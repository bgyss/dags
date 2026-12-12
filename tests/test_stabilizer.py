"""Phase 3: specular score, U-Net size, recurrence, facetization, temporal metrics, training step."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dags.metrics.temporal import ewarp, tlp
from dags.stabilizer.facetize import Facetizer, jittered_grid, triangle_map
from dags.stabilizer.recurrent import (
    ALBEDO_EPS,
    RecurrentStabilizer,
    blur,
    demodulated_log,
    illumination_key,
    remodulate,
)
from dags.stabilizer.train_stabilizer import _hflip, temporal_loss
from dags.stabilizer.unet import IN_CHANNELS, PARAM_TARGET, PARAM_TOLERANCE, StabilizerUNet, param_count
from dags.warp import specular_score

# --- warp additions ------------------------------------------------------------------------------


def test_specular_score_limits():
    rough = torch.tensor([0.0, 0.0, 1.0, 0.5]).view(4, 1, 1, 1)
    motion = torch.zeros(4, 2, 1, 1)
    motion[0, 0] = 10.0  # mirror, fast
    motion[1, 0] = 1.0  # mirror, half of m0
    motion[2, 0] = 10.0  # diffuse, fast
    motion[3, 1] = 10.0  # mid roughness, fast
    s = specular_score(rough, motion, p=2.0, m0=2.0).flatten()
    assert torch.allclose(s, torch.tensor([1.0, 0.5, 0.0, 0.25]))
    assert float(specular_score(rough, torch.zeros_like(motion)).abs().max()) == 0.0


# --- U-Net and recurrence ------------------------------------------------------------------------


def test_unet_param_count_matches_paper():
    n = param_count(StabilizerUNet())
    assert abs(n - PARAM_TARGET) / PARAM_TARGET <= PARAM_TOLERANCE, n


def test_unet_starts_as_identity_on_key():
    net = StabilizerUNet()
    x = torch.randn(2, IN_CHANNELS, 32, 48)
    with torch.no_grad():
        l_s, g, d = net(x)
    assert l_s.shape == (2, 3, 32, 48) and g.shape == (2, 1, 32, 48)
    assert torch.equal(l_s, x[:, :3])  # zero-initialized head
    assert float(g.abs().max()) == 0.0 and float(d.abs().max()) == 0.0


def test_unet_odd_sizes():
    l_s, _, _ = StabilizerUNet()(torch.randn(1, IN_CHANNELS, 37, 53))
    assert l_s.shape[-2:] == (37, 53)


def _seq(n=1, t=3, h=16, w=16, motion=0.0, hweight=1.0):
    return {
        "key": torch.randn(n, t, 3, h, w),
        "guides": torch.randn(n, t, 7, h, w),
        "motion": torch.full((n, t, 2, h, w), motion),
        "hweight": torch.full((n, t, 1, h, w), hweight),
    }


def test_no_history_is_per_frame():
    model = RecurrentStabilizer()
    seq = _seq()
    out, w = model(seq, use_history=False)
    for t in range(3):
        single = {k: v[:, t : t + 1] for k, v in seq.items()}
        ref, _ = model(single, use_history=False)
        assert torch.allclose(out[:, t], ref[:, 0])
    assert float(w.abs().max()) == 0.0


def test_history_blends_with_gate_and_weight():
    """With the zero-init head, σ(g) = 0.5 and L^s = key, so L̂_t = key + 0.5·h·(L̂_{t−1} − key)."""
    model = RecurrentStabilizer()
    seq = _seq(hweight=0.6)
    out, w = model(seq)
    assert torch.allclose(out[:, 0], seq["key"][:, 0])
    expected = seq["key"][:, 1] + 0.3 * (out[:, 0] - seq["key"][:, 1])
    assert torch.allclose(out[:, 1], expected, atol=1e-6)
    assert torch.allclose(w[:, 1:], torch.full_like(w[:, 1:], 0.3))


def test_history_is_ignored_where_weight_is_zero():
    model = RecurrentStabilizer()
    seq = _seq(hweight=0.0)
    a, _ = model(seq, use_history=True)
    b, _ = model(seq, use_history=False)
    assert torch.allclose(a, b)


def test_demodulation_round_trip():
    rgb = torch.rand(1, 3, 8, 8) + 0.1
    albedo = torch.rand(1, 3, 8, 8)
    assert torch.allclose(remodulate(demodulated_log(rgb, albedo), albedo), rgb, rtol=1e-5)
    assert ALBEDO_EPS > 0


def test_blur_preserves_constants_and_mean():
    x = torch.full((1, 3, 20, 20), 2.5)
    assert torch.allclose(blur(x), x)
    y = torch.zeros(1, 1, 31, 31)
    y[..., 15, 15] = 1.0
    b = blur(y)
    assert abs(float(b.sum()) - 1.0) < 1e-5 and float(b[..., 15, 15]) < 0.2


def test_key_of_converged_image_is_close_to_target():
    """The key is the blurred demodulated input: for a smooth noise-free input it matches the target."""
    rgb = torch.full((1, 3, 16, 16), 0.3)
    albedo = torch.full((1, 3, 16, 16), 0.5)
    assert torch.allclose(illumination_key(rgb, albedo), demodulated_log(rgb, albedo), atol=1e-5)


# --- facetization ------------------------------------------------------------------------------------


def test_grid_hull_is_full_frame():
    pts = jittered_grid(50, 70, spacing=10)
    assert pts[:, 0].min() == 0 and pts[:, 0].max() == 70
    assert pts[:, 1].min() == 0 and pts[:, 1].max() == 50
    for corner in ([0, 0], [70, 0], [0, 50], [70, 50]):
        assert (np.abs(pts - corner).sum(1) < 1e-9).any()


def test_triangle_map_covers_every_pixel_and_is_deterministic():
    ids, n = triangle_map(40, 60, spacing=8)
    assert ids.shape == (40, 60) and ids.min() >= 0 and ids.max() < n
    assert np.array_equal(ids, triangle_map(40, 60, spacing=8)[0])
    assert not np.array_equal(ids, triangle_map(40, 60, spacing=8, seed=1)[0])


def test_facetize_constant_and_piecewise_constant_and_mean():
    fz = Facetizer(40, 60, spacing=8)
    c = torch.full((2, 3, 40, 60), 0.7)
    assert torch.allclose(fz(c), c)
    x = torch.rand(2, 3, 40, 60)
    y = fz(x)
    ids = torch.from_numpy(triangle_map(40, 60, spacing=8)[0])
    for tri in (0, 5, int(ids.max())):
        m = ids == tri
        vals = y[0, 0][m]
        assert torch.allclose(vals, vals[0].expand_as(vals))
        assert torch.allclose(vals[0], x[0, 0][m].mean(), atol=1e-6)
    assert torch.allclose(y.mean((-2, -1)), x.mean((-2, -1)), atol=1e-6)  # area-weighted mean preserved
    assert torch.allclose(fz(fz(x)), fz(x), atol=1e-6)  # idempotent


def test_facetize_rejects_wrong_size():
    with pytest.raises(ValueError):
        Facetizer(16, 16)(torch.zeros(1, 3, 16, 17))


# --- temporal metrics --------------------------------------------------------------------------------


def test_ewarp_zero_for_consistent_motion():
    torch.manual_seed(0)
    base = torch.rand(1, 3, 24, 40)
    frames = torch.cat([base, torch.roll(base, 2, dims=-1)])  # content moves +2 px in x
    motion = torch.zeros(2, 2, 24, 40)
    motion[1, 0] = 2.0
    valid = torch.ones(2, 1, 24, 40)
    valid[1, ..., :2] = 0  # wrapped-around columns
    assert ewarp(frames, motion, valid) < 1e-9
    assert ewarp(frames, torch.zeros_like(motion), valid) > 1.0  # ignoring motion is penalized


def test_tlp_with_l1_distance():
    d = lambda a, b: (a - b).abs().mean((1, 2, 3))  # noqa: E731
    gt = torch.rand(4, 3, 8, 8)
    assert tlp(gt, gt, d) == 0.0
    static = torch.rand(1, 3, 8, 8).expand(4, 3, 8, 8)
    flicker = static + torch.tensor([0.0, 0.1, 0.0, 0.1]).view(4, 1, 1, 1)
    assert abs(tlp(flicker, static, d) - 0.1) < 1e-6


# --- training ----------------------------------------------------------------------------------------


def test_temporal_loss_zero_when_change_matches_target():
    target = torch.randn(2, 3, 3, 8, 8)
    motion = torch.zeros(2, 3, 2, 8, 8)
    valid = torch.ones(2, 3, 1, 8, 8)
    assert float(temporal_loss(target + 0.5, target, motion, valid)) < 1e-7  # constant offset: same change
    noisy = target + torch.randn_like(target)
    assert float(temporal_loss(noisy, target, motion, valid)) > 0.1


def test_hflip_negates_x_motion_and_normal_x():
    win = {
        "key": torch.arange(4.0).view(1, 1, 1, 4).expand(2, 3, 1, 4).clone(),
        "guides": torch.ones(2, 7, 1, 4),
        "motion": torch.ones(2, 2, 1, 4),
    }
    out = _hflip(win)
    assert torch.equal(out["key"][0, 0, 0], torch.tensor([3.0, 2, 1, 0]))
    assert torch.equal(out["motion"][0, :, 0, 0], torch.tensor([-1.0, 1.0]))
    assert float(out["guides"][0, 3, 0, 0]) == -1.0 and float(out["guides"][0, 4, 0, 0]) == 1.0


def test_training_reduces_loss_on_toy_sequence():
    """A smooth illumination target behind a noisy key: a few Adam steps must cut the L1 loss."""
    torch.manual_seed(0)
    n, t, h, w = 2, 4, 16, 16
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    target = (0.5 * xx + 0.3 * yy).expand(n, t, 3, h, w).contiguous()
    seq = _seq(n, t, h, w, hweight=1.0)
    seq["key"] = target + 0.5 * torch.randn_like(target)
    model = RecurrentStabilizer()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        pred, _ = model(seq)
        loss = (pred - target).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.6 * losses[0], (losses[0], losses[-1])

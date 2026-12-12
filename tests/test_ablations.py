"""Phase 8: CKA probe, hue sweep metrics, f_depth, and the ablation drivers."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from dags.ablations import (
    albedo_ablation,
    cka_probe,
    donor_clip,
    donor_sweep,
    hue_clip,
    hue_sweep,
    stream_ablation,
)
from dags.infer import InferOptions
from dags.metrics.cka import (
    gaussian_mi,
    linear_cka,
    positional_basis,
    probe,
    rbf_cka,
    remove_positional,
)
from dags.metrics.disentangle import (
    affine_r2,
    disparity,
    f_depth,
    f_normal,
    hsv_to_rgb,
    hue_match,
    hue_response,
    rgb_to_hsv,
    rotate_hue,
)
from dags.stabilizer.recurrent import illumination_key

from .test_infer import renderer, synthetic_clip


# --- CKA / MI -----------------------------------------------------------------------------------------------
def test_linear_cka_invariances():
    torch.manual_seed(0)
    x = torch.randn(300, 20)
    q, _ = torch.linalg.qr(torch.randn(20, 20))
    assert abs(linear_cka(x, x) - 1) < 1e-9
    assert abs(linear_cka(x, 3.0 * x @ q) - 1) < 1e-9  # orthogonal transform + isotropic scale
    assert linear_cka(x, torch.randn(300, 20)) < 0.15  # independent features
    assert abs(linear_cka(x, x + 5.0) - 1) < 1e-9  # centring removes offsets


def test_rbf_cka_identity_and_independence():
    torch.manual_seed(1)
    x = torch.randn(200, 8)
    assert abs(rbf_cka(x, x) - 1) < 1e-9
    assert rbf_cka(x, torch.randn(200, 8)) < 0.2


def test_gaussian_mi_matches_closed_form():
    """For a 1-D Gaussian pair with correlation ρ, I = −½ log(1 − ρ²)."""
    g = torch.Generator().manual_seed(2)
    n, rho = 20000, 0.8
    a = torch.randn(n, 1, generator=g)
    b = rho * a + math.sqrt(1 - rho**2) * torch.randn(n, 1, generator=g)
    assert abs(gaussian_mi(a, b, k=1) - (-0.5 * math.log(1 - rho**2))) < 0.03
    assert gaussian_mi(a, torch.randn(n, 1, generator=g), k=1) < 0.01


def test_positional_removal_kills_the_shared_component():
    """Both branches share a per-token positional pattern plus independent per-frame content."""
    g = torch.Generator().manual_seed(3)
    frames, tokens, d = 6, 64, 16
    pos = torch.randn(tokens, 4, generator=g)
    mix_g, mix_a = torch.randn(4, d, generator=g), torch.randn(4, d, generator=g)
    c_g = (pos @ mix_g) * 3 + torch.randn(frames, tokens, d, generator=g)
    c_a = (pos @ mix_a) * 3 + torch.randn(frames, tokens, d, generator=g)
    flat = lambda e: e.reshape(-1, d)  # noqa: E731
    before = linear_cka(flat(c_g), flat(c_a))
    after = linear_cka(
        flat(remove_positional(c_g, positional_basis(c_g, 4))),
        flat(remove_positional(c_a, positional_basis(c_a, 4))),
    )
    assert before > 0.5 and after < 0.1
    rep = probe(c_g, c_a, k_pos=4)
    assert rep["raw"]["cross_linear_cka"] > rep["no_positional"]["cross_linear_cka"]
    assert {"within_geometry_linear_cka", "within_appearance_linear_cka"} <= set(rep["raw"])


# --- hue ----------------------------------------------------------------------------------------------------
def test_hsv_round_trip_and_known_hues():
    x = torch.rand(3, 9, 7) * 4  # HDR values are fine
    assert torch.allclose(hsv_to_rgb(rgb_to_hsv(x)), x, atol=1e-5)
    prim = torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]).T.reshape(3, 1, 3)
    assert torch.allclose(rgb_to_hsv(prim)[0, 0], torch.tensor([0.0, 120.0, 240.0]))


def test_rotate_hue():
    x = torch.rand(3, 5, 5)
    assert torch.allclose(rotate_hue(x, 0), x, atol=1e-5)
    assert torch.allclose(rotate_hue(x, 360), x, atol=1e-5)
    red = torch.tensor([1.0, 0, 0]).view(3, 1, 1)
    assert torch.allclose(rotate_hue(red, 120), torch.tensor([0.0, 1, 0]).view(3, 1, 1), atol=1e-6)


def test_hue_response_and_match():
    torch.manual_seed(0)
    base = torch.rand(3, 16, 16) * 0.8 + 0.1
    base[0] *= 2  # chromatic
    follows = {d: rotate_hue(base, d) for d in (30.0, 60.0)}
    ignores = {d: base.clone() for d in (30.0, 60.0)}
    assert abs(hue_response(follows, base) - 1) < 0.02
    assert abs(hue_response(ignores, base)) < 1e-6
    assert hue_match(rotate_hue(base, 45), rotate_hue(base, 45)) > 0.999
    assert hue_match(base, rotate_hue(base, 180)) < 0


# --- f_depth ------------------------------------------------------------------------------------------------
def test_f_depth_and_normal():
    g = torch.Generator().manual_seed(4)
    own = torch.rand(32, 32, generator=g) * 5 + 1
    donor = torch.rand(32, 32, generator=g) * 5 + 1
    est_own = 3 * disparity(own) + 0.2
    assert f_depth(est_own, own, donor)["f_depth"] > 0.95
    shared = torch.linspace(0, 1, 32).view(32, 1).expand(32, 32)  # common floor-to-ceiling gradient
    own_s, donor_s = 1 / (shared + 0.2 * disparity(own)), 1 / (shared + 0.2 * disparity(donor))
    r = f_depth(disparity(own_s), own_s, donor_s)
    assert r["f_depth"] < 0.8 and r["f_depth_partial"] > 0.95  # partial R² removes the shared structure
    assert f_depth(3 * disparity(donor) - 1, own, donor)["f_depth"] < 0.05
    assert abs(affine_r2(est_own, disparity(own)) - 1) < 1e-9
    n_own = torch.nn.functional.normalize(torch.randn(3, 8, 8, generator=g), dim=0)
    n_don = -n_own
    assert f_normal(n_own, n_own, n_don)["f_normal"] == 1.0


# --- drivers on the synthetic clip --------------------------------------------------------------------------
def _l1_metrics(linear, clip):
    return {"l1": float((linear - clip.seq.gt).abs().mean())}


def test_stream_and_albedo_ablation_arms():
    r, clip = renderer(), synthetic_clip(t=2)
    with torch.no_grad():
        r.model.enc_g.proj.weight.normal_(std=0.05)
        r.model.enc_a.proj.weight.normal_(std=0.05)
    s = stream_ablation(r, clip, InferOptions(steps=1, guidance=False), _l1_metrics)
    assert set(s) == {"full", "no_geometry", "no_appearance"} and len({v["l1"] for v in s.values()}) == 3
    a = albedo_ablation(r, clip, InferOptions(steps=1, guidance=False), _l1_metrics)
    assert set(a) == {"full", "no_albedo (inference-only proxy)"}


def test_hue_clip_keeps_inputs_consistent():
    clip = synthetic_clip(t=2)
    lit = hue_clip(clip, 90, "lit")
    assert torch.allclose(lit.seq.key, illumination_key(lit.seq.rgb_1spp, lit.seq.albedo))
    assert not torch.allclose(lit.seq.rgb_1spp, clip.seq.rgb_1spp)
    assert torch.equal(lit.seq.albedo, clip.seq.albedo)
    alb = hue_clip(clip, 90, "albedo")
    assert torch.allclose(alb.buffers["albedo"], alb.seq.guides[:, :3])
    assert torch.equal(alb.seq.rgb_1spp, clip.seq.rgb_1spp)
    with pytest.raises(ValueError):
        hue_clip(clip, 10, "bogus")


def test_hue_sweep_runs():
    res = hue_sweep(renderer(), synthetic_clip(t=1), InferOptions(steps=1, guidance=False), deltas=(60.0,))
    assert set(res) == {"lit", "albedo", "deltas"} and "hue_match" in res["lit"]


def test_donor_swap_and_sweep():
    clip, donor = synthetic_clip(t=2, seed=0), synthetic_clip(t=2, seed=1)
    clip.depth_metric = torch.rand(2, 64, 64) * 4 + 1
    donor.depth_metric = torch.rand(2, 64, 64) * 4 + 1
    swapped = donor_clip(clip, donor)
    assert torch.equal(swapped.buffers["depth"], donor.buffers["depth"])
    assert torch.equal(swapped.buffers["albedo"], clip.buffers["albedo"])
    own_est = iter([3 * disparity(clip.depth_metric[t]) for t in range(2)])
    res = donor_sweep(
        renderer(), clip, donor, InferOptions(steps=1, guidance=False), lambda img: next(own_est)
    )
    assert res["frames"] == 2 and res["f_depth"] > 0.95


def test_cka_probe_on_renderer():
    r, clip = renderer(), synthetic_clip(t=4)
    with torch.no_grad():
        r.model.enc_g.proj.weight.normal_(std=0.05)
        r.model.enc_a.proj.weight.normal_(std=0.05)
    rep = cka_probe(r, clip, InferOptions(steps=1, guidance=False), k_pos=2)
    assert set(rep) == {"raw", "no_positional"}
    assert all(np.isfinite(v) for v in rep["raw"].values())

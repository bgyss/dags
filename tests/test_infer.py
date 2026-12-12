"""Phase 6: latent temporal guidance, motion gating, and the streaming renderer with P/G switches."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from dags.backbone import flux2
from dags.backbone.mock import MockVAE
from dags.flow import euler_sample, linear_sigmas
from dags.guidance import guidance_lambda, guided_euler_sample, latent_mask, motion_gate
from dags.infer import ARMS, Clip, InferOptions, Renderer, factorial, select_guidance
from dags.stabilizer.data import Sequence
from dags.stabilizer.recurrent import RecurrentStabilizer

from .test_flow import tiny_batch, tiny_model

H = W = 64


def synthetic_clip(t: int = 3, speed: float = 1.0, seed: int = 0) -> Clip:
    g = torch.Generator().manual_seed(seed)
    r = lambda c: torch.rand(t, c, H, W, generator=g)  # noqa: E731
    motion = torch.zeros(t, 2, H, W)
    motion[:, 0] = speed
    valid = torch.ones(t, 1, H, W)
    valid[0] = 0
    seq = Sequence(
        name="synthetic",
        key=r(3) - 1,
        guides=r(7) * 2 - 1,
        motion=motion,
        hweight=valid.clone(),
        valid=valid,
        albedo=r(3),
        rgb_1spp=r(3),
        gt=r(3) + 0.1,
        target=None,
    )
    buffers = {
        "depth": r(1) * 2 - 1,
        "normal": r(3) * 2 - 1,
        "albedo": r(3) * 2 - 1,
        "rgb_1spp": r(3) * 2 - 1,
    }
    return Clip("synthetic", seq, buffers)


def renderer(seed: int = 0) -> Renderer:
    torch.manual_seed(seed)
    return Renderer(tiny_model(seed), RecurrentStabilizer(), MockVAE())


# --- guidance ---------------------------------------------------------------------------------------------
def test_lambda_schedule():
    assert guidance_lambda(0.0, 0.5, 0.5) == 0.5
    assert guidance_lambda(0.25, 0.5, 0.5) == 0.25
    assert guidance_lambda(0.5, 0.5, 0.5) == 0.0 and guidance_lambda(0.9, 0.5, 0.5) == 0.0
    assert guidance_lambda(0.1, 0.5, 0.0) == 0.0


def test_latent_mask_is_min_pooled():
    v = torch.ones(1, 1, 32, 32)
    v[0, 0, 3, 20] = 0
    m = latent_mask(v, 16)
    assert m.shape == (1, 1, 2, 2)
    assert m.flatten().tolist() == [1.0, 0.0, 1.0, 1.0]


def test_motion_gate():
    m = torch.zeros(1, 2, 8, 8)
    assert motion_gate(m) == 1.0
    m[:, 0] = 10.0
    assert motion_gate(m, lo=4, hi=16) == 0.5
    m[:, 0] = 40.0
    assert motion_gate(m) == 0.0
    valid = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
    valid[..., :2, :] = True
    m[:, 0, 2:] = 0.0
    m[:, 0, :2] = 2.0
    assert motion_gate(m, valid) == 1.0  # speed measured on valid pixels only


def _model_and_conditions():
    m = tiny_model().eval()
    b = tiny_batch(1)
    with torch.no_grad():
        m.enc_g.proj.weight.normal_(std=0.02)
        c_g, c_a = m.conditions(b)
    return m, b, c_g, c_a


def test_zero_lambda_is_plain_euler():
    m, b, c_g, c_a = _model_and_conditions()
    x0 = torch.randn_like(b["z_gt"])
    s = linear_sigmas(4)
    ref = euler_sample(m, x0, s, c_g, c_a)
    z_prev = torch.randn_like(x0)
    assert torch.allclose(guided_euler_sample(m, x0, s, c_g, c_a, z_prev, None, 0.0), ref)
    assert torch.allclose(
        guided_euler_sample(m, x0, s, c_g, c_a, z_prev, torch.zeros_like(x0[:, :1]), 0.9, 2.0), ref
    )


def test_guidance_pulls_toward_previous_only_inside_mask():
    m, b, c_g, c_a = _model_and_conditions()
    x0 = torch.randn_like(b["z_gt"])
    s = linear_sigmas(4)
    ref = euler_sample(m, x0, s, c_g, c_a)
    z_prev = ref + 3.0
    mask = torch.zeros_like(x0[:, :1])
    mask[..., :2, :] = 1
    out = guided_euler_sample(m, x0, s, c_g, c_a, z_prev, mask, 0.9, 2.0)
    d_ref = (ref - z_prev).abs()[..., :2, :].mean()
    assert (out - z_prev).abs()[..., :2, :].mean() < 0.6 * d_ref  # pulled toward z_prev
    assert torch.allclose(
        out[..., 2:, :], ref[..., 2:, :], atol=0.5
    )  # outside the mask: only indirect change


# --- renderer ------------------------------------------------------------------------------------------
def test_render_shapes_and_switches():
    r, clip = renderer(), synthetic_clip()
    res = r.run(clip, InferOptions(steps=2))
    assert res["display"].shape == (3, 3, H, W) and res["linear"].min() >= 0
    assert res["relit"].shape == (3, 3, H, W)
    assert res["used_p"].tolist() == [False, True, True] and res["used_g"].tolist() == [False, True, True]
    off = r.run(clip, InferOptions(steps=2, history=False, guidance=False))
    assert not off["used_p"].any() and not off["used_g"].any()
    assert torch.allclose(off["display"][0], res["display"][0])  # frame 0 has no history either way


def test_fast_motion_disables_p_and_g():
    res = renderer().run(synthetic_clip(speed=40.0), InferOptions(steps=2))
    assert res["gate"].tolist() == [0.0, 0.0, 0.0]
    assert not res["used_p"].any() and not res["used_g"].any()


def test_guidance_with_zero_lambda_matches_guidance_off():
    r, clip = renderer(), synthetic_clip()
    a = r.run(clip, InferOptions(steps=2, guidance=True, lam_max=0.0))
    b = r.run(clip, InferOptions(steps=2, guidance=False))
    assert torch.allclose(a["display"], b["display"])


def test_history_changes_relit_prior():
    r, clip = renderer(), synthetic_clip()
    with_p = r.run(clip, InferOptions(steps=1, guidance=False))
    no_p = r.run(clip, InferOptions(steps=1, guidance=False, history=False))
    assert not torch.allclose(with_p["relit"][1:], no_p["relit"][1:])


def test_stream_drops():
    r, clip = renderer(), synthetic_clip(t=1)
    with torch.no_grad():
        r.model.enc_g.proj.weight.normal_(std=0.05)
        r.model.enc_a.proj.weight.normal_(std=0.05)
    full = r.run(clip, InferOptions(steps=2))
    no_geo = r.run(clip, InferOptions(steps=2, drop_streams=("geometry",)))
    both = r.run(clip, InferOptions(steps=2, drop_streams=("geometry", "appearance")))
    assert not torch.allclose(full["display"], no_geo["display"])
    with torch.no_grad():
        r.model.enc_g.proj.weight.zero_()
        r.model.enc_a.proj.weight.zero_()
    prior = r.run(clip, InferOptions(steps=2))
    assert torch.allclose(both["display"], prior["display"], atol=1e-6)


@pytest.mark.parametrize("source", ["relit", "noise", "albedo"])
def test_sources_run(source):
    res = renderer().run(synthetic_clip(t=2), InferOptions(steps=2, source=source))
    assert torch.isfinite(res["display"]).all()


def test_relit_source_with_zero_velocity_returns_relit_prior():
    """With σ going 1 → 0 and v ≡ 0, the output is the encoded R (decoded): the source is the prior."""
    r, clip = renderer(), synthetic_clip(t=1)
    r.model.velocity = lambda x, s: torch.zeros_like(x)
    res = r.run(clip, InferOptions(steps=3, guidance=False))
    from dags.data.transforms import tonemap

    expected = flux2.decode_latents(r.vae, flux2.encode_image(r.vae, tonemap(res["relit"]))).clamp(-1, 1)
    assert torch.allclose(res["display"], expected, atol=1e-5)


def test_factorial_and_selection():
    r, clip = renderer(), synthetic_clip()
    calls = []

    def metrics(linear, clip):
        calls.append(1)
        return {"mean": float(linear.mean())}

    out = factorial(r, clip, InferOptions(steps=1), metrics)
    assert set(out) == set(ARMS) and len(calls) == 4
    grid = [
        {"lam_max": 0.1, "psnr": 30.0, "tlp": 0.010},
        {"lam_max": 0.5, "psnr": 29.0, "tlp": 0.004},
        {"lam_max": 0.25, "psnr": 29.7, "tlp": 0.006},
    ]
    assert select_guidance(grid, base_psnr=30.0)["lam_max"] == 0.25
    assert select_guidance(grid, base_psnr=40.0) is None
    assert replace(InferOptions(), lam_max=0.1).lam_max == 0.1

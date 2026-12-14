"""Phase 4: flow-matching objective, sources, Euler sampler, the steered model and the training loop."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dags.backbone.mock import MockFlux2Transformer
from dags.backbone.prompt import mock_prompt
from dags.encoders import AppearanceEncoder, GeometryEncoder
from dags.flow import Steered, euler_sample, flow_loss, interpolate, linear_sigmas, make_source, sample_sigma

ROOT = Path(__file__).resolve().parents[1]
H = W = 64  # pixels; token grid 4x4
D = 32


def tiny_model(seed: int = 0, dim: int = D) -> Steered:
    torch.manual_seed(seed)
    t = MockFlux2Transformer(dim=dim, heads=4, in_channels=128, joint_attention_dim=24)
    kw = {"stem_widths": (8, 16), "trunk_widths": (16, 32), "buffer_dropout": 0.0, "feature_dropout": 0.0}
    p = mock_prompt(n_txt=4)
    return Steered(
        t, GeometryEncoder(dim, **kw), AppearanceEncoder(dim, **kw), p["prompt_embeds"], p["text_ids"]
    )


def tiny_batch(n: int = 2, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    b = {
        k: torch.randn(n, c, H, W, generator=g)
        for k, c in (("depth", 1), ("normal", 3), ("albedo", 3), ("rgb_1spp", 3), ("relit", 3))
    }
    b["z_gt"] = torch.randn(n, 128, H // 16, W // 16, generator=g)
    b["z_relit"] = b["z_gt"] + 0.3 * torch.randn(b["z_gt"].shape, generator=g)
    return b


# --- σ and sources ------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["logit_normal", "uniform"])
def test_sample_sigma_range_and_shift(mode):
    g = torch.Generator().manual_seed(0)
    s = sample_sigma(4096, mode, generator=g)
    assert s.min() > 0 and s.max() < 1
    shifted = sample_sigma(4096, mode, shift_mu=1.0, generator=torch.Generator().manual_seed(0))
    assert torch.all(shifted >= s - 1e-6) and shifted.mean() > s.mean()  # μ > 0 pushes toward σ = 1


def test_logit_normal_is_centred():
    s = sample_sigma(20000, generator=torch.Generator().manual_seed(0))
    assert abs(float(s.median()) - 0.5) < 0.02


def test_sources():
    z1 = torch.randn(2, 128, 4, 4)
    zr = torch.randn_like(z1)
    noise = make_source(z1, "noise", generator=torch.Generator().manual_seed(0))
    assert noise.shape == z1.shape and abs(float(noise.std()) - 1) < 0.1
    assert torch.equal(make_source(z1, "relit", zr), zr)
    jit = make_source(z1, "relit", zr, tau=0.1, generator=torch.Generator().manual_seed(0))
    assert 0 < float((jit - zr).std()) < 0.2
    with pytest.raises(ValueError):
        make_source(z1, "relit")
    with pytest.raises(ValueError):
        make_source(z1, "bogus")


def test_interpolation_endpoints_and_velocity():
    z1, x0 = torch.randn(3, 8, 2, 2), torch.randn(3, 8, 2, 2)
    xs, v = interpolate(z1, x0, torch.tensor([0.0, 1.0, 0.25]))
    assert torch.allclose(xs[0], z1[0]) and torch.allclose(xs[1], x0[1])
    assert torch.allclose(xs[2], 0.75 * z1[2] + 0.25 * x0[2])
    assert torch.allclose(v, x0 - z1)


# --- steered model ------------------------------------------------------------------------------------
def test_only_encoders_and_scales_are_trainable():
    m = tiny_model()
    assert not any(p.requires_grad for p in m.transformer.parameters())
    groups = m.trainable()
    assert sum(p.numel() for p in groups["scales"]) == 50
    trainable = {id(p) for p in m.parameters() if p.requires_grad}
    assert trainable == {id(p) for g in groups.values() for p in g}


def test_zero_init_velocity_equals_frozen_backbone():
    m = tiny_model().eval()
    b = tiny_batch()
    x, s = b["z_gt"], torch.tensor([0.3, 0.7])
    c_g, c_a = m.conditions(b)
    assert float(c_g.abs().max()) == 0 and float(c_a.abs().max()) == 0
    with torch.no_grad(), m.injector.conditioning(c_g, c_a):
        v = m.velocity(x, s)
    m.injector.detach()
    with torch.no_grad():
        ref = m.transformer(
            hidden_states=x.flatten(2).transpose(1, 2),
            encoder_hidden_states=m.prompt_embeds.expand(2, -1, -1),
            timestep=s,
            return_dict=False,
        )[0]
    assert torch.allclose(v.flatten(2).transpose(1, 2), ref)


class _Oracle(Steered):
    """Velocity field of the straight path to a known z1: v(x, σ) = (x − z1) / σ."""

    def __init__(self, z1):
        super().__init__(*_parts())
        self.z1 = z1

    def velocity(self, x, sigma):
        return (x - self.z1) / sigma.view(-1, 1, 1, 1)


def _parts():
    m = tiny_model()
    m.injector.detach()
    return m.transformer, m.enc_g, m.enc_a, m.prompt_embeds, m.text_ids


@pytest.mark.parametrize("steps", [1, 2, 8])
def test_euler_with_exact_velocity_lands_on_target(steps):
    z1 = torch.randn(2, 128, 4, 4)
    x0 = torch.randn_like(z1)
    oracle = _Oracle(z1)
    c = torch.zeros(2, 16, D)
    out = euler_sample(oracle, x0, linear_sigmas(steps), c, c)
    assert torch.allclose(out, z1, atol=1e-5)


def test_flow_loss_backprops_only_into_trainables_under_checkpointing():
    m = tiny_model()
    m.transformer.enable_gradient_checkpointing()
    b = tiny_batch()
    with torch.no_grad():
        m.enc_g.proj.weight.normal_(std=0.01)  # leave zero-init so gradients reach the trunk
    c_g, c_a = m.conditions(b)
    with m.injector.conditioning(c_g, c_a):
        loss = flow_loss(m, b["z_gt"], b["z_relit"], torch.tensor([0.4, 0.6]))
        loss.backward()
    assert m.injector.s_g.grad is not None and m.enc_g.proj.weight.grad.abs().sum() > 0
    assert m.enc_a.proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in m.transformer.parameters())


# --- training loop --------------------------------------------------------------------------------------
def test_train_step_overfits_and_ema_round_trips():
    from dags.train import EMA, make_optimizer, train_step, trainable_state

    m = tiny_model(dim=144)  # dim >= 128 latent channels, so every target is reachable
    cfg = {"lr_encoders": 3e-3, "lr_scales": 1e-2, "weight_decay": 0.0, "grad_clip": 1.0, "bf16": False}
    opt = make_optimizer(m, cfg)
    ema = EMA(m, 0.9)
    b = tiny_batch()
    x0 = make_source(b["z_gt"], "noise", generator=torch.Generator().manual_seed(1))
    sigma = torch.tensor([0.3, 0.6])
    losses = [train_step(m, opt, b, x0, sigma, cfg, "cpu") for _ in range(80)]
    ema.update(m)
    assert losses[-1] < losses[0] / 3, (losses[0], losses[-1])
    before = {k: v.clone() for k, v in trainable_state(m).items()}
    with ema.applied(m):
        assert not torch.equal(trainable_state(m)["s_g"], before["s_g"])
    after = trainable_state(m)
    assert all(torch.equal(before[k], after[k]) for k in before)


BUNDLE = ROOT / "data/bundles/proc_slow"
LATENTS = ROOT / "latents/proc_slow"


@pytest.mark.skipif(
    not (BUNDLE.exists() and LATENTS.exists()), reason="needs the phase 2 bundle and latent cache"
)
def test_train_resumes_from_checkpoint(tmp_path):
    from dags.train import load_config, train

    over = [
        f"out={tmp_path}",
        "steps=2",
        "batch=1",
        "log_every=1",
        "save_every=1",
        "mock_dim=32",
        "device=cpu",
        f"train_bundles=[{BUNDLE}]",
        f"latents={ROOT / 'latents'}",
        f"relit_cache={ROOT / 'relit_cache'}",
    ]
    cfg = load_config(ROOT / "configs/train_mock_overfit.yaml", over)
    _check_resume(cfg, train)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_train_resumes_on_mps(tmp_path):
    """Regression: the checkpoint loads to CPU; the EMA shadow must follow the model back to the device."""
    from dags.train import load_config, train

    over = [
        f"out={tmp_path}",
        "steps=2",
        "batch=1",
        "log_every=1",
        "save_every=1",
        "mock_dim=32",
        "device=mps",
        f"train_bundles=[{BUNDLE}]",
        f"latents={ROOT / 'latents'}",
        f"relit_cache={ROOT / 'relit_cache'}",
    ]
    _check_resume(load_config(ROOT / "configs/train_mock_overfit.yaml", over), train)


def _check_resume(cfg, train):
    first = train(cfg)["log"]
    assert first[-1]["step"] == 2
    cfg["steps"] = 3
    log = train(cfg)["log"]
    assert [r["step"] for r in log if "loss" in r][-1] == 3 and len(log) == len(first) + 1


def test_random_crop_keeps_pixels_and_latents_registered():
    import numpy as np

    from dags.train import LATENT_FACTOR, random_crop

    h = w = 4  # latent cells -> 64x64 pixels
    # Encode each cell's (row, col) in both a latent and a pixel buffer so we can check registration.
    rows = torch.arange(h).view(h, 1).expand(h, w).float()
    cols = torch.arange(w).view(1, w).expand(h, w).float()
    z = torch.stack([rows, cols]).unsqueeze(0).repeat(3, 1, 1, 1)
    px = z.repeat_interleave(LATENT_FACTOR, -1).repeat_interleave(LATENT_FACTOR, -2)
    b = {"z_gt": z, "albedo": px}
    out = random_crop(b, 2 * LATENT_FACTOR, np.random.default_rng(0))
    assert out["z_gt"].shape == (3, 2, 2, 2) and out["albedo"].shape == (3, 2, 32, 32)
    pooled = out["albedo"][..., ::LATENT_FACTOR, ::LATENT_FACTOR]
    assert torch.equal(pooled, out["z_gt"])
    with pytest.raises(ValueError):
        random_crop(b, 24, np.random.default_rng(0))

"""Phase 5: relit-source training, non-temporal evaluation, step sweep and source comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from dags.evaluate import best_steps, compare, evaluate_checkpoint
from dags.flow import make_source

from .test_flow import tiny_batch, tiny_model
from .test_infer import renderer, synthetic_clip

ROOT = Path(__file__).resolve().parents[1]


def test_compare_counts_wins_and_mean_delta():
    base = {
        "a": {"psnr": 25.0, "lpips": 0.20},
        "b": {"psnr": 27.0, "lpips": 0.10},
        "c": {"psnr": 20.0, "lpips": 0.3},
    }
    new = {
        "a": {"psnr": 28.0, "lpips": 0.15},
        "b": {"psnr": 26.0, "lpips": 0.09},
        "c": {"psnr": 26.0, "lpips": 0.2},
    }
    c = compare(base, new)
    assert c["scenes"] == 3 and c["lpips_wins"] == 3 and c["psnr_wins"] == 2
    assert abs(c["mean_delta_psnr"] - (3 - 1 + 6) / 3) < 1e-9 and c["max_delta_psnr"] == 6.0
    assert c["pass"]
    assert not compare(base, base)["pass"]


def test_best_steps_by_lpips():
    per = {2: {"s": {"lpips": 0.2}}, 4: {"s": {"lpips": 0.1}}, 8: {"s": {"lpips": 0.15}}}
    assert best_steps(per) == 4


def test_relit_source_starts_closer_and_trains():
    """The relit source is a shorter path: the initial loss is lower than from noise, and it still trains."""
    from dags.train import make_optimizer, train_step

    cfg = {"lr_encoders": 3e-3, "lr_scales": 1e-2, "weight_decay": 0.0, "grad_clip": 1.0, "bf16": False}
    b = tiny_batch()
    sigma = torch.tensor([0.4, 0.7])
    noise = make_source(b["z_gt"], "noise", generator=torch.Generator().manual_seed(0))
    m_noise, m_relit = tiny_model(dim=144), tiny_model(dim=144)
    first_noise = train_step(m_noise, make_optimizer(m_noise, cfg), b, noise, sigma, cfg, "cpu")
    opt = make_optimizer(m_relit, cfg)
    relit = make_source(b["z_gt"], "relit", b["z_relit"])
    losses = [train_step(m_relit, opt, b, relit, sigma, cfg, "cpu") for _ in range(60)]
    assert losses[0] < first_noise
    assert losses[-1] < losses[0] / 3


def test_evaluate_checkpoint_on_synthetic_clip():
    def l1(linear, clip):
        return {
            "psnr": -float((linear - clip.seq.gt).abs().mean()),
            "lpips": float((linear - clip.seq.gt).abs().mean()),
        }

    out = evaluate_checkpoint(renderer(), [synthetic_clip(t=2)], "relit", [1, 2], l1)
    assert set(out) == {1, 2} and set(out[1]) == {"synthetic"}


BUNDLE = ROOT / "data/bundles/proc_slow"
STAB = ROOT / "checkpoints/stabilizer/stabilizer.pt"


@pytest.mark.skipif(
    not (BUNDLE.exists() and (ROOT / "latents/proc_slow").exists() and STAB.exists()),
    reason="needs the phase 2 bundle, latent cache and stabilizer checkpoint",
)
def test_cli_end_to_end_on_mock_checkpoints(tmp_path):
    """Train two 1-step mock checkpoints (noise and relit), then run the evaluation CLI on a real bundle."""
    from dags.evaluate import main
    from dags.train import load_config, train

    cks = []
    for src in ("noise", "relit"):
        over = [
            f"out={tmp_path / src}",
            "steps=1",
            "batch=1",
            "log_every=1",
            "save_every=1",
            "mock_dim=32",
            "device=cpu",
            f"source={src}",
            f"train_bundles=[{BUNDLE}]",
            f"latents={ROOT / 'latents'}",
            f"relit_cache={ROOT / 'relit_cache'}",
        ]
        train(load_config(ROOT / "configs/train_mock_overfit.yaml", over))
        cks.append(str(tmp_path / src / "last.pt"))
    out = tmp_path / "eval.json"
    main(
        [
            "--ckpt",
            cks[0],
            "--ckpt",
            cks[1],
            "--bundles",
            str(BUNDLE),
            "--steps",
            "1",
            "--device",
            "cpu",
            "--stabilizer",
            str(STAB),
            "--json",
            str(out),
        ]
    )
    rep = json.loads(out.read_text())
    assert rep["checkpoints"][cks[1]]["source"] == "relit"
    assert rep["compare"]["1"]["scenes"] == 1
    m = rep["checkpoints"][cks[0]]["results"]["1"]["proc_slow"]
    assert {"psnr", "msssim", "lpips", "delta_e", "ewarp", "tlp"} <= set(m)

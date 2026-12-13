"""Phase 7: OIDN (Blender) and RGB↔X baselines, and the Table 2 writer."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from dags.baselines.rgbx import load_pipeline, normalize_irradiance, output_to_linear, prepare_inputs
from dags.data.transforms import luminance
from dags.table2 import BEGIN, END, markdown_table, per_scene_table, write_results


def _blender() -> str | None:
    p = (
        os.environ.get("DAGS_BLENDER")
        or shutil.which("blender")
        or "/Applications/Blender.app/Contents/MacOS/Blender"
    )
    return p if p and Path(p).exists() else None


# --- RGB↔X adapter ------------------------------------------------------------------------------------------
def test_rgbx_inputs_follow_demo_conventions():
    h = w = 16
    albedo = torch.rand(3, h, w) * 1.5
    normal_cv = torch.nn.functional.normalize(torch.randn(3, h, w), dim=0)
    rough = torch.rand(1, h, w)
    relit = torch.rand(3, h, w) * 5
    a = prepare_inputs(albedo, normal_cv, rough, relit)
    assert set(a) == {"albedo", "normal", "roughness", "metallic", "irradiance"}
    assert all(v.shape == (3, h, w) for v in a.values())
    assert a["albedo"].max() <= 1 and float(a["metallic"].abs().max()) == 0
    assert torch.allclose(a["normal"][0], normal_cv[0]) and torch.allclose(a["normal"][1:], -normal_cv[1:])
    assert torch.allclose(a["normal"].norm(dim=0), torch.ones(h, w), atol=1e-5)
    assert float(a["irradiance"].min()) >= 0 and float(a["irradiance"].max()) <= 1


def test_irradiance_key_is_0p18():
    irr = torch.rand(3, 32, 32) * 0.01 + 0.001  # dim, so nothing clips at 1
    out = normalize_irradiance(irr)
    log_avg = torch.exp(torch.log(luminance(out).clamp_min(1e-6)).mean())
    assert abs(float(log_avg) - 0.18) < 1e-3


def test_rgbx_output_gamma_is_inverted():
    lin = torch.rand(3, 4, 5)
    img = lin.pow(1 / 2.2).permute(1, 2, 0).numpy()
    assert torch.allclose(output_to_linear(img), lin, atol=1e-5)


def test_rgbx_needs_the_authors_repo(tmp_path, monkeypatch):
    monkeypatch.delenv("DAGS_RGBX_REPO", raising=False)
    with pytest.raises(RuntimeError, match="DAGS_RGBX_REPO"):
        load_pipeline("cpu", repo=str(tmp_path))


# --- OIDN through Blender -----------------------------------------------------------------------------------
def test_exr_rgb_round_trip(tmp_path):
    from dags.baselines.oidn import read_rgb, write_rgb

    x = np.random.default_rng(0).uniform(0, 5, (6, 7, 3)).astype(np.float32)
    write_rgb(tmp_path / "x.exr", x)
    assert np.allclose(read_rgb(tmp_path / "x.exr"), x)


@pytest.mark.blender
@pytest.mark.skipif(_blender() is None, reason="Blender not found")
def test_oidn_denoises_and_keeps_orientation():
    from dags.baselines.oidn import denoise

    rng = np.random.default_rng(0)
    h, w = 64, 96
    yy, xx = np.mgrid[0:h, 0:w]
    clean = np.stack([xx / w, yy / h, 0.5 * np.ones_like(xx, dtype=float)], -1).astype(np.float32)
    clean[: h // 4, : w // 4] = 2.0  # bright corner: catches flips
    noisy = clean * rng.exponential(1.0, clean.shape).astype(np.float32)
    albedo = np.full_like(clean, 0.5)
    normal = np.zeros_like(clean)
    normal[..., 2] = -1
    out = denoise(noisy, albedo, normal, blender=_blender())
    assert out.shape == clean.shape
    assert np.mean((out - clean) ** 2) < 0.3 * np.mean((noisy - clean) ** 2)
    assert out[: h // 4, : w // 4].mean() > 1.5 and out[-h // 4 :, -w // 4 :].mean() < 1.5


# --- Table 2 ------------------------------------------------------------------------------------------------
def _m(psnr, lpips):
    base = {"psnr": psnr, "msssim": 0.9, "lpips": lpips, "delta_e": 1.0, "ewarp": 0.5, "tlp": 0.01}
    return {"gain": base, "raw": base}


def test_markdown_table_bolds_best_per_column():
    t = markdown_table({"A": _m(30.0, 0.2), "B": _m(25.0, 0.1)})
    lines = t.splitlines()
    assert lines[0].startswith("| Method | PSNR↑")
    assert "**30.00**" in lines[2] and "**0.100**" in lines[3] and "**0.200**" not in t


def test_write_results_replaces_block(tmp_path):
    p = tmp_path / "results.md"
    p.write_text("# R\n\nintro\n\n" + BEGIN + "\nold\n" + END + "\n\nafter\n")
    write_results(p, "new table")
    write_results(p, "newer table")
    text = p.read_text()
    assert "old" not in text and "new table" not in text and text.count("newer table") == 1
    assert text.startswith("# R") and text.rstrip().endswith("after")


def test_per_scene_table_bolds_best_psnr_and_marks_missing():
    t = per_scene_table({"s1": {"A": _m(30.0, 0.2), "B": _m(25.0, 0.1)}, "s2": {"A": _m(20.0, 0.3)}})
    lines = t.splitlines()
    assert lines[0] == "| Scene | A | B |"
    assert "**30.00** / 0.200 / 0.0100" in lines[2] and "25.00 / 0.100" in lines[2]
    assert lines[3].endswith("| — |")

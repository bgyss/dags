"""The Table 2 metric protocol, applied identically to every method (plan §6).

`sequence_metrics(out_linear, gt_linear, motion, valid)` takes scene-linear (T, 3, H, W) sequences and
returns the mean over frames of PSNR, MS-SSIM, LPIPS and ΔE2000 plus E_warp and tLP, each computed both
**raw** and after the per-frame **exposure gain** (k·o, least squares against GT in linear space). All
image metrics are on `tonemap01` display values, with the same exposure for every method.
"""

from __future__ import annotations

import torch

from dags.data.transforms import tonemap01
from dags.metrics.image import apply_gain, mean_delta_e, msssim, psnr
from dags.metrics.temporal import Distance, ewarp, lpips_distance, tlp

METRICS = ("psnr", "msssim", "lpips", "delta_e", "ewarp", "tlp")
HIGHER_IS_BETTER = {
    "psnr": True,
    "msssim": True,
    "lpips": False,
    "delta_e": False,
    "ewarp": False,
    "tlp": False,
}


def _display_metrics(out01, gt01, motion, valid, dist: Distance) -> dict[str, float]:
    return {
        "psnr": float(psnr(out01, gt01).mean()),
        "msssim": float(msssim(out01, gt01).mean()),
        "lpips": float(dist(out01, gt01).mean()),
        "delta_e": float(mean_delta_e(out01, gt01).mean()),
        "ewarp": ewarp(out01, motion, valid) if len(out01) > 1 else float("nan"),
        "tlp": tlp(out01, gt01, dist) if len(out01) > 1 else float("nan"),
    }


def sequence_metrics(
    out_linear: torch.Tensor,
    gt_linear: torch.Tensor,
    motion: torch.Tensor,
    valid: torch.Tensor,
    exposure: float = 1.0,
    dist: Distance | None = None,
) -> dict[str, dict[str, float]]:
    dist = dist or lpips_distance("cpu")
    out_linear, gt_linear = out_linear.clamp_min(0), gt_linear.clamp_min(0)
    gt01 = tonemap01(gt_linear, exposure)
    raw = _display_metrics(tonemap01(out_linear, exposure), gt01, motion, valid, dist)
    gained = _display_metrics(
        tonemap01(apply_gain(out_linear, gt_linear), exposure), gt01, motion, valid, dist
    )
    return {"raw": raw, "gain": gained}


def mean_over(results: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    """Mean of `sequence_metrics` outputs over scenes (unweighted, as the paper's per-method means)."""
    out = {}
    for mode in results[0]:
        out[mode] = {k: float(sum(r[mode][k] for r in results) / len(results)) for k in results[0][mode]}
    return out

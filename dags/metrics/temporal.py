"""Temporal metrics: E_warp [Lai et al. 2018] and tLP [Chu et al. 2020].

Both take display-referred frames in [0, 1] (`tonemap01` of linear radiance), shaped (T, 3, H, W).

* `ewarp`: mean over t ≥ 1 of the masked MSE between O_t and W(O_{t−1}), warped with the bundle's
  motion and masked by history validity. Lai et al. use optical flow and an occlusion mask; we have exact
  G-buffer motion and validity. Reported ×10³ (`E_WARP_SCALE`): the paper does not state its scale, so
  only comparisons within this repo are meaningful.
* `tlp`: mean over t ≥ 1 of |d(O_t, O_{t−1}) − d(G_t, G_{t−1})| with d = LPIPS (AlexNet), i.e. unwarped
  consecutive-frame perceptual change, referenced to the change in ground truth.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import torch

from dags.warp import backward_warp

E_WARP_SCALE = 1e3

Distance = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def ewarp(
    frames: torch.Tensor, motion: torch.Tensor, valid: torch.Tensor, scale: float = E_WARP_SCALE
) -> float:
    errs = []
    for t in range(1, frames.shape[0]):
        warped, inside = backward_warp(frames[t - 1 : t], motion[t : t + 1])
        m = (valid[t : t + 1].bool() & inside).expand_as(warped).to(frames.dtype)
        errs.append(float((((frames[t : t + 1] - warped) ** 2) * m).sum() / m.sum().clamp_min(1)))
    return scale * sum(errs) / len(errs)


@cache
def _lpips_model(device: str):
    import lpips

    return lpips.LPIPS(net="alex", verbose=False).eval().to(device)


def lpips_distance(device: str = "cpu") -> Distance:
    """LPIPS (AlexNet) on [0, 1] images (N, 3, H, W) → (N,). Downloads AlexNet weights on first use."""
    model = _lpips_model(device)

    def d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model(a.to(device) * 2 - 1, b.to(device) * 2 - 1).flatten()

    return d


def tlp(frames: torch.Tensor, gt: torch.Tensor, dist: Distance) -> float:
    d_out = dist(frames[1:], frames[:-1])
    d_gt = dist(gt[1:], gt[:-1])
    return float((d_out - d_gt).abs().mean())

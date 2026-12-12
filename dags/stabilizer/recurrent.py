"""Recurrent lighting stabilizer (paper §2.3, plan §4.2): 1-spp + G-buffers → relit prior R.

Per frame t:
  1. demodulate:  ρ = I1 / (a + ε)                      (I1 firefly-clamped, a the albedo)
  2. fixed blur:  key = log(clamp(G_σ * ρ, 1e-3, 1e3))  (Gaussian σ≈1.5 px, not learned)
  3. U-Net:       L^s, g, δ = U(key, guides, W(L̂_{t-1}), h)
  4. recurrence:  L̂_t = L^s + h·σ(g) ⊙ (W(L̂_{t-1}) − L^s) + δ
                  h = v · (1 − s_spec) · inside             (usable-history weight, precomputed)
  5. remodulate:  (a + ε) ⊙ exp(L̂_t)
  6. facetize → R (see facetize.py)

[choice] The blur runs on demodulated *linear* radiance before the log: at 1 spp most pixels are 0,
and blurring after the log would average many log(1e-3) floor values into a heavily biased key.
[choice] `use_history=False` is the paper's "no P" arm: the gate input and the history weight are
zero, so L̂_t = L^s_t + δ_t (the per-frame spatial path).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from dags.stabilizer.unet import StabilizerUNet
from dags.warp import backward_warp

ALBEDO_EPS = 0.02
RATIO_MIN, RATIO_MAX = 1e-3, 1e3
BLUR_SIGMA = 1.5


def gaussian_kernel(sigma: float = BLUR_SIGMA) -> torch.Tensor:
    r = max(1, math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def blur(x: torch.Tensor, sigma: float = BLUR_SIGMA) -> torch.Tensor:
    """Separable Gaussian blur of (N, C, H, W) with reflect padding."""
    k = gaussian_kernel(sigma).to(x)
    r = k.numel() // 2
    c = x.shape[1]
    x = F.pad(x, (r, r, 0, 0), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    x = F.pad(x, (0, 0, r, r), mode="reflect")
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def demodulated_log(rgb: torch.Tensor, albedo: torch.Tensor) -> torch.Tensor:
    """log(clamp(rgb / (a + ε))): the log-illumination target when rgb is GT."""
    return torch.log((rgb / (albedo + ALBEDO_EPS)).clamp(RATIO_MIN, RATIO_MAX))


def illumination_key(rgb_1spp: torch.Tensor, albedo: torch.Tensor, sigma: float = BLUR_SIGMA) -> torch.Tensor:
    ratio = rgb_1spp / (albedo + ALBEDO_EPS)
    return torch.log(blur(ratio, sigma).clamp(RATIO_MIN, RATIO_MAX))


def remodulate(log_l: torch.Tensor, albedo: torch.Tensor) -> torch.Tensor:
    return (albedo + ALBEDO_EPS) * torch.exp(log_l)


class RecurrentStabilizer(nn.Module):
    """Runs the U-Net over a sequence with gated, warped history.

    `forward(seq, use_history)` takes a dict of (N, T, C, H, W) tensors:
      key     (3)  illumination_key(I1, a)
      guides  (7)  albedo_to_model(a), normal, depth_to_model(depth)
      motion  (2)  bundle motion, pixels, p_t − p_{t−1}
      hweight (1)  v · (1 − s_spec) in [0, 1]; frame 0 is ignored (no history)
    and returns L̂ (N, T, 3, H, W) plus the effective history weights (N, T, 1, H, W) for inspection."""

    def __init__(self, unet: StabilizerUNet | None = None):
        super().__init__()
        self.unet = unet or StabilizerUNet()

    def step(self, key, guides, motion, hweight, prev: torch.Tensor | None):
        if prev is None:
            warped, h = key, torch.zeros_like(hweight)
        else:
            warped, inside = backward_warp(prev, motion)
            h = hweight * inside.to(hweight.dtype)
        l_s, gate_logit, delta = self.unet(torch.cat([key, guides, warped, h], 1))
        w = h * torch.sigmoid(gate_logit)
        return l_s + w * (warped - l_s) + delta, w

    def forward(
        self, seq: dict[str, torch.Tensor], use_history: bool = True, prev: torch.Tensor | None = None
    ):
        outs, weights = [], []
        for t in range(seq["key"].shape[1]):
            l_hat, w = self.step(
                seq["key"][:, t],
                seq["guides"][:, t],
                seq["motion"][:, t],
                seq["hweight"][:, t],
                prev if use_history else None,
            )
            outs.append(l_hat)
            weights.append(w)
            prev = l_hat
        return torch.stack(outs, 1), torch.stack(weights, 1)

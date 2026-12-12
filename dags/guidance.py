"""Training-free temporal guidance (paper §2.6, plan §4.8), in latent space.

At Euler steps with σ < σ_max the clean estimate x̂ = x_σ − σ·v is pulled toward the encoded, warped previous
output on validly reprojected tokens:

    x̂ ← x̂ + λ(σ)·M ⊙ (z_prev − x̂),     λ(σ) = λ_max · max(0, 1 − σ/σ_max)

and the step continues from the guided estimate: x_{σ'} = (1 − σ')·x̂_g + σ'·(x̂ + v). With λ = 0 this is
exactly the plain Euler step x + (σ' − σ)·v. [choice] The source estimate x̂ + v (not the stored source) is
reused, so guidance only changes the clean component.

`M` is the history validity min-pooled to the latent grid (a token is valid only if all its pixels are), and
`motion_gate` weakens guidance and disables the stabilizer history under fast camera motion (paper §2.6).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def guidance_lambda(sigma: float, lam_max: float, sigma_max: float) -> float:
    if sigma_max <= 0:
        return 0.0
    return lam_max * max(0.0, 1.0 - sigma / sigma_max)


def latent_mask(valid: torch.Tensor, stride: int = 16) -> torch.Tensor:
    """(N, 1, H, W) validity → (N, 1, H/stride, W/stride) float, min-pooled (conservative)."""
    return -F.max_pool2d(-valid.float(), stride)


def motion_gate(
    motion: torch.Tensor, valid: torch.Tensor | None = None, lo: float = 4.0, hi: float = 16.0
) -> float:
    """1 for slow motion (mean speed ≤ `lo` px/frame), 0 for fast (≥ `hi`), linear between."""
    speed = motion.norm(dim=-3)
    if valid is not None and bool(valid.any()):
        speed = speed[valid.bool().squeeze(-3)]
    s = float(speed.mean()) if speed.numel() else 0.0
    if hi <= lo:
        return float(s <= lo)
    return float(min(1.0, max(0.0, (hi - s) / (hi - lo))))


@torch.no_grad()
def guided_euler_sample(
    model,
    x0: torch.Tensor,
    sigmas: torch.Tensor,
    c_g: torch.Tensor,
    c_a: torch.Tensor,
    z_prev: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    lam_max: float = 0.0,
    sigma_max: float = 0.5,
) -> torch.Tensor:
    x = x0
    guide = z_prev is not None and lam_max > 0
    with model.injector.conditioning(c_g, c_a):
        for s, s_next in zip(sigmas[:-1].tolist(), sigmas[1:].tolist(), strict=True):
            sig = torch.full((x.shape[0],), s, device=x.device)
            v = model.velocity(x, sig).to(x.dtype)
            step = x + (s_next - s) * v
            lam = guidance_lambda(s, lam_max, sigma_max) if guide else 0.0
            if lam > 0:
                x_hat = x - s * v
                m = mask if mask is not None else torch.ones_like(x[:, :1])
                step = step + (1 - s_next) * lam * m * (z_prev - x_hat)
            x = step
    return x

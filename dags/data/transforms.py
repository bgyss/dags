"""The shared HDR -> model-space normalization (plan section 3.3). One fixed, invertible transform for
`GT`, `I1` and `R` alike, so nothing differs between the target and the source except content.

Model space is [-1, 1] channels-first tensors, which is what the FLUX.2 VAE (`encode_image`) expects.
All functions take and return torch tensors shaped (..., C, H, W).
"""

from __future__ import annotations

import torch

EPS = 1e-6


def srgb_oetf(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(0.0031308) ** (1 / 2.4) - 0.055)


def srgb_eotf(y: torch.Tensor) -> torch.Tensor:
    y = y.clamp(0, 1)
    return torch.where(y <= 0.04045, y / 12.92, ((y + 0.055) / 1.055) ** 2.4)


def tonemap(x: torch.Tensor, exposure: float = 1.0) -> torch.Tensor:
    """Scene-linear HDR -> [-1, 1]: exposure, Reinhard x/(1+x), sRGB OETF, affine to [-1, 1]."""
    y = (x * exposure).clamp_min(0)
    return srgb_oetf(y / (1 + y)) * 2 - 1


def inverse_tonemap(m: torch.Tensor, exposure: float = 1.0, max_value: float = 1e4) -> torch.Tensor:
    """Exact inverse of `tonemap` on its range (values that hit 1.0 map to `max_value`)."""
    r = srgb_eotf((m + 1) / 2).clamp(max=1 / (1 + 1 / max_value))
    return r / (1 - r) / exposure


def tonemap01(x: torch.Tensor, exposure: float = 1.0) -> torch.Tensor:
    """`tonemap` in [0, 1], for metrics and image dumps."""
    return (tonemap(x, exposure) + 1) / 2


def luminance(x: torch.Tensor) -> torch.Tensor:
    w = torch.tensor([0.2126, 0.7152, 0.0722], dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x * w).sum(-3, keepdim=True)


def clamp_fireflies(x: torch.Tensor, quantile: float = 0.999) -> torch.Tensor:
    """Scale down pixels whose luminance exceeds the per-image `quantile` (keeps hue). For the 1-spp input."""
    lum = luminance(x)
    flat = lum.flatten(-3)
    thr = torch.quantile(flat.float(), quantile, dim=-1, keepdim=True).to(x.dtype)
    thr = thr.view(*lum.shape[:-3], 1, 1, 1).clamp_min(EPS)
    scale = torch.where(lum > thr, thr / lum.clamp_min(EPS), torch.ones_like(lum))
    return x * scale


def depth_to_model(depth: torch.Tensor) -> torch.Tensor:
    """log depth, normalized per image to [-1, 1]; background (+inf) maps to +1."""
    hit = torch.isfinite(depth)
    logd = torch.log(torch.where(hit, depth, torch.ones_like(depth)).clamp_min(EPS))
    big = torch.finfo(logd.dtype).max
    lo = torch.where(hit, logd, torch.full_like(logd, big)).flatten(-3).amin(-1)
    hi = torch.where(hit, logd, torch.full_like(logd, -big)).flatten(-3).amax(-1)
    lo, hi = lo.view(*lo.shape, 1, 1, 1), hi.view(*hi.shape, 1, 1, 1)
    out = (logd - lo) / (hi - lo).clamp_min(EPS) * 2 - 1
    return torch.where(hit, out, torch.ones_like(out))


def albedo_to_model(albedo: torch.Tensor) -> torch.Tensor:
    return srgb_oetf(albedo) * 2 - 1


def normal_to_model(normal: torch.Tensor) -> torch.Tensor:
    """Camera-space unit normals are already in [-1, 1]; background stays 0."""
    return normal.clamp(-1, 1)


def hwc_to_chw(a) -> torch.Tensor:
    """numpy (H, W, C) or (N, H, W, C) -> float32 torch (C, H, W) / (N, C, H, W)."""
    t = torch.as_tensor(a, dtype=torch.float32)
    return t.movedim(-1, -3).contiguous()

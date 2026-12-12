"""Per-frame reconstruction metrics (plan §6, paper Table 2).

All image metrics take display-referred tensors in [0, 1], shaped (N, 3, H, W) (or (3, H, W)), except
`exposure_gain`, which works on scene-linear radiance before tonemapping.

* `exposure_gain`: least-squares scalar k = ⟨o, g⟩ / ⟨o, o⟩ per frame (paper Table 2 protocol).
* `psnr`, `ssim`, `msssim`: Gaussian-window SSIM (11 taps, σ 1.5, K1 0.01, K2 0.03) and the 5-scale MS-SSIM
  of Wang et al. 2003 (weights 0.0448/0.2856/0.3001/0.2363/0.1333), on the luma-free RGB mean over channels.
* `srgb_to_lab` and `delta_e2000`: CIE-Lab (D65) from sRGB display values, and CIEDE2000 (Sharma et al. 2005).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from dags.data.transforms import srgb_eotf

MSSSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _batched(x: torch.Tensor) -> torch.Tensor:
    return x[None] if x.ndim == 3 else x


def exposure_gain(out_linear: torch.Tensor, gt_linear: torch.Tensor) -> torch.Tensor:
    """(N,) least-squares gains k so that k·o best matches g in linear space."""
    o, g = _batched(out_linear).flatten(1).double(), _batched(gt_linear).flatten(1).double()
    return ((o * g).sum(1) / (o * o).sum(1).clamp_min(1e-12)).float()


def apply_gain(out_linear: torch.Tensor, gt_linear: torch.Tensor) -> torch.Tensor:
    o = _batched(out_linear)
    return o * exposure_gain(o, gt_linear).view(-1, 1, 1, 1)


def psnr(a: torch.Tensor, b: torch.Tensor, peak: float = 1.0) -> torch.Tensor:
    """(N,) PSNR in dB."""
    mse = ((_batched(a).double() - _batched(b).double()) ** 2).flatten(1).mean(1)
    return (10 * torch.log10(peak**2 / mse.clamp_min(1e-20))).float()


def _gauss(size: int = 11, sigma: float = 1.5, dtype=torch.float64, device=None) -> torch.Tensor:
    x = torch.arange(size, dtype=dtype, device=device) - (size - 1) / 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    return g / g.sum()


def _filter(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    c = x.shape[1]
    x = F.conv2d(x, g.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(x, g.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def _ssim_parts(a, b, g, data_range=1.0, k1=0.01, k2=0.03):
    c1, c2 = (k1 * data_range) ** 2, (k2 * data_range) ** 2
    mu_a, mu_b = _filter(a, g), _filter(b, g)
    saa = _filter(a * a, g) - mu_a**2
    sbb = _filter(b * b, g) - mu_b**2
    sab = _filter(a * b, g) - mu_a * mu_b
    cs = (2 * sab + c2) / (saa + sbb + c2)
    lum = (2 * mu_a * mu_b + c1) / (mu_a**2 + mu_b**2 + c1)
    return lum * cs, cs


def ssim(a: torch.Tensor, b: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """(N,) mean SSIM over pixels (valid filtering, no padding) and channels."""
    a, b = _batched(a).double(), _batched(b).double()
    s, _ = _ssim_parts(a, b, _gauss(device=a.device), data_range)
    return s.flatten(1).mean(1).float()


def msssim(a: torch.Tensor, b: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """(N,) MS-SSIM. Uses as many of the 5 scales as the image size allows (each needs ≥ 11 px), with the
    weights renormalized, so small crops still get a value."""
    a, b = _batched(a).double(), _batched(b).double()
    g = _gauss(device=a.device)
    n_scales = max(1, min(len(MSSSIM_WEIGHTS), int(math.log2(min(a.shape[-2:]) / 11)) + 1))
    w = torch.tensor(MSSSIM_WEIGHTS[:n_scales], dtype=torch.float64, device=a.device)
    w = w / w.sum()
    vals = []
    for i in range(n_scales):
        s, cs = _ssim_parts(a, b, g, data_range)
        if i == n_scales - 1:
            vals.append(s.flatten(1).mean(1).clamp_min(0))
        else:
            vals.append(cs.flatten(1).mean(1).clamp_min(0))
            a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    return torch.prod(torch.stack(vals, 0) ** w.view(-1, 1), 0).float()


# --- colour ------------------------------------------------------------------------------------------------
_RGB2XYZ = torch.tensor(
    [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]],
    dtype=torch.float64,
)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float64)


def srgb_to_lab(img: torch.Tensor) -> torch.Tensor:
    """sRGB display values in [0, 1], (..., 3, H, W) → CIE-Lab (D65), same shape."""
    lin = srgb_eotf(img.double())
    xyz = torch.einsum("ij,...jhw->...ihw", _RGB2XYZ.to(lin.device), lin)
    t = xyz / _WHITE.to(lin.device).view(3, 1, 1)
    delta = 6 / 29
    f = torch.where(t > delta**3, t.clamp_min(1e-12) ** (1 / 3), t / (3 * delta**2) + 4 / 29)
    L = 116 * f[..., 1:2, :, :] - 16
    a = 500 * (f[..., 0:1, :, :] - f[..., 1:2, :, :])
    b = 200 * (f[..., 1:2, :, :] - f[..., 2:3, :, :])
    return torch.cat([L, a, b], -3)


def delta_e2000(lab1: torch.Tensor, lab2: torch.Tensor) -> torch.Tensor:
    """CIEDE2000 difference; Lab along dim -3, or the last dim if dim -3 is not of size 3."""
    dim = -3 if lab1.ndim >= 3 and lab1.shape[-3] == 3 else -1
    L1, a1, b1 = lab1.double().unbind(dim)
    L2, a2, b2 = lab2.double().unbind(dim)
    C1, C2 = torch.hypot(a1, b1), torch.hypot(a2, b2)
    Cbar = (C1 + C2) / 2
    G = 0.5 * (1 - torch.sqrt(Cbar**7 / (Cbar**7 + 25.0**7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = torch.hypot(a1p, b1), torch.hypot(a2p, b2)
    h1p = torch.rad2deg(torch.atan2(b1, a1p)) % 360
    h2p = torch.rad2deg(torch.atan2(b2, a2p)) % 360
    h1p = torch.where((a1p == 0) & (b1 == 0), torch.zeros_like(h1p), h1p)
    h2p = torch.where((a2p == 0) & (b2 == 0), torch.zeros_like(h2p), h2p)
    dLp = L2 - L1
    dCp = C2p - C1p
    zero = (C1p * C2p) == 0
    dh = h2p - h1p
    dh = torch.where(dh > 180, dh - 360, torch.where(dh < -180, dh + 360, dh))
    dh = torch.where(zero, torch.zeros_like(dh), dh)
    dHp = 2 * torch.sqrt(C1p * C2p) * torch.sin(torch.deg2rad(dh) / 2)
    Lbp = (L1 + L2) / 2
    Cbp = (C1p + C2p) / 2
    hsum = h1p + h2p
    hbp = torch.where(
        zero,
        hsum,
        torch.where(
            (h1p - h2p).abs() <= 180, hsum / 2, torch.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)
        ),
    )
    T = (
        1
        - 0.17 * torch.cos(torch.deg2rad(hbp - 30))
        + 0.24 * torch.cos(torch.deg2rad(2 * hbp))
        + 0.32 * torch.cos(torch.deg2rad(3 * hbp + 6))
        - 0.20 * torch.cos(torch.deg2rad(4 * hbp - 63))
    )
    d_theta = 30 * torch.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * torch.sqrt(Cbp**7 / (Cbp**7 + 25.0**7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / torch.sqrt(20 + (Lbp - 50) ** 2)
    Sc = 1 + 0.045 * Cbp
    Sh = 1 + 0.015 * Cbp * T
    Rt = -torch.sin(torch.deg2rad(2 * d_theta)) * Rc
    return torch.sqrt(
        (dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh)
    ).float()


def mean_delta_e(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(N,) mean CIEDE2000 between two sRGB display images in [0, 1]."""
    return delta_e2000(srgb_to_lab(_batched(a)), srgb_to_lab(_batched(b))).flatten(1).mean(1)

"""Disentanglement metrics (paper §3.3, plan §6): hue sweep and donor-geometry `f_depth`.

**Hue sweep.** The hue of the *lit* inputs that feed R (the 1-spp radiance) is rotated by δ in HSV. If
appearance controls colour, the output hue should follow:
  * `hue_response`: least-squares slope (through the origin) of the output's local hue shift
    (hue(out_δ) − hue(out_0), wrapped to ±180°) against the target shift δ, over chromatic pixels and all δ.
    1 means the output follows fully, 0 means it ignores the rotation.
  * `hue_match`: mean cos(hue(out_δ) − hue(rotate(GT, δ))) over chromatic pixels: 1 is a perfect match.
  The **albedo negative control** rotates the albedo instead; the paper's claim is that albedo carries
  structure cues, not colour control, so its response should be small.

**Donor geometry.** Geometry buffers (D, N) come from a donor frame while appearance stays. An off-the-shelf
estimator (Depth Anything V2 for depth, DSINE for normals) is run on the output, and
  `f_depth = v_o / (v_o + v_d)`
compares agreement with the own geometry (v_o) and with the donor's (v_d). [choice] For depth, v is the R²
of a least-squares scale-and-shift fit of the estimate to each disparity map (relative depth estimators are
only defined up to an affine map); for normals, v is the mean positive cosine. f = 1: output follows its own
scene;
f = 0: output follows the donor geometry. Paper: 0.84/0.81/0.71 on high-motion scenes (median 0.57).
"""

from __future__ import annotations

import math

import torch

CHROMA_MIN = 0.1  # HSV saturation below which hue is undefined enough to skip


def rgb_to_hsv(rgb: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """(…, 3, H, W) non-negative RGB (any range) → H in degrees [0, 360), S in [0, 1], V = max."""
    r, g, b = rgb.unbind(-3)
    mx, _ = rgb.max(-3)
    mn, _ = rgb.min(-3)
    d = mx - mn
    h = torch.zeros_like(mx)
    safe = d.clamp_min(eps)
    h = torch.where(mx == r, ((g - b) / safe) % 6, h)
    h = torch.where(mx == g, (b - r) / safe + 2, h)
    h = torch.where(mx == b, (r - g) / safe + 4, h)
    h = torch.where(d <= eps, torch.zeros_like(h), h) * 60
    s = torch.where(mx > eps, d / mx.clamp_min(eps), torch.zeros_like(mx))
    return torch.stack([h % 360, s, mx], -3)


def hsv_to_rgb(hsv: torch.Tensor) -> torch.Tensor:
    h, s, v = hsv.unbind(-3)
    c = v * s
    hp = (h % 360) / 60
    x = c * (1 - (hp % 2 - 1).abs())
    z = torch.zeros_like(h)
    sector = hp.floor().clamp(0, 5).long()
    table = [(c, x, z), (x, c, z), (z, c, x), (z, x, c), (x, z, c), (c, z, x)]
    out = torch.zeros(*h.shape, 3, dtype=hsv.dtype, device=hsv.device)
    for i, (a, b_, cc) in enumerate(table):
        m = sector == i
        out[m] = torch.stack([a[m], b_[m], cc[m]], -1)
    return (out + (v - c).unsqueeze(-1)).movedim(-1, -3)


def rotate_hue(rgb: torch.Tensor, degrees: float) -> torch.Tensor:
    hsv = rgb_to_hsv(rgb.clamp_min(0))
    hsv = torch.stack([hsv[..., 0, :, :] + degrees, hsv[..., 1, :, :], hsv[..., 2, :, :]], -3)
    return hsv_to_rgb(hsv)


def _wrap(deg: torch.Tensor) -> torch.Tensor:
    return (deg + 180) % 360 - 180


def hue_response(
    outs: dict[float, torch.Tensor], base: torch.Tensor, chroma_min: float = CHROMA_MIN
) -> float:
    """`outs`: {δ: output (…, 3, H, W)} for each rotation; `base`: the δ = 0 output."""
    hb = rgb_to_hsv(base.clamp_min(0))
    num = den = 0.0
    for delta, out in outs.items():
        ho = rgb_to_hsv(out.clamp_min(0))
        m = (hb[..., 1, :, :] > chroma_min) & (ho[..., 1, :, :] > chroma_min)
        if not bool(m.any()):
            continue
        shift = _wrap(ho[..., 0, :, :] - hb[..., 0, :, :])[m].double()
        num += float(shift.sum() * delta)
        den += float(m.sum()) * delta * delta
    return num / den if den > 0 else float("nan")


def hue_match(out: torch.Tensor, target: torch.Tensor, chroma_min: float = CHROMA_MIN) -> float:
    ho, ht = rgb_to_hsv(out.clamp_min(0)), rgb_to_hsv(target.clamp_min(0))
    m = (ho[..., 1, :, :] > chroma_min) & (ht[..., 1, :, :] > chroma_min)
    if not bool(m.any()):
        return float("nan")
    return float(torch.cos(torch.deg2rad(ho[..., 0, :, :] - ht[..., 0, :, :]))[m].mean())


def _r2(est: torch.Tensor, refs: list[torch.Tensor], mask: torch.Tensor | None = None) -> float:
    """R² of the least-squares fit est ≈ Σ aᵢ·refᵢ + b over finite (masked) pixels."""
    e = est.double().flatten()
    rs = [r.double().flatten() for r in refs]
    m = torch.isfinite(e)
    for r in rs:
        m &= torch.isfinite(r)
    if mask is not None:
        m &= mask.flatten().bool()
    e, rs = e[m], [r[m] for r in rs]
    if e.numel() < len(rs) + 2 or any(float(r.var()) == 0 for r in rs):
        return float("nan")
    a = torch.stack([*rs, torch.ones_like(e)], 1)
    coef = torch.linalg.lstsq(a, e[:, None]).solution
    resid = e - (a @ coef).squeeze(1)
    return float(max(0.0, 1 - resid.var() / e.var().clamp_min(1e-30)))


def affine_r2(est: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    """R² of the least-squares fit est ≈ a·ref + b over finite (masked) pixels."""
    return _r2(est, [ref], mask)


def disparity(depth: torch.Tensor) -> torch.Tensor:
    """Inverse depth with background (inf) at 0, the quantity relative depth estimators predict."""
    return torch.where(torch.isfinite(depth), 1 / depth.clamp_min(1e-6), torch.zeros_like(depth))


def f_depth(est_disparity: torch.Tensor, own_depth: torch.Tensor, donor_depth: torch.Tensor) -> dict:
    """`f_depth` (R² definition) plus `f_depth_partial`, which credits only the variance each geometry
    explains beyond the other (partial R²). Measured in phase 8: two unrelated interiors share coarse depth
    structure, so even GT renders score only 0.52–0.71 on the plain R² version; the partial version removes
    that shared part."""
    mask = torch.isfinite(own_depth) & torch.isfinite(donor_depth)
    d_own, d_don = disparity(own_depth), disparity(donor_depth)
    v_o = affine_r2(est_disparity, d_own, mask)
    v_d = affine_r2(est_disparity, d_don, mask)
    full = _r2(est_disparity, [d_own, d_don], mask)
    p_o, p_d = max(0.0, full - v_d), max(0.0, full - v_o)

    def ratio(a, b):
        return a / (a + b) if (a + b) > 0 and not math.isnan(a + b) else float("nan")

    return {
        "v_own": v_o,
        "v_donor": v_d,
        "f_depth": ratio(v_o, v_d),
        "partial_own": p_o,
        "partial_donor": p_d,
        "f_depth_partial": ratio(p_o, p_d),
    }


def f_normal(est_normal: torch.Tensor, own: torch.Tensor, donor: torch.Tensor) -> dict:
    def v(ref):
        cos = torch.nn.functional.cosine_similarity(est_normal.double(), ref.double(), dim=-3)
        return float(cos.clamp_min(0).mean())

    v_o, v_d = v(own), v(donor)
    return {"v_own": v_o, "v_donor": v_d, "f_normal": v_o / (v_o + v_d) if v_o + v_d > 0 else float("nan")}


# --- off-the-shelf estimators (loaded lazily; used in the remote run) ----------------------------------
def depth_anything_v2(device: str = "cpu", size: str = "Small"):
    """Relative-disparity estimator: image (3, H, W) in [0, 1] → (H, W) disparity (larger = closer)."""
    from transformers import pipeline

    pipe = pipeline("depth-estimation", model=f"depth-anything/Depth-Anything-V2-{size}-hf", device=device)

    def est(img: torch.Tensor) -> torch.Tensor:
        from PIL import Image

        arr = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
        out = pipe(Image.fromarray(arr))["predicted_depth"]
        return torch.nn.functional.interpolate(out[None, None].float(), size=img.shape[-2:], mode="bilinear")[
            0, 0
        ]

    return est


def dsine(device: str = "cpu"):
    """DSINE surface normals via torch.hub (remote code: review before running). [verify] Output convention:
    the hub model returns camera-space normals in its own axis convention; convert before `f_normal`."""
    model = torch.hub.load("hugoycj/DSINE-hub", "DSINE", trust_repo=True)

    def est(img: torch.Tensor) -> torch.Tensor:
        return model.infer_tensor(img[None].to(device))[0]

    return est

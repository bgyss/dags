"""Backward warping, reprojection and history validity (plan section 4.1).

Conventions are the bundle's: motion is `p_t - p_{t-1}` in pixels with +Y down, so frame t-1 is
sampled at `p - motion`. Pixel centres sit at integer + 0.5. Cameras are OpenCV (x right, y down,
z forward), depth is planar view-z in metres, +inf for background.

Phase 2 uses this for the warp check; phase 3 adds the specular-motion score for the stabilizer.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pixel_grid(h: int, w: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """(2, H, W) pixel-centre coordinates (u, v)."""
    v, u = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype) + 0.5,
        torch.arange(w, device=device, dtype=dtype) + 0.5,
        indexing="ij",
    )
    return torch.stack([u, v])


def backward_warp(
    x_prev: torch.Tensor, motion: torch.Tensor, mode: str = "bilinear"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp `x_prev` (N, C, H, W) into frame t using `motion` (N, 2, H, W).

    Returns the warped tensor and an (N, 1, H, W) bool mask of samples that land inside frame t-1.
    Out-of-frame samples are border-clamped (and flagged invalid by the mask)."""
    n, _, h, w = x_prev.shape
    src = pixel_grid(h, w, x_prev.device, motion.dtype).unsqueeze(0) - motion  # (N, 2, H, W)
    inside = (src[:, 0] >= 0) & (src[:, 0] <= w) & (src[:, 1] >= 0) & (src[:, 1] <= h)
    grid = torch.stack([src[:, 0] * (2 / w) - 1, src[:, 1] * (2 / h) - 1], dim=-1)
    warped = F.grid_sample(
        x_prev, grid.to(x_prev.dtype), mode=mode, padding_mode="border", align_corners=False
    )
    return warped, inside.unsqueeze(1)


def _as(t, ref: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(t, dtype=torch.float64, device=ref.device)


def unproject(depth: torch.Tensor, K, world_to_camera) -> torch.Tensor:
    """(H, W) depth -> (H, W, 3) world points (float64). Background gives non-finite points."""
    h, w = depth.shape
    K, w2c = _as(K, depth), _as(world_to_camera, depth)
    uv = pixel_grid(h, w, depth.device, torch.float64)
    pix = torch.cat([uv, torch.ones_like(uv[:1])]).permute(1, 2, 0)  # (H, W, 3)
    xc = (pix @ torch.linalg.inv(K).T) * depth.to(torch.float64)[..., None]
    c2w = torch.linalg.inv(w2c)
    return xc @ c2w[:3, :3].T + c2w[:3, 3]


def project(points: torch.Tensor, K, world_to_camera) -> tuple[torch.Tensor, torch.Tensor]:
    """(…, 3) world points -> ((…, 2) pixel coords, (…) view-z depth)."""
    K, w2c = _as(K, points), _as(world_to_camera, points)
    xc = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = xc[..., 2]
    pp = xc @ K.T
    return pp[..., :2] / pp[..., 2:3], z


def camera_flow(depth_t: torch.Tensor, cam_t, cam_prev) -> tuple[torch.Tensor, torch.Tensor]:
    """Motion implied by the cameras alone (static scene), as (2, H, W) `p_t - p_{t-1}`, plus the
    (H, W) depth each frame-t surface point would have in frame t-1. `cam_*` are `Camera`s."""
    pts = unproject(depth_t, cam_t.K, cam_t.world_to_camera)
    p_prev, z_prev = project(pts, cam_prev.K, cam_prev.world_to_camera)
    uv = pixel_grid(*depth_t.shape, depth_t.device, torch.float64).permute(1, 2, 0)
    flow = (uv - p_prev).permute(2, 0, 1)
    return flow.float(), z_prev.float()


def validity(
    depth_t: torch.Tensor,
    normal_t: torch.Tensor,
    depth_prev_w: torch.Tensor,
    normal_prev_w: torch.Tensor,
    inside: torch.Tensor,
    expected_prev_depth: torch.Tensor | None = None,
    prev_to_cur_rotation: torch.Tensor | None = None,
    rel_tol: float = 0.02,
    cos_min: float = 0.9,
) -> torch.Tensor:
    """History is valid where the warped previous depth matches what the current surface point should
    have in frame t-1 (`expected_prev_depth` from reprojection, else the current depth) within `rel_tol`,
    the normals agree (cosine > `cos_min`, after rotating previous camera-space normals into frame t if
    `prev_to_cur_rotation` is given), the sample is inside the frame, and both pixels hit geometry.

    Shapes: depths (1, H, W), normals (3, H, W), inside (1, H, W). Returns (1, H, W) bool."""
    ref = depth_t if expected_prev_depth is None else expected_prev_depth.reshape(depth_t.shape)
    hit = torch.isfinite(depth_t) & torch.isfinite(depth_prev_w) & torch.isfinite(ref)
    safe = torch.where(hit, ref, torch.ones_like(ref))
    dep_ok = (torch.where(hit, depth_prev_w, torch.zeros_like(ref)) - safe).abs() <= rel_tol * safe.abs()
    n_prev = normal_prev_w
    if prev_to_cur_rotation is not None:
        r = torch.as_tensor(prev_to_cur_rotation, dtype=normal_prev_w.dtype, device=normal_prev_w.device)
        n_prev = torch.einsum("ij,jhw->ihw", r, normal_prev_w)
    cos = F.cosine_similarity(normal_t, n_prev, dim=0, eps=1e-6).unsqueeze(0)
    return hit & dep_ok & (cos > cos_min) & inside


def masked_psnr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, peak: float = 1.0) -> float:
    """PSNR over pixels where `mask` (broadcast over channels) is true."""
    m = mask.expand_as(a).to(a.dtype)
    mse = (((a - b) ** 2) * m).sum() / m.sum().clamp_min(1)
    return float(10 * torch.log10(peak**2 / mse.clamp_min(1e-20)))


_FAR = 1e30


def warp_depth(depth_prev: torch.Tensor, motion: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest-neighbour backward warp of an (N, 1, H, W) depth with +inf background (bilinear would
    blend surfaces across silhouettes and turn inf into NaN). Returns (warped depth, inside)."""
    finite = torch.where(torch.isfinite(depth_prev), depth_prev, torch.full_like(depth_prev, _FAR))
    warped, inside = backward_warp(finite, motion, mode="nearest")
    return torch.where(warped >= _FAR * 0.5, torch.full_like(warped, float("inf")), warped), inside

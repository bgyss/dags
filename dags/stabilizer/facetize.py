"""Facetization v1 (paper §2.3 step 6, plan §4.3).

The paper says only that the stabilized result is "Delaunay-triangulated into flat colour facets". The
point layout decides temporal behaviour: points that move every frame make facets flicker. v1 uses a
**fixed jittered screen-space grid** (the same points for every frame), triangulated once. A precomputed
pixel→triangle map turns facetization into a scatter-mean, which is cheap and stable over time.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import Delaunay

DEFAULT_SPACING = 10.0
DEFAULT_JITTER = 0.35


def jittered_grid(
    h: int, w: int, spacing: float = DEFAULT_SPACING, jitter: float = DEFAULT_JITTER, seed: int = 0
):
    """(P, 2) points (x, y) in pixel units: a jittered grid inside the frame plus points along the
    border and at the corners, so the triangulation's hull covers every pixel centre."""
    rng = np.random.default_rng(seed)
    nx, ny = max(2, round(w / spacing) + 1), max(2, round(h / spacing) + 1)
    xs, ys = np.linspace(0, w, nx), np.linspace(0, h, ny)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx, gy], -1).reshape(-1, 2)
    interior = (pts[:, 0] > 0) & (pts[:, 0] < w) & (pts[:, 1] > 0) & (pts[:, 1] < h)
    step = np.array([w / (nx - 1), h / (ny - 1)])
    pts[interior] += rng.uniform(-jitter, jitter, size=(int(interior.sum()), 2)) * step
    # Border points slide along their edge only, so the hull stays the full frame rectangle.
    on_x = (~interior) & (pts[:, 1] > 0) & (pts[:, 1] < h)
    on_y = (~interior) & (pts[:, 0] > 0) & (pts[:, 0] < w)
    pts[on_x, 1] += rng.uniform(-jitter, jitter, size=int(on_x.sum())) * step[1]
    pts[on_y, 0] += rng.uniform(-jitter, jitter, size=int(on_y.sum())) * step[0]
    return pts


def triangle_map(
    h: int, w: int, spacing: float = DEFAULT_SPACING, jitter: float = DEFAULT_JITTER, seed: int = 0
):
    """(H, W) int64 triangle id of each pixel centre, and the number of triangles."""
    tri = Delaunay(jittered_grid(h, w, spacing, jitter, seed))
    v, u = np.mgrid[0:h, 0:w]
    ids = tri.find_simplex(np.stack([u.ravel() + 0.5, v.ravel() + 0.5], -1)).reshape(h, w)
    if (ids < 0).any():
        raise RuntimeError("pixel centre outside the triangulation hull")
    return ids.astype(np.int64), len(tri.simplices)


class Facetizer:
    """`Facetizer(h, w)(x)` replaces every pixel of x (N, C, H, W) by the mean over its triangle."""

    def __init__(
        self, h: int, w: int, spacing: float = DEFAULT_SPACING, jitter: float = DEFAULT_JITTER, seed: int = 0
    ):
        ids, self.n_tri = triangle_map(h, w, spacing, jitter, seed)
        self.size = (h, w)
        self._ids = torch.from_numpy(ids.ravel())
        self._counts = torch.bincount(self._ids, minlength=self.n_tri).clamp_min(1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        if (h, w) != self.size:
            raise ValueError(f"facetizer built for {self.size}, got {(h, w)}")
        ids = self._ids.to(x.device)
        flat = x.reshape(n * c, h * w)
        sums = torch.zeros(n * c, self.n_tri, dtype=x.dtype, device=x.device)
        sums.index_add_(1, ids, flat)
        means = sums / self._counts.to(x.device, x.dtype)
        return means[:, ids].reshape(n, c, h, w)

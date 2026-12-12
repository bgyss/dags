"""Mechanistic probe of the two conditioning branches (paper §3.3): CKA, RBF-CKA and Gaussian MI between
residual embeddings, after removing the shared positional subspace.

Inputs are feature matrices X (n, p), Y (n, q) whose rows are the same samples (tokens of the same frames).

* `linear_cka` (Kornblith et al. 2019): ‖Yᶜᵀ Xᶜ‖²_F / (‖Xᶜᵀ Xᶜ‖_F ‖Yᶜᵀ Yᶜ‖_F) on column-centred features.
* `rbf_cka`: HSIC with Gaussian kernels, bandwidth σ = `scale` × median pairwise distance.
* `gaussian_mi`: mutual information under a joint-Gaussian assumption, from the canonical correlations ρᵢ of
  (PCA-reduced) features: I = −½ Σ log(1 − ρᵢ²), in nats.
* `remove_positional`: [choice] the paper removes "the positional subspace" without defining it. Each token
  position has a component shared across all frames; we estimate it as the per-position mean over frames, take
  its top-k principal directions, and project them out of every embedding.
"""

from __future__ import annotations

import torch


def _center(x: torch.Tensor) -> torch.Tensor:
    x = x.double()
    return x - x.mean(0, keepdim=True)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = _center(x), _center(y)
    xy = (y.T @ x).norm() ** 2
    return float(xy / ((x.T @ x).norm() * (y.T @ y).norm()).clamp_min(1e-30))


def _rbf_gram(x: torch.Tensor, scale: float) -> torch.Tensor:
    d2 = torch.cdist(x.double(), x.double()).pow(2)
    med = d2[d2 > 0].median().sqrt() if bool((d2 > 0).any()) else torch.tensor(1.0, dtype=d2.dtype)
    return torch.exp(-d2 / (2 * (scale * med) ** 2))


def _hsic(k: torch.Tensor, l: torch.Tensor) -> torch.Tensor:  # noqa: E741
    n = k.shape[0]
    h = torch.eye(n, dtype=k.dtype) - 1.0 / n
    return torch.trace(k @ h @ l @ h)


def rbf_cka(x: torch.Tensor, y: torch.Tensor, scale: float = 1.0) -> float:
    k, l = _rbf_gram(x, scale), _rbf_gram(y, scale)  # noqa: E741
    return float(_hsic(k, l) / (_hsic(k, k) * _hsic(l, l)).sqrt().clamp_min(1e-30))


def _pca(x: torch.Tensor, k: int) -> torch.Tensor:
    x = _center(x)
    u, s, _ = torch.linalg.svd(x, full_matrices=False)
    return u[:, :k] * s[:k]


def canonical_correlations(
    x: torch.Tensor, y: torch.Tensor, k: int = 16, ridge: float = 1e-6
) -> torch.Tensor:
    x, y = _pca(x, min(k, x.shape[1], x.shape[0] - 1)), _pca(y, min(k, y.shape[1], y.shape[0] - 1))
    n = x.shape[0]
    cxx = x.T @ x / n + ridge * torch.eye(x.shape[1], dtype=x.dtype)
    cyy = y.T @ y / n + ridge * torch.eye(y.shape[1], dtype=y.dtype)
    cxy = x.T @ y / n
    wx = torch.linalg.inv(torch.linalg.cholesky(cxx))
    wy = torch.linalg.inv(torch.linalg.cholesky(cyy))
    return torch.linalg.svdvals(wx @ cxy @ wy.T).clamp(0, 1 - 1e-9)


def gaussian_mi(x: torch.Tensor, y: torch.Tensor, k: int = 16) -> float:
    rho = canonical_correlations(x, y, k)
    return float(-0.5 * torch.log1p(-(rho**2)).sum())


def positional_basis(emb: torch.Tensor, k: int = 8) -> torch.Tensor:
    """emb (frames, tokens, d) → (d, k) orthonormal basis of the per-position component shared over frames."""
    shared = emb.double().mean(0)  # (tokens, d)
    shared = shared - shared.mean(0, keepdim=True)
    _, _, vh = torch.linalg.svd(shared, full_matrices=False)
    return vh[:k].T


def remove_positional(emb: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Project the basis directions out of (…, d) embeddings."""
    e = emb.double()
    return e - (e @ basis) @ basis.T


def probe(
    c_g: torch.Tensor, c_a: torch.Tensor, k_pos: int = 8, max_tokens: int = 2048, seed: int = 0
) -> dict:
    """c_g, c_a: (frames, tokens, d) conditioning residuals. Cross-branch similarity before and after removing
    each branch's positional subspace, plus within-branch similarity between disjoint frame halves."""
    f = c_g.shape[0]
    g = torch.Generator().manual_seed(seed)

    def rows(e):
        flat = e.reshape(-1, e.shape[-1])
        idx = torch.randperm(flat.shape[0], generator=g)[:max_tokens]
        return flat[idx]

    out = {}
    for tag, (eg, ea) in {
        "raw": (c_g, c_a),
        "no_positional": (
            remove_positional(c_g, positional_basis(c_g, k_pos)),
            remove_positional(c_a, positional_basis(c_a, k_pos)),
        ),
    }.items():
        g.manual_seed(seed)
        xg = rows(eg)
        g.manual_seed(seed)
        xa = rows(ea)
        rec = {
            "cross_linear_cka": linear_cka(xg, xa),
            "cross_rbf_cka": rbf_cka(xg, xa),
            "cross_gaussian_mi": gaussian_mi(xg, xa),
        }
        if f >= 2:
            h = f // 2
            for name, e in (("geometry", eg), ("appearance", ea)):
                a, b = e[:h].reshape(-1, e.shape[-1]), e[h : 2 * h].reshape(-1, e.shape[-1])
                n = min(a.shape[0], max_tokens)
                rec[f"within_{name}_linear_cka"] = linear_cka(a[:n], b[:n])
        out[tag] = rec
    return out

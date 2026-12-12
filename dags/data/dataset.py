"""Per-frame training samples: model-ready buffers from a bundle, R from the relit cache, and cached VAE
latents (phases 4-5).

Buffers (CHW, all roughly in [-1, 1]):
  depth     depth_to_model (per-image log depth)     normal   camera-space unit normals
  albedo    sRGB albedo                              rgb_1spp tonemap(firefly-clamped 1 spp)
  relit     tonemap(R)                               gt       tonemap(GT) (for metrics, not a model input)
Latents (from `dags.data.latents`): z_gt, z_relit, z_albedo, each (128, H/16, W/16).
"""

from __future__ import annotations

from pathlib import Path

import torch

from dags.data.bundle import Bundle
from dags.data.exr_io import read_layers
from dags.data.transforms import (
    albedo_to_model,
    clamp_fireflies,
    depth_to_model,
    hwc_to_chw,
    normal_to_model,
    tonemap,
)

BUFFER_KEYS = ("depth", "normal", "albedo", "rgb_1spp", "relit")
LATENT_KEYS = ("z_gt", "z_relit", "z_albedo")


def relit_path(relit_dir: str | Path, bundle: Bundle, i: int) -> Path:
    return Path(relit_dir) / bundle.root.name / f"{i:06d}.exr"


def frame_buffers(bundle: Bundle, i: int, relit_dir: str | Path | None = None, exposure: float = 1.0) -> dict:
    f = {k: hwc_to_chw(v) for k, v in bundle.frame(i).items()}
    out = {
        "depth": depth_to_model(f["depth"]),
        "normal": normal_to_model(f["normal"]),
        "albedo": albedo_to_model(f["albedo"].clamp(0, 1)),
        "rgb_1spp": tonemap(clamp_fireflies(f["rgb_1spp"].clamp_min(0)), exposure),
    }
    rp = relit_path(relit_dir, bundle, i) if relit_dir else None
    if rp is not None and rp.exists():
        out["relit"] = tonemap(hwc_to_chw(read_layers(rp)["relit"]).clamp_min(0), exposure)
    else:
        out["relit"] = torch.zeros_like(out["albedo"])
        out["relit_missing"] = True
    if bundle.has_reference:
        out["gt"] = tonemap(hwc_to_chw(bundle.reference(i)["rgb"]).clamp_min(0), exposure)
    return out


def latent_path(latents_dir: str | Path, bundle: Bundle, i: int) -> Path:
    return Path(latents_dir) / bundle.root.name / f"{i:06d}.pt"


class FrameDataset(torch.utils.data.Dataset):
    """All frames of the given bundles, held in memory (fine at the scale we train locally)."""

    def __init__(self, bundles, latents_dir=None, relit_dir=None, exposure: float = 1.0, frames=None):
        self.items = []
        for path in bundles:
            b = Bundle.open(path)
            for i in frames if frames is not None else range(len(b)):
                item = frame_buffers(b, i, relit_dir, exposure)
                item["name"] = f"{b.root.name}/{i:06d}"
                if latents_dir is not None:
                    lp = latent_path(latents_dir, b, i)
                    if not lp.exists():
                        raise FileNotFoundError(f"{lp}: run `python -m dags.data.latents` first")
                    item.update(torch.load(lp, map_location="cpu", weights_only=True))
                self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]

    def batch(self, idx) -> dict:
        keys = [k for k in self.items[0] if isinstance(self.items[0][k], torch.Tensor)]
        return {k: torch.stack([self.items[j][k] for j in idx]) for k in keys}

"""Stabilizer inputs and targets from frame bundles, prepared once per bundle at full resolution.

Everything that depends only on the bundle (illumination key, normalized guides, validity, specular
score, log-space target) is computed here, so training crops are plain slices.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from dags.data.bundle import Bundle
from dags.data.transforms import albedo_to_model, clamp_fireflies, depth_to_model, hwc_to_chw, normal_to_model
from dags.stabilizer.recurrent import demodulated_log, illumination_key
from dags.warp import frame_validity, specular_score

SEQ_KEYS = ("key", "guides", "motion", "hweight")


@dataclass
class Sequence:
    """(T, C, H, W) tensors for one bundle."""

    name: str
    key: torch.Tensor
    guides: torch.Tensor
    motion: torch.Tensor
    hweight: torch.Tensor
    valid: torch.Tensor  # (T, 1, H, W) float, validity v (0 at t=0)
    albedo: torch.Tensor
    rgb_1spp: torch.Tensor  # firefly-clamped
    gt: torch.Tensor | None
    target: torch.Tensor | None  # log(GT / (a + ε))

    def __len__(self) -> int:
        return self.key.shape[0]

    def window(self, t0: int, length: int, y0: int = 0, x0: int = 0, size: tuple[int, int] | None = None):
        """dict of (length, C, h, w) slices, model inputs plus `target` and `valid`."""
        h, w = size or self.key.shape[-2:]
        sl = (slice(t0, t0 + length), slice(None), slice(y0, y0 + h), slice(x0, x0 + w))
        out = {k: getattr(self, k)[sl] for k in (*SEQ_KEYS, "valid", "albedo")}
        if self.target is not None:
            out["target"] = self.target[sl]
        return out


def load_sequence(path: str | Path, spec_p: float = 2.0, spec_m0: float = 2.0) -> Sequence:
    bundle = Bundle.open(path)
    frames = [{k: hwc_to_chw(v) for k, v in bundle.frame(i).items()} for i in range(len(bundle))]
    gts = (
        [hwc_to_chw(bundle.reference(i)["rgb"]) for i in range(len(bundle))] if bundle.has_reference else None
    )

    keys, guides, valids, hws, rgbs = [], [], [], [], []
    for t, f in enumerate(frames):
        rgb = clamp_fireflies(f["rgb_1spp"].clamp_min(0))
        rgbs.append(rgb)
        keys.append(illumination_key(rgb[None], f["albedo"][None])[0])
        guides.append(
            torch.cat(
                [albedo_to_model(f["albedo"]), normal_to_model(f["normal"]), depth_to_model(f["depth"])]
            )
        )
        if t == 0:
            v = torch.zeros_like(f["depth"])
        else:
            v = frame_validity(f, frames[t - 1], bundle.cameras[t], bundle.cameras[t - 1]).float()
        valids.append(v)
        hws.append(v * (1 - specular_score(f["roughness"], f["motion"], spec_p, spec_m0)))

    albedo = torch.stack([f["albedo"] for f in frames])
    gt = torch.stack(gts).clamp_min(0) if gts else None
    return Sequence(
        name=Path(path).name,
        key=torch.stack(keys),
        guides=torch.stack(guides),
        motion=torch.stack([f["motion"] for f in frames]),
        hweight=torch.stack(hws),
        valid=torch.stack(valids),
        albedo=albedo,
        rgb_1spp=torch.stack(rgbs),
        gt=gt,
        target=demodulated_log(gt, albedo) if gt is not None else None,
    )

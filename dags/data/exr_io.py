"""Multi-layer EXR I/O on top of the OpenEXR 3.x Python bindings.

Layers are `name -> (H, W, C) float32` arrays; channels are named `<layer>.<C>` on disk. Single-channel
layers use the suffixes in `CHANNEL_SUFFIXES` (e.g. `depth.Z`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import OpenEXR

# Channel suffix order for each layer width, and per-layer overrides.
_DEFAULT_SUFFIXES = {1: ("X",), 2: ("X", "Y"), 3: ("R", "G", "B"), 4: ("R", "G", "B", "A")}
CHANNEL_SUFFIXES: dict[str, tuple[str, ...]] = {
    "depth": ("Z",),
    "normal": ("X", "Y", "Z"),
    "motion": ("X", "Y"),
}
_ORDER = ["R", "G", "B", "A", "X", "Y", "Z", "W"]


def suffixes(layer: str, n: int) -> tuple[str, ...]:
    s = CHANNEL_SUFFIXES.get(layer, _DEFAULT_SUFFIXES[n])
    if len(s) != n:
        raise ValueError(f"layer {layer!r} has {n} channels, expected {len(s)}")
    return s


def write_layers(
    path: str | Path, layers: Mapping[str, np.ndarray], attributes: Mapping | None = None
) -> None:
    """Write `layers` as a single-part scanline EXR (float32, ZIP)."""
    channels = {}
    shape = None
    for name, arr in layers.items():
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 2:
            a = a[..., None]
        if shape is None:
            shape = a.shape[:2]
        elif a.shape[:2] != shape:
            raise ValueError(f"layer {name!r} is {a.shape[:2]}, others are {shape}")
        for i, suf in enumerate(suffixes(name, a.shape[2])):
            # OpenEXR ignores numpy strides: channel arrays must be contiguous.
            channels[f"{name}.{suf}"] = np.ascontiguousarray(a[..., i])
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    if attributes:
        header.update(attributes)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with OpenEXR.File(header, channels) as f:
        f.write(str(path))


def read_channels(path: str | Path) -> dict[str, np.ndarray]:
    """All channels of all parts, flat: `full channel name -> (H, W) float32`."""
    out: dict[str, np.ndarray] = {}
    with OpenEXR.File(str(path), separate_channels=True) as f:
        for part in f.parts:
            for name, ch in part.channels.items():
                out[name] = np.asarray(ch.pixels, dtype=np.float32)
    return out


def group_layers(channels: Mapping[str, np.ndarray], prefix: str = "") -> dict[str, np.ndarray]:
    """Group `[prefix]<layer>.<C>` channels into `(H, W, C)` layers, ordered RGBA then XYZW."""
    groups: dict[str, dict[str, np.ndarray]] = {}
    for full, arr in channels.items():
        if not full.startswith(prefix):
            continue
        layer, _, suf = full[len(prefix) :].rpartition(".")
        groups.setdefault(layer, {})[suf] = arr
    out = {}
    for layer, chans in groups.items():
        keys = sorted(chans, key=lambda s: _ORDER.index(s) if s in _ORDER else len(_ORDER))
        out[layer] = np.stack([chans[k] for k in keys], axis=-1)
    return out


def read_layers(path: str | Path, prefix: str = "") -> dict[str, np.ndarray]:
    return group_layers(read_channels(path), prefix)

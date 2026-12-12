"""`dags-frame-bundle` v1 reader and writer (see docs/integration.md section 1.1).

Every producer (Cycles, Vork, tet-cage) writes this layout and every loader in the repo reads only this:

    seq/bundle.json  seq/camera.json  seq/frames/NNNNNN.exr  [seq/reference/NNNNNN.exr]  [seq/dags/...]

`bundle.json` is validated against `schemas/frame-bundle.schema.json`; frame contents are checked by
`check_frame` (layer set, shapes, unit normals, positive depth, finite values).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

from dags.data.exr_io import read_layers, write_layers

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "frame-bundle.schema.json"

CONVENTIONS = {
    "color_space": "scene_linear_rec709",
    "depth": "view_z_metres",
    "depth_background": "inf",
    "normal_space": "camera_opencv",
    "motion": "pixels_current_minus_previous_y_down",
    "camera": "opencv_world_to_camera",
}
LAYER_CHANNELS = {
    "rgb_1spp": 3,
    "albedo": 3,
    "depth": 1,
    "normal": 3,
    "motion": 2,
    "roughness": 1,
    "object_id": 1,
}
REQUIRED_LAYERS = ("rgb_1spp", "albedo", "depth", "normal", "motion", "roughness")
REFERENCE_CHANNELS = {"rgb": 3}


class BundleError(ValueError):
    pass


@cache
def schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())


def _validate(instance: Any, which: str) -> None:
    s = schema()
    sub = {"$defs": s["$defs"], "$ref": f"#/$defs/{which}"}
    try:
        jsonschema.validate(instance, sub, cls=jsonschema.Draft202012Validator)
    except jsonschema.ValidationError as e:
        raise BundleError(f"{which}.json invalid at {list(e.absolute_path)}: {e.message}") from None


def check_frame(
    layers: Mapping[str, np.ndarray], expected: Mapping[str, int], shape: tuple[int, int]
) -> None:
    """Raise BundleError unless `layers` match the declared layer set and conventions."""
    missing = set(expected) - set(layers)
    if missing:
        raise BundleError(f"missing layers {sorted(missing)}")
    for name, n in expected.items():
        a = layers[name]
        if a.shape != (*shape, n):
            raise BundleError(f"layer {name!r} has shape {a.shape}, expected {(*shape, n)}")
    depth = layers.get("depth")
    if depth is not None:
        d = depth[..., 0]
        if np.isnan(d).any() or (d <= 0).any():
            raise BundleError("depth must be positive (+inf for background), no NaN")
        hit = np.isfinite(d)
        if "normal" in layers:
            norm = np.linalg.norm(layers["normal"], axis=-1)
            if hit.any() and np.abs(norm[hit] - 1).max() > 1e-2:
                raise BundleError(
                    f"normals must be unit length on hits (max error {np.abs(norm[hit] - 1).max():.3g})"
                )
    for name, a in layers.items():
        if name == "depth":
            continue
        if not np.isfinite(a).all():
            raise BundleError(f"layer {name!r} has non-finite values")
    if "roughness" in layers:
        r = layers["roughness"]
        if r.min() < -1e-4 or r.max() > 1 + 1e-4:
            raise BundleError("roughness must lie in [0, 1]")


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    world_to_camera: np.ndarray  # (4, 4) float64, OpenCV axes

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    @classmethod
    def from_json(cls, d: Mapping) -> Camera:
        return cls(d["fx"], d["fy"], d["cx"], d["cy"], np.asarray(d["world_to_camera"], dtype=np.float64))

    def to_json(self) -> dict:
        return {
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "world_to_camera": np.asarray(self.world_to_camera, dtype=np.float64).tolist(),
        }


class Bundle:
    """A frame bundle on disk. `Bundle.open(path)` to read, `Bundle.create(...)` + `write_frame` to write."""

    def __init__(self, root: Path, meta: dict, cameras: list[Camera]):
        self.root = Path(root)
        self.meta = meta
        self.cameras = cameras

    # --- reading ------------------------------------------------------------------------------------
    @classmethod
    def open(cls, root: str | Path) -> Bundle:
        root = Path(root)
        meta = json.loads((root / "bundle.json").read_text())
        _validate(meta, "bundle")
        cam = json.loads((root / "camera.json").read_text())
        _validate(cam, "camera")
        cams = [Camera.from_json(c) for c in cam["frames"]]
        if len(cams) != len(meta["frames"]):
            raise BundleError(f"camera.json has {len(cams)} frames, bundle.json has {len(meta['frames'])}")
        return cls(root, meta, cams)

    def __len__(self) -> int:
        return len(self.meta["frames"])

    @property
    def size(self) -> tuple[int, int]:
        """(height, width)."""
        w, h = self.meta["resolution"]
        return h, w

    @property
    def layers(self) -> dict[str, int]:
        return {k: LAYER_CHANNELS[k] for k in self.meta["layers"]}

    @property
    def has_reference(self) -> bool:
        return bool(self.meta.get("reference_layers")) and all("reference" in f for f in self.meta["frames"])

    def frame(self, i: int, check: bool = True) -> dict[str, np.ndarray]:
        layers = read_layers(self.root / self.meta["frames"][i]["file"])
        if check:
            check_frame(layers, self.layers, self.size)
        return {k: layers[k] for k in self.layers}

    def reference(self, i: int) -> dict[str, np.ndarray]:
        f = self.meta["frames"][i]
        if "reference" not in f:
            raise BundleError(f"frame {i} has no reference")
        layers = read_layers(self.root / f["reference"])
        expected = {k: REFERENCE_CHANNELS[k] for k in self.meta["reference_layers"]}
        check_frame(layers, expected, self.size)
        return {k: layers[k] for k in expected}

    # --- writing -----------------------------------------------------------------------------------
    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        producer: Mapping,
        resolution: tuple[int, int],
        fps: float,
        cameras: list[Camera],
        layers: tuple[str, ...] = REQUIRED_LAYERS,
        reference_layers: tuple[str, ...] = ("rgb",),
        notes: str | None = None,
    ) -> Bundle:
        """Start a bundle (frames are added with `write_frame`, then `finalize`). `resolution` = (w, h)."""
        root = Path(root)
        if (root / "bundle.json").exists():
            raise BundleError(f"{root} already holds a bundle")
        meta: dict[str, Any] = {
            "schema": "dags-frame-bundle",
            "version": 1,
            "producer": dict(producer),
            "resolution": [int(resolution[0]), int(resolution[1])],
            "fps": float(fps),
            "conventions": dict(CONVENTIONS),
            "layers": list(layers),
            "frames": [],
        }
        if reference_layers:
            meta["reference_layers"] = list(reference_layers)
        if notes:
            meta["notes"] = notes
        (root / "frames").mkdir(parents=True, exist_ok=True)
        return cls(root, meta, list(cameras))

    def write_frame(
        self, index: int, layers: Mapping[str, np.ndarray], reference: Mapping[str, np.ndarray] | None = None
    ) -> None:
        if index != len(self.meta["frames"]):
            raise BundleError(
                f"frames must be written in order; expected {len(self.meta['frames'])}, got {index}"
            )
        layers = {k: _hwc(v) for k, v in layers.items()}
        check_frame(layers, self.layers, self.size)
        entry = {"index": index, "file": f"frames/{index:06d}.exr"}
        write_layers(self.root / entry["file"], {k: layers[k] for k in self.layers})
        if reference is not None:
            reference = {k: _hwc(v) for k, v in reference.items()}
            expected = {k: REFERENCE_CHANNELS[k] for k in self.meta.get("reference_layers", [])}
            check_frame(reference, expected, self.size)
            entry["reference"] = f"reference/{index:06d}.exr"
            write_layers(self.root / entry["reference"], {k: reference[k] for k in expected})
        self.meta["frames"].append(entry)

    def finalize(self) -> None:
        if len(self.cameras) != len(self.meta["frames"]):
            raise BundleError(f"{len(self.cameras)} cameras for {len(self.meta['frames'])} frames")
        refs = ["reference" in f for f in self.meta["frames"]]
        if any(refs) and not all(refs):
            raise BundleError("either every frame has a reference or none does")
        if not any(refs):
            self.meta.pop("reference_layers", None)
        cam = {"convention": CONVENTIONS["camera"], "frames": [c.to_json() for c in self.cameras]}
        _validate(self.meta, "bundle")
        _validate(cam, "camera")
        (self.root / "camera.json").write_text(json.dumps(cam, indent=1))
        (self.root / "bundle.json").write_text(json.dumps(self.meta, indent=1))


def _hwc(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a[..., None] if a.ndim == 2 else a

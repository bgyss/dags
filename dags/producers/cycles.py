"""Cycles producer: Blender renders raw multilayer EXRs (`cycles_bpy.py`), this module normalizes them
into a `dags-frame-bundle` v1.

    python -m dags.producers.cycles --scene procedural --out data/bundles/proc_slow --frames 16 --motion slow
    python -m dags.producers.cycles --scene path/to/scene.blend --out data/bundles/x ...

Blender conventions, verified in phase 2 (see docs/progress.md):
  * `Vector.XY` is `p_{t-1} - p_t` in pixels with +Y **up**; the bundle wants `p_t - p_{t-1}` with +Y
    down, so motion = (-X, +Y). Camera-derived flow agrees to ~0.002 px EPE on the probe render.
  * `Depth.Z` is planar view-z (not ray length); background is 1e10.
  * `Normal` is world space and is averaged over samples (not unit at silhouettes): rotated into OpenCV
    camera space and renormalized.
  * Auxiliary layers come from the converged render (anti-aliased, noise-free), not the 1-spp one.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from dags.data.bundle import Bundle, Camera
from dags.data.exr_io import read_layers

BPY_SCRIPT = Path(__file__).with_name("cycles_bpy.py")
REPO = Path(__file__).resolve().parents[2]
SCENES_YAML = REPO / "configs" / "scenes.yaml"
SCENES_DIR = REPO / "data" / "scenes"
BLENDER_BACKGROUND_DEPTH = 1e9  # Cycles writes 1e10 for rays that miss
PREFIX = "ViewLayer."


MACOS_BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"


def blender_executable() -> str:
    exe = os.environ.get("DAGS_BLENDER") or shutil.which("blender")
    if not exe and Path(MACOS_BLENDER).exists():
        exe = MACOS_BLENDER
    if not exe:
        raise FileNotFoundError(
            "Blender not found: set DAGS_BLENDER (see mise.toml) or put `blender` on PATH"
        )
    return exe


def scene_config(name: str) -> dict:
    """Entry of configs/scenes.yaml, with `path` resolved under data/scenes/ (None for procedural)."""
    import yaml

    scenes = yaml.safe_load(SCENES_YAML.read_text())
    if name not in scenes:
        raise KeyError(f"unknown scene {name!r}; known: {sorted(scenes)}")
    cfg = dict(scenes[name])
    cfg["path"] = SCENES_DIR / cfg["file"] if "file" in cfg else None
    if cfg["path"] is not None and not cfg["path"].exists():
        raise FileNotFoundError(f"{cfg['path']} missing: run `mise run fetch-scenes`")
    return cfg


def normalize_frame(
    one_spp: dict[str, np.ndarray], gt: dict[str, np.ndarray], cam: Camera
) -> tuple[dict, dict]:
    """Raw Blender layers (prefix stripped) -> (bundle frame layers, reference layers)."""
    depth = gt["Depth"][..., :1].copy()
    bg = depth >= BLENDER_BACKGROUND_DEPTH
    depth[bg] = np.inf

    rot = np.asarray(cam.world_to_camera, dtype=np.float64)[:3, :3]
    n = gt["Normal"].astype(np.float64) @ rot.T
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(norm > 1e-6, n / np.maximum(norm, 1e-12), 0.0)
    n[bg[..., 0]] = 0.0
    # A hit pixel whose averaged normal cancelled out: fall back to facing the camera.
    degenerate = (~bg[..., 0]) & (norm[..., 0] <= 1e-6)
    n[degenerate] = (0.0, 0.0, -1.0)

    vec = gt["Vector"]
    motion = np.stack([-vec[..., 0], vec[..., 1]], axis=-1)

    layers = {
        "rgb_1spp": one_spp["Combined"][..., :3],
        "albedo": gt["Denoising Albedo"][..., :3],
        "depth": depth,
        "normal": n.astype(np.float32),
        "motion": motion,
        "roughness": np.clip(gt["roughness"][..., :1], 0.0, 1.0),
        "object_id": gt["Object Index"][..., :1],
    }
    return layers, {"rgb": gt["Combined"][..., :3]}


def convert_raw(raw: str | Path, out: str | Path) -> Bundle:
    raw = Path(raw)
    meta = json.loads((raw / "raw.json").read_text())
    cams = [Camera.from_json(c) for c in json.loads((raw / "camera.json").read_text())["frames"]]
    w, h = meta["resolution"]
    bundle = Bundle.create(
        out,
        producer={"name": "cycles", "version": f"blender-{meta['blender_version']}", "settings": meta},
        resolution=(w, h),
        fps=meta["fps"],
        cameras=cams,
        layers=("rgb_1spp", "albedo", "depth", "normal", "motion", "roughness", "object_id"),
        notes="Auxiliary layers come from the converged render; rgb_1spp uses a fresh seed per frame.",
    )
    for i in range(meta["frames"]):
        one = read_layers(raw / "1spp" / f"{i:04d}.exr", prefix=PREFIX)
        gt = read_layers(raw / "gt" / f"{i:04d}.exr", prefix=PREFIX)
        layers, ref = normalize_frame(one, gt, cams[i])
        bundle.write_frame(i, layers, ref)
    bundle.finalize()
    return bundle


def render_raw(
    raw: Path,
    *,
    scene: str = "procedural",
    frames: int = 16,
    res: tuple[int, ...] = (512,),
    gt_spp: int = 1024,
    motion: str = "slow",
    motion_scale: float = 1.0,
    seed: int = 0,
    gt_seed: int = 7919,
    device: str = "GPU",
    keep_camera_animation: bool = False,
) -> None:
    setup: dict = {}
    path: Path | None = None
    if scene != "procedural":
        if Path(scene).suffix in (".blend", ".obj"):
            path = Path(scene).expanduser().resolve()
        else:
            cfg = scene_config(scene)
            path, setup = cfg["path"], cfg.get("setup", {})
    cmd = [blender_executable(), "-b"]
    if path is not None and path.suffix == ".blend":
        cmd.append(str(path))
    cmd += ["--factory-startup", "--python-exit-code", "1", "--python", str(BPY_SCRIPT), "--"]
    if path is not None and path.suffix == ".obj":
        cmd += ["--obj", str(path)]
    cmd += ["--setup", json.dumps(setup)]
    cmd += ["--raw", str(raw), "--frames", str(frames), "--res", *map(str, res)]
    cmd += ["--gt-spp", str(gt_spp), "--motion", motion, "--seed", str(seed), "--device", device]
    cmd += ["--gt-seed", str(gt_seed), "--motion-scale", str(motion_scale)]
    if scene == "procedural" or (path is None):
        cmd.append("--procedural")
    if keep_camera_animation:
        cmd.append("--keep-camera-animation")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not (raw / "raw.json").exists():
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-30:])
        raise RuntimeError(f"Blender failed (exit {proc.returncode}):\n{tail}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m dags.producers.cycles", description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--scene", default="procedural", help="name in configs/scenes.yaml, 'procedural', or a .blend/.obj"
    )
    p.add_argument("--out", required=True, type=Path, help="bundle directory to create")
    p.add_argument("--raw", type=Path, help="raw Blender output dir (default: <out>.raw, removed afterwards)")
    p.add_argument("--keep-raw", action="store_true")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--res", type=int, nargs="+", default=[512])
    p.add_argument("--gt-spp", type=int, help="default: the scene's gt_spp in scenes.yaml, else 1024")
    p.add_argument("--motion", choices=["static", "slow", "fast"], default="slow")
    p.add_argument(
        "--motion-scale",
        type=float,
        default=1.0,
        help="step-size multiplier (small rooms need < 1 for 'fast')",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gt-seed", type=int, default=7919)
    p.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    p.add_argument(
        "--keep-camera-animation", action="store_true", help="use the scene's own camera animation"
    )
    a = p.parse_args(argv)
    if a.gt_spp is None:
        known = a.scene not in ("procedural",) and Path(a.scene).suffix not in (".blend", ".obj")
        a.gt_spp = scene_config(a.scene).get("gt_spp", 1024) if known else 1024
    raw = a.raw or a.out.with_name(a.out.name + ".raw")
    if not (raw / "raw.json").exists():
        render_raw(
            raw,
            scene=a.scene,
            frames=a.frames,
            res=tuple(a.res),
            gt_spp=a.gt_spp,
            motion=a.motion,
            motion_scale=a.motion_scale,
            seed=a.seed,
            gt_seed=a.gt_seed,
            device=a.device,
            keep_camera_animation=a.keep_camera_animation,
        )
    bundle = convert_raw(raw, a.out)
    if a.raw is None and not a.keep_raw:
        shutil.rmtree(raw)
    print(f"wrote {len(bundle)} frames to {bundle.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

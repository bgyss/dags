"""OIDN baseline (paper Table 2): Open Image Denoise on the 1-spp HDR with albedo and normal auxiliaries.

The denoiser runs through Blender's compositor Denoise node (OIDN, bundled with Blender), driven by
`oidn_bpy.py`, so no extra native dependency is needed. Each frame is denoised independently (OIDN is not
temporal), from the raw 1-spp radiance (no firefly clamp, as OIDN expects), albedo and camera-space normals.

    python -m dags.baselines.oidn data/bundles/fireplace_room_slow --out outputs/oidn/fireplace_room_slow
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import OpenEXR

from dags.data.bundle import Bundle
from dags.data.exr_io import write_layers
from dags.producers.cycles import blender_executable

SCRIPT = Path(__file__).with_name("oidn_bpy.py")


def write_rgb(path: Path, rgb: np.ndarray) -> None:
    """Plain R/G/B channels (what Blender reads as a single-layer image)."""
    rgb = np.asarray(rgb, dtype=np.float32)
    channels = {c: np.ascontiguousarray(rgb[..., i]) for i, c in enumerate("RGB")}
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, channels) as f:
        f.write(str(path))


def read_rgb(path: Path) -> np.ndarray:
    with OpenEXR.File(str(path), separate_channels=True) as f:
        ch = f.channels()
        names = sorted(ch, key=lambda n: "RGBA".find(n.split(".")[-1]))
        return np.stack(
            [np.asarray(ch[n].pixels, dtype=np.float32) for n in names if n.split(".")[-1] in "RGB"], -1
        )


def denoise(
    color: np.ndarray,
    albedo: np.ndarray | None = None,
    normal: np.ndarray | None = None,
    blender: str | None = None,
) -> np.ndarray:
    """(H, W, 3) scene-linear 1-spp → denoised (H, W, 3)."""
    with tempfile.TemporaryDirectory(prefix="dags_oidn_") as tmp:
        t = Path(tmp)
        cmd = [blender or blender_executable(), "-b", "--factory-startup", "--python", str(SCRIPT), "--"]
        for k, arr in (("color", color), ("albedo", albedo), ("normal", normal)):
            if arr is not None:
                write_rgb(t / f"{k}.exr", arr)
                cmd += [f"--{k}", str(t / f"{k}.exr")]
        cmd += ["--out", str(t / "out.exr")]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not (t / "out.exr").exists():
            raise RuntimeError(
                f"Blender OIDN failed ({proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
            )
        return read_rgb(t / "out.exr")


def denoise_bundle(path: str | Path, out: str | Path, use_aux: bool = True) -> list[Path]:
    b = Bundle.open(path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for i in range(len(b)):
        f = b.frame(i)
        res = denoise(
            np.clip(f["rgb_1spp"], 0, None),
            f["albedo"] if use_aux else None,
            f["normal"] if use_aux else None,
        )
        dst = out / f"{i:06d}.exr"
        write_layers(dst, {"rgb": res})
        files.append(dst)
    (out / "oidn.json").write_text(
        json.dumps(
            {
                "bundle": str(Path(path).resolve()),
                "aux": use_aux,
                "denoiser": "Blender compositor Denoise (OIDN), HDR, Accurate prefilter",
                "frames": [p.name for p in files],
            },
            indent=2,
        )
    )
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundles", nargs="+")
    ap.add_argument("--out", default="outputs/oidn")
    ap.add_argument("--no-aux", action="store_true")
    args = ap.parse_args()
    for p in args.bundles:
        files = denoise_bundle(p, Path(args.out) / Path(p).name, not args.no_aux)
        print(f"{Path(p).name}: {len(files)} frames -> {Path(args.out) / Path(p).name}")


if __name__ == "__main__":
    main()

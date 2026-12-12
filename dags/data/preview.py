"""Contact sheet of a bundle frame: rgb_1spp | reference | albedo / normal | depth | motion.

python -m dags.data.preview data/bundles/x --frame 0 --out outputs/x.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from dags.data.bundle import Bundle
from dags.data.transforms import depth_to_model, hwc_to_chw, srgb_oetf, tonemap01


def _png(path: Path, img: np.ndarray) -> None:
    import struct
    import zlib

    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def sheet(bundle: Bundle, i: int, exposure: float = 1.0) -> np.ndarray:
    f = {k: hwc_to_chw(v) for k, v in bundle.frame(i).items()}
    ref = hwc_to_chw(bundle.reference(i)["rgb"]) if bundle.has_reference else torch.zeros_like(f["rgb_1spp"])
    mot = f["motion"]
    mag = mot.norm(dim=0, keepdim=True)
    mvis = torch.cat([mot / (2 * mag.max().clamp_min(1e-6)) + 0.5, torch.full_like(mag, 0.5)])
    tiles = [
        tonemap01(f["rgb_1spp"], exposure),
        tonemap01(ref, exposure),
        srgb_oetf(f["albedo"]),
        f["normal"] * 0.5 + 0.5,
        ((depth_to_model(f["depth"]) + 1) / 2).expand(3, -1, -1),
        mvis,
    ]
    rows = [torch.cat(tiles[:3], -1), torch.cat(tiles[3:], -1)]
    img = torch.cat(rows, -2).clamp(0, 1).permute(1, 2, 0).numpy()
    return (img * 255 + 0.5).astype(np.uint8)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m dags.data.preview")
    p.add_argument("bundle", type=Path)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--exposure", type=float, default=1.0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    _png(a.out, sheet(Bundle.open(a.bundle), a.frame, a.exposure))
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Download the scenes listed in configs/scenes.yaml into data/scenes/ and verify their SHA-256.

    python -m dags.data.fetch_scenes [names...]

Each archive is extracted into its own fresh directory (data/scenes/<name>/). Archives only hold
geometry, materials and textures; nothing from them is executed.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

import yaml

from dags.producers.cycles import SCENES_DIR, SCENES_YAML


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str, cfg: dict, root: Path = SCENES_DIR) -> Path:
    archive = root / f"{name}.zip"
    root.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        req = urllib.request.Request(cfg["url"], headers={"User-Agent": "dags-fetch-scenes"})
        with urllib.request.urlopen(req) as r, tmp.open("wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        tmp.rename(archive)
    digest = sha256(archive)
    if digest != cfg["sha256"]:
        raise RuntimeError(f"{archive}: sha256 {digest} != expected {cfg['sha256']}")
    dest = root / name
    if not (root / cfg["file"]).exists():
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                target = (dest / member).resolve()
                if not target.is_relative_to(dest.resolve()):
                    raise RuntimeError(f"{archive}: unsafe member path {member!r}")
            z.extractall(dest)
    return root / cfg["file"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m dags.data.fetch_scenes")
    p.add_argument("names", nargs="*", help="default: every scene with a url")
    a = p.parse_args(argv)
    scenes = yaml.safe_load(SCENES_YAML.read_text())
    names = a.names or [n for n, c in scenes.items() if "url" in c]
    for n in names:
        path = fetch(n, scenes[n])
        print(f"{n}: {path} (license: {scenes[n].get('license', '?')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

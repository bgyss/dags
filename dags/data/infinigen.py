"""Scale-up driver: Infinigen Indoors scenes -> Cycles frame bundles (plan section 3.2).

    python -m dags.data.infinigen --infinigen ~/src/infinigen --scenes 60 --seqs 10
    python -m dags.data.infinigen ... --run      # actually execute (default is a dry run printing commands)

For each scene seed: generate a single-room interior with Infinigen (`--task coarse`, which writes
`scene.blend`), then render `--seqs` camera sequences from it with the Cycles producer, cycling the
motion regimes static / slow / fast. Scenes are split train/eval by seed (every `--eval-every`-th seed
is held out) so no eval room is ever seen in training.

Status: written in phase 2 but NOT run (Infinigen is a separate, heavy install, and the full render is
tens of GPU-days). The Infinigen command line follows its Indoors docs (`infinigen_examples.
generate_indoors`, `fast_solve.gin singleroom.gin`); check it against the installed version first.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOM_TYPES = ["DiningRoom", "LivingRoom", "Bedroom", "Kitchen", "Bathroom", "Office"]
MOTIONS = ["slow", "slow", "fast", "static"]


def generate_cmd(python: str, seed: int, out: Path, room: str) -> list[str]:
    return [
        python,
        "-m",
        "infinigen_examples.generate_indoors",
        "--seed",
        str(seed),
        "--task",
        "coarse",
        "--output_folder",
        str(out),
        "-g",
        "fast_solve.gin",
        "singleroom.gin",
        "-p",
        "compose_indoors.terrain_enabled=False",
        f'restrict_solving.restrict_parent_rooms=["{room}"]',
    ]


def render_cmd(blend: Path, out: Path, seq: int, frames: int, res: int, spp: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "dags.producers.cycles",
        "--scene",
        str(blend),
        "--out",
        str(out),
        "--frames",
        str(frames),
        "--res",
        str(res),
        "--gt-spp",
        str(spp),
        "--motion",
        MOTIONS[seq % len(MOTIONS)],
        "--seed",
        str(seq),
    ]


def plan(a: argparse.Namespace) -> list[tuple[list[str], Path | None]]:
    jobs = []
    for i in range(a.scenes):
        seed = a.first_seed + i
        split = "eval" if i % a.eval_every == a.eval_every - 1 else "train"
        scene_dir = a.out / "scenes" / f"{seed:05d}"
        blend = scene_dir / "scene.blend"
        jobs.append(
            (
                generate_cmd(a.infinigen_python, seed, scene_dir.resolve(), ROOM_TYPES[i % len(ROOM_TYPES)]),
                blend,
            )
        )
        for s in range(a.seqs):
            bundle = a.out / split / f"{seed:05d}_{s:02d}"
            jobs.append((render_cmd(blend, bundle, s, a.frames, a.res, a.spp), bundle / "bundle.json"))
    return jobs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m dags.data.infinigen")
    p.add_argument("--infinigen", type=Path, required=True, help="Infinigen checkout (run from there)")
    p.add_argument("--infinigen-python", default="python", help="interpreter of Infinigen's own environment")
    p.add_argument("--out", type=Path, default=Path("data/bundles/infinigen"))
    p.add_argument("--scenes", type=int, default=60)
    p.add_argument("--seqs", type=int, default=10)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--spp", type=int, default=2048)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--run", action="store_true", help="execute (default: print the commands)")
    a = p.parse_args(argv)
    for cmd, done in plan(a):
        if done is not None and done.exists():
            continue  # resumable
        print(shlex.join(cmd))
        if a.run:
            cwd = a.infinigen if "infinigen_examples" in " ".join(cmd) else None
            subprocess.run(cmd, check=True, cwd=cwd)
    return 0


if __name__ == "__main__":
    sys.exit(main())

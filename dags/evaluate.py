"""Non-temporal held-out evaluation, Euler step sweep and source comparison (phase 5, Table 1 left).

    python -m dags.evaluate --ckpt runs/train_noise/last.pt --ckpt runs/train_relit/last.pt \
        --bundles data/bundles/fireplace_room_slow ... --steps 2 4 8 --json runs/eval/table1_left.json

Each checkpoint is rendered with its own training source (noise / relit / albedo), with temporal guidance
off ("non-temporal inference"); R is the frozen stabilizer's output, as during training. Scores use the
Table 2 protocol (exposure-gain-corrected). With two checkpoints, `compare` reports the paper's claim
structure: on how many scenes the second beats the first on LPIPS and PSNR, and the mean PSNR difference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from dags.infer import InferOptions, Renderer, load_clip, load_renderer, suite_metrics

PHASE5_MEAN_DPSNR = 2.0  # dB, the trend in paper Table 1 (26.2 → 28.2)


def evaluate_checkpoint(renderer: Renderer, clips, source: str, steps_list, metrics_fn) -> dict:
    """{steps: {scene: metrics}} for one checkpoint."""
    out: dict = {}
    for steps in steps_list:
        out[steps] = {}
        for clip in clips:
            res = renderer.run(clip, InferOptions(steps=steps, source=source, guidance=False))
            out[steps][clip.name] = metrics_fn(res["linear"], clip)
    return out


def compare(base: dict[str, dict], new: dict[str, dict]) -> dict:
    """Per-scene comparison of two {scene: metrics} maps (the second is the candidate)."""
    scenes = sorted(set(base) & set(new))
    d_psnr = [new[s]["psnr"] - base[s]["psnr"] for s in scenes]
    lpips_wins = sum(new[s]["lpips"] < base[s]["lpips"] for s in scenes)
    psnr_wins = sum(d > 0 for d in d_psnr)
    return {
        "scenes": len(scenes),
        "lpips_wins": int(lpips_wins),
        "psnr_wins": int(psnr_wins),
        "mean_delta_psnr": float(np.mean(d_psnr)) if scenes else float("nan"),
        "max_delta_psnr": float(np.max(d_psnr)) if scenes else float("nan"),
        "min_delta_psnr": float(np.min(d_psnr)) if scenes else float("nan"),
        "pass": bool(scenes) and lpips_wins > len(scenes) / 2 and float(np.mean(d_psnr)) >= PHASE5_MEAN_DPSNR,
    }


def best_steps(per_steps: dict) -> int:
    """Euler step count with the best mean LPIPS over scenes."""
    return min(per_steps, key=lambda k: np.mean([m["lpips"] for m in per_steps[k].values()]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", required=True, help="one or two (baseline first)")
    ap.add_argument("--stabilizer", default="checkpoints/stabilizer/stabilizer.pt")
    ap.add_argument("--bundles", nargs="+", required=True)
    ap.add_argument("--steps", nargs="+", type=int, default=[2, 4, 8])
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--device")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    from dags.train import default_device

    dev = args.device or default_device()
    clips = [load_clip(b, args.exposure) for b in args.bundles]
    fn = suite_metrics(exposure=args.exposure)
    report: dict = {"checkpoints": {}}
    for ck in args.ckpt:
        r = load_renderer(ck, args.stabilizer, dev)
        report["checkpoints"][ck] = {
            "source": r.cfg["source"],
            "results": evaluate_checkpoint(r, clips, r.cfg["source"], args.steps, fn),
        }
    if len(args.ckpt) == 2:
        a, b = (report["checkpoints"][c]["results"] for c in args.ckpt)
        report["compare"] = {steps: compare(a[steps], b[steps]) for steps in args.steps}
    print(json.dumps(report, indent=2, default=float))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Summarize the RunPod timing runs: python scripts/runpod/summarize.py runs [--price 2.69]

Reads the JSON log lines each `dags.train` run printed (runs/<name>.out, so runs cut off by the timeout
still count). Steady-state seconds per step skip the first logged interval (CUDA warm-up and allocator
growth). The per-run hours and dollars are for the configured 40k steps; samples/s compares batch sizes.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
from pathlib import Path

FULL_STEPS = 40_000


def records(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if line.startswith("{") and '"step"' in line:
            with contextlib.suppress(json.JSONDecodeError):
                out.append(json.loads(line))
    return out


def batch_of(path: Path) -> int | None:
    m = re.search(r"batch=(\d+)", path.read_text(errors="replace")[:4000])
    return int(m.group(1)) if m else None


def steady_s_per_step(recs: list[dict]) -> float | None:
    """s_per_step is a running mean from step 1; difference two records to drop the warm-up."""
    train = [r for r in recs if "s_per_step" in r]
    if len(train) < 3:
        return None
    a, b = train[1], train[-1]
    return (b["s_per_step"] * b["step"] - a["s_per_step"] * a["step"]) / (b["step"] - a["step"])


def summarize(runs: Path, price: float, batches: dict[str, int]) -> dict:
    out = {}
    for f in sorted(runs.glob("rp_*.out")):
        name = f.stem
        recs = records(f)
        sps = steady_s_per_step(recs)
        text = f.read_text(errors="replace")
        row: dict = {"steps_logged": max((r["step"] for r in recs if "loss" in r), default=0)}
        if "OutOfMemoryError" in text or "CUDA out of memory" in text:
            row["result"] = "out of memory"
        if sps is not None:
            batch = batches.get(name)
            hours = sps * FULL_STEPS / 3600
            row |= {
                "s_per_step": round(sps, 3),
                "samples_per_s": round(batch / sps, 2) if batch else None,
                "hours_per_40k_steps": round(hours, 1),
                "dollars_per_40k_steps": round(hours * price, 0),
                "cuda_peak_gb": max((r.get("cuda_peak_gb", 0) for r in recs), default=None),
                "first_loss": recs[0].get("loss"),
                "last_loss": [r for r in recs if "loss" in r][-1]["loss"],
            }
        evals = [r for r in recs if any(k.startswith("psnr") for k in r)]
        if evals:
            row["held_out_eval"] = evals[-1]
        out[name] = row
    ev = runs / "rp_eval.json"
    if ev.exists():
        out["evaluate"] = json.loads(ev.read_text())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--price", type=float, default=float(os.environ.get("PRICE", 2.69)))
    a = ap.parse_args(argv)
    batches = {"rp_a_bs8_ckpt": 8, "rp_b_bs8_nockpt": 8, "rp_c_relit_bs8": 8, "rp_d_bs4_ckpt": 4}
    s = summarize(a.runs, a.price, batches)
    (a.runs / "runpod_summary.json").write_text(json.dumps(s, indent=2))
    print(f"price ${a.price}/h; full run = {FULL_STEPS} steps")
    for name, row in s.items():
        if name == "evaluate":
            continue
        if "s_per_step" in row:
            print(
                f"{name:18s} {row['s_per_step']:6.2f} s/step  {row['samples_per_s']} samples/s  "
                f"peak {row['cuda_peak_gb']} GB  -> {row['hours_per_40k_steps']} h, "
                f"${row['dollars_per_40k_steps']:.0f} per 40k-step run"
            )
        else:
            print(f"{name:18s} {row.get('result', 'no timing')} ({row['steps_logged']} steps logged)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

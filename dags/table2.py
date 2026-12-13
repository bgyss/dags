"""Paper Table 2 on our held-out scenes: every method scored with the same protocol (phase 7).

    python -m dags.table2 --bundles data/bundles/fireplace_room_slow ... [--ours outputs/infer] \
        [--oidn outputs/oidn] [--rgbx outputs/rgbx] [--write-results docs/results.md]

Methods are read as per-frame EXR directories (layer `rgb`, scene-linear) `<root>/<bundle>/NNNNNN.exr`:
  1 spp        the raw 1-spp input (no clamp)
  OIDN         `dags.baselines.oidn` (computed here if missing and Blender is available)
  R            the frozen stabilizer's relit prior (`relit_cache/`), for reference
  RGB↔X        `dags.baselines.rgbx.render_bundle` (needs the authors' repo and a GPU)
  DAGS (ours)  `dags.infer render` outputs (G+P)
Metrics: `dags.metrics.suite.sequence_metrics` (exposure gain per frame, then PSNR, MS-SSIM, LPIPS, ΔE2000 on
tonemapped display values; E_warp and tLP over the sequence), averaged over scenes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from dags.data.bundle import Bundle
from dags.data.exr_io import read_layers
from dags.data.transforms import hwc_to_chw
from dags.metrics.suite import HIGHER_IS_BETTER, METRICS, mean_over, sequence_metrics
from dags.metrics.temporal import lpips_distance
from dags.stabilizer.data import load_sequence

BEGIN, END = "<!-- table2:begin -->", "<!-- table2:end -->"
LABELS = {
    "psnr": "PSNR↑",
    "msssim": "MS-SSIM↑",
    "lpips": "LPIPS↓",
    "delta_e": "ΔE00↓",
    "ewarp": "E_warp↓",
    "tlp": "tLP↓",
}


def load_dir(root: str | Path, bundle: Bundle, layer: str = "rgb") -> torch.Tensor | None:
    d = Path(root) / bundle.root.name
    files = [d / f"{i:06d}.exr" for i in range(len(bundle))]
    if not all(f.exists() for f in files):
        return None
    return torch.stack([hwc_to_chw(read_layers(f)[layer]) for f in files]).clamp_min(0)


def method_outputs(bundle_path, args) -> dict[str, torch.Tensor]:
    b = Bundle.open(bundle_path)
    out = {"1 spp": torch.stack([hwc_to_chw(b.frame(i)["rgb_1spp"]) for i in range(len(b))]).clamp_min(0)}
    oidn = load_dir(args.oidn, b)
    if oidn is None and args.compute_oidn:
        from dags.baselines.oidn import denoise_bundle

        denoise_bundle(bundle_path, Path(args.oidn) / b.root.name)
        oidn = load_dir(args.oidn, b)
    if oidn is not None:
        out["OIDN"] = oidn
    relit = load_dir(args.relit_cache, b, "relit")
    if relit is not None:
        out["R (relit prior)"] = relit
    for name, root in (("RGB↔X", args.rgbx), ("DAGS (ours)", args.ours)):
        if root:
            x = load_dir(root, b)
            if x is not None:
                out[name] = x
    return out


def markdown_table(means: dict[str, dict], mode: str = "gain") -> str:
    head = "| Method | " + " | ".join(LABELS[m] for m in METRICS) + " |"
    sep = "|---|" + "---|" * len(METRICS)
    best = {}
    for m in METRICS:
        vals = [means[k][mode][m] for k in means]
        best[m] = max(vals) if HIGHER_IS_BETTER[m] else min(vals)
    rows = []
    for name, r in means.items():
        cells = []
        for m in METRICS:
            fmt = (
                "{:.2f}"
                if m in ("psnr", "delta_e")
                else "{:.3f}"
                if m in ("msssim", "lpips", "ewarp")
                else "{:.4f}"
            )
            s = fmt.format(r[mode][m])
            cells.append(f"**{s}**" if r[mode][m] == best[m] and len(means) > 1 else s)
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *rows])


def per_scene_table(per_scene: dict[str, dict], mode: str = "gain") -> str:
    """Scene x method grid of PSNR / LPIPS / tLP, best PSNR per scene in bold."""
    methods = list(next(iter(per_scene.values())))
    rows = ["| Scene | " + " | ".join(methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for scene, res in per_scene.items():
        best = max(res[m][mode]["psnr"] for m in methods if m in res)
        cells = []
        for m in methods:
            if m not in res:
                cells.append("—")
                continue
            r = res[m][mode]
            psnr = f"{r['psnr']:.2f}"
            psnr = f"**{psnr}**" if r["psnr"] == best and len(methods) > 1 else psnr
            cells.append(f"{psnr} / {r['lpips']:.3f} / {r['tlp']:.4f}")
        rows.append(f"| {scene} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_results(path: Path, block: str) -> None:
    text = path.read_text() if path.exists() else "# Results\n\n"
    if BEGIN in text and END in text:
        pre, rest = text.split(BEGIN, 1)
        _, post = rest.split(END, 1)
        text = pre + BEGIN + "\n" + block + "\n" + END + post
    else:
        text = text.rstrip() + "\n\n" + BEGIN + "\n" + block + "\n" + END + "\n"
    path.write_text(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundles", nargs="+", required=True)
    ap.add_argument("--oidn", default="outputs/oidn")
    ap.add_argument("--compute-oidn", action="store_true")
    ap.add_argument("--relit-cache", default="relit_cache")
    ap.add_argument("--rgbx")
    ap.add_argument("--ours")
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", default="runs/table2.json")
    ap.add_argument("--write-results")
    args = ap.parse_args(argv)

    dist = lpips_distance(args.device)
    per_scene: dict[str, dict] = {}
    for p in args.bundles:
        seq = load_sequence(p)
        if seq.gt is None:
            raise SystemExit(f"{p}: Table 2 needs GT")
        per_scene[seq.name] = {
            name: sequence_metrics(x, seq.gt, seq.motion, seq.valid, args.exposure, dist)
            for name, x in method_outputs(p, args).items()
        }
    methods = [m for m in next(iter(per_scene.values())) if all(m in s for s in per_scene.values())]
    means = {m: mean_over([s[m] for s in per_scene.values()]) for m in methods}
    table = markdown_table(means)
    print(table)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({"scenes": per_scene, "means": means}, indent=2))
    if args.write_results:
        scenes = ", ".join(per_scene)
        block = (
            f"Held-out scenes ({len(per_scene)}): {scenes}. Exposure-gain-corrected; raw values in "
            f"`{args.json}`.\n\n{table}"
        )
        if len(per_scene) > 1:
            block += f"\n\nPer scene (PSNR / LPIPS / tLP):\n\n{per_scene_table(per_scene)}"
        write_results(Path(args.write_results), block)
    return 0


if __name__ == "__main__":
    sys.exit(main())

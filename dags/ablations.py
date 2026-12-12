"""Phase 8: ablations and disentanglement probes on a trained checkpoint.

    python -m dags.ablations stream --ckpt runs/train_relit/last.pt --bundle B [--json out.json]
    python -m dags.ablations albedo --ckpt A.pt --ckpt-no-albedo runs/train_no_albedo/last.pt --bundle B
    python -m dags.ablations hue    --ckpt ... --bundle B [--deltas 30 60 90 120]
    python -m dags.ablations donor  --ckpt ... --bundle B --donor D      (Depth Anything V2 on the output)
    python -m dags.ablations cka    --ckpt ... --bundle B

* **stream**: zero c_g or c_a at inference (paper §3.1 stream ablation).
* **albedo**: the albedo-ablated checkpoint (`configs/train_no_albedo.yaml`) against the full model; without
  `--ckpt-no-albedo`, zeroes albedo at inference only (a cheaper proxy, labelled as such).
* **albedo-source flow**: train with `configs/train_albedo_source.yaml` and compare with `dags.evaluate`.
* **hue**: rotate the hue of the lit input (1-spp radiance, hence also R) and, as the negative control, of the
  albedo; report hue-response and hue-match (`dags.metrics.disentangle`).
* **donor**: swap the encoder's geometry inputs (D, N) for a donor clip's and measure `f_depth`.
* **cka**: CKA / RBF-CKA / Gaussian MI between c_g and c_a, before and after removing positional subspaces.
All runs are non-temporal (G off, P on), like Table 1 left, unless noted.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from dags.data.transforms import albedo_to_model, tonemap, tonemap01
from dags.infer import Clip, InferOptions, Renderer, load_clip, load_renderer, suite_metrics
from dags.metrics.cka import probe
from dags.metrics.disentangle import f_depth, hue_match, hue_response, rotate_hue
from dags.stabilizer.data import Sequence
from dags.stabilizer.recurrent import illumination_key


def _base_opts(renderer: Renderer, **kw) -> InferOptions:
    cfg = getattr(renderer, "cfg", {})
    return InferOptions(
        source=cfg.get("source", "relit"),
        guidance=False,
        drop_buffers=tuple(cfg.get("drop_buffers", ())),
        **kw,
    )


# --- clip transforms ----------------------------------------------------------------------------------------
def _with_seq(clip: Clip, **changes) -> Clip:
    s = clip.seq
    fields = {k: getattr(s, k) for k in s.__dataclass_fields__}
    return Clip(clip.name, Sequence(**(fields | changes)), dict(clip.buffers), clip.depth_metric)


def hue_clip(clip: Clip, degrees: float, target: str = "lit", exposure: float = 1.0) -> Clip:
    """Rotate the hue of the lit input (1-spp radiance) or of the albedo, keeping every derived input
    consistent (stabilizer key, encoder buffers, guides)."""
    s = clip.seq
    if target == "lit":
        rgb = rotate_hue(s.rgb_1spp, degrees)
        out = _with_seq(clip, rgb_1spp=rgb, key=illumination_key(rgb, s.albedo))
        out.buffers["rgb_1spp"] = tonemap(rgb, exposure)
        return out
    if target == "albedo":
        alb = rotate_hue(s.albedo, degrees).clamp(0, 1)
        guides = s.guides.clone()
        guides[:, :3] = albedo_to_model(alb)
        out = _with_seq(clip, albedo=alb, guides=guides, key=illumination_key(s.rgb_1spp, alb))
        out.buffers["albedo"] = albedo_to_model(alb)
        return out
    raise ValueError(f"unknown hue target {target!r}")


def donor_clip(clip: Clip, donor: Clip) -> Clip:
    """The encoder's geometry inputs (depth, normal) from `donor`, frame by frame; everything else own."""
    n = min(len(clip), len(donor))
    if clip.buffers["depth"].shape[-2:] != donor.buffers["depth"].shape[-2:]:
        raise ValueError("donor clip must have the same resolution")
    out = Clip(clip.name, clip.seq, dict(clip.buffers), clip.depth_metric)
    for k in ("depth", "normal"):
        out.buffers[k] = torch.cat([donor.buffers[k][:n], clip.buffers[k][n:]])
    return out


# --- ablations ----------------------------------------------------------------------------------------------
def stream_ablation(renderer: Renderer, clip: Clip, opts: InferOptions, metrics_fn) -> dict:
    arms = {"full": (), "no_geometry": ("geometry",), "no_appearance": ("appearance",)}
    return {
        k: metrics_fn(renderer.run(clip, replace(opts, drop_streams=v))["linear"], clip)
        for k, v in arms.items()
    }


def albedo_ablation(
    full: Renderer, clip: Clip, opts: InferOptions, metrics_fn, no_albedo: Renderer | None = None
) -> dict:
    out = {"full": metrics_fn(full.run(clip, opts)["linear"], clip)}
    if no_albedo is not None:
        out["no_albedo (retrained)"] = metrics_fn(
            no_albedo.run(clip, replace(opts, drop_buffers=("albedo",)))["linear"], clip
        )
    else:
        out["no_albedo (inference-only proxy)"] = metrics_fn(
            full.run(clip, replace(opts, drop_buffers=("albedo",)))["linear"], clip
        )
    return out


def hue_sweep(
    renderer: Renderer,
    clip: Clip,
    opts: InferOptions,
    deltas=(30.0, 60.0, 90.0, 120.0),
    exposure: float = 1.0,
) -> dict:
    base = tonemap01(renderer.run(clip, opts)["linear"], exposure)
    res = {}
    for target in ("lit", "albedo"):
        outs = {
            d: tonemap01(renderer.run(hue_clip(clip, d, target, exposure), opts)["linear"], exposure)
            for d in deltas
        }
        rec = {"hue_response": hue_response(outs, base)}
        if target == "lit" and clip.seq.gt is not None:
            gt01 = tonemap01(clip.seq.gt, exposure)
            rec["hue_match"] = float(np.nanmean([hue_match(o, rotate_hue(gt01, d)) for d, o in outs.items()]))
        res[target] = rec
    res["deltas"] = list(deltas)
    return res


def donor_sweep(
    renderer: Renderer, clip: Clip, donor: Clip, opts: InferOptions, depth_estimator, exposure: float = 1.0
) -> dict:
    """`depth_estimator(img01 (3, H, W)) → (H, W) disparity`. Own/donor depths come from the bundles."""
    out = tonemap01(renderer.run(donor_clip(clip, donor), opts)["linear"], exposure)
    own_depth = _metric_depth(clip)
    don_depth = _metric_depth(donor)
    n = min(len(clip), len(donor))
    recs = [f_depth(depth_estimator(out[t]), own_depth[t], don_depth[t]) for t in range(n)]
    return {k: float(np.nanmean([r[k] for r in recs])) for k in recs[0]} | {"frames": n}


def _metric_depth(clip: Clip) -> torch.Tensor:
    if clip.depth_metric is None:
        raise ValueError(f"{clip.name}: clip has no metric depth")
    return clip.depth_metric


def cka_probe(renderer: Renderer, clip: Clip, opts: InferOptions, k_pos: int = 8) -> dict:
    res = renderer.run(clip, replace(opts, keep_conditions=True, steps=1))
    return probe(res["c_g"], res["c_a"], k_pos)


# --- CLI ----------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["stream", "albedo", "hue", "donor", "cka"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt-no-albedo")
    ap.add_argument("--stabilizer", default="checkpoints/stabilizer/stabilizer.pt")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--donor")
    ap.add_argument("--deltas", nargs="+", type=float, default=[30.0, 60.0, 90.0, 120.0])
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--device")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    from dags.train import default_device

    dev = args.device or default_device()
    r = load_renderer(args.ckpt, args.stabilizer, dev)
    opts = _base_opts(r, steps=args.steps, exposure=args.exposure)
    fn = suite_metrics(exposure=args.exposure)
    if args.command == "stream":
        rep = stream_ablation(r, load_clip(args.bundle, args.exposure), opts, fn)
    elif args.command == "albedo":
        na = load_renderer(args.ckpt_no_albedo, args.stabilizer, dev) if args.ckpt_no_albedo else None
        rep = albedo_ablation(r, load_clip(args.bundle, args.exposure), opts, fn, na)
    elif args.command == "hue":
        rep = hue_sweep(r, load_clip(args.bundle, args.exposure), opts, tuple(args.deltas), args.exposure)
    elif args.command == "donor":
        if not args.donor:
            raise SystemExit("donor needs --donor <bundle>")
        from dags.metrics.disentangle import depth_anything_v2

        rep = donor_sweep(
            r,
            load_clip(args.bundle, args.exposure),
            load_clip(args.donor, args.exposure),
            opts,
            depth_anything_v2(dev),
            args.exposure,
        )
    else:
        rep = cka_probe(r, load_clip(args.bundle, args.exposure), opts)
    rep = {"command": args.command, "ckpt": args.ckpt, "bundle": args.bundle, "result": rep}
    print(json.dumps(rep, indent=2, default=float))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rep, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())

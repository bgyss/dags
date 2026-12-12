"""Train, evaluate and cache the recurrent lighting stabilizer (phase 3).

    python -m dags.stabilizer.train_stabilizer train    --train B1 B2 ... [--steps 3000] [--out ckpt.pt]
    python -m dags.stabilizer.train_stabilizer evaluate --ckpt ckpt.pt B1 B2 ... [--json out.json]
    python -m dags.stabilizer.train_stabilizer cache    --ckpt ckpt.pt B1 B2 ... [--out relit_cache]

Training: random 8-frame windows and spatial crops, full backpropagation through time, loss
`L1(L̂, L*) + λ_t·‖M⊙(L̂_t − W(L̂_{t−1})) − M⊙(L*_t − W(L*_{t−1}))‖₁` in log space (plan §4.2). History is
dropped for a whole batch with probability `--hist-dropout`, so the no-history arm stays in distribution.

Evaluation (the phase 3 go/no-go) compares, on full frames:
  facets(blur(I1))   per-frame facets of the blurred 1-spp input (no stabilizer)
  R, no history      the stabilizer with P disabled
  R                  the stabilizer with history
and reports E_warp, tLP and PSNR against GT, all on tonemap01 output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dags.data.exr_io import write_layers
from dags.data.transforms import tonemap01
from dags.metrics.temporal import ewarp, lpips_distance, tlp
from dags.stabilizer.data import SEQ_KEYS, Sequence, load_sequence
from dags.stabilizer.facetize import Facetizer
from dags.stabilizer.recurrent import RecurrentStabilizer, blur, remodulate
from dags.stabilizer.unet import StabilizerUNet, param_count
from dags.warp import backward_warp, masked_psnr

GOAL_TLP_REDUCTION = 0.40  # the paper's P effect (Table 1 right: .0115 → .0068)


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --- training -------------------------------------------------------------------------------------
def temporal_loss(
    pred: torch.Tensor, target: torch.Tensor, motion: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """(N, T, C, H, W) tensors; compares warped frame-to-frame change of prediction and target."""
    n, t = pred.shape[:2]
    if t < 2:
        return pred.new_zeros(())
    flat = lambda x: x[:, 1:].reshape(n * (t - 1), *x.shape[2:])  # noqa: E731
    prev = lambda x: x[:, :-1].reshape(n * (t - 1), *x.shape[2:])  # noqa: E731
    mot = flat(motion)
    pw, inside = backward_warp(prev(pred), mot)
    tw, _ = backward_warp(prev(target), mot)
    m = flat(valid) * inside.to(pred.dtype)
    return (m * ((flat(pred) - pw) - (flat(target) - tw))).abs().mean()


def _hflip(win: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {k: v.flip(-1) for k, v in win.items()}
    out["motion"] = out["motion"] * torch.tensor([-1.0, 1.0], device=out["motion"].device).view(2, 1, 1)
    sign = torch.ones(out["guides"].shape[-3], device=out["guides"].device)
    sign[3] = -1.0  # normal x (guides = albedo 3, normal 3, depth 1)
    out["guides"] = out["guides"] * sign.view(-1, 1, 1)
    return out


def sample_batch(seqs: list[Sequence], batch: int, length: int, crop: int, rng: np.random.Generator):
    wins = []
    for _ in range(batch):
        s = seqs[rng.integers(len(seqs))]
        h, w = s.key.shape[-2:]
        t0 = int(rng.integers(0, len(s) - length + 1))
        y0, x0 = int(rng.integers(0, h - crop + 1)), int(rng.integers(0, w - crop + 1))
        win = s.window(t0, length, y0, x0, (crop, crop))
        if rng.random() < 0.5:
            win = _hflip(win)
        wins.append(win)
    return {k: torch.stack([w[k] for w in wins]) for k in wins[0]}


def train(args) -> int:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = args.device or default_device()
    seqs = [load_sequence(p) for p in args.train]
    for s in seqs:
        if s.target is None:
            raise SystemExit(f"{s.name}: training needs reference (GT) frames")
        for k in (*SEQ_KEYS, "valid", "albedo", "target"):
            setattr(s, k, getattr(s, k).to(dev))
    length = min(args.seq, *(len(s) for s in seqs))
    model = RecurrentStabilizer().to(dev)
    print(
        f"stabilizer params: {param_count(model)}  device: {dev}  window: {length}x{args.crop}^2", flush=True
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda i: min(1.0, (i + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(i, args.steps) / args.steps)),
    )
    log, t_start = [], time.time()
    for step in range(1, args.steps + 1):
        b = sample_batch(seqs, args.batch, length, args.crop, rng)
        use_hist = rng.random() >= args.hist_dropout
        pred, _ = model({k: b[k] for k in SEQ_KEYS}, use_history=use_hist)
        l1 = (pred - b["target"]).abs().mean()
        lt = temporal_loss(pred, b["target"], b["motion"], b["valid"])
        loss = l1 + args.temporal_weight * lt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0 or step == 1:
            rec = {
                "step": step,
                "loss": loss.item(),
                "l1": l1.item(),
                "temporal": lt.item(),
                "hist": use_hist,
                "elapsed_s": round(time.time() - t_start, 1),
            }
            log.append(rec)
            print(json.dumps(rec), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "args": {k: v for k, v in vars(args).items() if k != "func"},
            "log": log,
            "params": param_count(model),
        },
        out,
    )
    print(f"saved {out}")
    return 0


def load_model(ckpt: str | Path, device: str) -> RecurrentStabilizer:
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = RecurrentStabilizer(StabilizerUNet())
    model.load_state_dict(state["state_dict"])
    return model.eval().to(device)


# --- inference ------------------------------------------------------------------------------------
@torch.no_grad()
def relight(
    model: RecurrentStabilizer,
    seq: Sequence,
    device: str,
    use_history: bool = True,
    facetizer: Facetizer | None = None,
) -> dict[str, torch.Tensor]:
    """Full-resolution stabilized radiance and R for a whole sequence, (T, 3, H, W) on CPU."""
    inputs = {k: getattr(seq, k)[None].to(device) for k in SEQ_KEYS}
    l_hat, w = model(inputs, use_history=use_history)
    stabilized = remodulate(l_hat[0].cpu(), seq.albedo)
    facetizer = facetizer or Facetizer(*stabilized.shape[-2:])
    return {"stabilized": stabilized, "relit": facetizer(stabilized), "history_weight": w[0].cpu()}


def _arm_metrics(frames: torch.Tensor, seq: Sequence, dist, exposure: float) -> dict:
    disp = tonemap01(frames, exposure)
    rec = {"ewarp": ewarp(disp, seq.motion, seq.valid)}
    if seq.gt is not None:
        gt = tonemap01(seq.gt, exposure)
        rec["tlp"] = tlp(disp, gt, dist)
        ones = torch.ones_like(disp[:, :1])
        rec["psnr"] = float(np.mean([masked_psnr(disp[t], gt[t], ones[t]) for t in range(len(disp))]))
    return rec


def evaluate(args) -> int:
    dev = args.device or default_device()
    model = load_model(args.ckpt, dev)
    dist = lpips_distance(dev)
    report = {"ckpt": str(args.ckpt), "bundles": {}}
    for path in args.bundles:
        seq = load_sequence(path)
        fz = Facetizer(*seq.key.shape[-2:])
        arms = {
            "facets_blur_i1": fz(blur(seq.rgb_1spp)),
            "r_no_history": relight(model, seq, dev, False, fz)["relit"],
        }
        with_hist = relight(model, seq, dev, True, fz)
        arms["r"] = with_hist["relit"]
        arms["stabilized"] = with_hist["stabilized"]
        if seq.gt is not None:
            arms["gt"] = seq.gt
            arms["facets_gt"] = fz(seq.gt)
        res = {k: _arm_metrics(v, seq, dist, args.exposure) for k, v in arms.items()}
        res["mean_history_weight"] = float(with_hist["history_weight"][1:].mean())
        r, nh, base = res["r"], res["r_no_history"], res["facets_blur_i1"]
        res["tlp_reduction_from_history"] = 1 - r["tlp"] / nh["tlp"] if "tlp" in r and nh["tlp"] > 0 else None
        res["ewarp_r_below_facets_blur_i1"] = r["ewarp"] < base["ewarp"]
        report["bundles"][seq.name] = res
        print(f"\n{seq.name}")
        print(f"  {'arm':<18}{'E_warp x1e3':>12}{'tLP':>10}{'PSNR':>8}")
        for k, v in res.items():
            if isinstance(v, dict):
                nan = float("nan")
                print(f"  {k:<18}{v['ewarp']:>12.3f}{v.get('tlp', nan):>10.4f}{v.get('psnr', nan):>8.2f}")
        print(
            f"  history weight {res['mean_history_weight']:.3f}  tLP reduction from history "
            f"{res['tlp_reduction_from_history']:.1%}",
            flush=True,
        )
    b = report["bundles"].values()
    report["summary"] = {
        "ewarp_r_below_baseline_all": all(x["ewarp_r_below_facets_blur_i1"] for x in b),
        "mean_tlp_reduction_from_history": float(np.mean([x["tlp_reduction_from_history"] for x in b])),
    }
    report["summary"]["pass"] = bool(
        report["summary"]["ewarp_r_below_baseline_all"]
        and report["summary"]["mean_tlp_reduction_from_history"] > 0.25
    )
    print("\n" + json.dumps(report["summary"]))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2))
    return 0 if report["summary"]["pass"] else 1


def cache(args) -> int:
    """Freeze the stabilizer and write R for every frame: `<out>/<bundle>/NNNNNN.exr` with layers
    `relit` (R) and `stabilized` (before facetization), plus `relit.json`."""
    dev = args.device or default_device()
    model = load_model(args.ckpt, dev)
    digest = hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest()[:16]
    for path in args.bundles:
        seq = load_sequence(path)
        out = relight(model, seq, dev, not args.no_history)
        d = Path(args.out) / seq.name
        d.mkdir(parents=True, exist_ok=True)
        files = []
        for t in range(len(seq)):
            f = d / f"{t:06d}.exr"
            write_layers(f, {k: out[k][t].permute(1, 2, 0).numpy() for k in ("relit", "stabilized")})
            files.append(f.name)
        (d / "relit.json").write_text(
            json.dumps(
                {
                    "bundle": str(Path(path).resolve()),
                    "checkpoint": str(args.ckpt),
                    "checkpoint_sha256_16": digest,
                    "history": not args.no_history,
                    "layers": ["relit", "stabilized"],
                    "frames": files,
                },
                indent=2,
            )
        )
        print(f"{seq.name}: {len(files)} frames -> {d}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", nargs="+", required=True)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--seq", type=int, default=8)
    t.add_argument("--crop", type=int, default=128)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--temporal-weight", type=float, default=0.5)
    t.add_argument("--hist-dropout", type=float, default=0.2)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="checkpoints/stabilizer/stabilizer.pt")
    t.set_defaults(func=train)
    for name, fn in (("evaluate", evaluate), ("cache", cache)):
        p = sub.add_parser(name)
        p.add_argument("bundles", nargs="+")
        p.add_argument("--ckpt", default="checkpoints/stabilizer/stabilizer.pt")
        p.set_defaults(func=fn)
    sub.choices["evaluate"].add_argument("--json")
    sub.choices["evaluate"].add_argument("--exposure", type=float, default=1.0)
    sub.choices["cache"].add_argument("--out", default="relit_cache")
    sub.choices["cache"].add_argument("--no-history", action="store_true")
    for p in sub.choices.values():
        p.add_argument("--device")
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

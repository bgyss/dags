"""Streaming DAGS inference with the P (stabilizer history) and G (temporal guidance) switches (phase 6).

    python -m dags.infer render    --ckpt runs/train_relit/last.pt --bundle B --out out/x [--no-P] [--no-G]
    python -m dags.infer factorial --ckpt ... --bundle B [--json out.json]     # none / P / G / G+P
    python -m dags.infer sweep     --ckpt ... --bundle B [--json out.json]     # λ_max × σ_max grid

Per frame t (paper Fig. 2):
  1. stabilizer step on (I1, G-buffers) with warped history if P and the motion gate allows → L̂_t
  2. R_t = facetize(a ⊙ exp(L̂_t))
  3. c_g = E_g(D, N), c_a = E_a(A, I1, R_t)   (computed once, reused at every ODE step)
  4. x0 = encode(tonemap(R_t)) (relit source) or noise
  5. if G: z_prev = encode(W(output_{t−1})), M = min-pooled validity; guided Euler from σ = 1 to 0
  6. decode, invert the tonemap → scene-linear output
Fast motion (the motion gate at 0) disables both P and G, as the paper recommends.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import torch

from dags.backbone import flux2
from dags.data.bundle import Bundle
from dags.data.dataset import frame_buffers
from dags.data.exr_io import write_layers
from dags.data.transforms import inverse_tonemap, tonemap
from dags.flow import Steered, make_source
from dags.guidance import guided_euler_sample, latent_mask, motion_gate
from dags.stabilizer.data import Sequence, load_sequence
from dags.stabilizer.facetize import Facetizer
from dags.stabilizer.recurrent import RecurrentStabilizer, remodulate
from dags.warp import backward_warp

MODEL_BUFFERS = ("depth", "normal", "albedo", "rgb_1spp")


@dataclass
class InferOptions:
    steps: int = 4
    source: str = "relit"  # relit | noise | albedo
    history: bool = True  # P
    guidance: bool = True  # G
    lam_max: float = 0.25
    sigma_max: float = 0.5
    gate_lo: float = 4.0  # px/frame: full P and G below
    gate_hi: float = 16.0  # px/frame: P and G off above
    drop_buffers: tuple[str, ...] = ()  # zeroed encoder inputs (albedo ablation)
    drop_streams: tuple[str, ...] = ()  # "geometry" / "appearance": zero c_g / c_a (stream ablation)
    keep_conditions: bool = False  # return c_g / c_a per frame (CKA probe)
    seed: int = 0
    exposure: float = 1.0


@dataclass
class Clip:
    """Everything inference needs for one sequence, (T, C, H, W) on CPU."""

    name: str
    seq: Sequence  # stabilizer inputs, motion, validity, albedo, firefly-clamped I1, GT
    buffers: dict[str, torch.Tensor] = field(default_factory=dict)  # model-ready depth/normal/albedo/rgb_1spp
    depth_metric: torch.Tensor | None = None  # (T, H, W) view-z metres, +inf background (donor sweep)

    def __len__(self) -> int:
        return len(self.seq)


def load_clip(path: str | Path, exposure: float = 1.0) -> Clip:
    seq = load_sequence(path)
    b = Bundle.open(path)
    frames = [frame_buffers(b, i, None, exposure) for i in range(len(b))]
    depth = torch.stack([torch.as_tensor(b.frame(i, check=False)["depth"])[..., 0] for i in range(len(b))])
    return Clip(Path(path).name, seq, {k: torch.stack([f[k] for f in frames]) for k in MODEL_BUFFERS}, depth)


class Renderer:
    def __init__(self, model: Steered, stabilizer: RecurrentStabilizer, vae, device: str = "cpu"):
        self.model, self.stabilizer, self.vae, self.device = model.eval(), stabilizer.eval(), vae, device
        self._facetizers: dict[tuple[int, int], Facetizer] = {}

    def facetizer(self, h: int, w: int) -> Facetizer:
        if (h, w) not in self._facetizers:
            self._facetizers[(h, w)] = Facetizer(h, w)
        return self._facetizers[(h, w)]

    def _encode(self, img: torch.Tensor) -> torch.Tensor:
        return flux2.encode_image(self.vae, img.float()).float()

    def _sigmas(self, opts: InferOptions, n_tokens: int) -> torch.Tensor:
        if opts.source == "noise":
            return flux2.shifted_sigmas(opts.steps, n_tokens)
        return torch.linspace(1.0, 0.0, opts.steps + 1)

    @torch.no_grad()
    def run(self, clip: Clip, opts: InferOptions) -> dict[str, torch.Tensor]:
        dev, s = self.device, clip.seq
        h, w = s.key.shape[-2:]
        fz = self.facetizer(h, w)
        gen = torch.Generator().manual_seed(opts.seed)
        prev_l = prev_disp = None
        disp, relit, gates, used_p, used_g = [], [], [], [], []
        cond_g, cond_a = [], []
        for t in range(len(clip)):
            motion, valid = s.motion[t : t + 1].to(dev), s.valid[t : t + 1].to(dev)
            gate = motion_gate(motion, valid, opts.gate_lo, opts.gate_hi) if t > 0 else 0.0
            use_p = opts.history and t > 0 and gate > 0
            l_hat, _ = self.stabilizer.step(
                s.key[t : t + 1].to(dev),
                s.guides[t : t + 1].to(dev),
                motion,
                s.hweight[t : t + 1].to(dev),
                prev_l if use_p else None,
            )
            prev_l = l_hat
            r_lin = fz(remodulate(l_hat, s.albedo[t : t + 1].to(dev)))
            b = {k: clip.buffers[k][t : t + 1].to(dev) for k in MODEL_BUFFERS}
            b["relit"] = tonemap(r_lin, opts.exposure)
            for k in opts.drop_buffers:
                b[k] = torch.zeros_like(b[k])
            c_g, c_a = self.model.conditions(b)
            if "geometry" in opts.drop_streams:
                c_g = torch.zeros_like(c_g)
            if "appearance" in opts.drop_streams:
                c_a = torch.zeros_like(c_a)
            if opts.keep_conditions:
                cond_g.append(c_g.float().cpu())
                cond_a.append(c_a.float().cpu())

            src_img = {"relit": b["relit"], "albedo": clip.buffers["albedo"][t : t + 1].to(dev)}.get(
                opts.source
            )
            if opts.source == "noise":
                hh, ww = flux2.token_grid(h, w)
                z_shape = torch.empty(1, 128, hh, ww)
                x0 = make_source(z_shape, "noise", generator=gen).to(dev)
            else:
                x0 = self._encode(src_img)

            use_g = opts.guidance and t > 0 and gate > 0 and opts.lam_max > 0
            z_prev = mask = None
            if use_g:
                warped, inside = backward_warp(prev_disp, motion)
                z_prev = self._encode(warped)
                mask = latent_mask(valid.bool() & inside, h // x0.shape[-2])
            z = guided_euler_sample(
                self.model,
                x0,
                self._sigmas(opts, x0.shape[-2] * x0.shape[-1]).to(dev),
                c_g,
                c_a,
                z_prev,
                mask,
                opts.lam_max * gate if use_g else 0.0,
                opts.sigma_max,
            )
            out = flux2.decode_latents(self.vae, z).float().clamp(-1, 1)
            prev_disp = out
            disp.append(out.cpu())
            relit.append(r_lin.cpu())
            gates.append(gate)
            used_p.append(use_p)
            used_g.append(use_g)
        display = torch.cat(disp)
        extra = {"c_g": torch.cat(cond_g), "c_a": torch.cat(cond_a)} if opts.keep_conditions else {}
        return extra | {
            "display": display,
            "linear": inverse_tonemap(display, opts.exposure),
            "relit": torch.cat(relit),
            "gate": torch.tensor(gates),
            "used_p": torch.tensor(used_p),
            "used_g": torch.tensor(used_g),
        }


# --- factorial and sweep ---------------------------------------------------------------------------
ARMS = {"none": (False, False), "P": (True, False), "G": (False, True), "G+P": (True, True)}


def factorial(renderer: Renderer, clip: Clip, opts: InferOptions, metrics_fn) -> dict:
    """Run the four arms (paper Table 1 right) and score each with `metrics_fn(linear, clip)`."""
    out = {}
    for arm, (p, g) in ARMS.items():
        res = renderer.run(clip, replace(opts, history=p, guidance=g))
        out[arm] = metrics_fn(res["linear"], clip)
    return out


def select_guidance(grid: list[dict], base_psnr: float, max_psnr_drop: float = 0.5) -> dict | None:
    """Lowest-tLP (λ_max, σ_max) whose PSNR is within `max_psnr_drop` of G off (plan §4.8)."""
    ok = [r for r in grid if r["psnr"] >= base_psnr - max_psnr_drop]
    return min(ok, key=lambda r: r["tlp"]) if ok else None


def sweep(renderer, clip, opts, metrics_fn, lams=(0.1, 0.25, 0.5), sigmas=(0.3, 0.5, 0.7)) -> dict:
    base = metrics_fn(renderer.run(clip, replace(opts, guidance=False))["linear"], clip)
    grid = []
    for lam, smax in itertools.product(lams, sigmas):
        m = metrics_fn(
            renderer.run(clip, replace(opts, guidance=True, lam_max=lam, sigma_max=smax))["linear"], clip
        )
        grid.append({"lam_max": lam, "sigma_max": smax, "psnr": m["psnr"], "tlp": m["tlp"]})
    return {
        "base": {"psnr": base["psnr"], "tlp": base["tlp"]},
        "grid": grid,
        "selected": select_guidance(grid, base["psnr"]),
    }


def suite_metrics(dist=None, exposure: float = 1.0):
    """`metrics_fn` that applies the Table 2 protocol (gain-corrected values) against the clip's GT."""
    from dags.metrics.suite import sequence_metrics

    def fn(linear: torch.Tensor, clip: Clip) -> dict:
        if clip.seq.gt is None:
            raise ValueError(f"{clip.name}: metrics need GT")
        return sequence_metrics(linear, clip.seq.gt, clip.seq.motion, clip.seq.valid, exposure, dist)["gain"]

    return fn


# --- loading -------------------------------------------------------------------------------------------
def load_renderer(ckpt: str | Path, stabilizer_ckpt: str | Path, device: str) -> Renderer:
    from dags.backbone.mock import MockVAE
    from dags.stabilizer.train_stabilizer import load_model as load_stabilizer
    from dags.train import build_model, load_trainable_state

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    model = build_model(cfg, device)
    load_trainable_state(model, ck["ema"])
    if cfg["backbone"] == "flux2":
        from dags.data.latents import load_vae

        vae = load_vae(device)
    else:
        vae = MockVAE().to(device)
    r = Renderer(model, load_stabilizer(stabilizer_ckpt, device), vae, device)
    r.cfg = cfg
    return r


def _write(out_dir: Path, res: dict, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in range(res["linear"].shape[0]):
        write_layers(
            out_dir / f"{t:06d}.exr",
            {
                "rgb": res["linear"][t].permute(1, 2, 0).numpy(),
                "relit": res["relit"][t].permute(1, 2, 0).numpy(),
            },
        )
    (out_dir / "infer.json").write_text(json.dumps(meta, indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["render", "factorial", "sweep"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stabilizer", default="checkpoints/stabilizer/stabilizer.pt")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--device")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--source", default="relit")
    ap.add_argument("--no-P", dest="history", action="store_false")
    ap.add_argument("--no-G", dest="guidance", action="store_false")
    ap.add_argument("--lam-max", type=float, default=0.25)
    ap.add_argument("--sigma-max", type=float, default=0.5)
    ap.add_argument("--exposure", type=float, default=1.0)
    args = ap.parse_args(argv)
    from dags.train import default_device

    dev = args.device or default_device()
    renderer = load_renderer(args.ckpt, args.stabilizer, dev)
    clip = load_clip(args.bundle, args.exposure)
    opts = InferOptions(
        steps=args.steps,
        source=args.source,
        history=args.history,
        guidance=args.guidance,
        lam_max=args.lam_max,
        sigma_max=args.sigma_max,
        exposure=args.exposure,
    )
    fn = suite_metrics(exposure=args.exposure)
    if args.command == "render":
        res = renderer.run(clip, opts)
        meta = {
            "options": asdict(opts),
            "ckpt": args.ckpt,
            "bundle": args.bundle,
            "gate": res["gate"].tolist(),
            "used_p": res["used_p"].tolist(),
            "used_g": res["used_g"].tolist(),
        }
        if clip.seq.gt is not None:
            meta["metrics"] = fn(res["linear"], clip)
        _write(Path(args.out or f"outputs/infer/{clip.name}"), res, meta)
        report = meta
    elif args.command == "factorial":
        report = {"options": asdict(opts), "arms": factorial(renderer, clip, opts, fn)}
    else:
        report = {"options": asdict(opts), **sweep(renderer, clip, opts, fn)}
    print(json.dumps(report, indent=2, default=float))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())

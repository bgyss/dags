"""Train the DAGS encoders and injection scales against a frozen backbone (phases 4-5).

    python -m dags.train configs/train_noise.yaml [--set steps=3 batch=1 ...]

Only the geometry/appearance encoders and the 2×25 scales train; the transformer is frozen (bf16, with
gradient checkpointing). The text encoder never loads: the prompt comes from `cache/prompt_embeds.pt`, and
targets/sources come from the latent cache (`dags.data.latents`). An EMA of the trainable weights is kept and
used for evaluation. Checkpoints are written to `<out>/last.pt` and resumed automatically.

`backbone: mock` swaps in the tiny CPU stand-in for plumbing checks; with `overfit_frames: N` each of the
first N frames gets a fixed noise sample and σ, so the target is a deterministic function of the conditions
and the loss can fall far (the phase 4 local go/no-go).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from dags.backbone import flux2
from dags.backbone import prompt as prompt_cache
from dags.backbone.mock import MockFlux2Transformer
from dags.data.dataset import FrameDataset
from dags.encoders import AppearanceEncoder, GeometryEncoder
from dags.flow import Steered, euler_sample, flow_loss, make_source, sample_sigma

MOCK_TEXT_DIM = 24


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for kv in overrides or []:
        k, _, v = kv.partition("=")
        cfg[k] = yaml.safe_load(v)
    return cfg


# --- model -----------------------------------------------------------------------------------------------
def build_model(cfg: dict, device: str) -> Steered:
    dropout = 0.0 if cfg.get("overfit_frames") else 0.1
    if cfg["backbone"] == "mock":
        d = int(cfg.get("mock_dim", 192))
        transformer = MockFlux2Transformer(dim=d, heads=4, in_channels=128, joint_attention_dim=MOCK_TEXT_DIM)
        p = prompt_cache.mock_prompt(dim=MOCK_TEXT_DIM)
    elif cfg["backbone"] == "flux2":
        d = flux2.facts()["transformer"]["d_model"]
        dtype = torch.bfloat16 if cfg.get("bf16", True) else torch.float32
        transformer = flux2.load_transformer(dtype=dtype, device=device)
        p = prompt_cache.load(cfg["prompt_cache"])
        if cfg.get("prompt_tokens"):  # local speed knob: keep a prefix of the right-padded 512 tokens
            n = int(cfg["prompt_tokens"])
            p = {**p, "prompt_embeds": p["prompt_embeds"][:, :n], "text_ids": p["text_ids"][:n]}
    else:
        raise ValueError(f"unknown backbone {cfg['backbone']!r}")
    if cfg.get("grad_checkpointing"):
        transformer.enable_gradient_checkpointing()
    kw = {"buffer_dropout": dropout, "feature_dropout": dropout}
    model = Steered(
        transformer, GeometryEncoder(d, **kw), AppearanceEncoder(d, **kw), p["prompt_embeds"], p["text_ids"]
    )
    return model.to(device)


def trainable_state(model: Steered) -> dict[str, torch.Tensor]:
    return {
        **{f"enc_g.{k}": v for k, v in model.enc_g.state_dict().items()},
        **{f"enc_a.{k}": v for k, v in model.enc_a.state_dict().items()},
        "s_g": model.injector.s_g.detach(),
        "s_a": model.injector.s_a.detach(),
    }


def load_trainable_state(model: Steered, state: dict[str, torch.Tensor]) -> None:
    model.enc_g.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("enc_g.")})
    model.enc_a.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("enc_a.")})
    with torch.no_grad():
        model.injector.s_g.copy_(state["s_g"])
        model.injector.s_a.copy_(state["s_a"])


class EMA:
    """Exponential moving average of the trainable floating-point state (fp32 shadow copy)."""

    def __init__(self, model: Steered, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().float().clone() for k, v in trainable_state(model).items()}

    @torch.no_grad()
    def update(self, model: Steered) -> None:
        for k, v in trainable_state(model).items():
            if v.dtype.is_floating_point:
                self.shadow[k].lerp_(v.float(), 1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    @contextlib.contextmanager
    def applied(self, model: Steered):
        backup = {k: v.detach().clone() for k, v in trainable_state(model).items()}
        load_trainable_state(model, self.shadow)
        try:
            yield
        finally:
            load_trainable_state(model, backup)


def make_optimizer(model: Steered, cfg: dict) -> torch.optim.Optimizer:
    groups = model.trainable()
    return torch.optim.AdamW(
        [
            {
                "params": groups["encoders"],
                "lr": cfg["lr_encoders"],
                "weight_decay": cfg.get("weight_decay", 0.0),
            },
            {"params": groups["scales"], "lr": cfg["lr_scales"], "weight_decay": 0.0},
        ]
    )


def autocast(device: str, enabled: bool):
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device, dtype=torch.bfloat16)


# --- one step ------------------------------------------------------------------------------------------
def train_step(model, opt, b, x0, sigma, cfg, device) -> float:
    model.train()
    model.transformer.eval()  # frozen: no dropout/BN updates in the backbone
    with autocast(device, cfg.get("bf16", False)):
        c_g, c_a = model.conditions(b)
        with model.injector.conditioning(c_g, c_a):
            loss = flow_loss(model, b["z_gt"], x0, sigma)
            opt.zero_grad(set_to_none=True)
            loss.backward()  # inside the context: checkpointed blocks re-run their hooks
    if cfg.get("grad_clip"):
        params = [p for g in opt.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
    opt.step()
    return loss.item()


LATENT_FACTOR = 16  # pixels per latent cell (FLUX.2 VAE /8 plus 2x2 patchify)


def random_crop(b: dict, crop: int, rng: np.random.Generator) -> dict:
    """Per-sample aligned random crop: `crop`×`crop` pixels and the matching latent window (keys `z_*`).
    Offsets are multiples of LATENT_FACTOR so pixel buffers and latents stay registered."""
    if crop % LATENT_FACTOR:
        raise ValueError(f"crop {crop} must be a multiple of {LATENT_FACTOR}")
    lc = crop // LATENT_FACTOR
    h, w = b["z_gt"].shape[-2:]
    if lc > h or lc > w:
        raise ValueError(f"crop {crop} is larger than the {h * LATENT_FACTOR}x{w * LATENT_FACTOR} frames")
    n = b["z_gt"].shape[0]
    ys, xs = rng.integers(0, h - lc + 1, size=n), rng.integers(0, w - lc + 1, size=n)
    out = {}
    for k, v in b.items():
        f = 1 if k.startswith("z_") else LATENT_FACTOR
        out[k] = torch.stack(
            [v[i, ..., ys[i] * f : (ys[i] + lc) * f, xs[i] * f : (xs[i] + lc) * f] for i in range(n)]
        )
    return out


def source_for(cfg: dict, b: dict, gen: torch.Generator) -> torch.Tensor:
    kind = cfg["source"]
    z_src = {"relit": b.get("z_relit"), "albedo": b.get("z_albedo")}.get(kind)
    return make_source(b["z_gt"], kind, z_src, cfg.get("source_jitter", 0.0), gen)


# --- evaluation -----------------------------------------------------------------------------------------
def _psnr01(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float(((a - b) ** 2).mean())
    return 10 * math.log10(1 / max(mse, 1e-12))


@torch.no_grad()
def evaluate(model: Steered, ds: FrameDataset, cfg: dict, device: str, vae=None) -> dict:
    """Held-out sampling with Euler at each of `eval_steps`. With a VAE, PSNR of the decoded output and of
    the raw 1-spp input against GT (tonemapped, [0, 1]); without one (mock), latent MSE only."""
    model.eval()
    res: dict = {}
    gen = torch.Generator().manual_seed(1234)
    for steps in cfg.get("eval_steps", [4]):
        psnr, psnr_1spp, lat_mse = [], [], []
        for i in range(len(ds)):
            b = {k: v.to(device) for k, v in ds.batch([i]).items()}
            x0 = source_for(cfg, b, gen)
            h, w = x0.shape[-2:]
            sigmas = (
                flux2.shifted_sigmas(steps, h * w)
                if cfg["source"] == "noise"
                else torch.linspace(1, 0, steps + 1)
            )
            with autocast(device, cfg.get("bf16", False)):
                c_g, c_a = model.conditions(b)
                z = euler_sample(model, x0, sigmas.to(device), c_g, c_a).float()
            lat_mse.append(float(((z - b["z_gt"]) ** 2).mean()))
            if vae is not None:
                img = flux2.decode_latents(vae, z).clamp(-1, 1)
                psnr.append(_psnr01((img + 1) / 2, (b["gt"] + 1) / 2))
                psnr_1spp.append(_psnr01((b["rgb_1spp"] + 1) / 2, (b["gt"] + 1) / 2))
        rec = {"latent_mse": float(np.mean(lat_mse))}
        if psnr:
            rec |= {"psnr": float(np.mean(psnr)), "psnr_1spp": float(np.mean(psnr_1spp))}
        res[f"euler_{steps}"] = rec
    return res


# --- main loop ---------------------------------------------------------------------------------------
def train(cfg: dict) -> dict:
    device = cfg.get("device") or default_device()
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))

    ds = FrameDataset(cfg["train_bundles"], cfg["latents"], cfg["relit_cache"])
    n_frames = len(ds)
    fixed = None
    if cfg.get("overfit_frames"):
        n_frames = min(n_frames, int(cfg["overfit_frames"]))
        fg = torch.Generator().manual_seed(cfg["seed"] + 1)
        b = ds.batch(range(n_frames))
        fixed = {
            "x0": make_source(b["z_gt"], "noise", generator=fg) if cfg["source"] == "noise" else None,
            "sigma": torch.linspace(0.2, 0.8, n_frames),
        }

    model = build_model(cfg, device)
    opt = make_optimizer(model, cfg)
    ema = EMA(model, cfg["ema"])
    step0, log = 0, []
    ckpt_path = out / "last.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        load_trainable_state(model, ck["model"])
        opt.load_state_dict(ck["opt"])
        ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}  # saved on-device, loaded to CPU
        step0, log = ck["step"], ck.get("log", [])
        print(f"resumed from {ckpt_path} at step {step0}", flush=True)

    vae = None
    eval_ds = None
    if cfg.get("eval_every") and cfg.get("eval_bundles"):
        eval_ds = FrameDataset(cfg["eval_bundles"], cfg["latents"], cfg["relit_cache"])
        if cfg["backbone"] == "flux2":
            from dags.data.latents import load_vae

            vae = load_vae(device)

    def save(step: int) -> None:
        torch.save(
            {
                "step": step,
                "model": trainable_state(model),
                "opt": opt.state_dict(),
                "ema": ema.shadow,
                "log": log,
                "cfg": cfg,
            },
            ckpt_path,
        )

    t0 = time.time()
    losses = []
    for step in range(step0 + 1, cfg["steps"] + 1):
        idx = rng.choice(n_frames, size=cfg["batch"], replace=n_frames < cfg["batch"])
        b = ds.batch(idx)
        if cfg.get("crop") and fixed is None:
            b = random_crop(b, int(cfg["crop"]), rng)
        b = {k: v.to(device) for k, v in b.items()}
        for k in cfg.get("drop_buffers", []):  # albedo ablation: train without the buffer
            b[k] = torch.zeros_like(b[k])
        if fixed is not None:
            x0 = (fixed["x0"][idx] if fixed["x0"] is not None else source_for(cfg, b, gen)).to(device)
            sigma = fixed["sigma"][idx].to(device)
        else:
            x0 = source_for(cfg, b, gen).to(device)
            sigma = sample_sigma(
                cfg["batch"],
                cfg.get("sigma", "logit_normal"),
                shift_mu=cfg.get("sigma_shift_mu"),
                generator=gen,
                device=device,
            )
        loss = train_step(model, opt, b, x0, sigma, cfg, device)
        ema.update(model)
        losses.append(loss)
        if step % cfg["log_every"] == 0 or step == step0 + 1:
            rec = {
                "step": step,
                "loss": float(np.mean(losses)),
                "s_g_mean": model.injector.s_g.mean().item(),
                "s_a_mean": model.injector.s_a.mean().item(),
                "s_per_step": round((time.time() - t0) / (step - step0), 3),
            }
            if device == "mps":
                rec["mps_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
            elif device.startswith("cuda"):
                rec["cuda_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            losses = []
            log.append(rec)
            print(json.dumps(rec), flush=True)
        if eval_ds is not None and step % cfg["eval_every"] == 0:
            with ema.applied(model):
                ev = {"step": step, "eval": evaluate(model, eval_ds, cfg, device, vae)}
            log.append(ev)
            print(json.dumps(ev), flush=True)
        if step % cfg["save_every"] == 0:
            save(step)
    save(cfg["steps"])
    (out / "log.json").write_text(json.dumps(log, indent=2))
    return {"log": log, "model": model, "ema": ema}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, key=value (YAML values)")
    args = ap.parse_args(argv)
    train(load_config(args.config, args.set))
    return 0


if __name__ == "__main__":
    sys.exit(main())

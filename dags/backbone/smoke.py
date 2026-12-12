"""Phase 1 smoke test: vanilla text-to-image with FLUX.2-klein-base-4B, plus a VAE round trip.

    python -m dags.backbone.smoke --out outputs/phase1

Writes t2i.png, roundtrip.png and smoke.json (timings, memory, VAE round-trip PSNR).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from dags.backbone import flux2

PROMPT = "a photorealistic path-traced render of a cozy interior scene with a wooden table, soft daylight"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/phase1"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from diffusers import Flux2KleinPipeline

    device = pick_device()
    dtype = torch.bfloat16
    t0 = time.perf_counter()
    pipe = Flux2KleinPipeline.from_pretrained(flux2.REPO, torch_dtype=dtype).to(device)
    load_s = time.perf_counter() - t0

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    t0 = time.perf_counter()
    image = pipe(
        prompt=PROMPT,
        height=args.size,
        width=args.size,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=gen,
    ).images[0]
    if device == "mps":
        torch.mps.synchronize()
    gen_s = time.perf_counter() - t0
    image.save(args.out / "t2i.png")

    # VAE round trip through the pipeline latent space (fp32, as force_upcast requires).
    vae = pipe.vae.to(torch.float32)
    x = torch.from_numpy(np.asarray(image, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        z = flux2.encode_image(vae, x)
        y = flux2.decode_latents(vae, z).clamp(-1, 1)
    rt = ((y[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    from PIL import Image

    Image.fromarray(rt).save(args.out / "roundtrip.png")
    a = np.asarray(image, dtype=np.float32) / 255.0
    b = rt.astype(np.float32) / 255.0

    report = {
        "device": device,
        "machine": platform.machine(),
        "torch": torch.__version__,
        "dtype": str(dtype),
        "size": args.size,
        "steps": args.steps,
        "guidance_scale": args.guidance,
        "cfg_active": bool(pipe.do_classifier_free_guidance),
        "seed": args.seed,
        "prompt": PROMPT,
        "load_seconds": round(load_s, 1),
        "generate_seconds": round(gen_s, 1),
        "seconds_per_step": round(gen_s / args.steps, 2),
        "latent_shape": list(z.shape),
        "latent_mean": round(float(z.mean()), 4),
        "latent_std": round(float(z.std()), 4),
        "vae_roundtrip_psnr_db": round(psnr(a, b), 2),
        "image_mean": round(float(a.mean()), 4),
        "image_std": round(float(a.std()), 4),
    }
    if device == "mps":
        report["mps_driver_allocated_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    (args.out / "smoke.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

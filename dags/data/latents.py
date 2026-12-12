"""Precompute FLUX.2 VAE latents for training (targets and sources).

    python -m dags.data.latents B1 B2 ... [--relit-cache relit_cache] [--out latents]

Writes `<out>/<bundle>/NNNNNN.pt` with z_gt = encode_image(tonemap(GT)), z_relit = encode_image(tonemap(R))
and z_albedo = encode_image(sRGB albedo), in the pipeline's normalized patchified latent space. The VAE runs
in fp32 (force_upcast).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dags.backbone import flux2
from dags.data.bundle import Bundle
from dags.data.dataset import frame_buffers, latent_path


def load_vae(device: str):
    from diffusers import AutoencoderKLFlux2

    return (
        AutoencoderKLFlux2.from_pretrained(flux2.REPO, subfolder="vae", torch_dtype=torch.float32)
        .to(device)
        .eval()
    )


@torch.no_grad()
def encode_bundle(
    vae, path, relit_dir, out_dir, device: str, exposure: float = 1.0, force: bool = False
) -> int:
    b = Bundle.open(path)
    n = 0
    for i in range(len(b)):
        dst = latent_path(out_dir, b, i)
        if dst.exists() and not force:
            continue
        buf = frame_buffers(b, i, relit_dir, exposure)
        if "gt" not in buf:
            raise SystemExit(f"{path}: latents need reference (GT) frames")
        if buf.get("relit_missing"):
            raise SystemExit(f"{path} frame {i}: no R in {relit_dir}; run `mise run cache-relit` first")
        imgs = torch.stack([buf["gt"], buf["relit"], buf["albedo"]]).to(device)
        z = flux2.encode_image(vae, imgs).cpu()
        dst.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"z_gt": z[0].clone(), "z_relit": z[1].clone(), "z_albedo": z[2].clone()}, dst)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundles", nargs="+")
    ap.add_argument("--relit-cache", default="relit_cache")
    ap.add_argument("--out", default="latents")
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    vae = load_vae(args.device)
    for p in args.bundles:
        n = encode_bundle(vae, p, args.relit_cache, args.out, args.device, args.exposure, args.force)
        print(f"{Path(p).name}: {n} frames encoded -> {Path(args.out) / Path(p).name}")


if __name__ == "__main__":
    main()

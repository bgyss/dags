"""Bundle acceptance checks (phase 2 go/no-go).

    python -m dags.data.checks data/bundles/proc_slow [--vae] [--json out.json]

* **warp check**: PSNR of `W(GT_{t-1})` vs `GT_t` on valid pixels (tonemapped to [0, 1]), the same for
  albedo (noise-free and view-independent, so it isolates the motion convention from render noise and
  view-dependent shading), and the end-point error between the motion layer and the motion implied by
  depth + cameras (exact for static geometry, so it proves motion, depth and intrinsics conventions).
* **VAE check** (`--vae`): FLUX.2 VAE round-trip PSNR on tonemapped GT. Needs the backbone extra and
  the downloaded weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from dags.data.bundle import Bundle
from dags.data.transforms import hwc_to_chw, tonemap01
from dags.warp import backward_warp, camera_flow, masked_psnr, validity, warp_depth

WARP_PSNR_MIN = 35.0
VAE_PSNR_MIN = 30.0


def _load(bundle: Bundle, i: int) -> dict[str, torch.Tensor]:
    f = bundle.frame(i)
    out = {k: hwc_to_chw(v) for k, v in f.items()}
    if bundle.has_reference:
        out["gt"] = hwc_to_chw(bundle.reference(i)["rgb"])
    return out


def warp_check(bundle: Bundle, exposure: float = 1.0) -> dict:
    pairs = []
    prev = _load(bundle, 0)
    for t in range(1, len(bundle)):
        cur = _load(bundle, t)
        motion = cur["motion"][None]
        dprev_w, inside = warp_depth(prev["depth"][None], motion)
        nprev_w, _ = backward_warp(prev["normal"][None], motion, mode="nearest")
        cam_t, cam_p = bundle.cameras[t], bundle.cameras[t - 1]
        flow, z_prev = camera_flow(cur["depth"][0], cam_t, cam_p)
        r_pc = cam_t.world_to_camera[:3, :3] @ cam_p.world_to_camera[:3, :3].T
        valid = validity(
            cur["depth"],
            cur["normal"],
            dprev_w[0],
            nprev_w[0],
            inside[0],
            expected_prev_depth=z_prev[None],
            prev_to_cur_rotation=torch.as_tensor(r_pc, dtype=torch.float32),
        )
        hit = torch.isfinite(cur["depth"][0])
        epe = (cur["motion"] - flow).norm(dim=0)[hit]
        rec = {
            "t": t,
            "valid_fraction": float(valid.float().mean()),
            "mean_motion_px": float(cur["motion"].norm(dim=0)[hit].mean()),
            "motion_vs_camera_epe_px": float(epe.mean()),
            "motion_vs_camera_epe_p99_px": float(epe.quantile(0.99)),
        }
        alb_w, _ = backward_warp(prev["albedo"][None], motion)
        rec["albedo_psnr"] = masked_psnr(alb_w[0].clamp(0, 1), cur["albedo"].clamp(0, 1), valid)
        if "gt" in cur:
            gt_w, _ = backward_warp(prev["gt"][None], motion)
            rec["gt_psnr"] = masked_psnr(tonemap01(gt_w[0], exposure), tonemap01(cur["gt"], exposure), valid)
        pairs.append(rec)
        prev = cur
    summary = {k: float(np.mean([p[k] for p in pairs])) for k in pairs[0] if k != "t"}
    summary["gt_psnr_min"] = float(min(p["gt_psnr"] for p in pairs)) if "gt_psnr" in pairs[0] else None
    summary["pass"] = bool(summary.get("gt_psnr", 0) > WARP_PSNR_MIN)
    return {"pairs": pairs, "summary": summary}


def noise_floor(a: Bundle, b: Bundle, exposure: float = 1.0) -> dict:
    """PSNR between the references of two renders of the same frames with different GT seeds.

    Two independent renders of one frame differ only by residual sampling noise, which is exactly
    what separates `W(GT_{t-1})` from `GT_t` once the warp is right. So this is the ceiling the warp
    check can reach for a scene at a given spp."""
    n = min(len(a), len(b))
    full = torch.ones(1, *a.size, dtype=torch.bool)
    vals = [
        masked_psnr(
            tonemap01(hwc_to_chw(a.reference(i)["rgb"]), exposure),
            tonemap01(hwc_to_chw(b.reference(i)["rgb"]), exposure),
            full,
        )
        for i in range(n)
    ]
    return {"frames": n, "mean_psnr": float(np.mean(vals)), "psnr": vals}


def vae_check(bundle: Bundle, frames: list[int], exposure: float = 1.0, device: str | None = None) -> dict:
    from diffusers import AutoencoderKLFlux2

    from dags.backbone.flux2 import REPO, decode_latents, encode_image

    device = device or (
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    )
    vae = (
        AutoencoderKLFlux2.from_pretrained(REPO, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
    )
    out = []
    with torch.no_grad():
        for i in frames:
            x = tonemap01(hwc_to_chw(bundle.reference(i)["rgb"]), exposure)[None].to(device)
            z = encode_image(vae, x * 2 - 1)
            y = (decode_latents(vae, z).clamp(-1, 1) + 1) / 2
            out.append(
                {"t": i, "psnr": masked_psnr(y.cpu(), x.cpu(), torch.ones(1, 1, *x.shape[-2:], dtype=bool))}
            )
    mean = float(np.mean([o["psnr"] for o in out]))
    return {"frames": out, "mean_psnr": mean, "pass": mean >= VAE_PSNR_MIN}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m dags.data.checks")
    p.add_argument("bundle", type=Path)
    p.add_argument("--exposure", type=float, default=1.0)
    p.add_argument("--vae", action="store_true", help="also run the FLUX.2 VAE round-trip check")
    p.add_argument("--vae-frames", type=int, default=4)
    p.add_argument("--noise-floor", type=Path, help="same frames rendered with another --gt-seed")
    p.add_argument("--json", type=Path, help="write the full report here")
    a = p.parse_args(argv)
    b = Bundle.open(a.bundle)
    report = {"bundle": str(a.bundle), "frames": len(b), "warp": warp_check(b, a.exposure)}
    s = report["warp"]["summary"]
    print(
        f"{a.bundle}: {len(b)} frames | motion {s['mean_motion_px']:.2f}px | EPE vs camera "
        f"{s['motion_vs_camera_epe_px']:.4f}px | valid {s['valid_fraction']:.3f} | albedo warp "
        f"{s['albedo_psnr']:.2f}dB | GT warp {s.get('gt_psnr', float('nan')):.2f}dB "
        f"(min {s['gt_psnr_min']:.2f}) -> {'PASS' if s['pass'] else 'FAIL'} (> {WARP_PSNR_MIN} dB)"
    )
    ok = s["pass"]
    if a.vae:
        idx = np.linspace(0, len(b) - 1, min(a.vae_frames, len(b))).round().astype(int).tolist()
        report["vae"] = vae_check(b, idx, a.exposure)
        v = report["vae"]
        print(
            f"VAE round trip on tonemapped GT: {v['mean_psnr']:.2f} dB -> {'PASS' if v['pass'] else 'FAIL'}"
        )
        ok = ok and v["pass"]
    if a.noise_floor:
        report["noise_floor"] = nf = noise_floor(b, Bundle.open(a.noise_floor), a.exposure)
        print(f"GT noise ceiling (two GT seeds, {nf['frames']} frames): {nf['mean_psnr']:.2f} dB")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(report, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

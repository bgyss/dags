"""RGB↔X X→RGB baseline (Zeng et al. 2024; paper Table 2), fed the same G-buffers, with irradiance from R.

The pipeline is the authors' `StableDiffusionAOVDropoutPipeline` (a local module in their repo,
https://github.com/zheng95z/rgbx, `x2rgb/pipeline_x2rgb.py`) with weights `zheng95z/x-to-rgb`. It is not
vendored here: clone the repo and point `DAGS_RGBX_REPO` at it (CUDA recommended; fp16).

Input conventions follow the authors' Gradio demo (`x2rgb/gradio_demo_x2rgb.py`, `load_image.py`):
  albedo     linear, clamped to [0, 1]                      (CHW, 3)
  normal     signed unit vectors                            (CHW, 3)
  roughness  [0, 1], replicated to 3 channels
  metallic   [0, 1], 3 channels (0 here: our bundles do not carry metalness)
  irradiance linear, exposure-normalized so the log-average luminance is 0.18, then clamped to [0, 1]
and the call uses DDIM (zero-SNR rescale, trailing spacing), 50 steps, guidance 7.5, image guidance 1.5,
guidance rescale 0.7, `output_type="np"`. The output is gamma 1/2.2 encoded; we decode with x^2.2 to linear.
[choice] Irradiance = R / (albedo + ε) (the demodulated relit prior). [verify] The demo applies no axis flip
to normals and does not document a camera convention; we convert our OpenCV camera normals (x right, y down,
z forward) to the OpenGL camera convention (x right, y up, z toward the viewer), the usual one for
image-space normal maps. Absolute scale is arbitrary, so Table 2 applies the exposure gain as for all methods.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from dags.data.transforms import luminance
from dags.stabilizer.recurrent import ALBEDO_EPS

MODEL_ID = "zheng95z/x-to-rgb"
CALL_DEFAULTS = {
    "num_inference_steps": 50,
    "guidance_scale": 7.5,
    "image_guidance_scale": 1.5,
    "guidance_rescale": 0.7,
    "required_aovs": ["albedo", "normal", "roughness", "metallic", "irradiance"],
}
OPENCV_TO_OPENGL = torch.tensor([1.0, -1.0, -1.0]).view(3, 1, 1)


def normalize_irradiance(irr: torch.Tensor, key: float = 0.18) -> torch.Tensor:
    """The demo's EXR irradiance exposure: scale so the log-average luminance is `key`, clamp to [0, 1]."""
    lum = luminance(irr).clamp_min(1e-6)
    log_avg = torch.exp(torch.log(lum).mean())
    return (irr * (key / log_avg)).clamp(0, 1)


def prepare_inputs(
    albedo: torch.Tensor,
    normal_cv: torch.Tensor,
    roughness: torch.Tensor,
    relit: torch.Tensor,
    metallic: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """CHW scene-linear buffers from a bundle (+ R) → the pipeline's AOV tensors (CHW)."""
    n = normal_cv * OPENCV_TO_OPENGL.to(normal_cv)
    n = torch.nn.functional.normalize(n, dim=0, eps=1e-6)
    rough = roughness.clamp(0, 1).expand(3, -1, -1).contiguous()
    metal = (metallic if metallic is not None else torch.zeros_like(roughness)).clamp(0, 1).expand(3, -1, -1)
    irr = relit.clamp_min(0) / (albedo.clamp(0, 1) + ALBEDO_EPS)
    return {
        "albedo": albedo.clamp(0, 1),
        "normal": n,
        "roughness": rough,
        "metallic": metal.contiguous(),
        "irradiance": normalize_irradiance(irr),
    }


def output_to_linear(img_np) -> torch.Tensor:
    """The pipeline's `output_type="np"` image (HWC, gamma 1/2.2) → CHW linear."""
    t = torch.as_tensor(img_np, dtype=torch.float32)
    return t.clamp(0, 1).pow(2.2).permute(2, 0, 1).contiguous()


def load_pipeline(device: str = "cuda", repo: str | None = None):
    repo = repo or os.environ.get("DAGS_RGBX_REPO")
    if not repo or not (Path(repo) / "x2rgb" / "pipeline_x2rgb.py").exists():
        raise RuntimeError(
            "RGB↔X baseline needs the authors' code: git clone https://github.com/zheng95z/rgbx and set "
            "DAGS_RGBX_REPO to the clone (it provides x2rgb/pipeline_x2rgb.py)."
        )
    sys.path.insert(0, str(Path(repo) / "x2rgb"))
    from diffusers import DDIMScheduler
    from pipeline_x2rgb import StableDiffusionAOVDropoutPipeline  # type: ignore[import-not-found]

    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionAOVDropoutPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
    pipe.scheduler = DDIMScheduler.from_config(
        pipe.scheduler.config, rescale_betas_zero_snr=True, timestep_spacing="trailing"
    )
    return pipe


@torch.no_grad()
def render_frame(
    pipe, aovs: dict[str, torch.Tensor], prompt: str = "", seed: int = 0, **overrides
) -> torch.Tensor:
    _, h, w = aovs["albedo"].shape
    gen = torch.Generator(device=pipe.device).manual_seed(seed)
    out = pipe(
        prompt=prompt,
        height=h,
        width=w,
        generator=gen,
        output_type="np",
        **{k: v.to(pipe.device, pipe.dtype) for k, v in aovs.items()},
        **(CALL_DEFAULTS | overrides),
    )
    return output_to_linear(out.images[0])


def render_bundle(
    bundle_path, out_dir, relit_dir="relit_cache", device: str = "cuda", prompt: str = ""
) -> int:
    """X→RGB for every frame of a bundle (frames independent), written as `<out>/NNNNNN.exr` (layer rgb)."""
    from dags.data.bundle import Bundle
    from dags.data.dataset import relit_path
    from dags.data.exr_io import read_layers, write_layers
    from dags.data.transforms import hwc_to_chw

    b = Bundle.open(bundle_path)
    pipe = load_pipeline(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(len(b)):
        f = {k: hwc_to_chw(v) for k, v in b.frame(i).items()}
        relit = hwc_to_chw(read_layers(relit_path(relit_dir, b, i))["relit"])
        aovs = prepare_inputs(f["albedo"], f["normal"], f["roughness"], relit)
        img = render_frame(pipe, aovs, prompt, seed=i)
        write_layers(out / f"{i:06d}.exr", {"rgb": img.permute(1, 2, 0).numpy()})
    return len(b)

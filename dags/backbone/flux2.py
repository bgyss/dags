"""FLUX.2-klein-base-4B adapter: facts from ``configs/backbone.yaml`` and latent-space helpers that
mirror ``Flux2KleinPipeline`` exactly (so training targets live in the same space the model was trained in).
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

import torch
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "backbone.yaml"
REPO = "black-forest-labs/FLUX.2-klein-base-4B"


@cache
def facts() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def transformer_kwargs() -> dict:
    t = facts()["transformer"]
    keys = [
        "patch_size",
        "in_channels",
        "num_layers",
        "num_single_layers",
        "attention_head_dim",
        "num_attention_heads",
        "joint_attention_dim",
        "timestep_guidance_channels",
        "mlp_ratio",
        "rope_theta",
        "eps",
        "guidance_embeds",
    ]
    return {k: t[k] for k in keys} | {"axes_dims_rope": tuple(t["axes_dims_rope"])}


def build_transformer(device: str | torch.device = "meta"):
    """Instantiate the transformer architecture (random or meta weights) without downloading anything."""
    from diffusers import Flux2Transformer2DModel

    with torch.device(device):
        return Flux2Transformer2DModel(**transformer_kwargs())


def load_transformer(dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cpu"):
    from diffusers import Flux2Transformer2DModel

    return Flux2Transformer2DModel.from_pretrained(REPO, subfolder="transformer", torch_dtype=dtype).to(
        device
    )


# -- tokens ---------------------------------------------------------------------------------------------
def token_grid(height: int, width: int) -> tuple[int, int]:
    s = facts()["tokens"]["stride"]
    if height % s or width % s:
        raise ValueError(f"{height}x{width} is not divisible by the token stride {s}")
    return height // s, width // s


def latent_ids(h: int, w: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """(h*w, 4) position ids (t=0, y, x, l=0), as Flux2KleinPipeline._prepare_latent_ids."""
    return torch.cartesian_prod(torch.arange(1), torch.arange(h), torch.arange(w), torch.arange(1)).to(device)


# -- latent space ----------------------------------------------------------------------------------------
def patchify(z: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z.shape
    return z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)


def unpatchify(z: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z.shape
    return z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


def pack(z: torch.Tensor) -> torch.Tensor:
    """(B, C, h, w) -> (B, h*w, C)."""
    return z.flatten(2).transpose(1, 2)


def unpack(tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], h, w)


def _bn_stats(vae, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(like.device, like.dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(
        like.device, like.dtype
    )
    return mean, std


def encode_image(vae, image: torch.Tensor) -> torch.Tensor:
    """Image in [-1, 1], (B, 3, H, W) -> normalized patchified latents (B, 128, H/16, W/16).

    Same as ``Flux2KleinPipeline._encode_vae_image`` (posterior mode, 2x2 patchify, BN normalization).
    """
    z = patchify(vae.encode(image).latent_dist.mode())
    mean, std = _bn_stats(vae, z)
    return (z - mean) / std


def decode_latents(vae, z: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`encode_image`: normalized patchified latents -> image in about [-1, 1]."""
    mean, std = _bn_stats(vae, z)
    return vae.decode(unpatchify(z * std + mean), return_dict=False)[0]


# -- schedule --------------------------------------------------------------------------------------------
def shifted_sigmas(num_steps: int, image_seq_len: int) -> torch.Tensor:
    """The pipeline's default sigma schedule (exponential dynamic shift), ending with 0."""
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_steps)
    s = torch.linspace(1.0, 1.0 / num_steps, num_steps, dtype=torch.float64)
    s = math.exp(mu) / (math.exp(mu) + (1.0 / s - 1.0))
    return torch.cat([s, torch.zeros(1, dtype=torch.float64)]).float()

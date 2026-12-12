"""Shared fixtures: small backbones that expose the FLUX.2 block interface, plus matching inputs."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from torch import nn

from dags.backbone.mock import MockFlux2Transformer
from dags.encoders import AppearanceEncoder, GeometryEncoder

IMG = 64  # pixel size of the test buffers
STRIDE = 16  # token stride (2 x VAE factor for FLUX.2; confirmed in phase 1)
GRID = IMG // STRIDE
N_IMG = GRID * GRID
N_TXT = 7
BATCH = 2


@dataclass
class Rig:
    name: str
    transformer: nn.Module
    n_layers: int
    dim: int
    in_channels: int
    joint_dim: int

    def inputs(self, seed: int = 0) -> dict:
        g = torch.Generator().manual_seed(seed)
        kw = {
            "hidden_states": torch.randn(BATCH, N_IMG, self.in_channels, generator=g),
            "encoder_hidden_states": torch.randn(BATCH, N_TXT, self.joint_dim, generator=g),
            "timestep": torch.full((BATCH,), 0.5),
        }
        if self.name == "flux2":
            ys, xs = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
            img_ids = torch.stack([torch.zeros_like(ys), ys, xs, torch.zeros_like(ys)], -1).reshape(-1, 4)
            txt_ids = torch.zeros(N_TXT, 4, dtype=torch.long)
            txt_ids[:, 3] = torch.arange(N_TXT)
            kw.update(img_ids=img_ids, txt_ids=txt_ids)
        return kw

    def run(self, **kw) -> torch.Tensor:
        return self.transformer(**kw, return_dict=False)[0]

    def enable_checkpointing(self) -> None:
        self.transformer.enable_gradient_checkpointing()


def _mock_rig() -> Rig:
    torch.manual_seed(0)
    return Rig(
        "mock",
        MockFlux2Transformer(5, 20, dim=64, heads=4, in_channels=16, joint_attention_dim=24),
        25,
        64,
        16,
        24,
    )


def _flux2_rig() -> Rig:
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    t = diffusers.Flux2Transformer2DModel(
        patch_size=1,
        in_channels=16,
        num_layers=2,
        num_single_layers=3,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=24,
        timestep_guidance_channels=32,
        axes_dims_rope=(4, 4, 4, 4),
        guidance_embeds=False,
    )
    return Rig("flux2", t, 5, 32, 16, 24)


@pytest.fixture(params=["mock", pytest.param("flux2", marks=pytest.mark.backbone)])
def rig(request) -> Rig:
    return _mock_rig() if request.param == "mock" else _flux2_rig()


def make_encoders(dim: int, seed: int = 0) -> tuple[GeometryEncoder, AppearanceEncoder, dict]:
    torch.manual_seed(seed)
    geo = GeometryEncoder(dim, token_stride=STRIDE, stem_widths=(8, 16), trunk_widths=(16, 32))
    app = AppearanceEncoder(dim, token_stride=STRIDE, stem_widths=(8, 16), trunk_widths=(16, 32))
    g = torch.Generator().manual_seed(seed + 1)
    bufs = {
        "depth": torch.randn(BATCH, 1, IMG, IMG, generator=g),
        "normal": torch.randn(BATCH, 3, IMG, IMG, generator=g),
        "albedo": torch.randn(BATCH, 3, IMG, IMG, generator=g),
        "rgb_1spp": torch.randn(BATCH, 3, IMG, IMG, generator=g),
        "relit": torch.randn(BATCH, 3, IMG, IMG, generator=g),
    }
    return geo, app, bufs


def encode(geo, app, bufs) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        geo(depth=bufs["depth"], normal=bufs["normal"]),
        app(albedo=bufs["albedo"], rgb_1spp=bufs["rgb_1spp"], relit=bufs["relit"]),
    )


def randomize_projection(*encoders) -> None:
    """Break the zero init so conditioning is non-zero."""
    g = torch.Generator().manual_seed(123)
    for e in encoders:
        with torch.no_grad():
            e.proj.weight.copy_(torch.randn(e.proj.weight.shape, generator=g) * 0.1)
            e.proj.bias.copy_(torch.randn(e.proj.bias.shape, generator=g) * 0.1)

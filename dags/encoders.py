"""Geometry and appearance encoders (paper §2.1, §2.2).

Each encoder maps per-pixel buffers to **token-aligned** conditioning of shape (B, n_img, d_model), laid
out exactly like diffusers' ``_pack_latents``: a row-major flatten of the (H/stride, W/stride) grid.
For FLUX.2 the token stride is 2 x the VAE downsample factor (confirm in phase 1, configs/backbone.yaml).

Structure: one stem per input buffer -> concatenate -> fused trunk of strided residual blocks down to the
token stride -> refinement -> zero-initialized 1x1 projection to d_model (so a fresh model leaves the
frozen backbone's output unchanged). The default widths (stems 32/64, trunk 96/280) were chosen in phase 4:
at d_model 3072 they give 4,795,008 (geometry) and 4,821,312 (appearance) parameters, the paper's 4.80 M and
4.82 M. The 1x1 projection 280 -> 3072 is about 18 % of each encoder.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import nn

TRUNK_WIDTHS = (96, 280)
PARAM_TARGETS = {"geometry": 4_800_000, "appearance": 4_820_000}  # paper §2.1-2.2, at d_model 3072


def to_tokens(grid: torch.Tensor) -> torch.Tensor:
    """(B, d, h, w) -> (B, h*w, d), row-major: the same layout as diffusers' Flux2 ``_pack_latents``."""
    return grid.flatten(2).transpose(1, 2)


def _gn(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(8, ch), ch)


class _ConvAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__(nn.Conv2d(cin, cout, 3, stride, 1), _gn(cout), nn.SiLU())


class _ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1),
            _gn(cout),
            nn.SiLU(),
            nn.Conv2d(cout, cout, 3, 1, 1),
            _gn(cout),
        )
        self.skip = nn.Identity() if (cin == cout and stride == 1) else nn.Conv2d(cin, cout, 1, stride)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class ConditionEncoder(nn.Module):
    """Multi-stem CNN encoder producing token-aligned conditioning."""

    def __init__(
        self,
        inputs: Mapping[str, int],
        d_model: int,
        token_stride: int = 16,
        stem_widths: Sequence[int] = (32, 64),
        trunk_widths: Sequence[int] = TRUNK_WIDTHS,
        buffer_dropout: float = 0.1,
        feature_dropout: float = 0.1,
    ):
        super().__init__()
        if token_stride < 4 or token_stride & (token_stride - 1):
            raise ValueError("token_stride must be a power of two >= 4")
        n_down_trunk = int(math.log2(token_stride)) - len(stem_widths)
        if n_down_trunk < 0:
            raise ValueError("stems downsample more than token_stride")

        self.input_names = tuple(inputs)
        self.token_stride = token_stride
        self.buffer_dropout = buffer_dropout

        self.stems = nn.ModuleDict()
        for name, cin in inputs.items():
            layers, c = [], cin
            for w in stem_widths:
                layers.append(_ConvAct(c, w, stride=2))
                c = w
            self.stems[name] = nn.Sequential(*layers)

        fused = stem_widths[-1] * len(inputs)
        widths = list(trunk_widths)
        trunk: list[nn.Module] = [nn.Conv2d(fused, widths[0], 1)]
        c = widths[0]
        for k in range(n_down_trunk):
            w = widths[min(k + 1, len(widths) - 1)]
            trunk.append(_ResBlock(c, w, stride=2))
            c = w
        trunk += [_ResBlock(c, c), nn.Dropout2d(feature_dropout)]
        self.trunk = nn.Sequential(*trunk)
        self.proj = nn.Conv2d(c, d_model, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, **buffers: torch.Tensor) -> torch.Tensor:
        missing = set(self.input_names) - set(buffers)
        if missing:
            raise KeyError(f"missing buffers: {sorted(missing)}")
        ref = buffers[self.input_names[0]]
        h, w = ref.shape[-2:]
        if h % self.token_stride or w % self.token_stride:
            raise ValueError(f"buffer size {h}x{w} is not divisible by token stride {self.token_stride}")

        feats = []
        for name in self.input_names:
            x = buffers[name]
            if self.training and self.buffer_dropout > 0:  # drop whole buffers per sample (paper §2.1)
                keep = torch.rand(x.shape[0], 1, 1, 1, device=x.device) >= self.buffer_dropout
                x = x * keep.to(x.dtype)
            feats.append(self.stems[name](x))
        y = self.proj(self.trunk(torch.cat(feats, dim=1)))  # (B, d, H/s, W/s)
        return to_tokens(y)


class GeometryEncoder(ConditionEncoder):
    """E_g(D, N): depth (1 ch) and camera-space normals (3 ch)."""

    def __init__(self, d_model: int, **kw):
        super().__init__({"depth": 1, "normal": 3}, d_model, **kw)


class AppearanceEncoder(ConditionEncoder):
    """E_a(A, I1, R): albedo, raw 1-spp RGB and the relit prior (3 ch each)."""

    def __init__(self, d_model: int, **kw):
        super().__init__({"albedo": 3, "rgb_1spp": 3, "relit": 3}, d_model, **kw)

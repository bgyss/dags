"""Tiny CPU stand-in for diffusers' ``Flux2Transformer2DModel``.

It reproduces the parts of the interface that DAGS depends on, so injection, freezing and training
plumbing can be tested without the 4 B model:

* ``transformer_blocks`` (double-stream) and ``single_transformer_blocks`` (single-stream) ModuleLists;
* block ``forward`` signatures and argument names, return conventions
  (double -> ``(encoder_hidden_states, hidden_states)``; single -> ``hidden_states``);
* the model loop: double blocks with separate streams, then ``cat([text, image])`` for single blocks,
  then the text prefix is dropped; under gradient checkpointing, blocks are called positionally;
* joint attention, so text tokens depend on image tokens (as in the real model).

Weights are random; numerics are not meant to match FLUX.2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


@dataclass
class MockOutput:
    sample: torch.Tensor


class _Mod(nn.Module):
    """Timestep modulation producing ``n_sets`` (shift, scale, gate) triples."""

    def __init__(self, dim: int, n_sets: int):
        super().__init__()
        self.n_sets = n_sets
        self.lin = nn.Linear(dim, dim * 3 * n_sets)
        # Small init keeps shift/scale/gate O(0.1), like a trained adaLN; large random modulation makes the
        # frozen mock badly conditioned (gradient norms ~1e5) and impossible to steer.
        nn.init.normal_(self.lin.weight, std=0.02)
        nn.init.zeros_(self.lin.bias)

    def forward(self, temb: torch.Tensor) -> torch.Tensor:
        return self.lin(nn.functional.silu(temb))[:, None, :]

    @staticmethod
    def split(mod: torch.Tensor, n_sets: int) -> list[tuple[torch.Tensor, ...]]:
        chunks = mod.chunk(3 * n_sets, dim=-1)
        return [tuple(chunks[3 * i : 3 * i + 3]) for i in range(n_sets)]


def _mlp(dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))


class MockDoubleBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm1_context = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ff = _mlp(dim)
        self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False)
        self.ff_context = _mlp(dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb_mod_img: torch.Tensor,
        temb_mod_txt: torch.Tensor,
        image_rotary_emb: Any = None,
        joint_attention_kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (sh, sc, g), (sh2, sc2, g2) = _Mod.split(temb_mod_img, 2)
        (csh, csc, cg), (csh2, csc2, cg2) = _Mod.split(temb_mod_txt, 2)
        n_txt = encoder_hidden_states.shape[1]
        x = (1 + sc) * self.norm1(hidden_states) + sh
        c = (1 + csc) * self.norm1_context(encoder_hidden_states) + csh
        joint = torch.cat([c, x], dim=1)
        a, _ = self.attn(joint, joint, joint, need_weights=False)
        a_txt, a_img = a[:, :n_txt], a[:, n_txt:]
        hidden_states = hidden_states + g * a_img
        hidden_states = hidden_states + g2 * self.ff((1 + sc2) * self.norm2(hidden_states) + sh2)
        encoder_hidden_states = encoder_hidden_states + cg * a_txt
        encoder_hidden_states = encoder_hidden_states + cg2 * self.ff_context(
            (1 + csc2) * self.norm2_context(encoder_hidden_states) + csh2
        )
        return encoder_hidden_states, hidden_states


class MockSingleBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = _mlp(dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        temb_mod: torch.Tensor,
        image_rotary_emb: Any = None,
        joint_attention_kwargs: dict | None = None,
        split_hidden_states: bool = False,
        text_seq_len: int | None = None,
    ):
        if encoder_hidden_states is not None:
            text_seq_len = encoder_hidden_states.shape[1]
            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        ((sh, sc, g),) = _Mod.split(temb_mod, 1)
        x = (1 + sc) * self.norm(hidden_states) + sh
        a, _ = self.attn(x, x, x, need_weights=False)
        hidden_states = hidden_states + g * (a + self.mlp(x))
        if split_hidden_states:
            return hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]
        return hidden_states


class MockFlux2Transformer(nn.Module):
    def __init__(
        self,
        num_layers: int = 5,
        num_single_layers: int = 20,
        dim: int = 64,
        heads: int = 4,
        in_channels: int = 16,
        joint_attention_dim: int = 24,
    ):
        super().__init__()
        self.inner_dim = dim
        self.t_embed = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.double_stream_modulation_img = _Mod(dim, 2)
        self.double_stream_modulation_txt = _Mod(dim, 2)
        self.single_stream_modulation = _Mod(dim, 1)
        self.x_embedder = nn.Linear(in_channels, dim, bias=False)
        self.context_embedder = nn.Linear(joint_attention_dim, dim, bias=False)
        self.transformer_blocks = nn.ModuleList(MockDoubleBlock(dim, heads) for _ in range(num_layers))
        self.single_transformer_blocks = nn.ModuleList(
            MockSingleBlock(dim, heads) for _ in range(num_single_layers)
        )
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, in_channels, bias=False)
        # A pretrained flow model outputs velocities of std ~1.4; a random projection after LayerNorm gives
        # ~0.6 and caps what any conditioning can reach. Orthogonal rows with gain 2 make every output
        # direction and magnitude reachable when dim >= in_channels.
        nn.init.orthogonal_(self.proj_out.weight, gain=2.0)
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor | None = None,
        txt_ids: torch.Tensor | None = None,
        guidance: torch.Tensor | None = None,
        joint_attention_kwargs: dict | None = None,
        return_dict: bool = True,
    ):
        num_txt_tokens = encoder_hidden_states.shape[1]
        temb = self.t_embed(timestep.to(hidden_states.dtype).reshape(-1, 1))  # σ in [0, 1]
        mod_img = self.double_stream_modulation_img(temb)
        mod_txt = self.double_stream_modulation_txt(temb)
        mod_single = self.single_stream_modulation(temb)
        hidden_states = self.x_embedder(hidden_states)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        ckpt = torch.is_grad_enabled() and self.gradient_checkpointing

        for block in self.transformer_blocks:
            if ckpt:
                encoder_hidden_states, hidden_states = checkpoint(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    mod_img,
                    mod_txt,
                    None,
                    None,
                    use_reentrant=False,
                )
            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb_mod_img=mod_img,
                    temb_mod_txt=mod_txt,
                    image_rotary_emb=None,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        for block in self.single_transformer_blocks:
            if ckpt:
                hidden_states = checkpoint(
                    block, hidden_states, None, mod_single, None, None, use_reentrant=False
                )
            else:
                hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=None,
                    temb_mod=mod_single,
                    image_rotary_emb=None,
                    joint_attention_kwargs=joint_attention_kwargs,
                )
        hidden_states = hidden_states[:, num_txt_tokens:, ...]
        out = self.proj_out(self.norm_out(hidden_states))
        return MockOutput(sample=out) if return_dict else (out,)


class _Posterior:
    def __init__(self, z: torch.Tensor):
        self._z = z

    def mode(self) -> torch.Tensor:
        return self._z


@dataclass
class _EncodeOut:
    latent_dist: _Posterior


class MockVAE(nn.Module):
    """Stand-in for ``AutoencoderKLFlux2`` with the interface `flux2.encode_image` / `decode_latents` use.

    Encode: 8x average pool, then 3 → 32 channels (the RGB mean in the first three, fixed random mixtures in
    the rest). Decode: the first three channels, nearest-upsampled 8x. A round trip is an 8x box blur, so
    tests can check that what goes in comes back out in the right place."""

    def __init__(self, latent_channels: int = 32, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        mix = torch.randn(latent_channels - 3, 3, generator=g) * 0.1
        self.register_buffer("mix", torch.cat([torch.eye(3), mix]))
        self.bn = nn.BatchNorm2d(latent_channels * 4, affine=False)
        self.config = type("Config", (), {"batch_norm_eps": 1e-4})()

    def encode(self, image: torch.Tensor) -> _EncodeOut:
        z = torch.einsum("cj,njhw->nchw", self.mix.to(image), nn.functional.avg_pool2d(image, 8))
        return _EncodeOut(_Posterior(z))

    def decode(self, z: torch.Tensor, return_dict: bool = True):
        img = nn.functional.interpolate(z[:, :3], scale_factor=8, mode="nearest")
        return (img,) if not return_dict else MockOutput(sample=img)

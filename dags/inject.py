"""Attention-free conditioning injection into a frozen FLUX.2-style transformer (paper §2.4).

    h^(l) <- h^(l) + s_g^(l) * c_g + s_a^(l) * c_a

applied to **image tokens only**, at the input of every double-stream and single-stream block.
c_g and c_a are computed once per frame (token-aligned, shape (B, n_img, d_model)) and reused for every
layer and every ODE step; only the 2 x n_layers scalars differ per layer.

The hooks follow the diffusers ``Flux2Transformer2DModel`` block interface (pinned commit in pyproject):

* double-stream blocks receive image tokens as ``hidden_states`` (keyword normally, first positional
  argument under gradient checkpointing) and text tokens separately as ``encoder_hidden_states``;
* single-stream blocks receive ``hidden_states = cat([text, image], dim=1)`` with
  ``encoder_hidden_states=None``, so image tokens are the last ``n_img`` rows.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn


def _find(args: tuple, kwargs: dict, name: str, pos: int) -> Any:
    if name in kwargs:
        return kwargs[name]
    if len(args) > pos:
        return args[pos]
    return None


def _replace(args: tuple, kwargs: dict, name: str, pos: int, value: Any) -> tuple[tuple, dict]:
    if name in kwargs:
        return args, {**kwargs, name: value}
    if len(args) > pos:
        return (*args[:pos], value, *args[pos + 1 :]), kwargs
    raise RuntimeError(f"block call has no '{name}' argument to inject into")


class ConditionInjector(nn.Module):
    """Owns the per-layer scales and the forward pre-hooks that add the conditioning residual."""

    def __init__(self, n_layers: int = 25, init_scale: float = 1.0):
        super().__init__()
        self.n_layers = n_layers
        self.s_g = nn.Parameter(torch.full((n_layers,), float(init_scale)))
        self.s_a = nn.Parameter(torch.full((n_layers,), float(init_scale)))
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._c_g: torch.Tensor | None = None
        self._c_a: torch.Tensor | None = None

    # -- attachment -----------------------------------------------------------------------------------
    @staticmethod
    def blocks_of(transformer: nn.Module) -> tuple[list[nn.Module], list[nn.Module]]:
        return list(transformer.transformer_blocks), list(transformer.single_transformer_blocks)

    def attach(self, transformer: nn.Module) -> None:
        if self._handles:
            raise RuntimeError("injector is already attached; call detach() first")
        double, single = self.blocks_of(transformer)
        if len(double) + len(single) != self.n_layers:
            raise ValueError(
                f"transformer has {len(double)} double + {len(single)} single = "
                f"{len(double) + len(single)} blocks, injector expects {self.n_layers}"
            )
        for i, block in enumerate(double):
            self._handles.append(block.register_forward_pre_hook(self._double_hook(i), with_kwargs=True))
        for j, block in enumerate(single):
            hook = self._single_hook(len(double) + j)
            self._handles.append(block.register_forward_pre_hook(hook, with_kwargs=True))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @property
    def num_hooks(self) -> int:
        return len(self._handles)

    # -- conditioning ---------------------------------------------------------------------------------
    @contextmanager
    def conditioning(self, c_g: torch.Tensor, c_a: torch.Tensor) -> Iterator[None]:
        """Set the per-frame conditioning for the duration of one or more transformer calls.

        Under gradient checkpointing, backward re-runs block forwards (and therefore these hooks), so
        ``loss.backward()`` must also happen inside this context.
        """
        if c_g.shape != c_a.shape or c_g.ndim != 3:
            raise ValueError(f"c_g {tuple(c_g.shape)} and c_a {tuple(c_a.shape)} must both be (B, n_img, d)")
        self._c_g, self._c_a = c_g, c_a
        try:
            yield
        finally:
            self._c_g = self._c_a = None

    def _delta(self, layer: int, like: torch.Tensor) -> torch.Tensor:
        if self._c_g is None or self._c_a is None:
            raise RuntimeError(
                "DAGS injector is attached but no conditioning is set: wrap the transformer call in "
                "injector.conditioning(c_g, c_a); with gradient checkpointing, call backward() inside it too"
            )
        delta = self.s_g[layer] * self._c_g + self.s_a[layer] * self._c_a
        return delta.to(dtype=like.dtype)

    def _check(self, image: torch.Tensor, delta: torch.Tensor, layer: int) -> None:
        if image.shape[0] != delta.shape[0] or image.shape[2] != delta.shape[2]:
            raise ValueError(
                f"layer {layer}: image tokens {tuple(image.shape)} "
                f"do not match conditioning {tuple(delta.shape)}"
            )

    # -- hooks ----------------------------------------------------------------------------------------
    def _double_hook(self, layer: int):
        def hook(module: nn.Module, args: tuple, kwargs: dict):
            hs = _find(args, kwargs, "hidden_states", 0)
            delta = self._delta(layer, hs)
            if hs.shape[1] != delta.shape[1]:
                raise ValueError(
                    f"layer {layer}: {hs.shape[1]} image tokens, conditioning has {delta.shape[1]}"
                )
            self._check(hs, delta, layer)
            return _replace(args, kwargs, "hidden_states", 0, hs + delta)

        return hook

    def _single_hook(self, layer: int):
        def hook(module: nn.Module, args: tuple, kwargs: dict):
            hs = _find(args, kwargs, "hidden_states", 0)
            ehs = _find(args, kwargs, "encoder_hidden_states", 1)
            delta = self._delta(layer, hs)
            n_img = delta.shape[1]
            if ehs is not None:  # streams passed separately: hidden_states is image-only
                if hs.shape[1] != n_img:
                    raise ValueError(f"layer {layer}: {hs.shape[1]} image tokens, conditioning has {n_img}")
                new = hs + delta
            else:  # concatenated [text, image]
                if hs.shape[1] <= n_img:
                    raise ValueError(
                        f"layer {layer}: joint stream of {hs.shape[1]} tokens has no text prefix"
                    )
                new = torch.cat([hs[:, :-n_img], hs[:, -n_img:] + delta], dim=1)
            self._check(hs, delta, layer)
            return _replace(args, kwargs, "hidden_states", 0, new)

        return hook


def freeze(module: nn.Module) -> nn.Module:
    """Freeze every parameter of a module (backbone, VAE, text encoder)."""
    module.requires_grad_(False)
    return module


def trainable_parameter_names(*modules: nn.Module) -> set[str]:
    return {f"{i}.{n}" for i, m in enumerate(modules) for n, p in m.named_parameters() if p.requires_grad}

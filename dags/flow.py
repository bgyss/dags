"""Flow matching on a frozen FLUX.2 backbone steered by the DAGS encoders (paper §2.4–2.5, plan §4.7).

Diffusers convention, σ = 1 is the source:

    x_σ = (1 − σ)·z1 + σ·x0          z1 = encode_image(tonemap(GT)),  x0 = ε (noise) | zR (relit) | zR + τ·ε
    v*  = x0 − z1                     loss = ‖ DiT(x_σ, σ; text, c_g, c_a) − v* ‖²

Only the encoders and the 50 injection scales receive gradients. The Euler sampler integrates from σ = 1
(at x0) to σ = 0: x ← x + (σ_{i+1} − σ_i)·v.

`Steered.velocity` must be called inside `injector.conditioning(c_g, c_a)`; with gradient
checkpointing, `backward()` must run inside the same context (see inject.py).
"""

from __future__ import annotations

import torch
from torch import nn

from dags.backbone.flux2 import latent_ids, pack, unpack
from dags.encoders import AppearanceEncoder, GeometryEncoder
from dags.inject import ConditionInjector, freeze

SOURCES = ("noise", "relit", "albedo")


# --- σ sampling and sources ---------------------------------------------------------------------------
def sample_sigma(
    n: int,
    mode: str = "logit_normal",
    mean: float = 0.0,
    std: float = 1.0,
    shift_mu: float | None = None,
    generator: torch.Generator | None = None,
    device=None,
) -> torch.Tensor:
    """Training σ in (0, 1). `logit_normal` (SD3) or `uniform`, optionally pushed toward σ = 1 with the
    base model's exponential time shift σ' = e^μ / (e^μ + 1/σ − 1)."""
    if mode == "logit_normal":
        s = torch.sigmoid(mean + std * torch.randn(n, generator=generator))
    elif mode == "uniform":
        s = torch.rand(n, generator=generator)
    else:
        raise ValueError(f"unknown sigma mode {mode!r}")
    s = s.clamp(1e-4, 1 - 1e-4)
    if shift_mu is not None:
        e = torch.exp(torch.tensor(shift_mu))
        s = e / (e + 1 / s - 1)
    return s.to(device)


def make_source(
    z1: torch.Tensor,
    kind: str = "noise",
    z_src: torch.Tensor | None = None,
    tau: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """x0 for the flow. `noise`: ε ~ N(0, I). `relit` / `albedo`: the encoded image `z_src`, plus τ·ε if
    `tau` > 0 (the optional source-jitter ablation)."""
    if kind not in SOURCES:
        raise ValueError(f"unknown source {kind!r}")

    def eps():
        return torch.randn(z1.shape, generator=generator, dtype=z1.dtype).to(z1.device)

    if kind == "noise":
        return eps()
    if z_src is None:
        raise ValueError(f"source {kind!r} needs z_src")
    return z_src + tau * eps() if tau > 0 else z_src


def interpolate(z1: torch.Tensor, x0: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(x_σ, v*) for per-sample σ (B,)."""
    s = sigma.view(-1, *([1] * (z1.ndim - 1))).to(z1)
    return (1 - s) * z1 + s * x0, x0 - z1


# --- the steered model -----------------------------------------------------------------------------------
class Steered(nn.Module):
    """Frozen transformer + trainable encoders + 2×25 injection scales, with a cached prompt."""

    def __init__(
        self,
        transformer: nn.Module,
        enc_g: GeometryEncoder,
        enc_a: AppearanceEncoder,
        prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
        n_layers: int = 25,
    ):
        super().__init__()
        self.transformer = freeze(transformer)
        self.enc_g, self.enc_a = enc_g, enc_a
        self.injector = ConditionInjector(n_layers)
        self.injector.attach(transformer)
        self.register_buffer("prompt_embeds", prompt_embeds, persistent=False)
        self.register_buffer("text_ids", text_ids, persistent=False)

    def trainable(self) -> dict[str, list[nn.Parameter]]:
        return {
            "encoders": [*self.enc_g.parameters(), *self.enc_a.parameters()],
            "scales": [self.injector.s_g, self.injector.s_a],
        }

    def conditions(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        c_g = self.enc_g(depth=b["depth"], normal=b["normal"])
        c_a = self.enc_a(albedo=b["albedo"], rgb_1spp=b["rgb_1spp"], relit=b["relit"])
        return c_g, c_a

    def velocity(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """x (B, C, h, w) latent grid, σ (B,) → predicted v (B, C, h, w). Call inside `conditioning`."""
        n, _, h, w = x.shape
        p = next(self.transformer.parameters())
        txt = self.prompt_embeds.to(p.dtype).expand(n, -1, -1)
        out = self.transformer(
            hidden_states=pack(x).to(p.dtype),
            encoder_hidden_states=txt,
            timestep=sigma.to(p.dtype),
            img_ids=latent_ids(h, w, x.device),
            txt_ids=self.text_ids,
            guidance=None,
            return_dict=False,
        )[0]
        return unpack(out[:, : h * w], h, w)


def flow_loss(model: Steered, z1: torch.Tensor, x0: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Mean squared velocity error. Call inside `model.injector.conditioning(c_g, c_a)`."""
    x_sigma, v_target = interpolate(z1, x0, sigma)
    v = model.velocity(x_sigma, sigma)
    return ((v.float() - v_target.float()) ** 2).mean()


@torch.no_grad()
def euler_sample(
    model: Steered, x0: torch.Tensor, sigmas: torch.Tensor, c_g: torch.Tensor, c_a: torch.Tensor
) -> torch.Tensor:
    """Integrate from σ = sigmas[0] (≈1, at x0) to sigmas[-1] (0). Conditions are computed once."""
    x = x0
    with model.injector.conditioning(c_g, c_a):
        for s, s_next in zip(sigmas[:-1].tolist(), sigmas[1:].tolist(), strict=True):
            sig = torch.full((x.shape[0],), s, device=x.device)
            x = x + (s_next - s) * model.velocity(x, sig).to(x.dtype)
    return x


def linear_sigmas(num_steps: int) -> torch.Tensor:
    return torch.linspace(1.0, 0.0, num_steps + 1)

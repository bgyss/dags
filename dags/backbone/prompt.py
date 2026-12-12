"""Cached static prompt embeddings (paper: one fixed prompt; plan §4.6).

    python -m dags.backbone.prompt [--out cache/prompt_embeds.pt]

Encodes the prompt once with the pipeline's Qwen3 text encoder (hidden layers 9/18/27, padded to 512
tokens, as `Flux2KleinPipeline.encode_prompt`), saves it, and frees the text encoder. Training and inference
load the file; the text encoder is never resident next to the transformer.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dags.backbone import flux2

PROMPT = "a photorealistic path-traced render of an interior scene"
DEFAULT_PATH = Path("cache/prompt_embeds.pt")


def encode(prompt: str = PROMPT, device: str = "cpu") -> dict:
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(
        flux2.REPO, transformer=None, vae=None, torch_dtype=torch.bfloat16
    ).to(device)
    with torch.no_grad():
        embeds, text_ids = pipe.encode_prompt(prompt, device=device)
    return {"prompt": prompt, "prompt_embeds": embeds.cpu(), "text_ids": text_ids.cpu(), "repo": flux2.REPO}


def load(path: str | Path = DEFAULT_PATH) -> dict:
    d = torch.load(path, map_location="cpu", weights_only=True)
    if d["text_ids"].ndim == 3:
        d["text_ids"] = d["text_ids"][0]
    return d


def mock_prompt(n_txt: int = 16, dim: int = 24, seed: int = 0) -> dict:
    """Fixed random stand-in for the mock backbone (its joint_attention_dim)."""
    g = torch.Generator().manual_seed(seed)
    return {
        "prompt": "<mock>",
        "prompt_embeds": torch.randn(1, n_txt, dim, generator=g),
        "text_ids": torch.zeros(n_txt, 4, dtype=torch.long),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--out", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    d = encode(args.prompt, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(d, args.out)
    print(f"{args.out}: {tuple(d['prompt_embeds'].shape)} {d['prompt_embeds'].dtype}")


if __name__ == "__main__":
    main()

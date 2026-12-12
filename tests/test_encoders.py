from __future__ import annotations

import pytest
import torch

from dags.encoders import AppearanceEncoder, GeometryEncoder, to_tokens

from .conftest import BATCH, N_IMG, STRIDE, make_encoders


def test_output_is_token_aligned():
    geo, app, bufs = make_encoders(dim=48)
    assert geo(depth=bufs["depth"], normal=bufs["normal"]).shape == (BATCH, N_IMG, 48)
    out = app(albedo=bufs["albedo"], rgb_1spp=bufs["rgb_1spp"], relit=bufs["relit"])
    assert out.shape == (BATCH, N_IMG, 48)


def test_fresh_encoders_output_zero():
    geo, app, bufs = make_encoders(dim=48)
    geo.eval()
    assert geo(depth=bufs["depth"], normal=bufs["normal"]).abs().max() == 0


def test_token_order_matches_diffusers_pack_latents():
    pytest.importorskip("diffusers")
    from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline

    grid = torch.randn(BATCH, 5, 3, 4)  # non-square so a transposed layout would be caught
    assert torch.equal(to_tokens(grid), Flux2KleinPipeline._pack_latents(grid))


def test_input_size_must_divide_token_stride():
    geo = GeometryEncoder(16, token_stride=STRIDE, stem_widths=(8, 16), trunk_widths=(16,))
    with pytest.raises(ValueError, match="divisible"):
        geo(depth=torch.zeros(1, 1, 60, 64), normal=torch.zeros(1, 3, 60, 64))


def test_missing_buffer_is_an_error():
    app = AppearanceEncoder(16, token_stride=STRIDE, stem_widths=(8, 16), trunk_widths=(16,))
    with pytest.raises(KeyError, match="relit"):
        app(albedo=torch.zeros(1, 3, 64, 64), rgb_1spp=torch.zeros(1, 3, 64, 64))


def test_buffer_dropout_drops_whole_buffers_in_training_only():
    geo, _, bufs = make_encoders(dim=8)
    with torch.no_grad():
        geo.proj.weight.normal_()
    geo.buffer_dropout = 1.0
    for m in geo.modules():
        if isinstance(m, torch.nn.Dropout2d):
            m.p = 0.0
    zeros = {"depth": torch.zeros_like(bufs["depth"]), "normal": torch.zeros_like(bufs["normal"])}
    geo.train()
    dropped = geo(depth=bufs["depth"], normal=bufs["normal"])
    assert torch.allclose(dropped, geo(**zeros))
    geo.eval()
    kept = geo(depth=bufs["depth"], normal=bufs["normal"])
    assert not torch.allclose(kept, geo.eval()(**zeros))

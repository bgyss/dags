"""Phase 0 acceptance: injection plumbing on the mock and on a tiny real diffusers FLUX.2 transformer."""

from __future__ import annotations

import pytest
import torch

from dags.backbone.mock import MockFlux2Transformer
from dags.inject import ConditionInjector, freeze, trainable_parameter_names

from .conftest import N_IMG, encode, make_encoders, randomize_projection


def _setup(rig, randomize: bool = False):
    geo, app, bufs = make_encoders(rig.dim)
    geo.eval()
    app.eval()
    if randomize:
        randomize_projection(geo, app)
    inj = ConditionInjector(n_layers=rig.n_layers)
    freeze(rig.transformer)
    return geo, app, bufs, inj


def test_mock_has_25_blocks_and_injector_registers_25_hooks():
    t = MockFlux2Transformer()
    inj = ConditionInjector(25)
    inj.attach(t)
    assert len(t.transformer_blocks) + len(t.single_transformer_blocks) == 25
    assert inj.num_hooks == 25
    inj.detach()
    assert inj.num_hooks == 0


def test_hook_count_matches_blocks(rig):
    inj = ConditionInjector(rig.n_layers)
    inj.attach(rig.transformer)
    double, single = inj.blocks_of(rig.transformer)
    assert inj.num_hooks == len(double) + len(single) == rig.n_layers


def test_block_count_mismatch_is_refused(rig):
    with pytest.raises(ValueError, match="blocks"):
        ConditionInjector(rig.n_layers + 1).attach(rig.transformer)


def test_double_attach_is_refused(rig):
    inj = ConditionInjector(rig.n_layers)
    inj.attach(rig.transformer)
    with pytest.raises(RuntimeError, match="already attached"):
        inj.attach(rig.transformer)


def test_missing_conditioning_is_an_error(rig):
    inj = ConditionInjector(rig.n_layers)
    inj.attach(rig.transformer)
    with torch.no_grad(), pytest.raises(RuntimeError, match="no conditioning"):
        rig.run(**rig.inputs())


def test_zero_init_reproduces_frozen_output_exactly(rig):
    geo, app, bufs, inj = _setup(rig)
    kw = rig.inputs()
    with torch.no_grad():
        base = rig.run(**kw)
        c_g, c_a = encode(geo, app, bufs)
        assert c_g.abs().max() == 0 and c_a.abs().max() == 0
        inj.attach(rig.transformer)
        with inj.conditioning(c_g, c_a):
            out = rig.run(**kw)
    assert torch.equal(base, out)


def test_injection_changes_output_and_detach_restores_it(rig):
    geo, app, bufs, inj = _setup(rig, randomize=True)
    kw = rig.inputs()
    with torch.no_grad():
        base = rig.run(**kw)
        c_g, c_a = encode(geo, app, bufs)
        inj.attach(rig.transformer)
        with inj.conditioning(c_g, c_a):
            out = rig.run(**kw)
        inj.detach()
        after = rig.run(**kw)
    assert not torch.allclose(base, out)
    assert torch.equal(base, after)


def test_only_image_tokens_are_modified_at_every_block(rig):
    """Spy hooks before and after the injector see each block's inputs: text must be bit-identical,
    image must move by exactly s_g*c_g + s_a*c_a."""
    geo, app, bufs, inj = _setup(rig, randomize=True)
    with torch.no_grad():
        inj.s_g.copy_(torch.linspace(0.5, 1.5, rig.n_layers))
        inj.s_a.copy_(torch.linspace(-1.0, 1.0, rig.n_layers))
        c_g, c_a = encode(geo, app, bufs)

    double, single = inj.blocks_of(rig.transformer)
    seen: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def split(layer: int, args, kwargs):
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        if layer < len(double):
            txt = kwargs["encoder_hidden_states"] if "encoder_hidden_states" in kwargs else args[1]
            return txt.clone(), hs.clone()
        return hs[:, :-N_IMG].clone(), hs[:, -N_IMG:].clone()

    def spy(layer: int, phase: str):
        def hook(module, args, kwargs):
            seen[(layer, phase)] = split(layer, args, kwargs)

        return hook

    blocks = double + single
    for i, b in enumerate(blocks):
        b.register_forward_pre_hook(spy(i, "pre"), with_kwargs=True)
    inj.attach(rig.transformer)
    for i, b in enumerate(blocks):
        b.register_forward_pre_hook(spy(i, "post"), with_kwargs=True)

    with torch.no_grad(), inj.conditioning(c_g, c_a):
        rig.run(**rig.inputs())

    assert len(seen) == 2 * rig.n_layers
    for i in range(rig.n_layers):
        (t_pre, i_pre), (t_post, i_post) = seen[(i, "pre")], seen[(i, "post")]
        assert t_pre.shape[1] > 0
        assert torch.equal(t_pre, t_post), f"text tokens changed at layer {i}"
        expected = i_pre + inj.s_g[i] * c_g + inj.s_a[i] * c_a
        torch.testing.assert_close(i_post, expected)
        assert not torch.equal(i_pre, i_post), f"image tokens untouched at layer {i}"


@pytest.mark.parametrize("checkpointing", [False, True])
def test_only_encoders_and_50_scalars_train(rig, checkpointing):
    geo, app, bufs, inj = _setup(rig)
    geo.train()
    app.train()
    if checkpointing:
        rig.enable_checkpointing()
    inj.attach(rig.transformer)

    names = trainable_parameter_names(rig.transformer, geo, app, inj)
    expected = (
        {f"1.{n}" for n, _ in geo.named_parameters()}
        | {f"2.{n}" for n, _ in app.named_parameters()}
        | {"3.s_g", "3.s_a"}
    )
    assert names == expected
    assert inj.s_g.numel() + inj.s_a.numel() == 2 * rig.n_layers

    c_g, c_a = encode(geo, app, bufs)
    with inj.conditioning(c_g, c_a):
        out = rig.run(**rig.inputs())
        out.pow(2).mean().backward()  # inside: checkpointing re-runs the hooks during backward

    assert all(p.grad is None for p in rig.transformer.parameters()), "frozen backbone received gradients"
    assert inj.s_g.grad is not None and inj.s_a.grad is not None
    # Zero-initialized projections still receive gradient (so training can start from the identity).
    assert geo.proj.weight.grad is not None and geo.proj.weight.grad.abs().sum() > 0
    assert app.proj.weight.grad is not None and app.proj.weight.grad.abs().sum() > 0


def test_backward_outside_conditioning_fails_loudly_under_checkpointing(rig):
    geo, app, bufs, inj = _setup(rig)
    rig.enable_checkpointing()
    inj.attach(rig.transformer)
    c_g, c_a = encode(geo, app, bufs)
    with inj.conditioning(c_g, c_a):
        out = rig.run(**rig.inputs())
    with pytest.raises(RuntimeError, match="backward"):
        out.pow(2).mean().backward()

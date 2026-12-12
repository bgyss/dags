"""Phase 1: backbone facts in configs/backbone.yaml agree with the pinned diffusers code and the model's
own configs, and the injector attaches to the full-size architecture."""

from __future__ import annotations

import json

import pytest
import torch

from dags.inject import ConditionInjector

pytestmark = pytest.mark.backbone
diffusers = pytest.importorskip("diffusers")

from dags.backbone import flux2  # noqa: E402
from dags.encoders import AppearanceEncoder, GeometryEncoder  # noqa: E402


def _hf_config(subfolder: str, name: str = "config.json") -> dict:
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(flux2.REPO, f"{subfolder}/{name}")
    if not isinstance(path, str):
        pytest.skip(f"{subfolder}/{name} not in the Hugging Face cache (run phase 1 download)")
    return json.loads(open(path).read())


def test_yaml_matches_model_configs():
    f = flux2.facts()
    t = _hf_config("transformer")
    for k, v in flux2.transformer_kwargs().items():
        assert (list(v) if isinstance(v, tuple) else v) == t[k], k
    assert f["transformer"]["total_blocks"] == t["num_layers"] + t["num_single_layers"] == 25
    assert f["transformer"]["d_model"] == t["num_attention_heads"] * t["attention_head_dim"]

    v = _hf_config("vae")
    assert f["vae"]["latent_channels"] == v["latent_channels"]
    assert f["vae"]["downsample"] == 2 ** (len(v["block_out_channels"]) - 1)
    assert f["transformer"]["in_channels"] == 4 * v["latent_channels"]
    assert f["tokens"]["stride"] == 2 * f["vae"]["downsample"]

    s = _hf_config("scheduler", "scheduler_config.json")
    for k in ("use_dynamic_shifting", "time_shift_type", "base_shift", "max_shift"):
        assert f["scheduler"][k] == s[k], k

    te = _hf_config("text_encoder")
    assert len(f["text_encoder"]["hidden_states_layers"]) * te["hidden_size"] == t["joint_attention_dim"]


def test_full_size_architecture_has_25_blocks_and_takes_25_hooks():
    t = flux2.build_transformer("meta")
    assert t.inner_dim == flux2.facts()["transformer"]["d_model"] == 3072
    inj = ConditionInjector(25)
    inj.attach(t)
    assert inj.num_hooks == 25


def test_full_size_forward_on_meta_with_conditioning():
    """Shape-level forward of the real 4B architecture with injection, without weights."""
    t = flux2.build_transformer("meta").requires_grad_(False)
    inj = ConditionInjector(25).to("meta")
    inj.attach(t)
    h, w = flux2.token_grid(512, 512)
    n_txt = 16
    with torch.device("meta"):
        x = torch.empty(1, h * w, 128)
        txt = torch.empty(1, n_txt, 7680)
        c = torch.empty(1, h * w, 3072)
        ts = torch.empty(1)
    txt_ids = torch.zeros(n_txt, 4, dtype=torch.long)
    with inj.conditioning(c, c):
        out = t(
            hidden_states=x,
            encoder_hidden_states=txt,
            timestep=ts,
            img_ids=flux2.latent_ids(h, w),
            txt_ids=txt_ids,
            return_dict=False,
        )[0]
    assert out.shape == (1, h * w, 128)


def test_encoders_at_real_width_are_token_aligned():
    d = flux2.facts()["transformer"]["d_model"]
    s = flux2.facts()["tokens"]["stride"]
    with torch.device("meta"):
        geo = GeometryEncoder(d, token_stride=s)
        app = AppearanceEncoder(d, token_stride=s)
        out = geo(depth=torch.empty(1, 1, 512, 768), normal=torch.empty(1, 3, 512, 768))
    assert out.shape == (1, (512 // 16) * (768 // 16), d)
    assert app.proj.out_channels == d


def test_encoder_param_counts_match_paper():
    from dags.encoders import PARAM_TARGETS

    d = flux2.facts()["transformer"]["d_model"]
    with torch.device("meta"):
        counts = {
            "geometry": sum(p.numel() for p in GeometryEncoder(d).parameters()),
            "appearance": sum(p.numel() for p in AppearanceEncoder(d).parameters()),
        }
    for k, n in counts.items():
        assert round(n / 1e6, 2) == PARAM_TARGETS[k] / 1e6, (k, n)


def test_latent_helpers_match_pipeline():
    from diffusers import AutoencoderKLFlux2
    from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline as P

    torch.manual_seed(0)
    z = torch.randn(2, 8, 6, 10)
    assert torch.equal(flux2.patchify(z), P._patchify_latents(z))
    assert torch.equal(flux2.unpatchify(flux2.patchify(z)), z)
    assert torch.equal(flux2.pack(z), P._pack_latents(z))
    assert torch.equal(flux2.unpack(flux2.pack(z), 6, 10), z)
    ids = P._prepare_latent_ids(torch.empty(1, 1, 3, 5))[0]
    assert torch.equal(flux2.latent_ids(3, 5), ids)

    vae = AutoencoderKLFlux2(
        block_out_channels=(8, 16),
        down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2,
        latent_channels=4,
        layers_per_block=1,
        norm_num_groups=4,
    ).eval()
    with torch.no_grad():
        vae.bn.running_mean.normal_()
        vae.bn.running_var.uniform_(0.5, 2.0)
        img = torch.rand(1, 3, 16, 16) * 2 - 1
        pipe = P.__new__(P)
        pipe.vae = vae
        ours = flux2.encode_image(vae, img)
        theirs = P._encode_vae_image(pipe, img, generator=None)
        torch.testing.assert_close(ours, theirs)
        assert flux2.decode_latents(vae, ours).shape == img.shape


def test_shifted_sigmas_match_scheduler():
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

    cfg = _hf_config("scheduler", "scheduler_config.json")
    sched = FlowMatchEulerDiscreteScheduler.from_config(cfg)
    n, seq = 8, 1024
    sched.set_timesteps(sigmas=list(torch.linspace(1.0, 1.0 / n, n).numpy()), mu=compute_empirical_mu(seq, n))
    torch.testing.assert_close(flux2.shifted_sigmas(n, seq), sched.sigmas.float(), atol=1e-6, rtol=1e-5)

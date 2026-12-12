"""Phase 7: metrics against published values and reference implementations."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dags.metrics.image import (
    apply_gain,
    delta_e2000,
    exposure_gain,
    mean_delta_e,
    msssim,
    psnr,
    srgb_to_lab,
    ssim,
)
from dags.metrics.suite import mean_over, sequence_metrics

# Sharma, Wu & Dalal (2005), "The CIEDE2000 color-difference formula", Table 1 test data (pair id, Lab1,
# Lab2, ΔE00).
SHARMA = [
    (1, (50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    (2, (50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    (3, (50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    (7, (50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    (17, (50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    (25, (60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
]


@pytest.mark.parametrize(("pid", "lab1", "lab2", "expected"), SHARMA)
def test_ciede2000_matches_sharma_table(pid, lab1, lab2, expected):
    d = delta_e2000(torch.tensor([lab1]), torch.tensor([lab2]))
    assert abs(float(d[0]) - expected) < 1e-4, pid
    d_rev = delta_e2000(torch.tensor([lab2]), torch.tensor([lab1]))  # symmetric
    assert abs(float(d_rev[0]) - expected) < 1e-4


def test_ciede2000_matches_skimage_on_random_colours():
    from skimage.color import deltaE_ciede2000

    rng = np.random.default_rng(0)
    lab1 = np.stack([rng.uniform(0, 100, 500), rng.uniform(-100, 100, 500), rng.uniform(-100, 100, 500)], -1)
    lab2 = lab1 + rng.normal(0, 8, lab1.shape)
    ours = delta_e2000(torch.from_numpy(lab1), torch.from_numpy(lab2)).numpy()
    assert np.allclose(ours, deltaE_ciede2000(lab1, lab2), atol=1e-4)


def test_srgb_to_lab_matches_skimage():
    from skimage.color import rgb2lab

    img = np.random.default_rng(1).uniform(0, 1, (8, 9, 3))
    ours = srgb_to_lab(torch.from_numpy(img).permute(2, 0, 1)).permute(1, 2, 0).numpy()
    assert np.allclose(ours, rgb2lab(img), atol=2e-3)
    white = srgb_to_lab(torch.ones(3, 1, 1)).flatten()
    assert torch.allclose(white, torch.tensor([100.0, 0, 0], dtype=white.dtype), atol=1e-2)


def test_ssim_matches_skimage():
    from skimage.metrics import structural_similarity

    rng = np.random.default_rng(2)
    a = rng.uniform(0, 1, (48, 64, 3))
    b = np.clip(a + rng.normal(0, 0.1, a.shape), 0, 1)
    ref = structural_similarity(
        a, b, channel_axis=2, data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False
    )
    ours = float(ssim(torch.from_numpy(a).permute(2, 0, 1), torch.from_numpy(b).permute(2, 0, 1)))
    assert abs(ours - ref) < 1e-4


def test_msssim_properties():
    torch.manual_seed(0)
    a = torch.rand(2, 3, 192, 192)
    assert torch.allclose(msssim(a, a), torch.ones(2), atol=1e-6)
    small = (a + 0.03 * torch.randn_like(a)).clamp(0, 1)
    big = (a + 0.2 * torch.randn_like(a)).clamp(0, 1)
    assert (msssim(a, small) > msssim(a, big)).all()
    assert msssim(a[..., :40, :40], small[..., :40, :40]).shape == (2,)  # fewer scales on small crops


def test_psnr_known_value():
    a = torch.zeros(1, 3, 4, 4)
    b = torch.full_like(a, 0.1)
    assert abs(float(psnr(a, b)) - 20.0) < 1e-4


def test_exposure_gain_recovers_scale():
    g = torch.rand(3, 3, 8, 8) + 0.1
    o = g * torch.tensor([0.5, 2.0, 1.0]).view(3, 1, 1, 1)
    assert torch.allclose(exposure_gain(o, g), torch.tensor([2.0, 0.5, 1.0]), atol=1e-5)
    assert torch.allclose(apply_gain(o, g), g, atol=1e-5)


def test_mean_delta_e_zero_for_identical():
    x = torch.rand(2, 3, 5, 5)
    assert float(mean_delta_e(x, x).abs().max()) < 1e-4


def _l1(a, b):
    return (a - b).abs().mean((1, 2, 3))


def test_sequence_metrics_identity_and_gain():
    torch.manual_seed(0)
    gt = torch.rand(3, 3, 32, 32) * 2
    motion = torch.zeros(3, 2, 32, 32)
    valid = torch.ones(3, 1, 32, 32)
    perfect = sequence_metrics(gt, gt, motion, valid, dist=_l1)
    assert perfect["raw"]["psnr"] > 100 and perfect["raw"]["lpips"] == 0 and perfect["raw"]["tlp"] == 0
    dim = sequence_metrics(gt * 0.5, gt, motion, valid, dist=_l1)
    assert dim["raw"]["psnr"] < 30 and dim["gain"]["psnr"] > 100  # exposure gain removes a global scale
    m = mean_over([perfect, dim])
    assert m["gain"]["psnr"] > 100 and set(m) == {"raw", "gain"}

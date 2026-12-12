"""Backward warp, reprojection and validity on cases with known answers."""

import numpy as np
import torch

from dags.data.bundle import Camera
from dags.warp import backward_warp, camera_flow, masked_psnr, project, unproject, validity, warp_depth

H, W = 24, 32


def cam(t=(0.0, 0.0, 0.0), rot=None) -> Camera:
    w2c = np.eye(4)
    if rot is not None:
        w2c[:3, :3] = rot
    w2c[:3, 3] = t
    return Camera(fx=30.0, fy=28.0, cx=W / 2 + 0.7, cy=H / 2 - 0.4, world_to_camera=w2c)


def test_integer_motion_is_an_exact_shift():
    x = torch.randn(1, 3, H, W)
    motion = torch.zeros(1, 2, H, W)
    motion[:, 0], motion[:, 1] = 2.0, 1.0  # p_t = p_{t-1} + (2, 1)
    y, inside = backward_warp(x, motion)
    torch.testing.assert_close(y[..., 1:, 2:], x[..., :-1, :-2])
    assert inside[..., 1:, 2:].all()


def test_subpixel_motion_on_a_ramp_is_exact():
    ramp = torch.arange(W, dtype=torch.float32).view(1, 1, 1, W).expand(1, 1, H, W).contiguous()
    motion = torch.zeros(1, 2, H, W)
    motion[:, 0] = 0.3
    y, _ = backward_warp(ramp, motion)
    torch.testing.assert_close(y[..., 2:-2], ramp[..., 2:-2] - 0.3)


def test_inside_mask_flags_out_of_frame_samples():
    motion = torch.zeros(1, 2, H, W)
    motion[:, 0] = 5.0
    _, inside = backward_warp(torch.zeros(1, 1, H, W), motion)
    assert not inside[..., :4].any() and inside[..., 6:].all()


def test_unproject_project_roundtrip():
    rot = torch.linalg.matrix_exp(torch.tensor([[0, -0.1, 0.05], [0.1, 0, -0.02], [-0.05, 0.02, 0]])).numpy()
    c = cam((0.3, -0.2, 0.5), rot)
    depth = torch.rand(H, W, dtype=torch.float64) * 4 + 1
    pts = unproject(depth, c.K, c.world_to_camera)
    uv, z = project(pts, c.K, c.world_to_camera)
    torch.testing.assert_close(z, depth)
    v, u = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
    torch.testing.assert_close(uv, torch.stack([u, v], -1).double())


def test_lateral_camera_translation_gives_analytic_flow():
    """Camera moves +x by tx in front of a fronto-parallel plane at depth d: flow_x = -fx*tx/d."""
    tx, d = 0.05, 2.5
    flow, z_prev = camera_flow(torch.full((H, W), d), cam((-tx, 0, 0)), cam())
    torch.testing.assert_close(flow[0], torch.full((H, W), -30.0 * tx / d))
    torch.testing.assert_close(flow[1], torch.zeros(H, W))
    torch.testing.assert_close(z_prev, torch.full((H, W), d))


def test_flow_then_warp_reconstructs_previous_frame_content():
    """Warping with camera flow maps each pixel onto where its surface point was in frame t-1."""
    d = torch.full((H, W), 3.0)
    flow, _ = camera_flow(d, cam((-0.06, 0.03, 0)), cam())
    uv_prev = torch.stack(
        torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")[::-1]
    ).float()[None]  # (1, 2, H, W): u, v of frame t-1 pixels
    warped, inside = backward_warp(uv_prev, flow[None])
    v, u = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
    expected = torch.stack([u, v]) - flow
    # Within half a pixel of the border the sampler clamps (inside, but not interpolable).
    m = inside[0, 0] & (expected[0] >= 0.5) & (expected[0] <= W - 0.5)
    m &= (expected[1] >= 0.5) & (expected[1] <= H - 0.5)
    assert m.float().mean() > 0.8
    torch.testing.assert_close(warped[0][:, m], expected[:, m], atol=1e-4, rtol=0)


def test_validity_rules():
    depth = torch.full((1, H, W), 2.0)
    normal = torch.zeros(3, H, W)
    normal[2] = -1
    inside = torch.ones(1, H, W, dtype=torch.bool)
    assert validity(depth, normal, depth.clone(), normal.clone(), inside).all()
    occluder = depth.clone()
    occluder[:, :5] = 1.0
    v = validity(depth, normal, occluder, normal, inside)
    assert not v[:, :5].any() and v[:, 5:].all()
    flipped = normal.clone()
    flipped[:, :, :4] *= -1
    assert not validity(depth, normal, depth, flipped, inside)[..., :4].any()
    bg = depth.clone()
    bg[..., 0] = float("inf")
    assert not validity(bg, normal, bg, normal, inside)[..., 0].any()
    # A previous normal expressed in a rotated camera is valid once rotated back.
    rot = torch.tensor([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])  # 90 deg about y
    n_prev = torch.einsum("ij,jhw->ihw", rot.T, normal)
    assert not validity(depth, normal, depth, n_prev, inside).any()
    assert validity(depth, normal, depth, n_prev, inside, prev_to_cur_rotation=rot).all()


def test_warp_depth_keeps_background_infinite():
    d = torch.full((1, 1, H, W), 2.0)
    d[..., :, :3] = float("inf")
    motion = torch.zeros(1, 2, H, W)
    motion[:, 0] = 1.0
    w, _ = warp_depth(d, motion)
    assert torch.isinf(w[..., :4]).all() and not torch.isnan(w).any()
    assert (w[..., 5:] == 2.0).all()


def test_masked_psnr_known_value():
    a = torch.zeros(3, 4, 4)
    b = torch.full((3, 4, 4), 0.1)
    b[:, 0, 0] = 1.0  # excluded by the mask
    mask = torch.ones(1, 4, 4, dtype=torch.bool)
    mask[:, 0, 0] = False
    assert abs(masked_psnr(a, b, mask) - 20.0) < 1e-4

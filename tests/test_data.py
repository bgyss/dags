"""EXR I/O, the frame-bundle contract and the shared HDR normalization."""

import json

import numpy as np
import OpenEXR
import pytest
import torch

from dags.data import transforms as T
from dags.data.bundle import Bundle, BundleError, Camera, check_frame
from dags.data.exr_io import read_layers, write_layers

H, W = 12, 16


def cam(tx: float = 0.0) -> Camera:
    w2c = np.eye(4)
    w2c[0, 3] = -tx
    return Camera(fx=20.0, fy=20.0, cx=W / 2, cy=H / 2, world_to_camera=w2c)


def frame(rng: np.random.Generator, bg: bool = True) -> dict[str, np.ndarray]:
    depth = rng.uniform(1, 5, (H, W, 1)).astype(np.float32)
    normal = rng.normal(size=(H, W, 3)).astype(np.float32)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    if bg:
        depth[0, :3] = np.inf
        normal[0, :3] = 0
    return {
        "rgb_1spp": rng.exponential(1, (H, W, 3)).astype(np.float32),
        "albedo": rng.uniform(0, 1, (H, W, 3)).astype(np.float32),
        "depth": depth,
        "normal": normal,
        "motion": rng.normal(size=(H, W, 2)).astype(np.float32),
        "roughness": rng.uniform(0, 1, (H, W, 1)).astype(np.float32),
    }


def make_bundle(root, n=3, reference=True) -> Bundle:
    rng = np.random.default_rng(0)
    b = Bundle.create(
        root,
        producer={"name": "test", "version": "0"},
        resolution=(W, H),
        fps=24,
        cameras=[cam(i) for i in range(n)],
    )
    for i in range(n):
        b.write_frame(i, frame(rng), {"rgb": rng.exponential(1, (H, W, 3))} if reference else None)
    b.finalize()
    return b


# --- exr_io ---------------------------------------------------------------------------------------------


def test_exr_roundtrip_is_exact_and_names_channels(tmp_path):
    rng = np.random.default_rng(1)
    layers = frame(rng)
    write_layers(tmp_path / "f.exr", layers)
    back = read_layers(tmp_path / "f.exr")
    assert set(back) == set(layers)
    for k in layers:
        np.testing.assert_array_equal(back[k], layers[k])
    with OpenEXR.File(str(tmp_path / "f.exr"), separate_channels=True) as f:
        names = set(f.parts[0].channels)
    assert {"depth.Z", "normal.X", "normal.Z", "motion.Y", "rgb_1spp.B", "roughness.X"} <= names


def test_read_layers_groups_blender_style_multipart(tmp_path):
    """Blender writes one part per pass with a `ViewLayer.` prefix; Vector is XYZW."""
    vec = np.arange(H * W * 4, dtype=np.float32).reshape(H, W, 4)
    parts = [
        OpenEXR.Part(
            {"type": OpenEXR.scanlineimage},
            {f"ViewLayer.Vector.{c}": np.ascontiguousarray(vec[..., i]) for i, c in enumerate("XYZW")},
            name="ViewLayer.Vector",
        ),
        OpenEXR.Part(
            {"type": OpenEXR.scanlineimage},
            {"ViewLayer.Depth.Z": np.ascontiguousarray(vec[..., 0])},
            name="ViewLayer.Depth",
        ),
    ]
    with OpenEXR.File(parts) as f:
        f.write(str(tmp_path / "b.exr"))
    back = read_layers(tmp_path / "b.exr", prefix="ViewLayer.")
    np.testing.assert_array_equal(back["Vector"], vec)
    assert back["Depth"].shape == (H, W, 1)


# --- bundle ------------------------------------------------------------------------------------------------


def test_bundle_roundtrip(tmp_path):
    make_bundle(tmp_path / "b")
    b = Bundle.open(tmp_path / "b")
    assert len(b) == 3 and b.size == (H, W) and b.has_reference
    f = b.frame(1)
    assert set(f) == {"rgb_1spp", "albedo", "depth", "normal", "motion", "roughness"}
    assert np.isinf(f["depth"][0, 0, 0])
    assert b.reference(2)["rgb"].shape == (H, W, 3)
    np.testing.assert_allclose(b.cameras[2].world_to_camera[0, 3], -2.0)
    assert b.meta["conventions"]["motion"] == "pixels_current_minus_previous_y_down"


def test_bundle_without_reference(tmp_path):
    b = make_bundle(tmp_path / "b", reference=False)
    assert "reference_layers" not in json.loads((tmp_path / "b" / "bundle.json").read_text())
    assert not Bundle.open(b.root).has_reference


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda m: m["conventions"].update(motion="pixels_previous_minus_current"), "conventions"),
        (lambda m: m["layers"].remove("roughness"), "layers"),
        (lambda m: m.update(version=2), "version"),
        (lambda m: m["frames"][0].update(file="frames/0.exr"), "frames"),
    ],
)
def test_schema_rejects_contract_violations(tmp_path, mutate, match):
    make_bundle(tmp_path / "b")
    p = tmp_path / "b" / "bundle.json"
    meta = json.loads(p.read_text())
    mutate(meta)
    p.write_text(json.dumps(meta))
    with pytest.raises(BundleError, match=match):
        Bundle.open(tmp_path / "b")


def test_camera_count_must_match(tmp_path):
    make_bundle(tmp_path / "b")
    p = tmp_path / "b" / "camera.json"
    cams = json.loads(p.read_text())
    cams["frames"].pop()
    p.write_text(json.dumps(cams))
    with pytest.raises(BundleError, match="camera.json has 2 frames"):
        Bundle.open(tmp_path / "b")


def test_frame_content_checks():
    rng = np.random.default_rng(2)
    spec = {"rgb_1spp": 3, "albedo": 3, "depth": 1, "normal": 3, "motion": 2, "roughness": 1}
    check_frame(frame(rng), spec, (H, W))
    bad = frame(rng)
    bad["normal"] *= 0.5
    with pytest.raises(BundleError, match="unit length"):
        check_frame(bad, spec, (H, W))
    bad = frame(rng)
    bad["depth"][3, 3] = -1
    with pytest.raises(BundleError, match="positive"):
        check_frame(bad, spec, (H, W))
    bad = frame(rng)
    del bad["motion"]
    with pytest.raises(BundleError, match="missing"):
        check_frame(bad, spec, (H, W))
    bad = frame(rng)
    bad["albedo"][0, 0, 0] = np.nan
    with pytest.raises(BundleError, match="non-finite"):
        check_frame(bad, spec, (H, W))


def test_writer_enforces_order_and_consistent_references(tmp_path):
    rng = np.random.default_rng(3)
    b = Bundle.create(
        tmp_path / "b",
        producer={"name": "t", "version": "0"},
        resolution=(W, H),
        fps=24,
        cameras=[cam(), cam()],
    )
    with pytest.raises(BundleError, match="in order"):
        b.write_frame(1, frame(rng))
    b.write_frame(0, frame(rng), {"rgb": np.ones((H, W, 3))})
    b.write_frame(1, frame(rng))
    with pytest.raises(BundleError, match="every frame has a reference"):
        b.finalize()
    with pytest.raises(BundleError, match="already holds"):
        make_bundle(tmp_path / "c")
        Bundle.create(
            tmp_path / "c", producer={"name": "t", "version": "0"}, resolution=(W, H), fps=24, cameras=[]
        )


# --- transforms ------------------------------------------------------------------------------------


def test_tonemap_range_monotone_and_invertible():
    x = torch.logspace(-4, 2, 200).view(1, 1, 200).expand(3, 1, 200)
    m = T.tonemap(x)
    assert m.min() >= -1 and m.max() <= 1
    assert (m[0, 0, 1:] > m[0, 0, :-1]).all()
    torch.testing.assert_close(T.inverse_tonemap(m), x, rtol=2e-4, atol=1e-6)
    torch.testing.assert_close(T.inverse_tonemap(T.tonemap(x, 2.0), 2.0), x, rtol=2e-4, atol=1e-6)
    assert float(T.tonemap(torch.zeros(1))) == -1.0


def test_srgb_pair_is_inverse():
    y = torch.linspace(0, 1, 101)
    torch.testing.assert_close(T.srgb_oetf(T.srgb_eotf(y)), y, atol=1e-6, rtol=0)


def test_firefly_clamp_only_touches_outliers_and_keeps_hue():
    x = torch.full((3, 32, 32), 0.5)
    x[:, 4, 4] = torch.tensor([200.0, 100.0, 50.0])
    y = T.clamp_fireflies(x, quantile=0.99)
    assert torch.equal(y[:, 10, 10], x[:, 10, 10])
    assert T.luminance(y)[0, 4, 4] < 1.0
    ratio = y[:, 4, 4] / x[:, 4, 4]
    torch.testing.assert_close(ratio, ratio[:1].expand(3))
    assert T.clamp_fireflies(x[None].expand(2, -1, -1, -1)).shape == (2, 3, 32, 32)


def test_depth_to_model_range_and_background():
    d = torch.tensor([[[1.0, 2.0], [4.0, float("inf")]]])
    m = T.depth_to_model(d)
    assert m.min() == -1 and m[0, 1, 1] == 1
    torch.testing.assert_close(m[0, 0, 1], torch.tensor(0.0))  # log-midpoint of 1 and 4
    assert torch.equal(T.albedo_to_model(torch.zeros(3, 1, 1)), -torch.ones(3, 1, 1))

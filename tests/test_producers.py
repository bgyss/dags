"""Cycles producer: raw Blender layer normalization (synthetic) and a real tiny render (marker `blender`)."""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from dags.data.bundle import Bundle, Camera
from dags.data.checks import warp_check
from dags.producers import cycles

H, W = 8, 10
# OpenCV world->camera of a Blender camera at the origin looking down world -Z (Blender's default axes).
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def raw_layers(rng):
    vec = rng.normal(size=(H, W, 4)).astype(np.float32)
    normal = np.zeros((H, W, 3), np.float32)
    normal[..., 2] = 1.0  # world +Z: faces this camera
    normal[0, 0] = 0.0  # averaged-out normal on a hit pixel
    depth = np.full((H, W, 1), 3.0, np.float32)
    depth[-1, -1] = 1e10
    gt = {
        "Combined": rng.exponential(1, (H, W, 4)).astype(np.float32),
        "Depth": depth,
        "Normal": normal,
        "Vector": vec,
        "Denoising Albedo": rng.uniform(0, 1, (H, W, 3)).astype(np.float32),
        "roughness": rng.uniform(-0.1, 1.1, (H, W, 1)).astype(np.float32),
        "Object Index": np.ones((H, W, 1), np.float32),
    }
    return {"Combined": rng.exponential(1, (H, W, 4)).astype(np.float32)}, gt


def test_normalize_frame_conventions():
    one, gt = raw_layers(np.random.default_rng(0))
    layers, ref = cycles.normalize_frame(one, gt, Camera(10, 10, W / 2, H / 2, GL_TO_CV))
    # Blender Vector.XY is (prev - cur) with +Y up -> bundle motion (cur - prev, +Y down) = (-X, +Y).
    np.testing.assert_array_equal(layers["motion"][..., 0], -gt["Vector"][..., 0])
    np.testing.assert_array_equal(layers["motion"][..., 1], gt["Vector"][..., 1])
    assert np.isinf(layers["depth"][-1, -1, 0]) and (layers["depth"][:-1] == 3.0).all()
    # World +Z normal -> OpenCV camera -Z (towards the viewer); background normal zero; degenerate -> -Z.
    np.testing.assert_allclose(layers["normal"][1, 1], [0, 0, -1])
    np.testing.assert_allclose(layers["normal"][0, 0], [0, 0, -1])
    np.testing.assert_array_equal(layers["normal"][-1, -1], [0, 0, 0])
    assert layers["roughness"].min() >= 0 and layers["roughness"].max() <= 1
    np.testing.assert_array_equal(layers["rgb_1spp"], one["Combined"][..., :3])
    np.testing.assert_array_equal(ref["rgb"], gt["Combined"][..., :3])


def test_convert_raw_writes_a_valid_bundle(tmp_path):
    import OpenEXR

    rng = np.random.default_rng(1)
    raw = tmp_path / "raw"
    for kind in ("1spp", "gt"):
        (raw / kind).mkdir(parents=True)
    n = 2
    for i in range(n):
        one, gt = raw_layers(rng)
        for kind, layers in (("1spp", one), ("gt", gt)):
            parts = []
            for name, a in layers.items():
                sufs = {
                    1: "Z" if name == "Depth" else "X",
                    3: "XYZ" if name == "Normal" else "RGB",
                    4: "XYZW" if name == "Vector" else "RGBA",
                }[a.shape[-1]]
                chans = {f"ViewLayer.{name}.{s}": np.ascontiguousarray(a[..., j]) for j, s in enumerate(sufs)}
                parts.append(OpenEXR.Part({"type": OpenEXR.scanlineimage}, chans, name=f"ViewLayer.{name}"))
            with OpenEXR.File(parts) as f:
                f.write(str(raw / kind / f"{i:04d}.exr"))
    cam = Camera(10, 10, W / 2, H / 2, GL_TO_CV).to_json()
    (raw / "camera.json").write_text(json.dumps({"frames": [cam] * n}))
    (raw / "raw.json").write_text(
        json.dumps({"blender_version": "5.3.0", "resolution": [W, H], "fps": 24.0, "frames": n})
    )
    cycles.convert_raw(raw, tmp_path / "bundle")
    b = Bundle.open(tmp_path / "bundle")
    assert len(b) == n and b.has_reference and "object_id" in b.layers
    assert b.meta["producer"]["version"] == "blender-5.3.0"
    b.frame(1)


def _blender() -> str | None:
    try:
        return cycles.blender_executable()
    except FileNotFoundError:
        return None


@pytest.mark.blender
@pytest.mark.skipif(_blender() is None, reason="no Blender (set DAGS_BLENDER)")
def test_real_blender_render_matches_conventions(tmp_path):
    """Tiny procedural render: motion must equal the camera-derived flow and normals must face the camera."""
    raw = tmp_path / "raw"
    cycles.render_raw(
        raw, frames=3, res=(64, 48), gt_spp=4, motion="fast", device=os.environ.get("DAGS_TEST_DEVICE", "GPU")
    )
    b = cycles.convert_raw(raw, tmp_path / "bundle")
    b = Bundle.open(b.root)
    s = warp_check(b)["summary"]
    assert s["mean_motion_px"] > 0.3, "camera did not move"
    assert s["motion_vs_camera_epe_px"] < 0.02
    f = b.frame(1)
    hit = np.isfinite(f["depth"][..., 0])
    k = b.cameras[1].K
    v, u = np.mgrid[0:48, 0:64] + 0.5
    rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], -1)
    facing = (f["normal"] * rays).sum(-1)[hit]
    assert (facing < 0).mean() > 0.99
    assert f["roughness"].min() >= 0 and f["roughness"].max() <= 1 and np.unique(f["roughness"]).size > 3
    assert torch.isfinite(torch.as_tensor(f["rgb_1spp"])).all()
    shutil.rmtree(raw)
    assert Path(b.root, "bundle.json").exists()


def test_infinigen_plan_splits_by_scene_and_resumes(tmp_path):
    from dags.data import infinigen

    a = argparse.Namespace(
        infinigen=tmp_path,
        infinigen_python="py",
        out=tmp_path / "o",
        scenes=10,
        seqs=2,
        frames=8,
        res=64,
        spp=4,
        first_seed=0,
        eval_every=5,
    )
    jobs = infinigen.plan(a)
    assert len(jobs) == 10 * 3
    bundles = [str(d) for _, d in jobs if d.name == "bundle.json"]
    evals = {Path(b).parent.name[:5] for b in bundles if "/eval/" in b}
    assert evals == {"00004", "00009"}  # whole scenes held out, never split across train/eval
    assert {Path(b).parent.name[:5] for b in bundles if "/train/" in b}.isdisjoint(evals)


def test_fetch_scenes_verifies_checksum_and_refuses_zip_slip(tmp_path):
    import hashlib
    import zipfile

    from dags.data.fetch_scenes import fetch

    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("room.obj", "v 0 0 0\n")
    digest = hashlib.sha256(good.read_bytes()).hexdigest()
    out = fetch(
        "room", {"url": good.as_uri(), "sha256": digest, "file": "room/room.obj"}, root=tmp_path / "s"
    )
    assert out.read_text() == "v 0 0 0\n"
    with pytest.raises(RuntimeError, match="sha256"):
        fetch(
            "other", {"url": good.as_uri(), "sha256": "0" * 64, "file": "other/room.obj"}, root=tmp_path / "s"
        )
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../escape.obj", "x")
    d = hashlib.sha256(evil.read_bytes()).hexdigest()
    with pytest.raises(RuntimeError, match="unsafe"):
        fetch("evil", {"url": evil.as_uri(), "sha256": d, "file": "evil/x.obj"}, root=tmp_path / "s")
    assert not (tmp_path / "s" / "escape.obj").exists()


def test_scene_registry_keeps_eval_geometry_out_of_training():
    import yaml

    scenes = yaml.safe_load(cycles.SCENES_YAML.read_text())
    train = {c["file"] for c in scenes.values() if c.get("split") == "train" and "file" in c}
    evals = {n: c for n, c in scenes.items() if c.get("split") == "eval"}
    assert {"fireplace_room", "sibenik", "conference", "salle_de_bain", "fireplace_room_glossy"} <= set(evals)
    for name, c in evals.items():
        assert c["file"] not in train, f"{name} reuses training geometry {c['file']}"
    for name, c in scenes.items():
        assert "license" in c, name
        if "url" in c:
            assert len(c["sha256"]) == 64, name


OVERRIDE_PROBE = """
import json, sys
sys.path.insert(0, sys.argv[-2])
import bpy
import cycles_bpy

def make(name):
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = nt.nodes.new("ShaderNodeTexNoise")
    nt.links.new(tex.outputs["Fac"], bsdf.inputs["Roughness"])
    nt.links.new(tex.outputs["Fac"], bsdf.inputs["Alpha"])
    return bsdf

floor, glass, wall = make("room:Floor"), make("staklo_plavo"), make("Wall")
cycles_bpy._override_materials({
    "opaque_materials": ["*"],
    "transparent_materials": ["staklo"],
    "gloss": [{"materials": ["Floor"], "roughness": 0.05, "specular": 0.6},
              {"materials": ["Wall"], "roughness": 0.01, "metallic": 1.0, "color": [0.9, 0.8, 0.7]}],
})
out = {}
for key, b in (("floor", floor), ("glass", glass), ("wall", wall)):
    i = b.inputs
    out[key] = dict(
        rough=i["Roughness"].default_value, rough_linked=i["Roughness"].is_linked,
        alpha=i["Alpha"].default_value, alpha_linked=i["Alpha"].is_linked,
        spec=i["Specular IOR Level"].default_value, metal=i["Metallic"].default_value,
        color=list(i["Base Color"].default_value)[:3],
    )
open(sys.argv[-1], "w").write(json.dumps(out))
"""


@pytest.mark.blender
@pytest.mark.skipif(_blender() is None, reason="no Blender (set DAGS_BLENDER)")
def test_material_overrides_in_blender(tmp_path):
    import subprocess

    script, out = tmp_path / "probe.py", tmp_path / "out.json"
    script.write_text(OVERRIDE_PROBE)
    bpy_dir = str(cycles.BPY_SCRIPT.parent)
    r = subprocess.run(
        [
            _blender(),
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
            "--",
            bpy_dir,
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    got = json.loads(out.read_text())
    assert got["floor"]["rough"] == pytest.approx(0.05) and not got["floor"]["rough_linked"]
    assert got["floor"]["spec"] == pytest.approx(0.6)
    assert got["floor"]["alpha"] == 1.0 and not got["floor"]["alpha_linked"]  # opaque wins
    assert got["glass"]["alpha"] == 0.0 and not got["glass"]["alpha_linked"]  # transparent after opaque
    assert got["glass"]["rough_linked"]  # no gloss spec matched: texture link kept
    assert got["wall"]["metal"] == 1.0 and got["wall"]["rough"] == pytest.approx(0.01)
    assert got["wall"]["color"] == pytest.approx([0.9, 0.8, 0.7])

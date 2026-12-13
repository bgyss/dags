"""Blender-side half of the Cycles producer. Runs *inside* Blender, so stdlib + bpy + numpy only.

    blender -b [scene.blend] --factory-startup --python dags/producers/cycles_bpy.py -- \
        --raw OUT --frames 16 --res 512 --gt-spp 1024 --motion slow --seed 0 [--procedural]

For every frame it renders twice with identical settings except samples and seed:
  OUT/1spp/NNNN.exr  1 sample, seed = seed*100003 + frame (a fresh seed per frame), no denoiser
  OUT/gt/NNNN.exr    --gt-spp samples, fixed seed, no denoiser, plus the auxiliary passes
and writes OUT/raw.json (settings, Blender version) and OUT/camera.json (per-frame intrinsics and
world->camera in the OpenCV convention). The Python adapter (`dags.producers.cycles`) normalizes these
raw Blender EXRs into a `dags-frame-bundle`. Keeping the conversion outside Blender keeps it testable.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Vector

MOTION = {
    # per-frame step scale: (translation metres, rotation degrees)
    "static": (0.0, 0.0),
    "slow": (0.015, 0.25),
    "fast": (0.08, 1.5),
}


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="cycles_bpy")
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--res", type=int, nargs="+", default=[512])
    p.add_argument("--gt-spp", type=int, default=1024)
    p.add_argument("--motion", choices=sorted(MOTION), default="slow")
    p.add_argument("--motion-scale", type=float, default=1.0, help="multiplies the preset's step sizes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--gt-seed", type=int, default=7919, help="sampling seed of the converged render (fixed per sequence)"
    )
    p.add_argument("--procedural", action="store_true", help="build the procedural test room")
    p.add_argument("--obj", type=Path, help="import this OBJ (+MTL) into an empty scene")
    p.add_argument("--setup", default="{}", help="JSON: camera / sun / sky / emission_scale overrides")
    p.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    p.add_argument("--keep-camera-animation", action="store_true")
    return p.parse_args(argv)


# --- procedural scene --------------------------------------------------------------------------------


def _material(name: str, build) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    build(nt, bsdf)
    return mat


def _tex(nt, kind: str, scale: float, **inputs):
    node = nt.nodes.new(kind)
    if "Scale" in node.inputs:
        node.inputs["Scale"].default_value = scale
    for k, v in inputs.items():
        node.inputs[k].default_value = v
    return node


def build_procedural_room() -> None:
    """A deterministic textured interior: high-frequency textures (to stress the warp check),
    glossy and rough materials (to exercise the roughness AOV), area light plus a warm point light."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    def floor(nt, bsdf):
        chk = _tex(nt, "ShaderNodeTexChecker", 12.0)
        chk.inputs["Color1"].default_value = (0.75, 0.70, 0.62, 1)
        chk.inputs["Color2"].default_value = (0.25, 0.18, 0.12, 1)
        nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.35

    def wall(nt, bsdf):
        brick = _tex(nt, "ShaderNodeTexBrick", 6.0)
        brick.inputs["Color1"].default_value = (0.55, 0.22, 0.15, 1)
        brick.inputs["Color2"].default_value = (0.40, 0.16, 0.10, 1)
        brick.inputs["Mortar"].default_value = (0.8, 0.8, 0.78, 1)
        nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.9

    def ceiling(nt, bsdf):
        bsdf.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1)
        bsdf.inputs["Roughness"].default_value = 0.8

    def metal(nt, bsdf):
        bsdf.inputs["Base Color"].default_value = (0.9, 0.75, 0.4, 1)
        bsdf.inputs["Metallic"].default_value = 1.0
        bsdf.inputs["Roughness"].default_value = 0.15

    def noisy(nt, bsdf):
        noise = _tex(nt, "ShaderNodeTexNoise", 18.0)
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (0.05, 0.2, 0.45, 1)
        ramp.color_ramp.elements[1].color = (0.7, 0.85, 0.9, 1)
        nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        # Roughness driven by a texture: the AOV must follow the link, not the default value.
        nt.links.new(noise.outputs["Fac"], bsdf.inputs["Roughness"])

    def wave(nt, bsdf):
        w = _tex(nt, "ShaderNodeTexWave", 4.0)
        nt.links.new(w.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.5

    mats = {
        k: _material(k, f)
        for k, f in dict(floor=floor, wall=wall, ceiling=ceiling, metal=metal, noisy=noisy, wave=wave).items()
    }

    def add(obj_op, mat, **kw):
        obj_op(**kw)
        obj = bpy.context.active_object
        obj.data.materials.append(mats[mat])
        return obj

    w, d, h = 6.0, 7.0, 3.0
    add(bpy.ops.mesh.primitive_plane_add, "floor", size=1, location=(0, 0, 0)).scale = (w, d, 1)
    add(
        bpy.ops.mesh.primitive_plane_add, "ceiling", size=1, location=(0, 0, h), rotation=(math.pi, 0, 0)
    ).scale = (
        w,
        d,
        1,
    )
    for loc, rot, sc in [
        ((0, d / 2, h / 2), (math.pi / 2, 0, 0), (w, h, 1)),
        ((0, -d / 2, h / 2), (-math.pi / 2, 0, 0), (w, h, 1)),
        ((w / 2, 0, h / 2), (0, -math.pi / 2, 0), (h, d, 1)),
        ((-w / 2, 0, h / 2), (0, math.pi / 2, 0), (h, d, 1)),
    ]:
        add(bpy.ops.mesh.primitive_plane_add, "wall", size=1, location=loc, rotation=rot).scale = sc
    add(
        bpy.ops.mesh.primitive_uv_sphere_add,
        "metal",
        radius=0.5,
        location=(-0.9, 1.2, 0.5),
        segments=64,
        ring_count=32,
    )
    bpy.ops.object.shade_smooth()
    add(bpy.ops.mesh.primitive_cube_add, "noisy", size=0.8, location=(0.8, 1.6, 0.4), rotation=(0, 0, 0.5))
    add(bpy.ops.mesh.primitive_cylinder_add, "wave", radius=0.3, depth=1.4, location=(1.6, 0.4, 0.7))
    add(
        bpy.ops.mesh.primitive_plane_add,
        "wave",
        size=1.2,
        location=(0, d / 2 - 0.01, 1.6),
        rotation=(math.pi / 2, 0, 0),
    )

    bpy.ops.object.light_add(type="AREA", location=(0, 0.5, h - 0.05))
    area = bpy.context.active_object
    area.data.energy = 600.0
    area.data.size = 1.5
    bpy.ops.object.light_add(type="POINT", location=(-2.0, -1.5, 2.2))
    pt = bpy.context.active_object
    pt.data.energy = 150.0
    pt.data.color = (1.0, 0.8, 0.6)

    bpy.ops.object.camera_add(location=(0.0, -2.6, 1.4), rotation=(math.radians(84), 0, 0))
    scene.camera = bpy.context.active_object
    scene.camera.data.lens = 28.0
    world = bpy.data.worlds.new("World")
    if bpy.app.version < (5, 0, 0):
        world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    scene.world = world


# --- imported scenes and per-scene setup -------------------------------------------------------------


def import_obj(path: Path, scale: float = 1.0) -> list[str]:
    """Import an OBJ+MTL into an empty scene (scaled by `scale` to metres); relink textures whose MTL
    paths use backslashes or differ in case. Returns the names of images that still could not be found."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=str(path), global_scale=scale)
    root = path.parent
    index = {f.name.lower(): f for f in root.rglob("*") if f.is_file()}
    missing = []
    for img in bpy.data.images:
        if img.source != "FILE":
            continue
        fp = Path(bpy.path.abspath(img.filepath))
        if fp.exists():
            continue
        cand = index.get(img.filepath.replace("\\", "/").split("/")[-1].lower())
        if cand is None:
            missing.append(img.filepath)
            continue
        img.filepath = str(cand)
        img.reload()
    return missing


def _look_at(cam, location, target) -> None:
    cam.location = Vector(location)
    direction = Vector(target) - Vector(location)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler("XYZ")


def apply_setup(scene, setup: dict) -> None:
    if "camera" in setup:
        c = setup["camera"]
        if scene.camera is None:
            bpy.ops.object.camera_add()
            scene.camera = bpy.context.active_object
        _look_at(scene.camera, c["location"], c["look_at"])
        scene.camera.data.lens = c.get("lens", 28.0)
        scene.camera.data.sensor_width = c.get("sensor_width", 36.0)
        scene.camera.data.clip_start = c.get("clip_start", 0.05)
    if "sun" in setup:
        s = setup["sun"]
        bpy.ops.object.light_add(type="SUN")
        sun = bpy.context.active_object
        el, az = math.radians(s["elevation_deg"]), math.radians(s["azimuth_deg"])
        # The sun shines *from* (azimuth, elevation): point its -Z along the opposite direction.
        toward = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        sun.rotation_euler = (-toward).to_track_quat("-Z", "Y").to_euler("XYZ")
        sun.data.energy = s.get("strength", 5.0)
        sun.data.angle = math.radians(s.get("angle_deg", 1.0))
        sun.data.color = s.get("color", (1.0, 0.95, 0.88))
    if "sky" in setup:
        k = setup["sky"]
        world = scene.world or bpy.data.worlds.new("World")
        scene.world = world
        bg = world.node_tree.nodes.get("Background")
        bg.inputs["Color"].default_value = (*k.get("color", (0.6, 0.75, 1.0)), 1.0)
        bg.inputs["Strength"].default_value = k.get("strength", 1.0)
    for spec in setup.get("lights", []):
        bpy.ops.object.light_add(type=spec.get("type", "POINT"), location=spec["location"])
        light = bpy.context.active_object
        light.data.energy = spec.get("energy", 100.0)
        light.data.color = spec.get("color", (1.0, 1.0, 1.0))
        if "size" in spec:
            light.data.size = spec["size"]  # AREA: edge length; POINT: radius via shadow_soft_size
        if "radius" in spec:
            light.data.shadow_soft_size = spec["radius"]
        if "look_at" in spec:
            d = Vector(spec["look_at"]) - Vector(spec["location"])
            light.rotation_euler = d.to_track_quat("-Z", "Y").to_euler("XYZ")
    _override_materials(setup)
    if "emission_scale" in setup:
        for mat in bpy.data.materials:
            for n in mat.node_tree.nodes if mat.node_tree else []:
                if n.type == "BSDF_PRINCIPLED":
                    n.inputs["Emission Strength"].default_value *= setup["emission_scale"]
    # matrix_world is stale until the depsgraph updates; animate_camera reads it.
    bpy.context.view_layer.update()


def _principled(mat):
    nt = mat.node_tree
    return [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"] if nt else []


def _matches(name: str, patterns) -> bool:
    return any(p == "*" or p.lower() in name.lower() for p in patterns)


def _override_materials(setup: dict) -> None:
    """Material overrides for imported scenes, applied in this order.

    opaque_materials: [substrings or "*"]. Alpha 1 and no transmission. Blender's OBJ importer reads
        some MTLs (e.g. "Tr 0" in Sibenik) as see-through.
    transparent_materials: [substrings]. Alpha 0, so light passes straight through, e.g. window glass
        that the importer turns opaque black.
    gloss: one spec or a list of {materials: [substrings or "*"], roughness, specular, metallic, color}.
        Unlinks any roughness texture and sets a constant roughness, so held-out scenes can carry glossy
        reflections that OBJ/MTL (Ns) imports lose. The roughness AOV reads the same input.
    """
    gloss = setup.get("gloss", [])
    gloss = [gloss] if isinstance(gloss, dict) else gloss
    opaque = setup.get("opaque_materials", [])
    clear = setup.get("transparent_materials", [])

    def force(mat, bsdf, key, value):
        for link in list(bsdf.inputs[key].links):
            mat.node_tree.links.remove(link)
        bsdf.inputs[key].default_value = value

    for mat in bpy.data.materials:
        for bsdf in _principled(mat):
            if _matches(mat.name, opaque):
                force(mat, bsdf, "Alpha", 1.0)
                force(mat, bsdf, "Transmission Weight", 0.0)
            if _matches(mat.name, clear):
                force(mat, bsdf, "Alpha", 0.0)
            for spec in gloss:
                if not _matches(mat.name, spec.get("materials", ["*"])):
                    continue
                force(mat, bsdf, "Roughness", spec.get("roughness", 0.08))
                if "specular" in spec:
                    force(mat, bsdf, "Specular IOR Level", spec["specular"])
                if "metallic" in spec:
                    force(mat, bsdf, "Metallic", spec["metallic"])
                if "color" in spec:  # e.g. a mirror whose MTL Kd is black
                    force(mat, bsdf, "Base Color", (*spec["color"], 1.0))


# --- render configuration ------------------------------------------------------------------------------


def configure_device(scene, want: str) -> str:
    scene.render.engine = "CYCLES"
    if want == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
            try:
                prefs.compute_device_type = backend
            except TypeError:
                continue
            prefs.get_devices()
            gpus = [dev for dev in prefs.devices if dev.type != "CPU"]
            if gpus:
                for dev in prefs.devices:
                    dev.use = dev.type != "CPU"
                scene.cycles.device = "GPU"
                return backend
    scene.cycles.device = "CPU"
    return "CPU"


def add_roughness_aov(view_layer) -> list[str]:
    """Write the Principled BSDF roughness (following any link) to a VALUE AOV named `roughness`.
    Materials without a Principled BSDF write 1.0 (treated as diffuse); returns their names."""
    if "roughness" not in view_layer.aovs:
        aov = view_layer.aovs.add()
        aov.name = "roughness"
        aov.type = "VALUE"
    fallback = []
    for mat in bpy.data.materials:
        if mat.node_tree is None:
            fallback.append(mat.name)
            continue
        nt = mat.node_tree
        out = nt.nodes.new("ShaderNodeOutputAOV")
        out.aov_name = "roughness"
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            out.inputs["Value"].default_value = 1.0
            fallback.append(mat.name)
            continue
        rin = bsdf.inputs["Roughness"]
        if rin.is_linked:
            nt.links.new(rin.links[0].from_socket, out.inputs["Value"])
        else:
            out.inputs["Value"].default_value = rin.default_value
    return fallback


def configure_passes(scene) -> dict:
    vl = scene.view_layers[0]
    vl.use_pass_combined = True
    vl.use_pass_z = True
    vl.use_pass_normal = True
    vl.use_pass_vector = True
    vl.use_pass_object_index = True
    vl.cycles.denoising_store_passes = True  # "Denoising Albedo": the albedo OIDN uses
    for i, obj in enumerate(o for o in scene.objects if o.type == "MESH"):
        obj.pass_index = i + 1
    fallback = add_roughness_aov(vl)

    r = scene.render
    r.use_motion_blur = False  # required for the Vector pass
    if hasattr(r.image_settings, "media_type"):  # Blender 5.x
        r.image_settings.media_type = "MULTI_LAYER_IMAGE"
        r.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    else:
        r.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    r.image_settings.color_depth = "32"
    r.image_settings.exr_codec = "ZIP"
    r.film_transparent = False
    c = scene.cycles
    c.use_denoising = False
    c.use_adaptive_sampling = False
    c.use_animated_seed = False
    return {"aov_fallback_materials": fallback}


# --- camera path --------------------------------------------------------------------------------------


def _catmull_rom(p0, p1, p2, p3, t):
    t2, t3 = t * t, t * t * t
    return 0.5 * (
        (2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
    )


def animate_camera(cam, frames: int, motion: str, seed: int, first: int, scale: float = 1.0) -> None:
    """Smooth random path around the camera's current pose. Keys every frame from first-1 to
    first+frames so the Vector pass (which looks one frame back and forward) sees the same path."""
    step_t, step_r = (v * scale for v in MOTION[motion])
    rng = random.Random(seed)
    base_loc = cam.matrix_world.to_translation()
    base_rot = cam.matrix_world.to_euler("XYZ")
    span = 8  # frames between control points
    n_ctrl = frames // span + 4

    def ctrl(scale):
        pts, acc = [], 0.0
        for _ in range(n_ctrl):
            pts.append(acc)
            acc += rng.uniform(-1, 1) * scale * span
        return pts

    tx, ty, tz = ctrl(step_t), ctrl(step_t), ctrl(step_t * 0.4)
    rx, rz = ctrl(math.radians(step_r) * 0.5), ctrl(math.radians(step_r))
    cam.animation_data_clear()
    for f in range(first - 1, first + frames + 1):
        u = (f - first + 1) / span
        k = min(int(u), n_ctrl - 4)
        t = u - k

        def ev(c, k=k, t=t):
            return _catmull_rom(c[k], c[k + 1], c[k + 2], c[k + 3], t)

        cam.location = base_loc + Vector((ev(tx), ev(ty), ev(tz)))
        cam.rotation_euler = Euler((base_rot.x + ev(rx), base_rot.y, base_rot.z + ev(rz)), "XYZ")
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)
    for fc in cam.animation_data.action.fcurves if hasattr(cam.animation_data.action, "fcurves") else []:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"


GL_TO_CV = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))


def camera_record(scene, w: int, h: int) -> dict:
    cam = scene.camera
    dg = bpy.context.evaluated_depsgraph_get()
    P = cam.calc_matrix_camera(dg, x=w, y=h, scale_x=1.0, scale_y=1.0)
    m = cam.matrix_world.normalized()
    w2c = GL_TO_CV @ m.inverted()
    return {
        "fx": P[0][0] * w / 2,
        "fy": P[1][1] * h / 2,
        "cx": w / 2 * (1 - P[0][2]),
        "cy": h / 2 * (1 + P[1][2]),
        "world_to_camera": [list(row) for row in w2c],
    }


def main() -> None:
    args = parse_args()
    missing_textures: list[str] = []
    if args.procedural:
        build_procedural_room()
    elif args.obj:
        missing_textures = import_obj(args.obj, scale=json.loads(args.setup).get("scale", 1.0))
    scene = bpy.context.scene
    setup = json.loads(args.setup)
    apply_setup(scene, setup)
    w, h = (args.res[0], args.res[0]) if len(args.res) == 1 else args.res[:2]
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    backend = configure_device(scene, args.device)
    pass_info = configure_passes(scene)
    if scene.camera is None:
        raise SystemExit("scene has no camera")
    first = scene.frame_start
    if not args.keep_camera_animation:
        animate_camera(scene.camera, args.frames, args.motion, args.seed, first, args.motion_scale)

    raw = args.raw
    (raw / "1spp").mkdir(parents=True, exist_ok=True)
    (raw / "gt").mkdir(parents=True, exist_ok=True)
    cams = []
    for i in range(args.frames):
        scene.frame_set(first + i)
        cams.append(camera_record(scene, w, h))
        for kind, spp, seed in (("1spp", 1, args.seed * 100003 + i), ("gt", args.gt_spp, args.gt_seed)):
            scene.cycles.samples = spp
            scene.cycles.seed = seed
            scene.render.filepath = str(raw / kind / f"{i:04d}.exr")
            bpy.ops.render.render(write_still=True)
        print(f"[cycles_bpy] frame {i + 1}/{args.frames}", flush=True)

    (raw / "camera.json").write_text(json.dumps({"frames": cams}, indent=1))
    c = scene.cycles
    meta = {
        "blender_version": bpy.app.version_string,
        "blend_file": bpy.data.filepath or ("procedural" if args.procedural else str(args.obj or "")),
        "setup": setup,
        "missing_textures": missing_textures,
        "device": backend,
        "resolution": [w, h],
        "frames": args.frames,
        "frame_start": first,
        "fps": scene.render.fps / scene.render.fps_base,
        "gt_spp": args.gt_spp,
        "motion": args.motion if not args.keep_camera_animation else "scene",
        "motion_scale": args.motion_scale,
        "seed": args.seed,
        "gt_seed": args.gt_seed,
        "max_bounces": c.max_bounces,
        "sample_clamp_direct": c.sample_clamp_direct,
        "sample_clamp_indirect": c.sample_clamp_indirect,
        "filter_width": c.filter_width,
        "view_transform_ignored": scene.view_settings.view_transform,
        **pass_info,
    }
    (raw / "raw.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

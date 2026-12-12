"""Runs inside Blender: denoise one frame with the compositor's Denoise node (Intel Open Image Denoise).

    blender -b --factory-startup --python oidn_bpy.py -- \\
        --color c.exr --albedo a.exr --normal n.exr --out o.exr

Inputs are plain RGB EXRs (scene-linear colour; albedo and normal are read as non-colour data). Uses the
HDR mode and the "Accurate" prefilter, which denoises the auxiliary buffers too (they come from a converged
render here, but the setting matches how the baseline is normally run). stdlib + bpy only.
"""

import argparse
import sys

import bpy


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    for k in ("color", "albedo", "normal", "out"):
        ap.add_argument(f"--{k}", required=k in ("color", "out"))
    ap.add_argument("--prefilter", default="Accurate")
    args = ap.parse_args(argv)

    scene = bpy.context.scene
    imgs = {}
    for k in ("color", "albedo", "normal"):
        path = getattr(args, k)
        if path:
            im = bpy.data.images.load(path)
            if k != "color":
                im.colorspace_settings.name = "Non-Color"
            imgs[k] = im
    w, h = imgs["color"].size

    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = w, h, 100
    scene.render.use_compositing = True
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGB"
    if scene.camera is None:
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        scene.collection.objects.link(cam)
        scene.camera = cam

    ng = bpy.data.node_groups.new("dags_oidn", "CompositorNodeTree")
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    den = ng.nodes.new("CompositorNodeDenoise")
    den.inputs["HDR"].default_value = True
    den.inputs["Prefilter"].default_value = args.prefilter  # menu: None | Fast | Accurate
    for k, socket in (("color", "Image"), ("albedo", "Albedo"), ("normal", "Normal")):
        if k in imgs:
            node = ng.nodes.new("CompositorNodeImage")
            node.image = imgs[k]
            ng.links.new(node.outputs["Image"], den.inputs[socket])
    out = ng.nodes.new("NodeGroupOutput")
    ng.links.new(den.outputs["Image"], out.inputs[0])
    scene.compositing_node_group = ng

    scene.render.filepath = args.out
    bpy.ops.render.render(write_still=True)


main()

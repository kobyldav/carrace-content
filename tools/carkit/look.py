"""Pictures of a finished car for checking, rendered with Blender's Cycles (pip install bpy).

Usage: python -m carkit.look <car.zip or body.glb> <picture.jpg> <view> [...]
Views: front34, rear34, side, front, rear, top, cockpit, low34, wheel, dash or "x,y,z:x,y,z[:lens]" (from:to).
"""
import sys
import tempfile
import zipfile
from pathlib import Path

VIEWS = {
    "front34": ((-3.6, 1.35, -4.6), (0, 0.52, -0.1), 50), "rear34": ((3.5, 1.5, 4.7), (0, 0.55, 0.1), 50), "side": ((-9, 0.75, 0), (0, 0.6, 0), 68),
    "front": ((0, 0.8, -9), (0, 0.6, 0), 120), "rear": ((0, 0.8, 9), (0, 0.6, 0), 120), "top": ((0.001, 11, 0), (0, 0, 0), 72),
    "low34": ((-2.6, 0.45, -3.9), (-0.1, 0.5, -0.4), 42), "wheel": ((-2.2, 0.5, -1.7), (-0.8, 0.36, -1.23), 60),
    "rearlow": ((2.2, 0.5, 4.0), (0.1, 0.5, 0.6), 42),
}


def main():
    import bpy
    from mathutils import Vector
    source, picture, views = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    size, samples = (960, 540), int(__import__('os').environ.get('SAMPLES', 12))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if source.suffix == ".zip":
        folder = Path(tempfile.mkdtemp())
        with zipfile.ZipFile(source) as z:
            z.extract("body.glb", folder)
        source = folder / "body.glb"
    bpy.ops.import_scene.gltf(filepath=str(source))
    scene = bpy.context.scene
    objects = [o for o in scene.objects if o.type == "MESH"]
    low = min((o.matrix_world @ Vector(c)).z for o in objects for c in o.bound_box)
    eye = next((o.matrix_world.translation.copy() for o in scene.objects if o.name.startswith("CarraceCameraEYES")), Vector((-0.35, 0, 0.6)))
    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = "CPU", samples, True
    scene.cycles.max_bounces = 5
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.image_settings.file_format, scene.render.image_settings.quality = "JPEG", 90
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    world = scene.world = bpy.data.worlds.new("w")
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    sky = nodes.new("ShaderNodeTexGradient")
    ramp, coord, mapping = nodes.new("ShaderNodeValToRGB"), nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeSeparateXYZ")
    links.new(coord.outputs["Generated"], mapping.inputs[0])
    links.new(mapping.outputs["Z"], ramp.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.0, (0.16, 0.17, 0.18, 1)
    e[1].position, e[1].color = 0.75, (0.30, 0.42, 0.62, 1)
    dark = e.new(0.02)
    dark.color = (0.05, 0.055, 0.06, 1)
    band = e.new(0.06)
    band.color = (0.85, 0.9, 1.0, 1)
    links.new(ramp.outputs[0], nodes["Background"].inputs[0])
    nodes["Background"].inputs[1].default_value = 0.9
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, low))
    ground = bpy.context.object
    m = bpy.data.materials.new("g")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.09, 0.095, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.7
    ground.data.materials.append(m)
    bpy.ops.object.light_add(type="SUN", rotation=(0.7, 0.35, 0.9))
    bpy.context.object.data.energy, bpy.context.object.data.angle = 3.2, 0.05
    camera = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    camera.data.clip_start = 0.02
    scene.collection.objects.link(camera)
    scene.camera = camera
    to_blender = lambda p: Vector((p[0], -p[2], p[1]))
    made = []
    for i, view in enumerate(views):
        if view in ("cockpit", "dash", "right"):
            a = eye.copy()
            b = a + {"cockpit": Vector((0, 1, -0.10)), "dash": Vector((0.25, 0.8, -0.45)), "right": Vector((1, 0.35, -0.3))}[view]
            lens = 18 if view == "cockpit" else 20
        else:
            if view in VIEWS:
                a, b, lens = VIEWS[view]
            else:
                a, b, *rest = view.split(":")
                a, b, lens = [float(t) for t in a.split(",")], [float(t) for t in b.split(",")], float(rest[0]) if rest else 45
            a, b = to_blender(a), to_blender(b)
            a.z, b.z = a.z + low, b.z + low
        scene.view_settings.exposure = 2.0 if view in ("cockpit", "dash", "right") else 0
        camera.location, camera.data.lens = a, lens
        camera.rotation_euler = (b - a).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(picture.with_suffix("")) + "_%d.jpg" % i
        bpy.ops.render.render(write_still=True)
        made.append(scene.render.filepath)
    from PIL import Image
    columns = 1 if len(made) == 1 else 2
    rows = -(-len(made) // columns)
    page = Image.new("RGB", (size[0] * columns, size[1] * rows))
    for i, name in enumerate(made):
        page.paste(Image.open(name), (i % columns * size[0], i // columns * size[1]))
        Path(name).unlink()
    page.save(picture, quality=88)


if __name__ == "__main__":
    main()

# запуск: blender.exe -b -P blender_import_mesh.py -- <файл> <формат> <префикс_картинок>
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
mesh_path, fmt, out_prefix = argv[0], argv[1], argv[2]

bpy.ops.wm.read_factory_settings(use_empty=True)
if fmt == "stl":
    bpy.ops.wm.stl_import(filepath=mesh_path)
elif fmt == "obj":
    bpy.ops.wm.obj_import(filepath=mesh_path)
elif fmt == "ply":
    bpy.ops.wm.ply_import(filepath=mesh_path)
obj = bpy.context.selected_objects[0]
print("IMPORT_OK name=%s verts=%d faces=%d" %
      (obj.name, len(obj.data.vertices), len(obj.data.polygons)))

# глубина идет по Z, ставим модель вертикально
obj.rotation_euler = (math.radians(90), 0, 0)
bpy.context.view_layer.update()

corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
center = sum(corners, Vector()) / 8.0
span = max((corners[i] - corners[j]).length
           for i in range(8) for j in range(8)) / math.sqrt(3.0)

mat = bpy.data.materials.new("Mat")
mat.use_nodes = True
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.3, 0.45, 0.7, 1.0)
bsdf.inputs["Roughness"].default_value = 0.6
obj.data.materials.append(mat)

cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
bpy.context.scene.collection.objects.link(cam)
bpy.context.scene.camera = cam

light = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", type='SUN'))
light.data.energy = 3.0
light.rotation_euler = (math.radians(35), math.radians(-15), math.radians(25))
bpy.context.scene.collection.objects.link(light)

scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE_NEXT'
scene.render.resolution_x = 1024
scene.render.resolution_y = 768
world = bpy.data.worlds.new("W")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.18, 0.2, 0.24, 1.0)
scene.world = world

views = [
    ("front", Vector((0.0, -2.0 * span, 0.4 * span))),
    ("iso", Vector((1.4 * span, -1.4 * span, 1.0 * span))),
]
for name, offset in views:
    cam.location = center + offset
    cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = "%s_%s.png" % (out_prefix, name)
    bpy.ops.render.render(write_still=True)
    print("RENDERED", scene.render.filepath)

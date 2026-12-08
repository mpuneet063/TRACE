"""
import_run.py: run inside Blender (Scripting workspace, Alt+P).
Reads belt_run.npz and keyframes one copy of the "Orange" object per fruit.
Save your .blend in the same folder as belt_run.npz, or set NPZ to the full path.
"""
import os
import bpy
import numpy as np

NPZ = bpy.path.abspath("//belt_run.npz")     # "//" = the folder of the saved .blend file
R_MASTER = 0.036                             # radius of the master "Orange" object, m

if not os.path.exists(NPZ):
    raise FileNotFoundError(f"{NPZ} not found: save the .blend next to belt_run.npz "
                            "or set NPZ to the full path")

d = np.load(NPZ)
x, z, theta, active, R = d["x"], d["z"], d["theta"], d["active"], d["R"]
n_frames, n_fruit = x.shape

scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start, scene.frame_end = 1, n_frames

master = bpy.data.objects["Orange"]
master.hide_render = master.hide_viewport = True       # keep the master out of shot

# collection for the copies; empty it if the script has been run before
col = bpy.data.collections.get("Fruit")
if col is None:
    col = bpy.data.collections.new("Fruit")
    scene.collection.children.link(col)
for ob in list(col.objects):
    bpy.data.objects.remove(ob, do_unlink=True)

for i in range(n_fruit):
    ob = master.copy()                  # new object sharing the master's mesh and material
    ob.animation_data_clear()
    ob.name = f"orange_{i:02d}"
    col.objects.link(ob)
    s = R[i] / R_MASTER
    ob.scale = (s, s, s)
    ob.rotation_mode = "XYZ"
    for k in range(n_frames):
        f = k + 1
        ob.location = (x[k, i], 0.0, z[k, i])
        ob.rotation_euler = (0.0, -theta[k, i], 0.0)    # sim spin (CCW) -> Blender Y rotation
        hidden = not bool(active[k, i])
        ob.hide_render = hidden
        ob.hide_viewport = hidden
        ob.keyframe_insert("location", frame=f)
        ob.keyframe_insert("rotation_euler", frame=f)
        ob.keyframe_insert("hide_render", frame=f)
        ob.keyframe_insert("hide_viewport", frame=f)

scene.frame_set(1)
print(f"keyframed {n_fruit} oranges over {n_frames} frames from {NPZ}")
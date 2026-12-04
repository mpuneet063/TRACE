"""TRACE: procedural citrus generator (Blender / bpy).

Renders single citrus fruit with randomised variety, colour, peel texture,
defects, lighting, camera and background. Each image's grade label comes
from the defect parameters used to draw it, so labels are exact by construction.

    python gen/citrus.py --n 800 --out synth --res 256 --samples 16 --seed 0

Grades
    accept : clean peel, or minor marks (small blemishes, scars, green patches)
    reject : mould and/or soft rot patch (the out-grade a packhouse removes)
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
import bmesh
import numpy as np
from mathutils import Euler


# ----------------------------------------------------------------------------- utils
def node_input(node, name, sock_type=None):
    for s in node.inputs:
        if s.name == name and (sock_type is None or s.type == sock_type):
            return s
    raise KeyError(f"{node.bl_idname} has no input {name}/{sock_type}")


def node_output(node, name, sock_type=None):
    for s in node.outputs:
        if s.name == name and (sock_type is None or s.type == sock_type):
            return s
    raise KeyError(f"{node.bl_idname} has no output {name}/{sock_type}")


def hsv_to_rgb(h, s, v):
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r, g, b = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]
    return (r ** 2.2, g ** 2.2, b ** 2.2, 1.0)  # sRGB-ish -> linear


def random_unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


# ----------------------------------------------------------------------------- scene
def reset_scene(res, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 92
    sc.view_settings.view_transform = "AgX" if "AgX" in [
        v.identifier for v in sc.view_settings.bl_rna.properties["view_transform"].enum_items
    ] else "Filmic"
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    sc.world = world
    return sc


def clear_objects():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.images):
        for blk in list(coll):
            if blk.users == 0:
                coll.remove(blk)


# ----------------------------------------------------------------------------- fruit geometry
VARIETIES = {
    #            elongation   tip size   colour hue range (0=red, .17=yellow)   size (m)
    "lemon":    dict(elong=(1.15, 1.55), tip=(0.03, 0.22), hue=(0.128, 0.160), sat=(0.85, 1.00), size=(0.030, 0.040)),
    "orange":   dict(elong=(0.92, 1.05), tip=(0.00, 0.02), hue=(0.060, 0.095), sat=(0.85, 1.00), size=(0.034, 0.045)),
    "mandarin": dict(elong=(0.78, 0.92), tip=(0.00, 0.02), hue=(0.055, 0.085), sat=(0.85, 1.00), size=(0.026, 0.034)),
}


def make_fruit(rng, p):
    """Build the fruit mesh with numpy-driven shape, defect masks and shrivel."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=128, v_segments=64, radius=1.0)
    me = bpy.data.meshes.new("fruit")
    bm.to_mesh(me)
    bm.free()

    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    unit = co / np.linalg.norm(co, axis=1, keepdims=True)

    # profile: elongation along z, pointed nipple ends for lemons
    z = unit[:, 2]
    r_xy = np.sqrt(1 - np.clip(z, -1, 1) ** 2)
    tip = p["tip"] * np.exp(-((1 - np.abs(z)) / 0.035) ** 2)          # sharp bump at both poles
    tip *= np.where(z > 0, 1.0, p["tip_asym"])
    shape = co.copy()
    shape[:, 2] = z * (p["elong"] + tip)
    shape[:, 0] = unit[:, 0]
    shape[:, 1] = unit[:, 1]
    # low-frequency lumpiness
    lump = np.zeros(n)
    for _ in range(4):
        d = random_unit(rng)
        lump += rng.uniform(-1, 1) * p["lump"] * np.cos(rng.integers(1, 4) * np.arccos(np.clip(unit @ d, -1, 1)))
    shape *= (1 + lump)[:, None]
    # equatorial flattening noise
    shape[:, 0] *= p["sx"]
    shape[:, 1] *= p["sy"]

    # defect masks (per vertex), centred on random surface points
    def patch(center, radius, wobble, falloff=0.08):
        ang = np.arccos(np.clip(unit @ center, -1, 1))
        jitter = np.zeros(n)
        for _ in range(3):
            d = random_unit(rng)
            jitter += wobble * np.sin(rng.integers(3, 9) * np.arccos(np.clip(unit @ d, -1, 1)) + rng.uniform(0, 6.28))
        return np.clip((radius + jitter - ang) / falloff, 0, 1)

    ang_top = np.arccos(np.clip(unit[:, 2], -1, 1))
    calyx = np.clip((p["calyx_r"] - ang_top) / 0.03, 0, 1) if p["calyx"] else np.zeros(n)
    style = np.clip((p["style_r"] - (np.pi - ang_top)) / 0.02, 0, 1)
    nub = 0.035 * np.clip((0.05 - ang_top) / 0.05, 0, 1) if p["calyx"] else np.zeros(n)
    shape[:, 2] += nub * np.sign(unit[:, 2])
    mould = np.zeros(n)
    rot = np.zeros(n)
    blem = np.zeros(n)
    green = np.zeros(n)
    for c, r in p["mould_patches"]:
        mould = np.maximum(mould, patch(np.array(c), r, 0.22, 0.3))
    for c, r in p["rot_patches"]:
        rot = np.maximum(rot, patch(np.array(c), r, 0.12, 0.25))
    for c, r in p["blemishes"]:
        blem = np.maximum(blem, patch(np.array(c), r, 0.02))
    for c, r in p["green_patches"]:
        green = np.maximum(green, patch(np.array(c), r, 0.15))

    # shrivel / wrinkles where mould or rot sits
    soft = np.maximum(mould, rot)
    if soft.any():
        wr = np.zeros(n)
        for _ in range(6):
            d = random_unit(rng)
            wr += np.sin(rng.uniform(5, 12) * (unit @ d) + rng.uniform(0, 6.28))
        shape *= (1 - soft * (p["shrink"] + 0.012 * wr))[:, None]

    me.vertices.foreach_set("co", (shape * p["size"]).astype(np.float32).ravel())
    for name, arr in (("mould", mould), ("rot", rot), ("blem", blem), ("green", green), ("calyx", calyx), ("style", style)):
        att = me.attributes.new(name, "FLOAT", "POINT")
        att.data.foreach_set("value", arr.astype(np.float32))
    me.update()
    for poly in me.polygons:
        poly.use_smooth = True

    ob = bpy.data.objects.new("fruit", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.rotation_euler = p["rot"]
    ob.location = (p["offset"][0], p["offset"][1], 0)
    # calyx / style dot as a tiny dark sphere at one pole
    return ob, soft


def fruit_material(p):
    m = bpy.data.materials.new("peel")
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    bsdf = N.new("ShaderNodeBsdfPrincipled")
    L.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    tc = N.new("ShaderNodeTexCoord")

    def attr(name):
        a = N.new("ShaderNodeAttribute")
        a.attribute_name = name
        return node_output(a, "Factor")

    def mix(fac, a, b):
        mx = N.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        L.new(fac, node_input(mx, "Factor", "VALUE"))
        for sock, val in ((node_input(mx, "A", "RGBA"), a), (node_input(mx, "B", "RGBA"), b)):
            if isinstance(val, tuple):
                sock.default_value = val
            else:
                L.new(val, sock)
        return node_output(mx, "Result", "RGBA")

    def math(op, a, b=None, clamp=True):
        mt = N.new("ShaderNodeMath")
        mt.operation = op
        mt.use_clamp = clamp
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                mt.inputs[i].default_value = v
            else:
                L.new(v, mt.inputs[i])
        return mt.outputs[0]

    def noise(scale, detail=6.0, rough=0.6):
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = detail
        nz.inputs["Roughness"].default_value = rough
        L.new(tc.outputs["Object"], nz.inputs["Vector"])
        return nz.outputs["Factor"]

    # base peel colour with mottling
    mot = noise(p["mottle_scale"], 4, 0.5)
    base = mix(mot, p["col_a"], p["col_b"])
    base = mix(attr("green"), base, p["col_green"])

    # blemishes: brown/grey scars with speckle
    sp = math("GREATER_THAN", noise(400, 2, 0.5), 0.55)
    blem_f = math("MULTIPLY", attr("blem"), math("ADD", sp, 0.55))
    base = mix(blem_f, base, p["col_blem"])

    base = mix(attr("calyx"), base, p["col_calyx"])
    base = mix(attr("style"), base, p["col_blem"])
    # oil-gland speckle: darker pores
    pores = math("GREATER_THAN", noise(p["dimple_scale"] * 0.9, 1, 0.5), 0.62)
    base = mix(math("MULTIPLY", pores, p["pore_dark"]), base, p["col_b"])

    # rot: soft brown, water-soaked
    rot_f = math("MULTIPLY", attr("rot"), math("ADD", noise(60, 3, 0.6), 0.5))
    base = mix(rot_f, base, p["col_rot"])

    # mould: grey-green / white fuzzy mycelium with sporulating centre
    m_attr = attr("mould")
    fuzz = noise(p["mould_scale"], 12, 0.8)
    patchy = noise(p["mould_scale"] / 8, 4, 0.7)
    mould_f = math("MULTIPLY", m_attr, math("ADD", math("MULTIPLY", patchy, 1.6), -0.1))
    mould_f = math("MULTIPLY", math("ADD", mould_f, 0.0), 1.4)
    mould_col = mix(math("POWER", m_attr, 3.0), p["col_mould_edge"], p["col_mould_core"])
    mould_col = mix(fuzz, mould_col, p["col_mould_spore"])
    base = mix(mould_f, base, mould_col)
    L.new(base, bsdf.inputs["Base Color"])

    # roughness: glossy peel, matte mould/rot
    soft = math("MAXIMUM", m_attr, attr("rot"))
    rough = math("ADD", p["rough"], math("MULTIPLY", soft, 0.6))
    L.new(rough, bsdf.inputs["Roughness"])
    try:
        node_input(bsdf, "Subsurface Weight").default_value = 0.08
        node_input(bsdf, "Subsurface Radius").default_value = (0.01, 0.006, 0.002)
        node_input(bsdf, "Subsurface Scale").default_value = 0.05
    except KeyError:
        pass

    # peel dimples (oil glands) + mould fuzz bump
    vor = N.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = p["dimple_scale"]
    L.new(tc.outputs["Object"], vor.inputs["Vector"])
    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = p["dimple_strength"]
    bump.inputs["Distance"].default_value = 0.02
    height = math("ADD", node_output(vor, "Distance"), math("MULTIPLY", math("MULTIPLY", mould_f, fuzz), 4.0, clamp=False), clamp=False)
    L.new(height, bump.inputs["Height"])
    L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


# ----------------------------------------------------------------------------- background, lights, camera
BACKGROUNDS = ["void", "void", "void", "black", "dark_grey", "belt_rubber", "belt_green", "wood", "cloth", "white"]


def make_background(rng, kind):
    if kind == "void":
        return None
    me = bpy.data.meshes.new("ground")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("ground", me)
    bpy.context.scene.collection.objects.link(ob)
    m = bpy.data.materials.new("ground")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(nz.outputs["Factor"], ramp.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    cols = {
        "black": ((0.004, 0.004, 0.004), (0.01, 0.01, 0.01), 0.9, 50),
        "dark_grey": ((0.02, 0.02, 0.02), (0.05, 0.05, 0.05), 0.8, 80),
        "belt_rubber": ((0.01, 0.01, 0.012), (0.04, 0.04, 0.045), 0.6, 400),
        "belt_green": ((0.01, 0.05, 0.03), (0.03, 0.09, 0.05), 0.5, 300),
        "wood": ((0.20, 0.09, 0.03), (0.35, 0.18, 0.07), 0.6, 8),
        "cloth": (tuple(rng.uniform(0.02, 0.4, 3)), tuple(rng.uniform(0.02, 0.4, 3)), 0.95, 200),
        "white": ((0.6, 0.6, 0.6), (0.8, 0.8, 0.8), 0.7, 50),
    }[kind]
    ramp.color_ramp.elements[0].color = (*cols[0], 1)
    ramp.color_ramp.elements[1].color = (*cols[1], 1)
    bsdf.inputs["Roughness"].default_value = cols[2]
    nz.inputs["Scale"].default_value = cols[3]
    if kind == "wood":
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1, 30, 1)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    me.materials.append(m)
    ob.location.z = -0.05
    return ob


def make_lights(rng, sc, void=False):
    w = sc.world.node_tree.nodes["Background"]
    w.inputs["Strength"].default_value = 0.0 if void else rng.uniform(0.0, 0.4)
    w.inputs["Color"].default_value = (1, 1, 1, 1)
    for i in range(rng.integers(1, 4)):
        ld = bpy.data.lights.new(f"key{i}", "AREA")
        ld.energy = rng.uniform(2, 12)
        ld.size = rng.uniform(0.02, 0.4)
        kelvin = rng.uniform(3500, 7000)
        t = (kelvin - 3500) / 3500
        ld.color = (1.0, 0.85 + 0.15 * t, 0.7 + 0.3 * t)
        ob = bpy.data.objects.new(f"key{i}", ld)
        sc.collection.objects.link(ob)
        az, el, dist = rng.uniform(0, 2 * math.pi), rng.uniform(0.6, 1.5), rng.uniform(0.25, 0.5)
        ob.location = (dist * math.cos(az) * math.cos(el), dist * math.sin(az) * math.cos(el), dist * math.sin(el))
        ob.rotation_euler = (0, 0, 0)
        con = ob.constraints.new("TRACK_TO")
        tgt = bpy.data.objects["fruit"]
        con.target = tgt
        con.track_axis = "TRACK_NEGATIVE_Z"
        con.up_axis = "UP_Y"


def make_camera(rng, sc, fruit_size):
    cd = bpy.data.cameras.new("cam")
    cd.lens = rng.uniform(35, 70)
    ob = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(ob)
    sc.camera = ob
    # distance so the fruit fills ~35-75% of the frame width
    fill = rng.uniform(0.35, 0.75)
    fov = 2 * math.atan(18 / cd.lens)
    dist = (2 * fruit_size * 1.3 / fill) / (2 * math.tan(fov / 2))
    tilt = rng.uniform(0, 0.35)
    az = rng.uniform(0, 2 * math.pi)
    ob.location = (dist * math.sin(tilt) * math.cos(az), dist * math.sin(tilt) * math.sin(az), dist * math.cos(tilt))
    con = ob.constraints.new("TRACK_TO")
    con.target = bpy.data.objects["fruit"]
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"


# ----------------------------------------------------------------------------- sampling
def sample_params(rng, grade, variety=None):
    variety = variety or rng.choice(["lemon"] * 2 + ["orange", "mandarin"])
    v = VARIETIES[variety]
    hue = rng.uniform(*v["hue"])
    sat = rng.uniform(*v["sat"])
    val = rng.uniform(0.80, 1.0)
    p = dict(
        variety=variety, grade=grade,
        elong=rng.uniform(*v["elong"]), tip=rng.uniform(*v["tip"]), tip_asym=rng.uniform(0.4, 1.0),
        lump=rng.uniform(0.005, 0.03) if rng.random() < 0.6 else rng.uniform(0.03, 0.07), sx=rng.uniform(0.95, 1.05), sy=rng.uniform(0.95, 1.05),
        size=rng.uniform(*v["size"]),
        rot=(tuple(rng.uniform(0, 2 * math.pi, 3)) if rng.random() < 0.65 else (rng.normal(0, 0.35) + rng.choice([0, math.pi]), rng.normal(0, 0.35), rng.uniform(0, 2 * math.pi))),
        offset=tuple(rng.uniform(-0.01, 0.01, 2)),
        col_a=hsv_to_rgb(hue, sat, val),
        col_b=hsv_to_rgb(hue + rng.uniform(-0.012, 0.012), sat * rng.uniform(0.85, 1.0), val * rng.uniform(0.8, 0.95)),
        col_green=hsv_to_rgb(rng.uniform(0.18, 0.24), rng.uniform(0.6, 0.9), rng.uniform(0.4, 0.7)),
        col_blem=hsv_to_rgb(rng.uniform(0.05, 0.10), rng.uniform(0.3, 0.7), rng.uniform(0.25, 0.55)),
        col_rot=hsv_to_rgb(rng.uniform(0.06, 0.11), rng.uniform(0.4, 0.8), rng.uniform(0.25, 0.5)),
        col_mould_edge=hsv_to_rgb(rng.uniform(0.10, 0.20), rng.uniform(0.0, 0.15), rng.uniform(0.55, 0.85)),
        col_mould_core=hsv_to_rgb(rng.uniform(0.12, 0.30), rng.uniform(0.15, 0.40), rng.uniform(0.18, 0.42)),
        col_mould_spore=hsv_to_rgb(rng.uniform(0.08, 0.30), rng.uniform(0.05, 0.3), rng.uniform(0.25, 0.5)),
        mould_scale=rng.uniform(150, 450),
        mottle_scale=rng.uniform(20, 80),
        rough=rng.uniform(0.25, 0.5),
        dimple_scale=rng.uniform(400, 800), dimple_strength=rng.uniform(0.1, 0.3),
        shrink=rng.uniform(0.03, 0.12),
        mould_patches=[], rot_patches=[], blemishes=[], green_patches=[],
        calyx=bool(rng.random() < 0.75), calyx_r=rng.uniform(0.04, 0.10), style_r=rng.uniform(0.01, 0.04),
        col_calyx=hsv_to_rgb(rng.uniform(0.10, 0.22), rng.uniform(0.4, 0.8), rng.uniform(0.08, 0.3)),
        pore_dark=rng.uniform(0.2, 0.8),
        background=rng.choice(BACKGROUNDS),
    )
    # minor marks appear on both grades (so the model can't use "any mark" as the cue)
    for _ in range(rng.integers(0, 30)):
        p["blemishes"].append((random_unit(rng).tolist(), rng.uniform(0.008, 0.05)))
    if rng.random() < 0.3:
        p["green_patches"].append((random_unit(rng).tolist(), rng.uniform(0.2, 0.6)))
    # world->object rotation so the first defect patch faces the (roughly overhead) camera;
    # otherwise a "reject" label can sit on the hidden side and become label noise
    R = np.array(Euler(p["rot"]).to_matrix())

    def facing(max_tilt=1.0):
        t, a = rng.uniform(0, max_tilt), rng.uniform(0, 2 * math.pi)
        w = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])
        return (R.T @ w).tolist()

    if grade == "reject":
        kind = rng.choice(["mould", "mould", "rot", "both"])
        if kind in ("mould", "both"):
            p["mould_patches"].append((facing(), rng.uniform(0.25, 2.2)))
            for _ in range(rng.integers(0, 2)):
                p["mould_patches"].append((random_unit(rng).tolist(), rng.uniform(0.25, 2.2)))
        if kind in ("rot", "both"):
            p["rot_patches"].append((facing() if kind == "rot" else random_unit(rng).tolist(), rng.uniform(0.3, 1.0)))
        p["defect_kind"] = kind
    else:
        p["defect_kind"] = "none"
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="synth")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    sc = reset_scene(args.res, args.samples)
    meta_path = os.path.join(args.out, f"labels_{args.seed}.jsonl")
    t0 = time.time()
    with open(meta_path, "a") as fh:
        for i in range(args.start, args.start + args.n):
            grade = "reject" if i % 2 else "accept"
            p = sample_params(rng, grade)
            clear_objects()
            fruit, _ = make_fruit(rng, p)
            fruit.data.materials.append(fruit_material(p))
            make_background(rng, p["background"])
            make_lights(rng, sc, p["background"] == "void")
            make_camera(rng, sc, p["size"] * max(p["elong"], 1.0))
            name = f"s{args.seed}_{i:05d}_{grade}.jpg"
            sc.render.filepath = os.path.join(os.path.abspath(args.out), grade, name)
            bpy.ops.render.render(write_still=True)
            rec = {k: p[k] for k in ("variety", "grade", "defect_kind", "background", "elong", "size")}
            rec["file"] = f"{grade}/{name}"
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if i == args.start or (i + 1) % 25 == 0:
                print(f"{i + 1 - args.start}/{args.n}  {(time.time() - t0) / (i + 1 - args.start):.2f}s/img", flush=True)


if __name__ == "__main__":
    main()

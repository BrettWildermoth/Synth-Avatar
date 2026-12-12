"""Build Synth the robot (D28/D30/D32) with Blender's bpy module from the parts sheet (docs/robot-reference-sheet.png).

  .venv\\Scripts\\python build_synth.py                     -> ../../assets/robot/synth.glb + previews/*.png
  .venv\\Scripts\\python build_synth.py --no-render          mesh only (fast)
  .venv\\Scripts\\python build_synth.py --blend synth.blend  also save a .blend to open in Blender

Every part is a rigid mesh object whose origin is its pivot (mm on the sheet, metres here: the robot is 1.0 m tall).
Parts are a plain node hierarchy (root > pelvis > torso > neck > head > screen / ear pods; torso > shoulder > upper arm
> forearm > hand; pelvis > thigh > shin > foot), no armature: rigid parts need no skin weights, and Godot animates
node transforms directly. Materials are Principled BSDF: pearl (clearcoat), satin chrome, bronze, cyan emissive,
black glass (the screen; Godot swaps in the live face texture).

Axes: Blender Z up, -Y is the robot's front. The glTF exporter converts to Y-up / -Z forward for Godot.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MM = 0.001

# -- parts sheet (mm) --------------------------------------------------------------------------------------------
Z = dict(head_top=1000, screen_top=920, screen_bot=647, neck=598, shoulder=535, lamp=502, elbow=423, wrist=314,
         hip=304, knee=190, ankle=81, floor=0)
SHOULDER_X = 140            # shoulder pivots 280 apart
HIP_X = 78.5                # hip span 157
HEAD = (397, 401, 395)      # W, D, H
SCREEN = (330, 273)         # W, H, inset ~10
EAR = dict(bezel=175, ring=130, proud=38)
TORSO = (236, 230, 290)     # W, D, H (sheet: 320 incl. the overlap with the pelvis; waist 185 deep)
PELVIS = (236, 170, 90)
LAMP = dict(ring=57, bezel=78)
UPPER_ARM = (100, 112)      # width, length (shoulder -> elbow); chunky rounded segments like the legs (Brett)
FOREARM = (105, 109)
HAND = (72, 107)
THIGH = (125, 114, 114)     # W, D, length
SHIN = (125, 114, 109)
FOOT = (120, 200, 81)       # W, D, H
A_POSE = 20.0               # upper arm out, degrees
FORE_OUT = 12.0


# -- materials -------------------------------------------------------------------------------------------------
def material(name, base, metallic=0.0, rough=0.5, clearcoat=0.0, emission=None, strength=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*base, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    if clearcoat:
        bsdf.inputs["Coat Weight"].default_value = clearcoat
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    return m


MATS = {}


def mats():
    MATS["pearl"] = material("pearl", (0.93, 0.91, 0.87), 0.0, 0.28, clearcoat=1.0)
    MATS["chrome"] = material("chrome", (0.90, 0.90, 0.92), 1.0, 0.32)
    MATS["bronze"] = material("bronze", (0.62, 0.42, 0.22), 1.0, 0.38)
    MATS["dark"] = material("dark", (0.06, 0.06, 0.07), 0.6, 0.45)
    MATS["cyan"] = material("cyan", (0.02, 0.05, 0.06), 0.0, 0.4, emission=(0.35, 0.88, 1.0), strength=6.0)
    MATS["glass"] = material("glass", (0.012, 0.014, 0.02), 0.0, 0.12, clearcoat=1.0)


# -- primitives (all return an object with its origin at `origin`, geometry placed in world mm) ------------------
def _finish(obj, name, mat, origin):
    obj.name = name
    obj.data.name = name
    obj.data.materials.append(MATS[mat])
    # move the origin to the pivot without moving the geometry
    off = Vector(origin) * MM - obj.location
    obj.data.transform(Matrix.Translation(-off))
    obj.location += off
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def rounded_box(name, mat, size, centre, origin=None, radius=None, segments=8):
    """Box W×D×H (mm) centred at `centre`, edges bevelled with `radius` (mm) -> a rounded 'squircle' solid."""
    w, d, h = size
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=Vector(centre) * MM)
    o = bpy.context.active_object
    o.scale = (w * MM, d * MM, h * MM)
    bpy.ops.object.transform_apply(scale=True)
    r = (radius if radius is not None else min(size) * 0.45) * MM
    b = o.modifiers.new("bevel", "BEVEL")
    b.width, b.segments, b.limit_method = min(r, min(size) * MM / 2 - 1e-4), segments, "NONE"
    bpy.ops.object.modifier_apply(modifier=b.name)
    return _finish(o, name, mat, origin or centre)


def sphere(name, mat, dia, centre, origin=None, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=dia * MM / 2, location=Vector(centre) * MM, segments=48, ring_count=24)
    o = bpy.context.active_object
    o.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    return _finish(o, name, mat, origin or centre)


def cylinder(name, mat, dia, length, centre, axis="z", origin=None, radius_bevel=0.0):
    bpy.ops.mesh.primitive_cylinder_add(radius=dia * MM / 2, depth=length * MM, location=Vector(centre) * MM, vertices=48)
    o = bpy.context.active_object
    if axis == "x":
        o.rotation_euler = (0, math.pi / 2, 0)
    elif axis == "y":
        o.rotation_euler = (math.pi / 2, 0, 0)
    bpy.ops.object.transform_apply(rotation=True)
    if radius_bevel:
        b = o.modifiers.new("bevel", "BEVEL")
        b.width, b.segments, b.limit_method = radius_bevel * MM, 6, "ANGLE"
        bpy.ops.object.modifier_apply(modifier=b.name)
    return _finish(o, name, mat, origin or centre)


def capsule(name, mat, dia, length, top, origin=None, tilt_deg=0.0, tilt_axis="y"):
    """A limb: cylinder with hemispherical ends, from `top` (pivot) downwards, tilted outwards by `tilt_deg`
    about the pivot (around Y for sideways, X for forwards)."""
    r = dia / 2
    bpy.ops.mesh.primitive_cylinder_add(radius=r * MM, depth=(length - dia) * MM, location=(0, 0, -(length / 2) * MM), vertices=48)
    body = bpy.context.active_object
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r * MM, location=(0, 0, -r * MM), segments=48, ring_count=24)
    s1 = bpy.context.active_object
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r * MM, location=(0, 0, -(length - r) * MM), segments=48, ring_count=24)
    s2 = bpy.context.active_object
    bpy.ops.object.select_all(action="DESELECT")
    for ob in (body, s1, s2):
        ob.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    o = bpy.context.active_object
    o.data.transform(Matrix.Translation(o.location))              # join kept the cylinder's origin: put it at the top
    o.location = Vector(top) * MM
    o.name = name
    o.data.name = name
    o.data.materials.append(MATS[mat])
    for p in o.data.polygons:
        p.use_smooth = True
    o.rotation_euler = (math.radians(tilt_deg), 0, 0) if tilt_axis == "x" else (0, math.radians(tilt_deg), 0)
    return o


def segment(name, mat, width, length, top, tilt_deg=0.0, radius=40, overlap=24):
    """A chunky limb segment: rounded box width×width×(length+overlap) hanging from the pivot `top`, tilted outwards."""
    o = rounded_box(name, mat, (width, width, length + overlap), (0, 0, -(length + overlap) / 2 + overlap / 2),
                    origin=(0, 0, 0), radius=radius)
    o.location = Vector(top) * MM
    o.rotation_euler = (0, math.radians(tilt_deg), 0)
    return o


def torus(name, mat, major_dia, tube_dia, centre, axis="y", origin=None):
    bpy.ops.mesh.primitive_torus_add(major_radius=major_dia * MM / 2, minor_radius=tube_dia * MM / 2,
                                     location=Vector(centre) * MM, major_segments=64, minor_segments=16)
    o = bpy.context.active_object
    if axis == "x":
        o.rotation_euler = (0, math.pi / 2, 0)
    elif axis == "y":
        o.rotation_euler = (math.pi / 2, 0, 0)
    bpy.ops.object.transform_apply(rotation=True)
    return _finish(o, name, mat, origin or centre)


def boolean(target, other, op="DIFFERENCE", keep=False):
    m = target.modifiers.new("bool", "BOOLEAN")
    m.operation, m.object, m.solver = op, other, "EXACT"
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=m.name)
    if not keep:
        bpy.data.objects.remove(other)
    return target


def boolean_cut(target, cutter):
    return boolean(target, cutter, "DIFFERENCE")


def planar_uv(obj):
    """UVs projected along Y (front view): u = x across, v = z up, over the mesh's own bounds."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv = bm.loops.layers.uv.verify()
    xs = [v.co.x for v in bm.verts]; zs = [v.co.z for v in bm.verts]
    x0, x1, z0, z1 = min(xs), max(xs), min(zs), max(zs)
    for f in bm.faces:
        for l in f.loops:
            l[uv].uv = ((l.vert.co.x - x0) / (x1 - x0), (l.vert.co.z - z0) / (z1 - z0))
    bm.to_mesh(obj.data)
    bm.free()


def parent(child, par):
    """Parent keeping the world transform; the child's local location becomes pivot - parent pivot."""
    bpy.context.view_layer.update()                             # matrix_world is stale until the depsgraph runs
    mw = child.matrix_world.copy()
    child.parent = par
    child.matrix_parent_inverse.identity()
    child.matrix_world = mw
    bpy.context.view_layer.update()


def rounded_panel(name, mat, w, h, depth, centre, origin=None, radius=40, segments=12):
    """A flat plate in the XZ plane (normal -Y, the front) W×H (mm) with rounded corners, `depth` thick."""
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, 0))
    o = bpy.context.active_object
    o.scale = (w * MM, h * MM, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    b = o.modifiers.new("corners", "BEVEL")
    b.affect, b.width, b.segments = "VERTICES", radius * MM, segments
    bpy.ops.object.modifier_apply(modifier=b.name)
    so = o.modifiers.new("thick", "SOLIDIFY")
    so.thickness, so.offset = depth * MM, 0.0
    bpy.ops.object.modifier_apply(modifier=so.name)
    o.rotation_euler = (math.pi / 2, 0, 0)                      # plane normal +Z -> -Y
    bpy.ops.object.transform_apply(rotation=True)
    o.location = Vector(centre) * MM
    return _finish(o, name, mat, origin or centre)


def empty(name, at):
    o = bpy.data.objects.new(name, None)
    o.empty_display_size = 0.02
    o.location = Vector(at) * MM
    bpy.context.collection.objects.link(o)
    return o


# -- the robot ---------------------------------------------------------------------------------------------------
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats()
    root = empty("root", (0, 0, 0))

    # pelvis + torso
    pelvis = rounded_box("pelvis", "pearl", PELVIS, (0, 0, Z["hip"]), origin=(0, 0, Z["hip"]), radius=40)
    parent(pelvis, root)
    tz = Z["neck"] - 8 - TORSO[2] / 2
    torso = rounded_box("torso", "pearl", TORSO, (0, 0, tz), origin=(0, 0, Z["hip"] + 45), radius=70)
    parent(torso, pelvis)
    belt = rounded_box("belt", "bronze", (TORSO[0] + 6, TORSO[1] + 6, 16), (0, 0, Z["hip"] + 60), origin=torso.location / MM, radius=7)
    parent(belt, torso)
    # chest lamp on the front (−Y)
    yf = -TORSO[1] / 2
    bezel = cylinder("lamp_bezel", "bronze", LAMP["bezel"], 10, (0, yf + 2, Z["lamp"]), axis="y", origin=torso.location / MM)
    parent(bezel, torso)
    ring = torus("lamp", "cyan", LAMP["ring"], 7, (0, yf - 4, Z["lamp"]), axis="y", origin=torso.location / MM)
    parent(ring, torso)
    lens = cylinder("lamp_lens", "dark", LAMP["ring"] - 8, 4, (0, yf - 3, Z["lamp"]), axis="y", origin=torso.location / MM)
    parent(lens, torso)

    # neck + head
    neck_ball = sphere("neck_ball", "chrome", 80, (0, 0, Z["neck"]), origin=(0, 0, Z["neck"]))
    parent(neck_ball, torso)
    neck = cylinder("neck", "chrome", 50, 40, (0, 0, Z["neck"] + 8), origin=(0, 0, Z["neck"]))
    parent(neck, torso)
    head_c = (0, 0, Z["head_top"] - HEAD[2] / 2)
    HR = 95                                                     # helmet corner radius

    def head_shape(name, mat, grow):                            # the helmet solid, offset outwards by `grow` mm
        return rounded_box(name, mat, tuple(d + 2 * grow for d in HEAD), head_c, origin=(0, 0, Z["neck"]),
                           radius=HR + grow, segments=12)

    head = head_shape("head", "pearl", 0)
    parent(head, neck_ball)
    # screen: a rounded-rectangle column through the front; the cavity, the glass and the bezel all follow the
    # helmet's curved surface (offset copies of the helmet intersected with the column), so nothing pokes out
    sz = (Z["screen_top"] + Z["screen_bot"]) / 2
    yfront = -HEAD[1] / 2
    col = lambda name, w, h, r: rounded_panel(name, "dark", w, h, 200, (0, yfront + 60, sz), radius=r)   # noqa: E731
    boolean_cut(head, col("cavity", SCREEN[0], SCREEN[1], 50))
    glass = boolean(head_shape("screen", "glass", -8), col("glass_col", SCREEN[0] - 1, SCREEN[1] - 1, 49.5), "INTERSECT")
    planar_uv(glass)                                            # the live face texture maps straight onto the front
    parent(glass, head)
    bez = boolean(head_shape("screen_bezel", "chrome", 2), head_shape("bez_in", "dark", -6), "DIFFERENCE")
    rim = boolean(col("rim", SCREEN[0] + 24, SCREEN[1] + 24, 62), col("rim_in", SCREEN[0], SCREEN[1], 50), "DIFFERENCE")
    boolean(bez, rim, "INTERSECT")
    parent(bez, head)
    # antenna: chrome stalk on the crown, a cyan tip that flashes while thinking (Brett, 2026-12-12)
    ant_base = (0, 40, Z["head_top"] - 12)
    stalk = cylinder("antenna", "chrome", 12, 120, (0, 40, Z["head_top"] + 42), origin=(0, 0, Z["neck"]))
    parent(stalk, head)
    foot = sphere("antenna_base", "chrome", 34, ant_base, origin=(0, 0, Z["neck"]))
    parent(foot, head)
    tip = sphere("antenna_tip", "cyan", 36, (0, 40, Z["head_top"] + 108), origin=(0, 0, Z["neck"]))
    parent(tip, head)
    # ear pods
    ez = Z["neck"] + 185
    for sx, side in ((-1, "L"), (1, "R")):
        x = sx * (HEAD[0] / 2 - 6)
        pod = sphere(f"ear_{side}", "chrome", EAR["bezel"], (x, 0, ez), origin=(0, 0, Z["neck"]),
                     scale=(2 * (EAR["proud"] + 6) / EAR["bezel"], 1, 1))
        parent(pod, head)
        xo = sx * (HEAD[0] / 2 + EAR["proud"] - 4)
        r = torus(f"ear_ring_{side}", "cyan", EAR["ring"], 8, (xo, 0, ez), axis="x", origin=(0, 0, Z["neck"]))
        parent(r, head)
        disc = cylinder(f"ear_disc_{side}", "dark", EAR["ring"] - 12, 3, (xo, 0, ez), axis="x", origin=(0, 0, Z["neck"]))
        parent(disc, head)

    # arms
    for sx, side in ((-1, "L"), (1, "R")):
        sp = (sx * SHOULDER_X, 0, Z["shoulder"])
        shoulder = empty(f"shoulder_{side}", sp)
        parent(shoulder, torso)
        ball = sphere(f"shoulder_ball_{side}", "chrome", 104, sp, origin=sp)
        parent(ball, shoulder)
        ua = segment(f"upper_arm_{side}", "pearl", UPPER_ARM[0], UPPER_ARM[1], sp, tilt_deg=-sx * A_POSE, radius=40)
        parent(ua, shoulder)
        # elbow pivot = end of the tilted upper arm
        ep = Vector(sp) + Vector((sx * math.sin(math.radians(A_POSE)), 0, -math.cos(math.radians(A_POSE)))) * UPPER_ARM[1]
        eb = sphere(f"elbow_ball_{side}", "chrome", 92, ep, origin=ep)
        parent(eb, ua)
        fa = segment(f"forearm_{side}", "pearl", FOREARM[0], FOREARM[1], ep, tilt_deg=-sx * FORE_OUT, radius=42)
        parent(fa, eb)
        wp = ep + Vector((sx * math.sin(math.radians(FORE_OUT)), 0, -math.cos(math.radians(FORE_OUT)))) * FOREARM[1]
        wb = sphere(f"wrist_ball_{side}", "chrome", 68, wp, origin=wp)
        parent(wb, fa)
        # hands hang with the palms facing the body and the thumbs forward (Brett: the neutral pose)
        hand = rounded_box(f"hand_{side}", "pearl", (44, HAND[0], 66), wp + Vector((0, 0, -40)), origin=wp, radius=20)
        parent(hand, wb)
        for i, dy in enumerate((-23, 0, 23)):
            f = capsule(f"finger_{side}{i}", "pearl", 21, 54, wp + Vector((0, dy, -68)))
            parent(f, hand)
        th = capsule(f"thumb_{side}", "pearl", 19, 42, wp + Vector((sx * 6, -38, -44)), tilt_deg=35, tilt_axis="x")
        parent(th, hand)

    # legs
    for sx, side in ((-1, "L"), (1, "R")):
        hp = (sx * HIP_X, 0, Z["hip"])
        hb = sphere(f"hip_ball_{side}", "chrome", 90, hp, origin=hp)
        parent(hb, pelvis)
        thigh = rounded_box(f"thigh_{side}", "pearl", (THIGH[0], THIGH[1], THIGH[2] + 10),
                            (hp[0], 0, Z["hip"] - 30 - (THIGH[2] + 10) / 2 + 10), origin=hp, radius=30)
        parent(thigh, hb)
        kp = (sx * HIP_X, 0, Z["knee"])
        knee = cylinder(f"knee_{side}", "chrome", 100, 135, kp, axis="x", origin=kp, radius_bevel=10)
        parent(knee, thigh)
        shin = rounded_box(f"shin_{side}", "pearl", (SHIN[0], SHIN[1], SHIN[2] + 10),
                           (kp[0], 0, Z["knee"] - 25 - (SHIN[2] + 10) / 2 + 10), origin=kp, radius=28)
        parent(shin, knee)
        ap = (sx * HIP_X, 0, Z["ankle"] - 6)
        ab = sphere(f"ankle_ball_{side}", "chrome", 70, ap, origin=ap)
        parent(ab, shin)
        foot = rounded_box(f"foot_{side}", "pearl", FOOT, (ap[0], -40, FOOT[2] / 2 + 6), origin=ap, radius=34)
        parent(foot, ab)
        sole = rounded_box(f"sole_{side}", "chrome", (FOOT[0] + 4, FOOT[1] + 4, 10), (ap[0], -40, 5), origin=ap, radius=5)
        parent(sole, foot)
    return root


# -- output ---------------------------------------------------------------------------------------------------------
def export(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", export_apply=True, export_yup=True,
                              export_materials="EXPORT", export_cameras=False, export_lights=False,
                              export_animations=False, use_selection=True)
    return path.stat().st_size


def render(out_dir: Path, size=(600, 900), samples=96):
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "CUDA"
        sc.cycles.device = "GPU"
    except Exception:
        sc.cycles.device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.film_transparent = False
    world = bpy.data.worlds.new("world")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.063, 0.075, 0.11, 1)       # #10131C like the Gemini views
    bg.inputs[1].default_value = 1.0
    # three-point light rig + a big soft overhead so the chrome has something to reflect
    for name, loc, energy, sz in (("key", (1.2, -1.6, 1.9), 250, 1.2), ("fill", (-1.6, -1.2, 1.2), 90, 2.0),
                                  ("rim", (0.6, 1.6, 1.7), 160, 0.8), ("top", (0, 0, 3.0), 120, 3.0)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy, ld.size = energy, sz
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        sc.collection.objects.link(lo)
        tgt = lo.constraints.new("TRACK_TO")
        tgt.target = bpy.data.objects["torso"]
        tgt.track_axis, tgt.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    cam_d = bpy.data.cameras.new("cam")
    cam_d.lens = 60
    cam = bpy.data.objects.new("cam", cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam
    tgt = cam.constraints.new("TRACK_TO")
    tgt.target = bpy.data.objects["torso"]
    tgt.track_axis, tgt.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    aim = empty("aim", (0, 0, 500))
    aim_z = 0.50
    views = {"front": 0.0, "three_quarter": -40.0, "side": -90.0, "back": 180.0}
    files = []
    for name, deg in views.items():
        a = math.radians(deg)
        cam.location = (2.3 * math.sin(a), -2.3 * math.cos(a), aim_z + 0.05)
        tgt.target = aim
        sc.render.filepath = str(out_dir / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        files.append(out_dir / f"{name}.png")
    # head close-up
    cam.location = (0.9 * math.sin(math.radians(-30)), -0.9 * math.cos(math.radians(-30)), 0.86)
    tgt.target = bpy.data.objects["head"]
    cam_d.lens = 85
    sc.render.filepath = str(out_dir / "head.png")
    bpy.ops.render.render(write_still=True)
    files.append(out_dir / "head.png")
    from PIL import Image
    ims = [Image.open(f).convert("RGB") for f in files]
    strip = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims)), (16, 19, 28))
    x = 0
    for im in ims:
        strip.paste(im, (x, 0)); x += im.width
    strip.save(out_dir / "strip.png")
    files.append(out_dir / "strip.png")
    return files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "assets" / "robot" / "synth.glb"))
    ap.add_argument("--previews", default=str(ROOT / "assets" / "robot" / "previews"))
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--blend", help="also save a .blend")
    a = ap.parse_args(argv)
    build()
    n_obj = sum(1 for o in bpy.data.objects if o.type == "MESH")
    n_tri = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH")
    size = export(Path(a.out))
    print(f"{a.out}: {n_obj} mesh parts, {n_tri} faces, {size / 1e6:.2f} MB")
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.blend).resolve()))
    if not a.no_render:
        for f in render(Path(a.previews), samples=a.samples):
            print("still:", f)


if __name__ == "__main__":
    main(sys.argv[1:])

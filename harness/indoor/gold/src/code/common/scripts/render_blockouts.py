

import argparse, math, os, random, sys
import bpy
from mathutils import Vector

W, H, FPS, N = 1280, 720, 24, 120

def reset(threads):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = 24
    s.cycles.use_denoising = True
    s.cycles.max_bounces = 4
    s.render.threads_mode = "FIXED"
    s.render.threads = threads
    s.render.resolution_x, s.render.resolution_y = W, H
    s.render.fps = FPS
    s.frame_start, s.frame_end = 1, N
    s.render.image_settings.file_format = "PNG"
    s.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("w"); s.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.55, 0.57, 0.6, 1); bg.inputs[1].default_value = 0.7
    return s

_mats = {}
def mat(v=0.72, color=None):
    key = color or (v, v, v)
    if key in _mats:
        return _mats[key]
    m = bpy.data.materials.new(f"m{len(_mats)}")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*key, 1)
    b.inputs["Roughness"].default_value = 0.85
    _mats[key] = m
    return m

def _finish(o, m):
    o.data.materials.append(m or mat())
    return o

def box(loc, size, m=None, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    o = bpy.context.object; o.scale = size
    return _finish(o, m)

def cyl(loc, r, h, m=None, rot=(0, 0, 0), verts=32):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, location=loc, rotation=rot, vertices=verts)
    return _finish(bpy.context.object, m)

def cone(loc, r, h, m=None, verts=24, r2=0):
    bpy.ops.mesh.primitive_cone_add(radius1=r, radius2=r2, depth=h, location=loc, vertices=verts)
    return _finish(bpy.context.object, m)

def sphere(loc, r, m=None):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=24, ring_count=12)
    o = bpy.context.object
    bpy.ops.object.shade_smooth()
    return _finish(o, m)

def ground(size=400, v=0.62):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, 0))
    return _finish(bpy.context.object, mat(v))

def sun(rot=(math.radians(50), 0, math.radians(35)), energy=2.5):
    d = bpy.data.lights.new("sun", "SUN"); d.energy = energy; d.angle = math.radians(3)
    o = bpy.data.objects.new("sun", d); o.rotation_euler = rot
    bpy.context.collection.objects.link(o)

def area(loc, energy=800, size=6):
    d = bpy.data.lights.new("area", "AREA"); d.energy = energy; d.size = size
    o = bpy.data.objects.new("area", d); o.location = loc
    bpy.context.collection.objects.link(o)
    c = o.constraints.new("TRACK_TO"); c.target = _origin(); c.track_axis = "TRACK_NEGATIVE_Z"; c.up_axis = "UP_Y"

_o = None
def _origin():
    global _o
    if _o is None:
        _o = bpy.data.objects.new("origin", None); bpy.context.collection.objects.link(_o)
    return _o

def camera(keys, lens=28):

    cd = bpy.data.cameras.new("cam"); cd.lens = lens; cd.clip_end = 2000
    cam = bpy.data.objects.new("cam", cd); bpy.context.collection.objects.link(cam)
    tgt = bpy.data.objects.new("tgt", None); bpy.context.collection.objects.link(tgt)
    for f, loc, look in keys:
        cam.location = loc; cam.keyframe_insert("location", frame=f)
        tgt.location = look; tgt.keyframe_insert("location", frame=f)
    c = cam.constraints.new("TRACK_TO"); c.target = tgt
    c.track_axis = "TRACK_NEGATIVE_Z"; c.up_axis = "UP_Y"
    bpy.context.scene.camera = cam
    return cam

def linear(obj):
    if obj.animation_data and obj.animation_data.action:
        for fc in obj.animation_data.action.fcurves:
            for k in fc.keyframe_points:
                k.interpolation = "LINEAR"

def mannequin(start, end, color, height=1.8, f0=1, f1=N, phase=0.0, walk=True):

    root = bpy.data.objects.new("man", None); bpy.context.collection.objects.link(root)
    s = height / 1.8
    m = mat(color=color)
    parts = [box((0, 0, 1.15 * s), (0.42 * s, 0.24 * s, 0.62 * s), m),
             sphere((0, 0, 1.62 * s), 0.13 * s, mat(0.85))]
    legs = []

    def joint(loc, child_size, child_m, swing):

        j = bpy.data.objects.new("joint", None); bpy.context.collection.objects.link(j)
        j.parent = root; j.location = loc
        limb = box((0, 0, 0), child_size, child_m)
        limb.parent = j; limb.location = (0, 0, -child_size[2] / 2)
        legs.append((j, swing))

    for side in (-1, 1):
        joint((side * 0.11 * s, 0, 0.84 * s), (0.15 * s, 0.17 * s, 0.82 * s), mat(0.35), side)
        joint((side * 0.27 * s, 0, 1.42 * s), (0.1 * s, 0.12 * s, 0.6 * s), m, -side)
    for p in parts:
        p.parent = root
    d = Vector(end) - Vector(start)
    root.rotation_euler = (0, 0, math.atan2(d.y, d.x) - math.pi / 2)
    root.location = start; root.keyframe_insert("location", frame=f0)
    root.location = end; root.keyframe_insert("location", frame=f1)
    linear(root)
    if walk:
        for f in range(f0, f1 + 1, 3):
            a = math.sin((f - f0) / FPS * 2 * math.pi * 1.6 + phase) * 0.45
            for j, side in legs:
                j.rotation_euler = (a * side, 0, 0); j.keyframe_insert("rotation_euler", frame=f)
    return root

def car(start, end, color=(0.55, 0.6, 0.7), f0=1, f1=N, scale=1.0):
    root = bpy.data.objects.new("car", None); bpy.context.collection.objects.link(root)
    s = scale
    pieces = [box((0, 0, 0.62 * s), (1.8 * s, 4.2 * s, 0.7 * s), mat(color=color)),
              box((0, -0.2 * s, 1.2 * s), (1.6 * s, 2.2 * s, 0.55 * s), mat(0.5))]
    for x in (-0.85, 0.85):
        for y in (-1.35, 1.35):
            pieces.append(cyl((x * s, y * s, 0.36 * s), 0.36 * s, 0.25 * s, mat(0.18), rot=(0, math.pi / 2, 0)))
    for p in pieces:
        p.parent = root
    d = Vector(end) - Vector(start)
    root.rotation_euler = (0, 0, math.atan2(d.y, d.x) - math.pi / 2)
    root.location = start; root.keyframe_insert("location", frame=f0)
    root.location = end; root.keyframe_insert("location", frame=f1)
    linear(root)
    return root

def building(x, y, w, d, h, v=None, windows=True):
    v = v if v is not None else random.uniform(0.62, 0.82)
    b = box((x, y, h / 2), (w, d, h), mat(round(v, 2)))
    if windows and h > 6:
        dark = mat(0.3)
        for z in range(3, int(h) - 1, 3):
            box((x, y, z), (w + 0.06, d * 0.8, 0.9), dark)
    return b

def city_street_dolly():
    ground(); sun()
    box((0, 60, 0.02), (9, 200, 0.04), mat(0.45))
    random.seed(1)
    for side in (-1, 1):
        y = -10
        while y < 150:
            w = random.uniform(6, 12)
            building(side * random.uniform(11, 13), y + w / 2, 8, w - 0.6, random.uniform(8, 26))
            y += w
    for i in range(10):
        box((random.choice([-6.2, 6.2]), random.uniform(5, 120), 2.2), (0.2, 0.2, 4.4), mat(0.3))
    car((-2.2, 20, 0), (-2.2, 70, 0)); car((2.2, 90, 0), (2.2, 40, 0), color=(0.7, 0.45, 0.4))
    mannequin((-6.8, 12, 0), (-6.8, 18, 0), (0.75, 0.6, 0.3))
    camera([(1, (0, -4, 2.2), (0, 40, 3)), (N, (0, 30, 2.2), (0, 80, 3.5))], lens=24)

def city_aerial_orbit():
    ground(); sun(energy=4)
    random.seed(2)
    for gx in range(-6, 7):
        for gy in range(-6, 7):
            if abs(gx) <= 1 and abs(gy) <= 1:
                continue
            building(gx * 14, gy * 14, random.uniform(7, 11), random.uniform(7, 11), random.uniform(6, 40))
    cyl((0, 0, 30), 5, 60, mat(0.85)); cone((0, 0, 66), 5.5, 12, mat(0.75))
    keys = []
    for i, f in enumerate(range(1, N + 1, 20)):
        a = math.radians(-40 + i * 16)
        keys.append((f, (math.cos(a) * 110, math.sin(a) * 110, 70), (0, 0, 25)))
    keys.append((N, (math.cos(math.radians(56)) * 110, math.sin(math.radians(56)) * 110, 70), (0, 0, 25)))
    camera(keys, lens=35)

def living_room_pan():
    ground(40, 0.55); sun(rot=(math.radians(60), 0, math.radians(-30)), energy=4)
    box((0, 6, 1.6), (12, 0.2, 3.2), mat(0.8))
    box((-1.5, 6, 1.7), (3, 0.3, 1.8), mat(0.95))
    box((-6, 0, 1.6), (0.2, 12, 3.2), mat(0.8))
    box((0.5, 4.4, 0.4), (3.6, 1.0, 0.8), mat(0.5))
    box((0.5, 4.95, 0.95), (3.6, 0.25, 0.9), mat(0.5))
    box((0.5, 2.6, 0.22), (1.6, 0.9, 0.44), mat(0.35))
    box((-4.5, 3.5, 0.9), (0.6, 2.0, 1.8), mat(0.6))
    cyl((3.6, 4.6, 0.6), 0.3, 1.2, mat(0.7)); sphere((3.6, 4.6, 1.5), 0.45, mat(0.6))
    box((0.5, 2.6, 0.005), (4.5, 3.0, 0.01), mat(0.45))
    area((1, 0, 3.0), 300, 3)
    camera([(1, (4.5, -2.5, 1.5), (-1.5, 4.5, 1.0)), (N, (-2.5, -2.5, 1.5), (2.5, 4.5, 1.0))], lens=22)

def kitchen_push():
    ground(30, 0.6); sun(rot=(math.radians(55), 0, math.radians(20)))
    box((0, 4, 1.6), (8, 0.2, 3.2), mat(0.82))
    for x in range(-3, 4):
        box((x * 0.95, 3.6, 0.45), (0.92, 0.6, 0.9), mat(0.55))
        box((x * 0.95, 3.75, 2.2), (0.92, 0.35, 0.8), mat(0.6))
    box((0, 3.6, 0.93), (6.8, 0.65, 0.06), mat(0.9))
    box((0, 1.4, 0.45), (2.4, 1.0, 0.9), mat(0.5)); box((0, 1.4, 0.93), (2.6, 1.2, 0.06), mat(0.9))
    for x in (-0.8, 0, 0.8):
        cyl((x, 0.5, 0.35), 0.18, 0.7, mat(0.3))
    cyl((1.8, 3.6, 1.06), 0.14, 0.2, mat(0.3)); box((-1.6, 3.6, 1.1), (0.5, 0.35, 0.3), mat(0.35))
    mannequin((-2.5, 2.4, 0), (-1.0, 2.4, 0), (0.4, 0.55, 0.75), f0=20, f1=100)
    camera([(1, (0, -4.5, 1.7), (0, 3, 1.2)), (N, (0, -0.8, 1.5), (0, 3, 1.1))], lens=26)

def product_turntable_bottle():
    ground(30, 0.7); area((3, -3, 4), 350, 4); area((-4, 1, 3), 150, 4)
    cyl((0, 0, 0.25), 1.2, 0.5, mat(0.9), verts=64)
    root = bpy.data.objects.new("prod", None); bpy.context.collection.objects.link(root)
    for o in (cyl((0, 0, 1.3), 0.38, 1.6, mat(0.75), verts=64),
              cone((0, 0, 2.3), 0.38, 0.4, mat(0.75), verts=64, r2=0.14),
              cyl((0, 0, 2.65), 0.15, 0.35, mat(0.3), verts=48),
              box((0, -0.37, 1.3), (0.5, 0.05, 0.6), mat(0.55))):
        o.parent = root
    root.rotation_euler = (0, 0, 0); root.keyframe_insert("rotation_euler", frame=1)
    root.rotation_euler = (0, 0, math.radians(200)); root.keyframe_insert("rotation_euler", frame=N)
    linear(root)
    camera([(1, (0, -7.5, 2.4), (0, 0, 1.4)), (N, (0, -6.5, 2.0), (0, 0, 1.5))], lens=40)

def product_headphones():
    ground(30, 0.7); area((2, -3, 4), 350, 4); area((-3, 2, 3), 120, 4)
    box((0, 0, 0.3), (2.4, 2.4, 0.6), mat(0.92))
    bpy.ops.mesh.primitive_torus_add(major_radius=0.75, minor_radius=0.07, location=(0, 0, 1.45), rotation=(math.pi / 2, 0, 0))
    _finish(bpy.context.object, mat(0.3))
    for x in (-0.72, 0.72):
        cyl((x, 0, 0.95), 0.33, 0.22, mat(0.35), rot=(0, math.pi / 2, 0), verts=48)
        cyl((x * 0.86, 0, 0.95), 0.27, 0.12, mat(0.6), rot=(0, math.pi / 2, 0), verts=48)
    camera([(1, (4.6, -5.0, 2.4), (0, 0, 1.0)), (60, (0.2, -6.6, 1.7), (0, 0, 1.0)), (N, (-4.4, -4.8, 3.0), (0, 0, 1.0))], lens=45)

def car_road_tracking():
    ground(); sun(energy=4)
    box((0, 0, 0.02), (400, 10, 0.04), mat(0.42))
    for x in range(-200, 200, 8):
        box((x, 0, 0.05), (3, 0.2, 0.02), mat(0.9))
    random.seed(3)
    for x in range(-200, 200, 18):
        cone((x + random.uniform(-3, 3), 14 + random.uniform(0, 8), 4), 2.2, 8, mat(0.5))
        cone((x + random.uniform(-3, 3), -14 - random.uniform(0, 8), 4), 2.2, 8, mat(0.5))
    for x in range(-200, 200, 60):
        building(x, 45, 20, 12, random.uniform(8, 18), windows=False)
    car((-40, -2.4, 0), (20, -2.4, 0), color=(0.8, 0.3, 0.3))
    camera([(1, (-46, -9, 1.6), (-40, -2.4, 0.9)), (N, (26, -9, 1.6), (20, -2.4, 0.9))], lens=30)
    linear(bpy.data.objects["cam"]); linear(bpy.data.objects["tgt"])

def mannequin_walk_alley():
    ground(); sun(rot=(math.radians(65), 0, math.radians(70)))
    for side in (-1, 1):
        for y in range(-10, 60, 6):
            building(side * 4.5, y, 3, 5.6, random.uniform(5, 9), windows=False)
    for y in range(0, 50, 7):
        box((-2.6, y, 0.5), (0.8, 0.8, 1.0), mat(0.5))
    mannequin((0, 2, 0), (0, 12, 0), (0.75, 0.25, 0.25))
    camera([(1, (0.6, -3, 1.6), (0, 6, 1.3)), (N, (0.6, 7.5, 1.6), (0, 16, 1.3))], lens=28)
    linear(bpy.data.objects["cam"]); linear(bpy.data.objects["tgt"])

def game_scifi_corridor():
    ground(200, 0.4); area((0, 10, 3.2), 500, 2); area((0, 30, 3.2), 500, 2)
    for y in range(-2, 60, 4):
        box((-2.4, y, 1.75), (0.4, 0.6, 3.5), mat(0.55)); box((2.4, y, 1.75), (0.4, 0.6, 3.5), mat(0.55))
        box((0, y, 3.6), (5.2, 0.6, 0.3), mat(0.5))
    box((-2.7, 30, 1.75), (0.2, 64, 3.5), mat(0.7)); box((2.7, 30, 1.75), (0.2, 64, 3.5), mat(0.7))
    box((0, 30, 3.8), (5.6, 64, 0.2), mat(0.65))
    box((0, 46, 1.6), (3.2, 0.3, 3.2), mat(0.85))
    for y in (8, 18, 28):
        box((random.choice([-1.6, 1.6]), y, 0.5), (0.8, 0.8, 1.0), mat(0.45))
    camera([(1, (0, 0, 1.7), (0, 10, 1.6)), (N, (0, 26, 1.7), (0, 40, 1.6))], lens=20)

def game_castle_courtyard():
    ground(200, 0.6); sun(energy=4)
    for a in range(0, 360, 90):
        r = math.radians(a)
        box((math.cos(r) * 20, math.sin(r) * 20, 4), (40 if a % 180 == 90 else 2, 2 if a % 180 == 90 else 40, 8), mat(0.7))
    for x in (-20, 20):
        for y in (-20, 20):
            cyl((x, y, 6), 3, 12, mat(0.75)); cone((x, y, 14), 3.6, 4, mat(0.5))
    box((0, 8, 5), (10, 6, 10), mat(0.78)); cone((0, 8, 12), 5, 4, mat(0.5), verts=4)
    cyl((0, -4, 0.4), 2.5, 0.8, mat(0.6))
    for i in range(4):
        mannequin((-6 + i * 3, -12, 0), (-6 + i * 3, -6, 0), [(0.7, 0.5, 0.3), (0.3, 0.5, 0.7), (0.5, 0.7, 0.3), (0.6, 0.3, 0.6)][i], phase=i)
    camera([(1, (0, -18, 1.8), (0, 0, 2)), (N, (0, -26, 22), (0, 4, 4))], lens=24)

def bridge_flyover():
    ground(1000, 0.5)
    sun(energy=4)
    box((0, 0, 0.3), (1000, 60, 0.4), mat(0.35))
    box((0, 0, 9), (8, 120, 1.2), mat(0.75))
    for y in (-25, 25):
        box((0, y, 4.5), (6, 3, 9), mat(0.65)); box((0, y, 18), (1.5, 1.5, 18), mat(0.7))
    for y in range(-60, 61, 6):
        box((-4, y, 10), (0.3, 0.3, 1.6), mat(0.4)); box((4, y, 10), (0.3, 0.3, 1.6), mat(0.4))
    for side in (-1, 1):
        for x in range(-200, 201, 30):
            building(x, side * 80, 18, 18, random.uniform(10, 30), windows=False)
    camera([(1, (-60, -90, 35), (0, 0, 8)), (N, (60, -40, 25), (0, 20, 8))], lens=28)

def plaza_fountain():
    ground(300, 0.68); sun(energy=4)
    cyl((0, 0, 0.4), 5, 0.8, mat(0.8), verts=64); cyl((0, 0, 1.5), 1.2, 2.2, mat(0.75)); cyl((0, 0, 2.8), 2.2, 0.4, mat(0.8))
    random.seed(4)
    for a in range(0, 360, 30):
        r = math.radians(a)
        building(math.cos(r) * 45, math.sin(r) * 45, 14, 14, random.uniform(10, 18))
    cols = [(0.75, 0.6, 0.3), (0.3, 0.55, 0.7), (0.7, 0.3, 0.3), (0.4, 0.7, 0.4), (0.6, 0.5, 0.7)]
    for i in range(8):
        a = random.uniform(0, 2 * math.pi); b = a + random.uniform(0.5, 1.2)
        rad = random.uniform(9, 16)
        mannequin((math.cos(a) * rad, math.sin(a) * rad, 0), (math.cos(b) * rad, math.sin(b) * rad, 0), cols[i % 5], phase=i)
    camera([(1, (-22, -22, 3), (0, 0, 2)), (N, (-8, -28, 6), (0, 0, 2))], lens=26)

def warehouse_dolly():
    ground(200, 0.55); area((0, 10, 9), 2000, 10); area((0, 35, 9), 2000, 10)
    for x in (-6, -2, 2, 6):
        for y in range(0, 50, 2):
            for z in (0.6, 2.2, 3.8):
                box((x, y, z), (1.4, 1.8, 1.2), mat(round(random.uniform(0.45, 0.7), 2)))
            box((x, y, 4.5), (1.6, 2, 0.08), mat(0.4))
    box((0, 25, 10), (30, 60, 0.3), mat(0.7))
    car((0, 5, 0), (0, 25, 0), color=(0.8, 0.65, 0.2), scale=0.6)
    camera([(1, (0, -6, 2.0), (0, 20, 2)), (N, (0, 22, 3.0), (0, 45, 1.8))], lens=24)

def temple_stairs():
    ground(400, 0.6); sun(rot=(math.radians(40), 0, math.radians(-40)), energy=4)
    for i in range(20):
        box((0, i * 0.8, i * 0.35 + 0.175), (8, 0.8, 0.35), mat(0.75))
    base_y, base_z = 22, 7
    for i, (w, h) in enumerate([(14, 3), (11, 2.5), (8, 2.2), (5.5, 2)]):
        z = base_z + sum([3, 2.5, 2.2, 2][:i])
        box((0, base_y, z + h / 2), (w, w, h), mat(0.7))
        cone((0, base_y, z + h + 0.6), w * 0.75, 1.2, mat(0.4), verts=4)
    for x in (-5, 5):
        box((x, 0, 1.5), (0.6, 0.6, 3), mat(0.5))
    camera([(1, (0, -10, 1.2), (0, 4, 2)), (N, (0, -6, 3), (0, 22, 14))], lens=24)

def forest_path():
    ground(400, 0.5); sun(rot=(math.radians(55), 0, math.radians(60)), energy=4)
    box((0, 40, 0.02), (3, 120, 0.04), mat(0.7))
    random.seed(5)
    for _ in range(220):
        x = random.uniform(-40, 40); y = random.uniform(-5, 100)
        if abs(x) < 3:
            continue
        h = random.uniform(6, 14)
        cyl((x, y, h * 0.2), 0.25, h * 0.4, mat(0.35)); cone((x, y, h * 0.6), random.uniform(1.4, 2.4), h * 0.7, mat(0.55))
    for y in (12, 30):
        sphere((random.choice([-2.5, 2.5]), y, 0.5), 0.7, mat(0.5))
    camera([(1, (0, -2, 1.6), (0.5, 20, 2)), (60, (0.6, 14, 1.6), (-0.5, 35, 2)), (N, (0, 30, 1.6), (0.5, 55, 2))], lens=26)

def spaceship_hangar():
    ground(200, 0.45); area((0, 0, 14), 4000, 14); area((-15, -10, 6), 800, 6)
    box((0, 25, 8), (60, 1, 16), mat(0.7)); box((-30, 0, 8), (1, 50, 16), mat(0.7)); box((30, 0, 8), (1, 50, 16), mat(0.7))
    box((0, 0, 16), (60, 50, 0.4), mat(0.6))
    root = bpy.data.objects.new("ship", None); bpy.context.collection.objects.link(root)
    parts = [box((0, 0, 3), (4, 14, 2.2), mat(0.78)),
             cone((0, 8.5, 3), 1.6, 3.5, mat(0.78), verts=4),
             box((0, -1.5, 3), (16, 5, 0.4), mat(0.72)),
             box((0, -6.5, 4.8), (0.4, 3, 3.2), mat(0.72)),
             box((0, 2.5, 4.3), (1.8, 3, 0.9), mat(0.3))]
    for x in (-2.5, 2.5):
        parts.append(cyl((x, -7.5, 3), 0.9, 2, mat(0.35), rot=(math.pi / 2, 0, 0)))
    for x, y in ((-3, 2), (3, 2), (0, -5)):
        parts.append(cyl((x, y, 1), 0.2, 2, mat(0.4)))
    for p in parts:
        p.parent = root
    for i in range(3):
        mannequin((8 + i * 1.5, -12, 0), (6 + i * 1.5, -6, 0), (0.85, 0.6, 0.2), phase=i)
    keys = []
    for i, f in enumerate(range(1, N + 1, 20)):
        a = math.radians(-120 + i * 14)
        keys.append((f, (math.cos(a) * 22, math.sin(a) * 22, 4 + i * 0.6), (0, 0, 3)))
    keys.append((N, (math.cos(math.radians(-36)) * 22, math.sin(math.radians(-36)) * 22, 7.6), (0, 0, 3)))
    camera(keys, lens=28)

def desk_topdown():
    ground(20, 0.45); area((0, -1, 4), 120, 3); sun(energy=1.2)
    box((0, 0, 0.75), (2.4, 1.2, 0.06), mat(0.8))
    for x in (-1.1, 1.1):
        for y in (-0.5, 0.5):
            box((x, y, 0.37), (0.06, 0.06, 0.74), mat(0.3))
    box((0, 0.1, 0.79), (0.7, 0.48, 0.02), mat(0.35))
    box((0, 0.36, 0.95), (0.7, 0.02, 0.34), mat(0.35), rot=(math.radians(-15), 0, 0))
    cyl((0.65, -0.15, 0.83), 0.05, 0.12, mat(0.85))
    box((-0.7, -0.2, 0.79), (0.3, 0.42, 0.02), mat(0.95))
    cyl((-0.9, 0.35, 0.95), 0.03, 0.35, mat(0.4)); cone((-0.9, 0.35, 1.15), 0.12, 0.1, mat(0.4))
    sphere((0.85, 0.35, 0.86), 0.08, mat(0.55))
    camera([(1, (-1.2, -1.3, 2.4), (-0.6, 0.0, 0.78)), (N, (0.9, -1.3, 2.4), (0.5, 0.0, 0.78))], lens=30)

def train_station():
    ground(600, 0.55); sun(energy=4)
    box((0, -4, 0.5), (200, 5, 1.0), mat(0.75))
    for y in (0, 1.4):
        box((0, y, 0.08), (200, 0.12, 0.16), mat(0.3))
    for x in range(-60, 61, 10):
        box((x, -5.5, 3), (0.3, 0.3, 5), mat(0.5))
    box((0, -4.5, 5.6), (130, 4, 0.2), mat(0.65))
    root = bpy.data.objects.new("train", None); bpy.context.collection.objects.link(root)
    for i in range(4):
        c = box((i * -21, 0.7, 2.2), (20, 3, 3.6), mat(0.82)); c.parent = root
        w = box((i * -21, -0.82, 2.6), (18, 0.02, 1.0), mat(0.3)); w.parent = root
    cone((10.5, 0.7, 2.2), 1.8, 3, mat(0.82), verts=4).parent = root
    root.location = (90, 0, 0); root.keyframe_insert("location", frame=1)
    root.location = (8, 0, 0); root.keyframe_insert("location", frame=N)
    fc = root.animation_data.action.fcurves
    for c in fc:
        c.keyframe_points[0].interpolation = "SINE"; c.keyframe_points[0].easing = "EASE_OUT"
    for i in range(4):
        mannequin((-10 + i * 4, -5, 1.0), (-10 + i * 4 + 0.2, -5.2, 1.0), [(0.7, 0.5, 0.3), (0.3, 0.5, 0.7), (0.6, 0.3, 0.3), (0.4, 0.6, 0.4)][i], walk=False)
    camera([(1, (-20, -9, 2.8), (10, 0, 2)), (N, (-14, -9, 2.8), (12, 0, 2))], lens=24)

SCENES = {f.__name__: f for f in [
    city_street_dolly, city_aerial_orbit, living_room_pan, kitchen_push, product_turntable_bottle,
    product_headphones, car_road_tracking, mannequin_walk_alley, game_scifi_corridor, game_castle_courtyard,
    bridge_flyover, plaza_fountain, warehouse_dolly, temple_stairs, forest_path, spaceship_hangar,
    desk_topdown, train_station]}

def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene"); ap.add_argument("--out"); ap.add_argument("--list", action="store_true")
    ap.add_argument("--threads", type=int, default=16); ap.add_argument("--frames", type=str, default=None,
                    help="e.g. 1,60,120 to render only these frames (preview)")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(SCENES)); return
    global _o
    _o = None; _mats.clear()
    random.seed(0)
    s = reset(a.threads)
    SCENES[a.scene]()
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    frames = [int(x) for x in a.frames.split(",")] if a.frames else range(1, N + 1)
    for f in frames:
        s.frame_set(f)
        s.render.filepath = os.path.join(a.out, "frames", f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    print("DONE", a.scene)

if __name__ == "__main__":
    main()

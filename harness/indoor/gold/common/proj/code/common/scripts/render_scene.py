"""Render a scene.json blockout with the original camera (bpy, Cycles).

Each object's GT box is filled by a category template in the style of the H3
procedural blockouts (render_blockouts.py): cars = body + cabin + 4 wheels,
people = walking box mannequins, poles = cylinders, trees = trunk + crown,
buildings = blocks with window bands. Indoor scenes keep plain boxes. Objects
with "poly" are surfaces (road, sidewalk, crosswalk, markings: thin slabs) or
extruded footprints (buildings, "height"). Camera intrinsics follow K exactly
(principal point via lens shift). Writes <frames_dir>/####.png.

Usage (env blender, LD_LIBRARY_PATH=$E/lib):
  python render_scene.py --scene data/_unused/gt_blockout/ca1m/45261179/scene.json \
      --frames /tmp/v2b_render/ca1m_45261179 [--scale 0.5] [--stride 1] [--threads 32]
"""
import argparse, json, math, os, sys, zlib
import bpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prim_shapes as PS  # shaped indoor parts (cyl / tray / cup), same geometry as gpu_render.py
import bmesh  # only importable after bpy
from mathutils import Matrix, Vector

CV2BL = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))


def setup(sc, scale, threads, samples, gpu=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    if gpu is not None:
        # one CUDA device per process (CUDA_VISIBLE_DEVICES picks which)
        pr = bpy.context.preferences.addons["cycles"].preferences
        pr.compute_device_type = "CUDA"; pr.get_devices()
        for d in pr.devices:
            d.use = d.type == "CUDA"
        s.cycles.device = "GPU"
    s.cycles.samples = samples
    s.cycles.use_denoising = True
    s.cycles.max_bounces = 3
    s.render.threads_mode = "FIXED"
    s.render.threads = threads
    s.render.resolution_x = round(sc["width"] * scale)
    s.render.resolution_y = round(sc["height"] * scale)
    s.render.image_settings.file_format = "PNG"
    s.view_settings.view_transform = "AgX"
    w = bpy.data.worlds.new("w"); s.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    # outdoor: pale blue sky so the horizon separates from the dark ground
    bg.inputs[0].default_value = (0.62, 0.72, 0.86, 1) if sc.get("outdoor") else (0.55, 0.57, 0.6, 1)
    bg.inputs[1].default_value = 0.8 if sc.get("outdoor") else 1.0
    if sc.get("outdoor"):
        d = bpy.data.lights.new("sun", "SUN"); d.energy = 2.5; d.angle = math.radians(3)
        o = bpy.data.objects.new("sun", d); o.rotation_euler = (math.radians(50), 0, math.radians(35))
        s.collection.objects.link(o)
    return s


_mats = {}
def mat(key, v):
    if key not in _mats:
        m = bpy.data.materials.new(key); m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*v, 1)
        b.inputs["Roughness"].default_value = 0.85
        _mats[key] = m
    return _mats[key]


def h01(x):
    return (zlib.crc32(str(x).encode()) % 1000) / 1000


def gray_for(o, outdoor):
    if o["kind"] == "human":
        return "human", (0.80, 0.58, 0.42)
    if o["kind"] == "stuff":
        # ground / walls darker than objects so boxes read against them
        return ("stuff_o", (0.10, 0.10, 0.11)) if outdoor else ("stuff_i", (0.50, 0.50, 0.51))
    # stable per-category shade so neighbouring objects stay distinguishable
    g = 0.68 + 0.27 * h01(o["category"])
    return f"g{g:.3f}", (g, g, g)


def box_matrix(b):
    R = Matrix(b["R"])
    return Matrix.Translation(Vector(b["center"])) @ R.to_4x4() @ Matrix.Diagonal((*b["size"], 1))


# ---------------------------------------------------------------- templates
CAR_COLORS = [(0.85, 0.128, 0.128), (0.186, 0.62, 0.457), (0.85, 0.128, 0.669), (0.24, 0.62, 0.186), (0.489, 0.128, 0.85), (0.566, 0.62, 0.186), (0.128, 0.308, 0.85), (0.62, 0.349, 0.186), (0.128, 0.85, 0.85), (0.62, 0.186, 0.349), (0.128, 0.85, 0.308), (0.566, 0.186, 0.62), (0.489, 0.85, 0.128), (0.24, 0.186, 0.62), (0.85, 0.669, 0.128), (0.186, 0.457, 0.62)]  # 16 saturated identity colours, index int(h01(id) * 16)
SHIRTS = [(0.75, 0.6, 0.3), (0.4, 0.55, 0.75), (0.75, 0.25, 0.25), (0.45, 0.65, 0.45), (0.6, 0.45, 0.7)]


# ---- tmplfix_v24: category -> template by whole tokens (was: substring of the space-stripped name) ----
import re as _tf_re
_TF_PARTS = ("arm", "head", "bracket", "housing", "cap", "base", "crossarm", "mastarm")   # fixture sub-parts: drawn as their own box
_TF_FIXTURE = ("light", "sign", "pole")                                                 # templates a sub-part word overrides
_TF_OUT = (((("bicycle",), ("motorcycle",), ("cyclist",), ("bicyclist",), ("motorcyclist",), ("rider",)), "bike"),
           (((("bus",), ("truck",), ("trailer",), ("construction",), ("emergency",), ("caravan",))), "truck"),
           ((("car",), ("vehicle",), ("van",)), "car"), ((("tree",), ("vegetation",)), "tree"),
           ((("traffic", "light"), ("signal",)), "light"), ((("sign",),), "sign"),
           ((("pole",), ("lamp",)), "pole"), ((("cone",),), "cone"), ((("building",),), "building"))
_TF_VOCAB = {w for keys, _ in _TF_OUT for k in keys for w in k} | set(_TF_PARTS) | {
    "traffic", "street", "post", "board", "plate", "box", "palm", "stop", "rack", "bike", "fire", "hydrant", "road", "utility"}


def _tf_split(w):
    """split a run-together lower-case word into known words (trafficlight -> traffic light); unchanged if it does not split fully."""
    best = {0: []}
    for i in range(1, len(w) + 1):
        for j in range(i):
            if j in best and w[j:i] in _TF_VOCAB:
                best[i] = best[j] + [w[j:i]]; break
    return best.get(len(w)) or [w]


def cat_tokens(cat):
    out = []
    for p in _tf_re.split(r"[^A-Za-z0-9]+", str(cat)):
        for t in _tf_re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+", p):
            t = t.lower()
            for s in _tf_split(t):
                out.append(s[:-1] if s.endswith("s") and s not in _TF_VOCAB and s[:-1] in _TF_VOCAB else s)
    return out


def _tf_has(toks, key):
    n = len(key)
    return any(tuple(toks[i:i + n]) == key for i in range(len(toks) - n + 1))


def outdoor_template(cat):
    toks = cat_tokens(cat)
    t = "box"
    for keys, tt in _TF_OUT:
        if any(_tf_has(toks, k) for k in keys):
            t = tt; break
    if t in _TF_FIXTURE and any(p in toks for p in _TF_PARTS):
        return "box"          # arm / head / housing / bracket ... of a light / sign / pole: draw its own box, not the whole-fixture template
    return t


def template_of(o, outdoor):
    c = o["category"].lower().replace(" ", "")
    if o["kind"] == "human" or "pedestrian" in c or "person" in c:
        return "person"
    if o["kind"] == "stuff":
        return "box"
    if not outdoor:
        for keys, t in ((("table", "desk"), "table"), (("chair", "stool"), "seat"), (("bed",), "bed"),
                        (("cabinet", "nightstand", "drawer", "dresser", "shelf"), "cabinet"),
                        (("plant",), "plant")):
            if any(k in c for k in keys) and "light" not in c:
                return t
        return "box"
    return outdoor_template(o["category"])   # tmplfix_v24: whole-token match + sub-part priority (was substring match)


def canon(R, size, idx=None):
    """Reorder box axes to (forward = longer horizontal, left, up); returns (R4, L, W, H, idx)."""
    R = Matrix(R)
    cols = [Vector(R.col[i]) for i in range(3)]
    if idx is None:
        up = max(range(3), key=lambda i: abs(cols[i].z))
        hz = [i for i in range(3) if i != up]
        f = max(hz, key=lambda i: size[i])
        idx = (f, up)
    f, up = idx
    u = cols[up] * (1 if cols[up].z >= 0 else -1)
    fw = cols[f]
    l = u.cross(fw)
    M = Matrix((fw, l, u)).transposed().to_4x4()
    side = [i for i in range(3) if i not in idx][0]
    return M, size[f], size[side], size[up], idx


def part_box(root, loc, dims, m):
    bpy.ops.mesh.primitive_cube_add(size=1)
    p = bpy.context.object; p.data.materials.append(m)
    p.parent = root; p.location = loc; p.scale = dims
    return p


def part_cyl(root, loc, r, h, m, rot=(0, 0, 0), verts=20):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, vertices=verts)
    p = bpy.context.object; p.data.materials.append(m)
    p.parent = root; p.location = loc; p.rotation_euler = rot
    return p


def part_sphere(root, loc, r, m, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=20, ring_count=10)
    p = bpy.context.object; p.data.materials.append(m); bpy.ops.object.shade_smooth()
    p.parent = root; p.location = loc; p.scale = scale
    return p


def build_template(t, root, o, L, W, H):
    """Parts in canonical box frame (x fwd, y left, z up, origin = box centre). Returns swinging joints."""
    z0 = -H / 2
    if t == "car":
        col = mat(f"car{int(h01(o['id']) * len(CAR_COLORS))}", CAR_COLORS[int(h01(o["id"]) * len(CAR_COLORS))])
        r = min(0.36, 0.22 * H)
        part_box(root, (0, 0, z0 + r * 0.9 + 0.27 * H), (L, W, 0.5 * H), col)
        part_box(root, (-0.06 * L, 0, z0 + r * 0.9 + 0.52 * H + 0.2 * H), (0.52 * L, 0.88 * W, 0.4 * H), mat("glass", (0.42, 0.44, 0.47)))
        for x in (-0.32, 0.32):
            for y in (-1, 1):
                part_cyl(root, (x * L, y * 0.42 * W, z0 + r), r, 0.22, mat("tyre", (0.14, 0.14, 0.15)), rot=(math.pi / 2, 0, 0))
        return []
    if t == "truck":
        col = mat(f"trk{int(h01(o['id']) * len(CAR_COLORS))}", CAR_COLORS[int(h01(o["id"]) * len(CAR_COLORS))])
        r = min(0.5, 0.15 * H)
        cab = min(2.4, 0.25 * L)
        part_box(root, (L / 2 - cab / 2, 0, z0 + r + 0.4 * (H - r)), (cab, W, 0.8 * (H - r)), col)
        part_box(root, (-cab / 2, 0, z0 + r + (H - r) / 2), (L - cab - 0.15, W, H - r), mat("cargo", (0.72, 0.72, 0.7)))
        for x in (-0.38, -0.2, 0.36):
            for y in (-1, 1):
                part_cyl(root, (x * L, y * 0.42 * W, z0 + r), r, 0.3, mat("tyre", (0.14, 0.14, 0.15)), rot=(math.pi / 2, 0, 0))
        return []
    if t == "bike":
        r = min(0.35, 0.3 * H)
        for x in (-0.33, 0.33):
            part_cyl(root, (x * L, 0, z0 + r), r, 0.06, mat("tyre", (0.14, 0.14, 0.15)), rot=(math.pi / 2, 0, 0))
        part_box(root, (0, 0, z0 + r * 1.3), (0.66 * L, 0.08, 0.12), mat("frame", (0.3, 0.3, 0.32)))
        if H > 1.2:  # rider
            sh = mat(f"shirt{h01(o['id']):.2f}", SHIRTS[int(h01(o["id"]) * len(SHIRTS))])
            part_box(root, (0, 0, z0 + 0.62 * H), (0.25, 0.4, 0.34 * H), sh)
            part_sphere(root, (0.05, 0, z0 + 0.88 * H), 0.12, mat("skin", (0.85, 0.85, 0.85)))
        return []
    if t == "person":
        s = H / 1.8
        sh = mat(f"shirt{h01(o['id']):.2f}", SHIRTS[int(h01(o["id"]) * len(SHIRTS))])
        legm = mat("legs", (0.35, 0.35, 0.36))
        part_box(root, (0, 0, z0 + 1.15 * s), (0.24 * s, 0.42 * s, 0.62 * s), sh)
        part_sphere(root, (0, 0, z0 + 1.62 * s), 0.13 * s, mat("skin", (0.85, 0.85, 0.85)))
        joints = []
        for side in (-1, 1):
            for (jz, jy, dims, m, sw) in ((0.84, 0.11, (0.17, 0.15, 0.82), legm, side),
                                          (1.42, 0.27, (0.12, 0.1, 0.6), sh, -side)):
                j = bpy.data.objects.new("joint", None); bpy.context.collection.objects.link(j)
                j.parent = root; j.location = (0, side * jy * s, z0 + jz * s)
                part_box(j, (0, 0, -dims[2] * s / 2), tuple(d * s for d in dims), m)
                joints.append((j, sw))
        return joints
    if t == "tree":
        bark = mat("bark", (0.32, 0.27, 0.22))
        crown = mat(f"crown{0.5 + 0.2 * h01(o['id']):.2f}", (0.5 + 0.2 * h01(o["id"]),) * 3)
        if H < 4 and o.get("crown_only", True):  # KITTI-360 crowns float: add a trunk below
            part_cyl(root, (0, 0, z0 - 1.5), 0.15, 3.0 + 0.3 * H, bark)
        else:
            part_cyl(root, (0, 0, z0 + 0.2 * H), max(0.12, 0.05 * min(L, W)), 0.4 * H, bark)
        part_sphere(root, (0, 0, z0 + (0.65 * H if H >= 4 else H / 2)), 0.5, crown,
                    scale=(L, W, 0.7 * H if H >= 4 else H))
        return []
    if t == "pole":
        m = mat("pole", (0.3, 0.3, 0.32))
        part_cyl(root, (0, 0, 0), max(0.06, min(L, W) / 2), H, m, verts=12)
        if "lamp" in o["category"].lower():
            part_box(root, (0.4, 0, H / 2 - 0.1), (0.9, 0.2, 0.12), m)
        return []
    if t in ("sign", "light"):
        m = mat("pole", (0.3, 0.3, 0.32))
        head = min(H * 0.35, 1.0)
        part_cyl(root, (0, 0, -head / 2), 0.05, H - head, m, verts=12)
        part_box(root, (0, 0, H / 2 - head / 2), (max(0.08, L * 0.3), max(0.5, W), head),
                 mat("signface", (0.9, 0.9, 0.88)) if t == "sign" else mat("lighthead", (0.2, 0.2, 0.22)))
        return []
    if t == "cone":
        bpy.ops.mesh.primitive_cone_add(radius1=max(L, W) / 2, depth=H, vertices=16)
        p = bpy.context.object; p.data.materials.append(mat("cone", (0.85, 0.45, 0.2))); p.parent = root
        return []
    if t == "table":
        wood = mat("wood", (0.62, 0.55, 0.47)); th = min(0.05, 0.1 * H); lg = min(0.06, 0.1 * min(L, W))
        part_box(root, (0, 0, H / 2 - th / 2), (L, W, th), wood)
        for x in (-1, 1):
            for y in (-1, 1):
                part_box(root, (x * (L / 2 - lg), y * (W / 2 - lg), -th / 2), (lg, lg, H - th), mat("leg", (0.35, 0.33, 0.3)))
        return []
    if t == "seat":
        stool = "stool" in o["category"].lower()
        m = mat("seat", (0.5, 0.5, 0.52)); sh = H if stool else min(0.47, 0.55 * H); th = 0.05; lg = 0.04
        part_box(root, (0, 0, z0 + sh - th / 2), (L, W, th), m)
        for x in (-1, 1):
            for y in (-1, 1):
                part_box(root, (x * (L / 2 - lg), y * (W / 2 - lg), z0 + (sh - th) / 2), (lg, lg, sh - th), mat("leg", (0.35, 0.33, 0.3)))
        if not stool and H > 0.7:  # backrest: unknown side, use the short edge at -x (marked approximate)
            part_box(root, (-L / 2 + 0.03, 0, z0 + sh + (H - sh) / 2), (0.05, W, H - sh), m)
        return []
    if t == "bed":
        part_box(root, (0, 0, z0 + 0.3 * H), (L, W, 0.6 * H), mat("bedbase", (0.45, 0.42, 0.4)))
        part_box(root, (0, 0, z0 + 0.8 * H), (0.97 * L, 0.97 * W, 0.4 * H), mat("mattress", (0.88, 0.88, 0.86)))
        return []
    if t == "cabinet":
        part_box(root, (0, 0, 0), (L, W, H), mat("cab", (0.7, 0.68, 0.64)))
        n = max(1, min(4, int(H / 0.35)))
        for i in range(1, n):  # drawer / shelf gaps as dark bands
            part_box(root, (0, 0, z0 + H * i / n), (L + 0.01, W + 0.01, 0.015), mat("gap", (0.25, 0.25, 0.26)))
        return []
    if t == "plant":
        part_cyl(root, (0, 0, z0 + 0.15 * H), min(L, W) * 0.3, 0.3 * H, mat("pot", (0.55, 0.38, 0.3)))
        part_sphere(root, (0, 0, z0 + 0.62 * H), 0.5, mat("leaf", (0.42, 0.55, 0.4)), scale=(L, W, 0.7 * H))
        return []
    if t == "building":
        g = 0.62 + 0.2 * h01(o["id"])
        part_box(root, (0, 0, 0), (L, W, H), mat(f"bld{g:.2f}", (g, g, g)))
        for z in range(3, int(H) - 1, 3):
            part_box(root, (0, 0, z0 + z), (L + 0.06, W + 0.06, 0.9), mat("win", (0.3, 0.3, 0.32)))
        return []
    return None


# SMPL 24-joint skeleton -> blocky mannequin bones (a, b, width, part)
BONES = [(1, 4, 0.16, "leg"), (4, 7, 0.13, "leg"), (2, 5, 0.16, "leg"), (5, 8, 0.13, "leg"),
         (7, 10, 0.10, "leg"), (8, 11, 0.10, "leg"),
         (16, 18, 0.11, "shirt"), (18, 20, 0.09, "shirt"), (17, 19, 0.11, "shirt"), (19, 21, 0.09, "shirt")]


def bone_matrix(a, b, w, fwd):
    d = b - a; L = max(d.length, 1e-3); z = d / L
    x = fwd - z * fwd.dot(z)
    x = x.normalized() if x.length > 1e-4 else z.orthogonal().normalized()
    y = z.cross(x)
    R = Matrix((x, y, z)).transposed().to_4x4()
    return Matrix.Translation((a + b) / 2) @ R @ Matrix.Diagonal((w, w, L, 1))


def add_posed_person(o, nframes):
    """Mannequin whose bones follow per-frame world joints (o["poses"]: {frame: 24x3})."""
    boxes = {b["frame"]: b for b in o["boxes"]}
    poses = {int(k): [Vector(j) for j in v] for k, v in o["poses"].items()}
    have = sorted(poses)
    sh = mat(f"shirt{h01(o['id']):.2f}", SHIRTS[int(h01(o["id"]) * len(SHIRTS))])
    legm = mat("legs", (0.35, 0.35, 0.36)); skin = mat("skin", (0.85, 0.85, 0.85))
    parts = []
    for a, b, w, kind in BONES:
        bpy.ops.mesh.primitive_cube_add(size=1); p = bpy.context.object
        p.data.materials.append(legm if kind == "leg" else sh); parts.append(("bone", (a, b, w), p))
    bpy.ops.mesh.primitive_cube_add(size=1); torso = bpy.context.object; torso.data.materials.append(sh)
    parts.append(("torso", None, torso))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=20, ring_count=10); head = bpy.context.object
    bpy.ops.object.shade_smooth(); head.data.materials.append(skin); parts.append(("head", None, head))

    def joints_at(f):
        if f in poses:
            return poses[f]
        k = min(have, key=lambda q: abs(q - f))          # nearest posed frame, carried with the box
        off = Vector(boxes[f]["center"]) - Vector(boxes[k]["center"]) if k in boxes else Vector()
        off.z = 0
        return [j + off for j in poses[k]]

    for f in range(nframes):
        vis = f in boxes
        for _, _, p in parts:
            p.hide_render = not vis; p.keyframe_insert("hide_render", frame=f)
        if not vis:
            continue
        J = joints_at(f)
        hips = J[2] - J[1]; up = (J[12] - J[0]).normalized()
        fwd = up.cross(hips).normalized() if hips.length > 1e-4 else Vector((1, 0, 0))
        for kind, arg, p in parts:
            if kind == "bone":
                a, b, w = arg; M = bone_matrix(J[a], J[b], w, fwd)
            elif kind == "torso":
                width = max((J[17] - J[16]).length, 0.3)
                M = bone_matrix(J[0], J[12], 0.22, fwd); M = M @ Matrix.Diagonal((1, width / 0.22, 1, 1))
            else:
                r = max(0.09, 0.55 * (J[15] - J[12]).length)
                M = Matrix.Translation(J[15] + up * r * 0.3) @ Matrix.Diagonal((r, r, r * 1.1, 1))
            p.matrix_world = M
            for path in ("location", "rotation_euler", "scale"):
                p.keyframe_insert(path, frame=f)
    for _, _, p in parts:
        for fc in p.animation_data.action.fcurves:
            for k in fc.keyframe_points:
                k.interpolation = "CONSTANT" if fc.data_path == "hide_render" else "LINEAR"


USE_PARTS = True   # render_passes.py --mode L0 switches it off (plain GT boxes)
PART_MATS = {"top": ("wood", (0.62, 0.55, 0.47)), "base": ("cab", (0.7, 0.68, 0.64)), "seat": ("seat", (0.5, 0.5, 0.52)),
             "leg": ("leg", (0.35, 0.33, 0.3))}


def add_parts(o, outdoor):
    """Indoor static object with laser-carved parts (o["parts"]: world boxes, see ca1m_shape.py)."""
    root = bpy.data.objects.new(str(o["id"])[:60], None); bpy.context.collection.objects.link(root)
    for p in o["parts"]:
        if p.get("shape", "box") == "box":
            bpy.ops.mesh.primitive_cube_add(size=1)
            ob = bpy.context.object
            ob.data.materials.append(mat(*PART_MATS.get(p.get("m"), gray_for(o, outdoor))))
            ob.matrix_world = box_matrix(p); ob.parent = root
            continue
        for key, M in PS.part_prims(p):         # cyl / tray / cup: the exact meshes gpu_render.py rasterises
            v, f = PS.unit_mesh(key)
            me = bpy.data.meshes.new(f"{str(o['id'])[:40]}_{p.get('shape')}")
            me.from_pydata([tuple(map(float, x)) for x in v], [], [tuple(map(int, t)) for t in f]); me.update()
            ob = bpy.data.objects.new(me.name, me); bpy.context.collection.objects.link(ob)
            ob.data.materials.append(mat(*PART_MATS.get(p.get("m"), gray_for(o, outdoor))))
            ob.matrix_world = Matrix([list(r) for r in M]); ob.parent = root


def _pmat(o, p, outdoor):
    c = p.get("rgb")
    if c is not None:
        return mat("rgb%.2f_%.2f_%.2f" % tuple(c), tuple(c))
    return mat(*PART_MATS.get(p.get("m"), gray_for(o, outdoor)))


def add_mesh_parts(o, parent, parts, outdoor, local=False):
    """Template-fit parts (box / cyl / ell, prim_shapes geometry) as children of `parent`; local=True: matrices are
    in the parent's frame (o["lparts"]), else world (o["parts"])."""
    for p in parts:
        for key, M in PS.part_prims(p):
            v, f = PS.unit_mesh(key)
            me = bpy.data.meshes.new(f"{str(o['id'])[:40]}_{p.get('shape', 'box')}")
            me.from_pydata([tuple(map(float, x)) for x in v], [], [tuple(map(int, t)) for t in f]); me.update()
            ob = bpy.data.objects.new(me.name, me); bpy.context.collection.objects.link(ob)
            ob.data.materials.append(_pmat(o, p, outdoor))
            ob.parent = parent
            if local:
                ob.matrix_parent_inverse = Matrix.Identity(4); ob.matrix_basis = Matrix([list(r) for r in M])
            else:
                ob.matrix_world = Matrix([list(r) for r in M])


def add_lparts_object(o, nframes):
    """Vehicle template (gtq_out_tmpl): parts in the box frame, parent empty keyframed with the per-frame box pose."""
    import numpy as _np
    boxes = o["boxes"]
    ob = bpy.data.objects.new(str(o["id"])[:60], None); bpy.context.collection.objects.link(ob)
    add_mesh_parts(o, ob, o["lparts"], True, local=True)
    tf = lambda b: Matrix.Translation(Vector(b["center"])) @ Matrix([list(r) + [0.0] for r in b["R"]] + [[0.0, 0.0, 0.0, 1.0]])
    if len(boxes) == 1 and boxes[0]["frame"] == -1:
        ob.matrix_world = tf(boxes[0]); return
    present = {b["frame"] for b in boxes}
    for b in boxes:
        ob.matrix_world = tf(b)
        ob.keyframe_insert("location", frame=b["frame"]); ob.keyframe_insert("rotation_euler", frame=b["frame"])
    for c in ob.children_recursive:
        for f in range(nframes):
            c.hide_render = f not in present; c.keyframe_insert("hide_render", frame=f)
        for fc in c.animation_data.action.fcurves:
            for k in fc.keyframe_points:
                k.interpolation = "CONSTANT"


def add_object(o, nframes, outdoor=False):
    boxes = o["boxes"]
    if (USE_PARTS and not outdoor and o.get("parts") and o["kind"] != "human" and len(boxes) == 1 and boxes[0]["frame"] == -1
            and template_of(o, outdoor) != "person"):
        return add_parts(o, outdoor)
    if USE_PARTS and outdoor and o.get("parts") and o["kind"] != "human" and len(boxes) == 1 and boxes[0]["frame"] == -1:
        root = bpy.data.objects.new(str(o["id"])[:60], None); bpy.context.collection.objects.link(root)
        return add_mesh_parts(o, root, o["parts"], True)
    if USE_PARTS and o.get("lparts") and o["kind"] != "human":
        return add_lparts_object(o, nframes)
    t = template_of(o, outdoor)
    if t == "person" and o.get("poses"):
        return add_posed_person(o, nframes)
    if t == "box":
        bpy.ops.mesh.primitive_cube_add(size=1)
        ob = bpy.context.object
        ob.data.materials.append(mat(*gray_for(o, outdoor)))
        tf = box_matrix
    else:
        ob = bpy.data.objects.new("obj", None); bpy.context.collection.objects.link(ob)
        M0, L, W, H, idx = canon(boxes[0]["R"], boxes[0]["size"])
        joints = build_template(t, ob, o, L, W, H)
        tf = lambda b: Matrix.Translation(Vector(b["center"])) @ canon(b["R"], b["size"], idx)[0]
    ob.name = str(o["id"])[:60]
    if len(boxes) == 1 and boxes[0]["frame"] == -1:
        ob.matrix_world = tf(boxes[0])
        return
    present = {b["frame"] for b in boxes}
    for b in boxes:
        ob.matrix_world = tf(b)
        ob.keyframe_insert("location", frame=b["frame"])
        ob.keyframe_insert("rotation_euler", frame=b["frame"])
        if t == "box":
            ob.keyframe_insert("scale", frame=b["frame"])
    # hide outside the annotated span and in gaps (children follow the parent)
    for f in range(nframes):
        ob.hide_render = f not in present
        ob.keyframe_insert("hide_render", frame=f)
    if t != "box":
        for c in ob.children_recursive:
            c.hide_render = True; c.keyframe_insert("hide_render", frame=0)
            for f in range(nframes):
                c.hide_render = f not in present; c.keyframe_insert("hide_render", frame=f)
            for fc in c.animation_data.action.fcurves:
                for k in fc.keyframe_points:
                    k.interpolation = "CONSTANT"
    for fc in ob.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "CONSTANT" if fc.data_path == "hide_render" else "LINEAR"
    if t == "person" and joints:
        # leg/arm swing driven by distance walked (stride ~1.4 m per cycle)
        bs = sorted(boxes, key=lambda b: b["frame"]); dist = 0.0; prev = None
        for b in bs:
            c = Vector(b["center"])
            if prev is not None:
                dist += (c - prev).length
            prev = c
            a = math.sin(dist / 1.4 * 2 * math.pi) * min(0.45, 0.45 * dist / 0.5 if dist < 0.5 else 0.45)
            for j, side in joints:
                j.rotation_euler = (0, a * side, 0); j.keyframe_insert("rotation_euler", frame=b["frame"])


def add_surface(o):
    """Polygon slab (road / sidewalk / marking) or extruded footprint (building)."""
    pts = [Vector(p) for p in o["poly"]]
    if len(pts) < 3:
        return
    up = o.get("height", 0.0); down = o.get("thickness", 0.02 if not up else 0.0)
    bm = bmesh.new()
    top = [bm.verts.new((p.x, p.y, p.z + up)) for p in pts]
    bot = [bm.verts.new((p.x, p.y, p.z - down)) for p in pts]
    try:
        bm.faces.new(top); bm.faces.new(list(reversed(bot)))
        for i in range(len(pts)):
            j = (i + 1) % len(pts)
            bm.faces.new((bot[i], bot[j], top[j], top[i]))
    except ValueError:
        bm.free(); return
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(str(o["id"])[:60]); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(me.name, me); bpy.context.collection.objects.link(ob)
    c = o["category"]
    shade = {"road": 0.16, "drivable_area": 0.16, "lane": 0.16, "sidewalk": 0.42, "walkway": 0.42,
             "carpark": 0.24, "parking": 0.24, "crosswalk": 0.85, "ped_crossing": 0.85, "marking": 0.9,
             "curb": 0.5, "ground": 0.10, "terrain": 0.28, "grass": 0.28, "path": 0.42}.get(c)
    if c == "building":
        g = 0.62 + 0.2 * h01(o["id"])
        me.materials.append(mat(f"bld{g:.2f}", (g, g, g)))
        if up > 6:  # window bands: slightly inflated copies of the footprint
            cen = sum(pts, Vector()) / len(pts)
            for z in range(3, int(up) - 1, 3):
                band = dict(id=f"{o['id']}_w{z}", category="window", poly=[[*(cen + (p - cen) * 1.004 + Vector((0, 0, 0)))][:2] + [p.z + z - 0.45] for p in pts], height=0.9, thickness=0.0)
                add_surface(band)
    elif c == "window":
        me.materials.append(mat("win", (0.3, 0.3, 0.32)))
    elif c == "water":   # same tint as gpu_render.SURF_RGB
        me.materials.append(mat("water", (0.10, 0.15, 0.22)))
    else:
        v = shade if shade is not None else 0.35
        me.materials.append(mat(f"surf{v:.2f}", (v, v, v)))


def add_camera(s, sc):
    cd = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cd)
    s.collection.objects.link(cam); s.camera = cam
    cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0
    cd.clip_start, cd.clip_end = 0.05, 500
    W, H = sc["width"], sc["height"]
    for i, fr in enumerate(sc["frames"]):
        K = fr["K"]
        cd.lens = K[0][0] / W * cd.sensor_width
        cd.shift_x = (W / 2 - K[0][2]) / max(W, H)
        cd.shift_y = (K[1][2] - H / 2) / max(W, H)
        cam.matrix_world = Matrix(fr["c2w"]) @ CV2BL
        cam.keyframe_insert("location", frame=i)
        cam.keyframe_insert("rotation_euler", frame=i)
        for p in ("lens", "shift_x", "shift_y"):
            cd.keyframe_insert(p, frame=i)
    return cam


def find_poses(sc, scene_dir):
    """poses.json next to the scene file, else the dataset's original scene dir (refined versions live elsewhere)."""
    c = [os.path.join(scene_dir, "poses.json")] if scene_dir else []
    seq = str(sc.get("seq", ""))
    if seq:   # dataset names in scene.json ("waymo_v2", "av2") do not always match the directory names: match on seq
        import glob
        c += sorted(glob.glob(os.path.join(os.environ["V2B_PROJ"] + os.environ.get("V2B_EXTRA_GT_ROOT", "/_unset_extra_gt_root") + "/gt_blockout", "*", seq, "poses.json")))
    return next((p for p in c if os.path.exists(p)), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--min_size", type=float, default=0.12)
    ap.add_argument("--no_poses", action="store_true")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    a = ap.parse_args()
    sc = json.load(open(a.scene))
    pj = find_poses(sc, os.path.dirname(os.path.abspath(a.scene)))
    if pj and not a.no_poses:
        # per-frame SMPL joints from an image HMR model, anchored to the GT boxes (see hmr_post.py)
        P = json.load(open(pj))["objects"]
        for o in sc["objects"]:
            if str(o["id"]) in P and P[str(o["id"])]:
                o["poses"] = P[str(o["id"])]
    s = setup(sc, a.scale, a.threads, a.samples, 0 if a.gpu else None)
    n = len(sc["frames"])
    for o in sc["objects"]:
        if "poly" in o:
            add_surface(o)
        elif not sc.get("outdoor") and o["kind"] != "stuff" and max(o["boxes"][0]["size"]) < a.min_size:
            continue  # sub-12 cm clutter (outlets, spoons) is below blockout granularity
        else:
            add_object(o, n, bool(sc.get("outdoor")))
    cam = add_camera(s, sc)
    if not sc.get("outdoor"):
        # closed rooms block the world light; carry a soft headlight with the camera
        ld = bpy.data.lights.new("head", "POINT"); ld.energy = 60; ld.shadow_soft_size = 0.5
        lo = bpy.data.objects.new("head", ld); lo.parent = cam; lo.location = (0.3, 0.4, 0.2)
        s.collection.objects.link(lo)
    for fc in s.camera.animation_data.action.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "CONSTANT"  # cameras are per-frame samples, no blending
    os.makedirs(a.frames, exist_ok=True)
    todo = range(a.start, min(n, a.end or n), a.stride)
    for i in todo:
        s.frame_set(i)
        s.render.filepath = f"{a.frames}/{i:04d}.png"
        bpy.ops.render.render(write_still=True)
    print("rendered", len(todo), "frames")


if __name__ == "__main__":
    main()

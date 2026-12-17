"""GPU (torch) drop-in for render_passes.py: per-pixel camera-z depth + object id of a gt_blockout scene.

Rebuilds exactly the geometry render_scene.py makes in Blender (same category templates, part boxes, posed
mannequins, polygon slabs / extruded footprints with window bands, indoor min_size cut, L0 = plain boxes,
shaped indoor parts cyl / tray / cup from prim_shapes.py) as
triangle meshes, then rasterises them with a z-buffer on the GPU (near-plane clipping at 0.05 m, far 500 m,
pixel-centre sampling, perspective-correct depth). Output per frame: <out>/####.npz with depth (float32,
camera z in m, 0 = nothing) and idx (int32, 0 = nothing, else 1 + index into scene["objects"]) -- identical
contract to render_passes.py, so hg_core.render_passes can switch backends (HG_RENDERER=torch).

Usage:  python gpu_render.py --scene S.json --out DIR --scale 0.25 --frames 0,5,10 [--mode L1|L0]
"""
import argparse, json, math, os, sys, zlib
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prim_shapes as PS   # shaped indoor parts (cyl / tray / cup), shared with render_scene.py

# ------------------------------------------------------------------ unit meshes (Blender primitive layouts)
def _cube():
    v = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], np.float32)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, np.array([t for a, b, c, d in q for t in ((a, b, c), (a, c, d))], np.int64)


def _cyl(n):  # radius 1, depth 1 (z in [-.5,.5]); caps are n-gons (fan)
    a = np.arange(n) * 2 * np.pi / n
    ring = np.stack([np.sin(a), np.cos(a)], 1)
    v = np.concatenate([np.c_[ring, np.full(n, -.5)], np.c_[ring, np.full(n, .5)]]).astype(np.float32)
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, n + j), (i, n + j, n + i)]
    f += [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i, n + i + 1) for i in range(1, n - 1)]
    return v, np.array(f, np.int64)


def _cone(n):  # radius1 1, depth 1, apex at +z
    a = np.arange(n) * 2 * np.pi / n
    v = np.concatenate([np.c_[np.sin(a), np.cos(a), np.full(n, -.5)], [[0, 0, .5]]]).astype(np.float32)
    f = [(i, (i + 1) % n, n) for i in range(n)] + [(0, i, i + 1) for i in range(1, n - 1)]
    return v, np.array(f, np.int64)


def _sphere(seg=20, rings=10):  # radius 1 uv sphere
    v = [[0, 0, 1]]
    for r in range(1, rings):
        th = np.pi * r / rings
        for s in range(seg):
            ph = 2 * np.pi * s / seg
            v.append([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    v.append([0, 0, -1]); v = np.array(v, np.float32)
    f = []; ring = lambda r, s: 1 + (r - 1) * seg + (s % seg)
    for s in range(seg):
        f.append((0, ring(1, s), ring(1, s + 1)))
        f.append((len(v) - 1, ring(rings - 1, s + 1), ring(rings - 1, s)))
    for r in range(1, rings - 1):
        for s in range(seg):
            a, b, c, d = ring(r, s), ring(r, s + 1), ring(r + 1, s + 1), ring(r + 1, s)
            f += [(a, b, c), (a, c, d)]
    return v, np.array(f, np.int64)


MESHES = {"box": _cube(), "cyl20": _cyl(20), "cyl12": _cyl(12), "cone16": _cone(16), "sph": _sphere()}


# ------------------------------------------------------------------ small matrix helpers
def T(t):
    M = np.eye(4); M[:3, 3] = t; return M


def S(s):
    return np.diag([*s, 1.0])


def Rx(a):
    c, s = math.cos(a), math.sin(a); M = np.eye(4); M[1:3, 1:3] = [[c, -s], [s, c]]; return M


def Ry(a):
    c, s = math.cos(a), math.sin(a); M = np.eye(4); M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, s, -s, c; return M


def R4(R):
    M = np.eye(4); M[:3, :3] = np.array(R, float); return M


def h01(x):
    return (zlib.crc32(str(x).encode()) % 1000) / 1000


# ------------------------------------------------------------------ render_scene.py logic, mirrored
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


def template_of(o, outdoor, L0=False):
    if L0:
        return "box"
    if o.get("prim"):        # explicit render primitives (semantic category and render template kept separate; full templates are no longer triggered by category-name substrings)
        return o["prim"]
    c = o["category"].lower().replace(" ", "")
    if o["kind"] == "human" or "pedestrian" in c or "person" in c:
        return "person"
    if o["kind"] == "stuff":
        return "box"
    if not outdoor:
        for keys, t in ((("table", "desk"), "table"), (("chair", "stool"), "seat"), (("bed",), "bed"),
                        (("cabinet", "nightstand", "drawer", "dresser", "shelf"), "cabinet"), (("plant",), "plant")):
            if any(k in c for k in keys) and "light" not in c:
                return t
        return "box"
    return outdoor_template(o["category"])   # tmplfix_v24: whole-token match + sub-part priority (was substring match)


def canon(R, size, idx=None):
    R = np.array(R, float); cols = [R[:, i] for i in range(3)]
    if idx is None:
        up = max(range(3), key=lambda i: abs(cols[i][2]))
        hz = [i for i in range(3) if i != up]
        f = max(hz, key=lambda i: size[i]); idx = (f, up)
    f, up = idx
    u = cols[up] * (1 if cols[up][2] >= 0 else -1); fw = cols[f]; l = np.cross(u, fw)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = fw, l, u
    side = [i for i in range(3) if i not in idx][0]
    return M, size[f], size[side], size[up], idx


def box_matrix(b):
    return T(b["center"]) @ R4(b["R"]) @ S(b["size"])


def pbox(loc, dims, c=None):
    return ("box", T(loc) @ S(dims), c)


def pcyl(loc, r, h, rot=(0, 0, 0), verts=20, c=None):
    return ("cyl20" if verts == 20 else "cyl12", T(loc) @ Rx(rot[0]) @ S((r, r, h)), c)


def psph(loc, r, scale=(1, 1, 1), c=None):
    return ("sph", T(loc) @ S([s * r for s in scale]), c)


CAR_COLORS = [(0.85, 0.128, 0.128), (0.186, 0.62, 0.457), (0.85, 0.128, 0.669), (0.24, 0.62, 0.186), (0.489, 0.128, 0.85), (0.566, 0.62, 0.186), (0.128, 0.308, 0.85), (0.62, 0.349, 0.186), (0.128, 0.85, 0.85), (0.62, 0.186, 0.349), (0.128, 0.85, 0.308), (0.566, 0.186, 0.62), (0.489, 0.85, 0.128), (0.24, 0.186, 0.62), (0.85, 0.669, 0.128), (0.186, 0.457, 0.62)]  # 16 saturated identity colours, index int(h01(id) * 16)
SHIRTS = [(0.75, 0.6, 0.3), (0.4, 0.55, 0.75), (0.75, 0.25, 0.25), (0.45, 0.65, 0.45), (0.6, 0.45, 0.7)]
TYRE, GLASS, SKIN, LEGS, POLE, LEGW = (0.14, 0.14, 0.15), (0.42, 0.44, 0.47), (0.85, 0.85, 0.85), (0.35, 0.35, 0.36), (0.3, 0.3, 0.32), (0.35, 0.33, 0.3)
# legs: dark trousers, the two legs in slightly different tones so they read apart even when overlapping (colour only)
LEGS_L, LEGS_R = (0.11, 0.12, 0.18), (0.17, 0.19, 0.27)
PART_COL = {"top": (0.62, 0.55, 0.47), "base": (0.7, 0.68, 0.64), "seat": (0.5, 0.5, 0.52), "leg": LEGW}


def gray_for(o, outdoor):
    if o["kind"] == "human":
        return (0.80, 0.58, 0.42)
    if o["kind"] == "stuff":
        return (0.10, 0.10, 0.11) if outdoor else (0.50, 0.50, 0.51)
    g = 0.68 + 0.27 * h01(o["category"]); return (g, g, g)


def template_parts(t, o, L, W, H):
    """[(mesh, local 4x4)] in canonical box frame, plus swinging joints [(joint_loc, sw, child_loc, dims)]."""
    z0 = -H / 2; P = []
    if t == "car":
        r = min(0.36, 0.22 * H)
        col = CAR_COLORS[int(h01(o["id"]) * len(CAR_COLORS))]
        P += [pbox((0, 0, z0 + r * 0.9 + 0.27 * H), (L, W, 0.5 * H), col),
              pbox((-0.06 * L, 0, z0 + r * 0.9 + 0.52 * H + 0.2 * H), (0.52 * L, 0.88 * W, 0.4 * H), GLASS)]
        P += [pcyl((x * L, y * 0.42 * W, z0 + r), r, 0.22, rot=(math.pi / 2, 0, 0), c=TYRE) for x in (-0.32, 0.32) for y in (-1, 1)]
        return P, []
    if t == "truck":
        r = min(0.5, 0.15 * H); cab = min(2.4, 0.25 * L)
        col = CAR_COLORS[int(h01(o["id"]) * len(CAR_COLORS))]
        P += [pbox((L / 2 - cab / 2, 0, z0 + r + 0.4 * (H - r)), (cab, W, 0.8 * (H - r)), col),
              pbox((-cab / 2, 0, z0 + r + (H - r) / 2), (L - cab - 0.15, W, H - r), (0.72, 0.72, 0.7))]
        P += [pcyl((x * L, y * 0.42 * W, z0 + r), r, 0.3, rot=(math.pi / 2, 0, 0), c=TYRE) for x in (-0.38, -0.2, 0.36) for y in (-1, 1)]
        return P, []
    if t == "bike":
        r = min(0.35, 0.3 * H)
        P += [pcyl((x * L, 0, z0 + r), r, 0.06, rot=(math.pi / 2, 0, 0), c=TYRE) for x in (-0.33, 0.33)]
        P.append(pbox((0, 0, z0 + r * 1.3), (0.66 * L, 0.08, 0.12), POLE))
        if H > 1.2:
            P += [pbox((0, 0, z0 + 0.62 * H), (0.25, 0.4, 0.34 * H), SHIRTS[int(h01(o["id"]) * len(SHIRTS))]),
                  psph((0.05, 0, z0 + 0.88 * H), 0.12, c=SKIN)]
        return P, []
    if t == "person":
        s = H / 1.8
        sh = SHIRTS[int(h01(o["id"]) * len(SHIRTS))]
        P += [pbox((0, 0, z0 + 1.15 * s), (0.24 * s, 0.42 * s, 0.62 * s), sh), psph((0, 0, z0 + 1.62 * s), 0.13 * s, c=SKIN)]
        J = []
        for side in (-1, 1):
            for (jz, jy, dims, sw, cc) in ((0.84, 0.11, (0.17, 0.15, 0.82), side, LEGS_L if side < 0 else LEGS_R), (1.42, 0.27, (0.12, 0.1, 0.6), -side, sh)):
                J.append(((0, side * jy * s, z0 + jz * s), sw, (0, 0, -dims[2] * s / 2), tuple(d * s for d in dims), cc))
        return P, J
    if t == "tree":
        bark = (0.32, 0.27, 0.22); g = 0.5 + 0.2 * h01(o["id"])
        if H < 4 and o.get("crown_only", True):
            P.append(pcyl((0, 0, z0 - 1.5), 0.15, 3.0 + 0.3 * H, c=bark))
        else:
            P.append(pcyl((0, 0, z0 + 0.2 * H), max(0.12, 0.05 * min(L, W)), 0.4 * H, c=bark))
        P.append(psph((0, 0, z0 + (0.65 * H if H >= 4 else H / 2)), 0.5, scale=(L, W, 0.7 * H if H >= 4 else H), c=(g, g, g)))
        return P, []
    if t == "pole":
        P.append(pcyl((0, 0, 0), max(0.06, min(L, W) / 2), H, verts=12, c=POLE))
        if "lamp" in o["category"].lower():
            P.append(pbox((0.4, 0, H / 2 - 0.1), (0.9, 0.2, 0.12), POLE))
        return P, []
    if t in ("sign", "light"):
        head = min(H * 0.35, 1.0)
        P += [pcyl((0, 0, -head / 2), 0.05, H - head, verts=12, c=POLE),
              pbox((0, 0, H / 2 - head / 2), (max(0.08, L * 0.3), max(0.5, W), head), (0.9, 0.9, 0.88) if t == "sign" else (0.2, 0.2, 0.22))]
        return P, []
    if t == "cone":
        return [("cone16", S((max(L, W) / 2, max(L, W) / 2, H)), (0.85, 0.45, 0.2))], []
    if t == "table":
        th = min(0.05, 0.1 * H); lg = min(0.06, 0.1 * min(L, W))
        P.append(pbox((0, 0, H / 2 - th / 2), (L, W, th), PART_COL["top"]))
        P += [pbox((x * (L / 2 - lg), y * (W / 2 - lg), -th / 2), (lg, lg, H - th), LEGW) for x in (-1, 1) for y in (-1, 1)]
        return P, []
    if t == "seat":
        stool = "stool" in o["category"].lower()
        sh = H if stool else min(0.47, 0.55 * H); th = 0.05; lg = 0.04
        sc_ = PART_COL["seat"]
        P.append(pbox((0, 0, z0 + sh - th / 2), (L, W, th), sc_))
        P += [pbox((x * (L / 2 - lg), y * (W / 2 - lg), z0 + (sh - th) / 2), (lg, lg, sh - th), LEGW) for x in (-1, 1) for y in (-1, 1)]
        if not stool and H > 0.7:
            P.append(pbox((-L / 2 + 0.03, 0, z0 + sh + (H - sh) / 2), (0.05, W, H - sh), sc_))
        return P, []
    if t == "bed":
        return [pbox((0, 0, z0 + 0.3 * H), (L, W, 0.6 * H), (0.45, 0.42, 0.4)), pbox((0, 0, z0 + 0.8 * H), (0.97 * L, 0.97 * W, 0.4 * H), (0.88, 0.88, 0.86))], []
    if t == "cabinet":
        P.append(pbox((0, 0, 0), (L, W, H), PART_COL["base"]))
        n = max(1, min(4, int(H / 0.35)))
        P += [pbox((0, 0, z0 + H * i / n), (L + 0.01, W + 0.01, 0.015), (0.25, 0.25, 0.26)) for i in range(1, n)]
        return P, []
    if t == "plant":
        return [pcyl((0, 0, z0 + 0.15 * H), min(L, W) * 0.3, 0.3 * H, c=(0.55, 0.38, 0.3)), psph((0, 0, z0 + 0.62 * H), 0.5, scale=(L, W, 0.7 * H), c=(0.42, 0.55, 0.4))], []
    if t == "building":
        g = 0.62 + 0.2 * h01(o["id"])
        P.append(pbox((0, 0, 0), (L, W, H), (g, g, g)))
        P += [pbox((0, 0, z0 + z), (L + 0.06, W + 0.06, 0.9), POLE) for z in range(3, int(H) - 1, 3)]
        return P, []
    return None, []


BONES = [(1, 4, 0.16), (4, 7, 0.13), (2, 5, 0.16), (5, 8, 0.13), (7, 10, 0.10), (8, 11, 0.10),
         (16, 18, 0.11), (18, 20, 0.09), (17, 19, 0.11), (19, 21, 0.09)]


def _nrm(v):
    n = np.linalg.norm(v); return v / n if n > 0 else v


def bone_matrix(a, b, w, fwd):
    d = b - a; L = max(np.linalg.norm(d), 1e-3); z = d / L
    x = fwd - z * fwd.dot(z)
    if np.linalg.norm(x) > 1e-4:
        x = _nrm(x)
    else:  # mathutils Vector.orthogonal()
        ax = np.abs(z); o = np.array([0., 0., 0.]); i = int(np.argmin(ax))
        o = np.cross(z, np.eye(3)[i]); x = _nrm(o)
    y = np.cross(z, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = x, y, z
    return T((a + b) / 2) @ M @ S((w, w, L))


def posed_person_parts(o, f):
    boxes = {b["frame"]: b for b in o["boxes"]}
    if f not in boxes:
        return []
    poses = {int(k): np.array(v, float) for k, v in o["poses"].items()}
    if f in poses:
        J = poses[f]
    else:
        k = min(poses, key=lambda q: abs(q - f))
        off = np.array(boxes[f]["center"]) - np.array(boxes[k]["center"]) if k in boxes else np.zeros(3)
        off[2] = 0; J = poses[k] + off
    hips = J[2] - J[1]; up = _nrm(J[12] - J[0])
    fwd = _nrm(np.cross(up, hips)) if np.linalg.norm(hips) > 1e-4 else np.array([1., 0, 0])
    sh = SHIRTS[int(h01(o["id"]) * len(SHIRTS))]
    P = [("box", bone_matrix(J[a], J[b], w, fwd), (LEGS_L if k in (0, 1, 4) else LEGS_R) if k < 6 else sh) for k, (a, b, w) in enumerate(BONES)]
    width = max(np.linalg.norm(J[17] - J[16]), 0.3)
    P.append(("box", bone_matrix(J[0], J[12], 0.22, fwd) @ S((1, width / 0.22, 1)), sh))
    r = max(0.09, 0.55 * np.linalg.norm(J[15] - J[12]))
    P.append(("sph", T(J[15] + up * r * 0.3) @ S((r, r, r * 1.1)), SKIN))
    return P


def swing_angles(boxes):
    bs = sorted(boxes, key=lambda b: b["frame"]); dist = 0.0; prev = None; out = {}
    for b in bs:
        c = np.array(b["center"], float)
        if prev is not None:
            dist += np.linalg.norm(c - prev)
        prev = c
        out[b["frame"]] = math.sin(dist / 1.4 * 2 * math.pi) * min(0.45, 0.45 * dist / 0.5 if dist < 0.5 else 0.45)
    return out


def _part_col(o, p, outdoor):
    c = p.get("rgb")
    return tuple(c) if c is not None else PART_COL.get(p.get("m"), gray_for(o, outdoor))


def outdoor_parts(o, cache):
    """Outdoor static template object: o["parts"] world boxes {center, R, size, shape box|cyl|ell, rgb}; building
    parts with "bands" get the same 0.9 m window bands as extruded footprints (colour only, 3 cm proud)."""
    key = ("oparts", id(o))
    if key not in cache:
        out = []
        for p in o["parts"]:
            c = _part_col(o, p, True)
            out += [(k, M, c) for k, M in PS.part_prims(p)]
            if p.get("bands") and p["size"][2] > 6:
                L, W, H = p["size"]; B = T(p["center"]) @ R4(p["R"])
                out += [("box", B @ T((0, 0, -H / 2 + z)) @ S((L + 0.06, W + 0.06, 0.9)), POLE) for z in range(3, int(H) - 1, 3)]
        cache[key] = out
    return cache[key]


def local_parts(o, f, static, cache):
    """o["lparts"]: parts in the box frame of o (center / R / size relative to the box centre and axes, metres at
    o["lparts_size"]); per frame the box pose (and size ratio) is applied, so tracks keep their per-frame poses."""
    boxes = o["boxes"]
    if static:
        b = boxes[0]
    else:
        bm = cache.setdefault(("bmap", id(o)), {bb["frame"]: bb for bb in boxes})
        b = bm.get(f)
        if b is None:
            return []
    key = ("lparts", id(o))
    if key not in cache:
        cache[key] = [(k, M, _part_col(o, p, True)) for p in o["lparts"] for k, M in PS.part_prims(p)]
    ref = np.array(o.get("lparts_size") or boxes[0]["size"], float)
    root = T(b["center"]) @ R4(b["R"]) @ S(np.array(b["size"], float) / np.maximum(ref, 1e-6))
    return [(k, root @ M, c) for k, M, c in cache[key]]


def object_instances(o, f, outdoor, L0, cache):
    """[(mesh, world 4x4)] of object o at frame f ([] if hidden)."""
    boxes = o["boxes"]
    static = len(boxes) == 1 and boxes[0]["frame"] == -1
    t = template_of(o, outdoor, L0)
    if (not L0 and not outdoor and o.get("parts") and o["kind"] != "human" and static and t != "person"):
        return [(k, M, PART_COL.get(p.get("m"), gray_for(o, outdoor))) for p in o["parts"] for k, M in PS.part_prims(p)]
    if not L0 and outdoor and o.get("parts") and o["kind"] != "human" and static and t != "person":
        return outdoor_parts(o, cache)          # template fit (gtq_out_tmpl): world parts box / cyl / ell
    if not L0 and o.get("lparts") and o["kind"] != "human":
        return local_parts(o, f, static, cache)  # template fit: parts in the frame of the per-frame box
    if t == "person" and o.get("poses") and not L0:
        return posed_person_parts(o, f)
    if static:
        b = boxes[0]
    else:
        bm = cache.setdefault(("bmap", id(o)), {bb["frame"]: bb for bb in boxes})
        b = bm.get(f)
        if b is None:
            return []
    if t == "box":
        return [("box", box_matrix(b), gray_for(o, outdoor))]
    key = ("canon", id(o))
    if key not in cache:
        _, L, W, H, idx = canon(boxes[0]["R"], boxes[0]["size"])
        cache[key] = (template_parts(t, o, L, W, H), idx)
    (parts, joints), idx = cache[key]
    if parts is None:
        return []
    root = T(b["center"]) @ canon(b["R"], b["size"], idx)[0]
    out = [(m, root @ M, c) for m, M, c in parts]
    if joints:
        a = 0.0
        if not static and t == "person":
            sk = ("swing", id(o))
            if sk not in cache:
                cache[sk] = swing_angles(boxes)
            a = cache[sk].get(f, 0.0)
        for jl, sw, cl, dims, cc in joints:
            out.append(("box", root @ T(jl) @ Ry(a * sw) @ T(cl) @ S(dims), cc))
    return out


# ------------------------------------------------------------------ polygon slabs
def _earclip(xy):
    n = len(xy)
    if n == 3:
        return [(0, 1, 2)]
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    tris = []; guard = 0
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1; m = len(idx); ok = False
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = xy[i0], xy[i1], xy[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = xy[j]
                if cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0:
                    inside = True; break
            if inside:
                continue
            tris.append((i0, i1, i2)); idx.pop(k); ok = True; break
        if not ok:  # degenerate: fan the rest
            tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]; idx = idx[:3]; break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def slab_mesh(poly, up, down):
    P = np.array(poly, float)
    if len(P) < 3:
        return None
    n = len(P)
    top = P + [0, 0, up]; bot = P - [0, 0, down]
    V = np.concatenate([top, bot])
    cap = _earclip(P[:, :2])
    F = [t for t in cap] + [(a + n, b + n, c + n) for a, b, c in cap]
    for i in range(n):
        j = (i + 1) % n
        F += [(n + i, n + j, j), (n + i, j, i)]
    return V.astype(np.float64), np.array(F, np.int64)


SURF_SHADE = {"road": 0.16, "drivable_area": 0.16, "lane": 0.16, "sidewalk": 0.42, "walkway": 0.42, "carpark": 0.24, "parking": 0.24,
              "crosswalk": 0.85, "ped_crossing": 0.85, "marking": 0.9, "curb": 0.5, "ground": 0.10, "terrain": 0.28, "grass": 0.28, "path": 0.42}
SURF_RGB = {"water": (0.10, 0.15, 0.22)}   # the one tinted surface (schema.POLY_CATEGORIES)


def surface_meshes(o, cache):
    """[(V, F, rgb)] slabs of a poly object (building footprints get their window bands)."""
    key = ("surf", id(o))
    if key in cache:
        return cache[key]
    out = []; pts = o["poly"]; c = o["category"]
    up = o.get("height", 0.0); down = o.get("thickness", 0.02 if not up else 0.0)
    m = slab_mesh(pts, up, down)
    if m is not None:
        if c == "building":
            g = 0.62 + 0.2 * h01(o["id"]); col = (g, g, g)
        elif c == "window":
            col = POLE
        else:
            v = SURF_SHADE.get(c, 0.35); col = SURF_RGB.get(c, (v, v, v))
        out.append((*m, col))
        if c == "building" and up > 6:
            P = np.array(pts, float); cen = P.mean(0)
            for z in range(3, int(up) - 1, 3):
                band = [[*(cen[:2] + (p[:2] - cen[:2]) * 1.004), p[2] + z - 0.45] for p in P]
                mb = slab_mesh(band, 0.9, 0.0)
                if mb is not None:
                    out.append((*mb, POLE))
    cache[key] = out
    return out


# ------------------------------------------------------------------ rasteriser
class Raster:
    def __init__(self, device):
        self.dev = device
        self.unit = {k: (torch.tensor(v, device=device, dtype=torch.float64), torch.tensor(f, device=device)) for k, (v, f) in MESHES.items()}

    def scene_tris(self, inst, slabs):
        """inst: {mesh: (Ms [n,4,4], oid [n], rgb [n,3])}, slabs: [(V, F, oid, rgb)] -> (tris [m,3,3], oid [m], rgb [m,3])."""
        tv, to, tc = [], [], []
        for mesh, (Ms, oid, col) in inst.items():
            if not len(Ms):
                continue
            if mesh not in self.unit:     # shaped-part meshes (prim_shapes.unit_mesh), built on first use
                v, f = PS.unit_mesh(mesh)
                self.unit[mesh] = (torch.tensor(v, device=self.dev, dtype=torch.float64), torch.tensor(f, device=self.dev))
            V, F = self.unit[mesh]
            M = torch.tensor(np.array(Ms), device=self.dev, dtype=torch.float64)
            W = torch.einsum("nij,vj->nvi", M[:, :3, :3], V) + M[:, None, :3, 3]
            tv.append(W[:, F].reshape(-1, 3, 3))
            to.append(torch.tensor(oid, device=self.dev).repeat_interleave(len(F)))
            tc.append(torch.tensor(np.array(col), device=self.dev, dtype=torch.float32).repeat_interleave(len(F), 0))
        if slabs:
            tv.append(torch.tensor(np.concatenate([V[F] for V, F, _, _ in slabs]), device=self.dev, dtype=torch.float64))
            to.append(torch.tensor(np.concatenate([np.full(len(F), o) for _, F, o, _ in slabs]), device=self.dev))
            tc.append(torch.tensor(np.concatenate([np.tile(c, (len(F), 1)) for _, F, _, c in slabs]), device=self.dev, dtype=torch.float32))
        if not tv:
            z = torch.zeros
            return z(0, 3, 3, device=self.dev, dtype=torch.float64), z(0, dtype=torch.long, device=self.dev), z(0, 3, device=self.dev)
        return torch.cat(tv), torch.cat(to).long(), torch.cat(tc)
    def render(self, tri, oid, w2c, fx, fy, cx, cy, W, H, near=0.05, far=500.0):
        dev = self.dev
        R = torch.tensor(w2c[:3, :3], device=dev, dtype=torch.float64); t = torch.tensor(w2c[:3, 3], device=dev, dtype=torch.float64)
        P = tri @ R.T + t                                    # camera coords [m,3,3]
        z = P[..., 2]
        keep = (z > near).any(1) & (z < far).any(1)
        P, z, oid = P[keep], z[keep], oid[keep]
        tid = torch.arange(len(P), device=dev)
        nb = (z <= near).sum(1)
        out_P, out_t = [P[nb == 0]], [tid[nb == 0]]
        for case in (1, 2):
            m = nb == case
            if not m.any():
                continue
            Q, zz, tt = P[m], z[m], tid[m]
            odd = (zz <= near) if case == 1 else (zz > near)          # the single vertex on its own side
            r = odd.float().argmax(1)
            order = (torch.arange(3, device=dev)[None] + r[:, None]) % 3
            Q = torch.gather(Q, 1, order[..., None].expand(-1, -1, 3))
            A, B, C = Q[:, 0], Q[:, 1], Q[:, 2]
            ip = lambda X, Y: X + (Y - X) * ((near - X[:, 2]) / (Y[:, 2] - X[:, 2]))[:, None]
            if case == 1:   # A behind: quad (AB', B, C, AC')
                ab, ac = ip(A, B), ip(A, C)
                out_P += [torch.stack([ab, B, C], 1), torch.stack([ab, C, ac], 1)]; out_t += [tt, tt]
            else:           # only A in front
                out_P.append(torch.stack([A, ip(A, B), ip(A, C)], 1)); out_t.append(tt)
        P = torch.cat(out_P); tid = torch.cat(out_t)
        z = P[..., 2].clamp_min(near)
        u = fx * P[..., 0] / z + cx; v = fy * P[..., 1] / z + cy
        u0 = torch.ceil(u.min(1).values - 0.5).clamp(0, W - 1).long(); u1 = torch.floor(u.max(1).values - 0.5).clamp(-1, W - 1).long()
        v0 = torch.ceil(v.min(1).values - 0.5).clamp(0, H - 1).long(); v1 = torch.floor(v.max(1).values - 0.5).clamp(-1, H - 1).long()
        ok = (u1 >= u0) & (v1 >= v0) & (u.max(1).values > -0.5) & (u.min(1).values < W - 0.5) & (v.max(1).values > -0.5) & (v.min(1).values < H - 0.5)
        u, v, z, tid, u0, u1, v0, v1 = u[ok], v[ok], z[ok], tid[ok], u0[ok], u1[ok], v0[ok], v1[ok]
        zbuf = torch.full((W * H,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=dev)
        # R3 fast path: enumerate (triangle, 8x8 tile) pairs, drop tiles robustly outside one edge, then the original per-pixel code
        TS = 8
        def _edges(ti, fxp, fyp):
            ux, vy = u[ti], v[ti]
            e0 = (ux[:, 2] - ux[:, 1]) * (fyp - vy[:, 1]) - (vy[:, 2] - vy[:, 1]) * (fxp - ux[:, 1])
            e1 = (ux[:, 0] - ux[:, 2]) * (fyp - vy[:, 2]) - (vy[:, 0] - vy[:, 2]) * (fxp - ux[:, 2])
            e2 = (ux[:, 1] - ux[:, 0]) * (fyp - vy[:, 0]) - (vy[:, 1] - vy[:, 0]) * (fxp - ux[:, 0])
            return e0, e1, e2
        sc_ = (u.abs().amax(1) + v.abs().amax(1) + float(W + H))          # coordinate magnitude bound per triangle
        mg = []
        for a_, b_ in ((1, 2), (2, 0), (0, 1)):
            mg.append(1e-9 * ((u[:, b_] - u[:, a_]).abs() + (v[:, b_] - v[:, a_]).abs() + 1.0) * sc_)
        tx0 = u0 // TS; tx1 = u1 // TS; ty0 = v0 // TS; ty1 = v1 // TS
        ntx = tx1 - tx0 + 1; nt = ntx * (ty1 - ty0 + 1)
        cst = torch.cumsum(nt, 0); s0 = 0; CHT = 1 << 22
        while s0 < len(nt):
            bse = cst[s0 - 1] if s0 else torch.zeros((), dtype=torch.long, device=dev)
            s1 = max(int(torch.searchsorted(cst, bse + CHT, right=True)), s0 + 1)
            c = nt[s0:s1]; tot = int(c.sum())
            tj = torch.repeat_interleave(torch.arange(s0, s1, device=dev), c)
            k = torch.arange(tot, device=dev) - torch.repeat_interleave(torch.cumsum(c, 0) - c, c)
            tx = tx0[tj] + k % ntx[tj]; ty = ty0[tj] + k // ntx[tj]
            x0 = torch.maximum(tx * TS, u0[tj]); x1 = torch.minimum(tx * TS + TS - 1, u1[tj])
            y0 = torch.maximum(ty * TS, v0[tj]); y1 = torch.minimum(ty * TS + TS - 1, v1[tj])
            E = [_edges(tj, xx.double() + 0.5, yy.double() + 0.5) for xx, yy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
            A = E[0][0] + E[0][1] + E[0][2]; mag = E[0][0].abs() + E[0][1].abs() + E[0][2].abs()
            sg = torch.sign(A); robust = A.abs() > 1e-6 * mag + 1e-6
            rej = torch.zeros_like(robust)
            for q in range(3):
                allneg = torch.ones_like(robust)
                for cc in range(4):
                    allneg &= (sg * E[cc][q]) < -mg[q][tj]
                rej |= allneg
            keep_t = ~(robust & rej)
            tj, x0, x1, y0, y1 = tj[keep_t], x0[keep_t], x1[keep_t], y0[keep_t], y1[keep_t]
            bw = x1 - x0 + 1; cnt = bw * (y1 - y0 + 1)
            cs = torch.cumsum(cnt, 0); start = 0; CH = 1 << 24
            while start < len(cnt):
                base = cs[start - 1] if start else torch.zeros((), dtype=torch.long, device=dev)
                end = int(torch.searchsorted(cs, base + CH, right=True)); end = max(end, start + 1)
                sl = slice(start, end); c2 = cnt[sl]; tot2 = int(c2.sum())
                pi = torch.repeat_interleave(torch.arange(start, end, device=dev), c2)
                kk = torch.arange(tot2, device=dev) - torch.repeat_interleave(torch.cumsum(c2, 0) - c2, c2)
                ti = tj[pi]
                px = x0[pi] + kk % bw[pi]; py = y0[pi] + kk // bw[pi]
                fxp = px.double() + 0.5; fyp = py.double() + 0.5
                ux, vy, zz = u[ti], v[ti], z[ti]
                e0 = (ux[:, 2] - ux[:, 1]) * (fyp - vy[:, 1]) - (vy[:, 2] - vy[:, 1]) * (fxp - ux[:, 1])
                e1 = (ux[:, 0] - ux[:, 2]) * (fyp - vy[:, 2]) - (vy[:, 0] - vy[:, 2]) * (fxp - ux[:, 2])
                e2 = (ux[:, 1] - ux[:, 0]) * (fyp - vy[:, 0]) - (vy[:, 1] - vy[:, 0]) * (fxp - ux[:, 0])
                area = e0 + e1 + e2
                inside = ((e0 >= 0) & (e1 >= 0) & (e2 >= 0) | (e0 <= 0) & (e1 <= 0) & (e2 <= 0)) & (area.abs() > 1e-12)
                b0, b1, b2 = e0 / area, e1 / area, e2 / area
                invz = b0 / zz[:, 0] + b1 / zz[:, 1] + b2 / zz[:, 2]
                d = 1.0 / invz
                m = inside & (d > near * 0.999) & (d < far)
                key = (d[m] * 1e4).round().long() * (1 << 24) + tid[ti[m]]
                zbuf.scatter_reduce_(0, (py[m] * W + px[m]), key, "amin")
                start = end
            s0 = s1
        hit = zbuf != torch.iinfo(torch.int64).max
        depth = torch.where(hit, (zbuf >> 24).double() / 1e4, torch.zeros((), dtype=torch.float64, device=dev))
        tri_of = torch.where(hit, zbuf & ((1 << 24) - 1), torch.zeros((), dtype=torch.long, device=dev))
        return depth.reshape(H, W), tri_of.reshape(H, W), hit.reshape(H, W)


def camera_params(sc, fr, scale):
    W0, H0 = sc["width"], sc["height"]; W, H = round(W0 * scale), round(H0 * scale)
    K = fr["K"]; fx = K[0][0] / W0 * W                     # Blender: horizontal sensor fit, square pixels
    m0, m = max(W0, H0), max(W, H)
    cx = W / 2 - (W0 / 2 - K[0][2]) / m0 * m
    cy = H / 2 + (K[1][2] - H0 / 2) / m0 * m
    return fx, fx, cx, cy, W, H


SUN = np.array([math.sin(math.radians(50)) * math.sin(math.radians(35)), -math.sin(math.radians(50)) * math.cos(math.radians(35)),
                math.cos(math.radians(50))])   # render_scene.py sun: rotation_euler (50 deg, 0, 35 deg) -> light from
HEAD_OFS = np.array([0.3, -0.4, -0.2])   # render_scene.py indoor headlight: camera-local (0.3, 0.4, 0.2) Blender -> OpenCV axes
SUN_RES, SUN_RANGE, HEAD_RES = 4096, 120.0, 1024
# 16-tap Poisson disk (unit radius) for percentage-closer filtering
_PCF = np.array([(-0.94, -0.40), (0.95, -0.77), (-0.09, -0.93), (0.34, 0.29), (-0.92, 0.46), (-0.24, -0.15), (0.53, -0.39),
                 (0.07, 0.68), (-0.55, 0.81), (0.62, 0.75), (-0.43, -0.67), (0.84, 0.13), (-0.71, -0.03), (0.19, -0.55),
                 (0.28, 0.98), (-0.20, 0.37)])


def _ortho_depth(tri_l, Wl, Hl):
    """Orthographic min-depth map; tri_l [m,3,3] already in texel units (u, v, depth). Scanline spans (no bounding-box
    waste on long thin wall triangles); depth is affine in screen space. Colour previews only, never depth / idx."""
    dev = tri_l.device
    u, v, z = tri_l[..., 0], tri_l[..., 1], tri_l[..., 2]
    du1, dv1, dz1 = u[:, 1] - u[:, 0], v[:, 1] - v[:, 0], z[:, 1] - z[:, 0]
    du2, dv2, dz2 = u[:, 2] - u[:, 0], v[:, 2] - v[:, 0], z[:, 2] - z[:, 0]
    den = du1 * dv2 - du2 * dv1
    v0 = torch.ceil(v.min(1).values - 0.5).clamp(0, Hl - 1).long(); v1 = torch.floor(v.max(1).values - 0.5).clamp(-1, Hl - 1).long()
    ok = (den.abs() > 1e-9) & (v1 >= v0) & (u.max(1).values > -0.5) & (u.min(1).values < Wl - 0.5) & (v.max(1).values > -0.5) & (v.min(1).values < Hl - 0.5)
    u, v, z, v0, v1, den = u[ok], v[ok], z[ok], v0[ok], v1[ok], den[ok]
    du1, dv1, dz1, du2, dv2, dz2 = du1[ok], dv1[ok], dz1[ok], du2[ok], dv2[ok], dz2[ok]
    A = (dz1 * dv2 - dz2 * dv1) / den; B = (dz2 * du1 - dz1 * du2) / den; C = z[:, 0] - A * u[:, 0] - B * v[:, 0]
    zbuf = torch.full((Wl * Hl,), float("inf"), dtype=torch.float32, device=dev)
    nr = v1 - v0 + 1
    ti = torch.repeat_interleave(torch.arange(len(nr), device=dev), nr)              # one entry per (triangle, row)
    py = v0[ti] + torch.arange(len(ti), device=dev) - torch.repeat_interleave(torch.cumsum(nr, 0) - nr, nr)
    yc = py.double() + 0.5
    xl = torch.full_like(yc, float("inf")); xr = torch.full_like(yc, -float("inf"))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ua, va, ub, vb = u[ti, a], v[ti, a], u[ti, b], v[ti, b]
        m = (torch.minimum(va, vb) <= yc) & (yc <= torch.maximum(va, vb)) & (va != vb)
        x = ua + (yc - va) * (ub - ua) / torch.where(va != vb, vb - va, torch.ones_like(va))
        xl = torch.where(m, torch.minimum(xl, x), xl); xr = torch.where(m, torch.maximum(xr, x), xr)
    c0 = torch.ceil(xl - 0.5).clamp(0, Wl - 1); c1 = torch.floor(xr - 0.5).clamp(-1, Wl - 1)
    w = (c1 - c0 + 1).clamp_min(0).nan_to_num(0).long(); c0 = c0.nan_to_num(0).long()
    sel = w > 0
    ti, py, c0, w = ti[sel], py[sel], c0[sel], w[sel]
    cs = torch.cumsum(w, 0); start = 0; CH = 1 << 25
    while start < len(w):
        base = cs[start - 1] if start else torch.zeros((), dtype=torch.long, device=dev)
        end = max(int(torch.searchsorted(cs, base + CH, right=True)), start + 1)
        c = w[start:end]; tot = int(c.sum())
        ri = torch.repeat_interleave(torch.arange(start, end, device=dev), c)
        px = c0[ri] + torch.arange(tot, device=dev) - torch.repeat_interleave(torch.cumsum(c, 0) - c, c)
        t_ = ti[ri]; yy = py[ri]
        d = A[t_] * (px.double() + 0.5) + B[t_] * (yy.double() + 0.5) + C[t_]
        zbuf.scatter_reduce_(0, yy * Wl + px, d.float(), "amin")
        start = end
    return zbuf.reshape(Hl, Wl)


def _pcf(sm, u, v, s, bias, radius):
    """Fraction of 16 Poisson taps (radius in texels) whose occluder depth is not in front of s - bias."""
    Hl, Wl = sm.shape
    off = torch.tensor(_PCF, device=sm.device, dtype=u.dtype)
    lit = torch.zeros_like(u)
    inside = (u >= 0) & (u < Wl) & (v >= 0) & (v < Hl)
    for du, dv in off:
        x = (u + du * radius).floor().long().clamp(0, Wl - 1); y = (v + dv * radius).floor().long().clamp(0, Hl - 1)
        lit += (sm[y, x].double() >= s - bias).double()
    return torch.where(inside, lit / len(_PCF), torch.ones_like(lit))   # outside the map: lit


def _shadow(raster, tri, Pw, n, hit, outdoor, c2w, depth, caster=None):
    """Light visibility in [0, 1] per pixel (shadow map + PCF). Pw / n: world position / camera-facing normal [H,W,3]."""
    dev = raster.dev
    vis = torch.ones(hit.shape, dtype=torch.float64, device=dev)
    if outdoor:   # sun: orthographic shadow map fitted to the visible ground within SUN_RANGE of the camera
        L = torch.tensor(SUN, device=dev, dtype=torch.float64)
        e1 = torch.linalg.cross(L, torch.tensor([0., 0., 1.], device=dev, dtype=torch.float64)); e1 = e1 / e1.norm()
        e2 = torch.linalg.cross(L, e1)
        B = torch.stack([e1, e2, -L], 1)                                  # world -> (a, b, s); s grows along the light ray
        sel = hit & (depth < SUN_RANGE) & ((n * L).sum(-1) > 0)
        if not sel.any():
            return vis
        q = Pw[sel] @ B
        lo = q[:, :2].min(0).values - 2.0; hi = q[:, :2].max(0).values + 2.0
        ts = float((hi - lo).max()) / SUN_RES                              # square texels
        Wl = int(math.ceil(float(hi[0] - lo[0]) / ts)); Hl = int(math.ceil(float(hi[1] - lo[1]) / ts))
        tl = (tri if caster is None else tri[caster]) @ B
        tl = torch.cat([(tl[..., :2] - lo) / ts, tl[..., 2:]], -1)
        sm = _ortho_depth(tl, min(Wl, SUN_RES), min(Hl, SUN_RES))
        cos = (n[sel] * L).sum(-1).clamp(0.05, 1)
        po = Pw[sel] + n[sel] * (1.5 * ts)                                # normal offset kills acne on lit faces
        qo = po @ B
        bias = ts * (1.0 + 2.0 * torch.sqrt(1 - cos ** 2) / cos).clamp(max=6.0)
        vis[sel] = _pcf(sm, (qo[:, 0] - lo[0]) / ts, (qo[:, 1] - lo[1]) / ts, qo[:, 2], bias, 1.5)
        return vis
    # indoor headlight: perspective shadow map from the light, same orientation as the camera
    lp = c2w[:3, :3] @ HEAD_OFS + c2w[:3, 3]
    w2l = np.eye(4); w2l[:3, :3] = c2w[:3, :3].T; w2l[:3, 3] = -c2w[:3, :3].T @ lp
    Rl = torch.tensor(w2l[:3, :3], device=dev, dtype=torch.float64); tl_ = torch.tensor(w2l[:3, 3], device=dev, dtype=torch.float64)
    sel = hit
    q = Pw[sel] @ Rl.T + tl_
    sel_ok = q[:, 2] > 0.06
    if not sel_ok.any():
        return vis
    tan = (q[sel_ok, :2].abs() / q[sel_ok, 2:]).max(0).values.max().item()
    N = HEAD_RES; fl = (N / 2 - 3) / max(tan, 1e-3)
    sm, _, smh = raster.render(tri, torch.zeros(len(tri), dtype=torch.long, device=dev), w2l, fl, fl, N / 2, N / 2, N, N)
    sm = torch.where(smh, sm, torch.full_like(sm, float("inf")))
    po = Pw[sel] + n[sel] * 0.01
    qo = po @ Rl.T + tl_; z = qo[:, 2].clamp_min(0.06)
    ts = z / fl                                                           # world size of one shadow texel at that depth
    Ld = -qo / qo.norm(dim=-1, keepdim=True)                              # towards the light (light frame)
    cos = (n[sel] @ Rl.T * Ld).sum(-1).clamp(0.05, 1)
    bias = 0.01 + ts * (1.5 + 2.0 * torch.sqrt(1 - cos ** 2) / cos).clamp(max=8.0)
    v_ = _pcf(sm, fl * qo[:, 0] / z + N / 2, fl * qo[:, 1] / z + N / 2, z, bias, 3.0)
    vis[sel] = torch.where(q[:, 2] > 0.06, v_, torch.ones_like(v_))
    return vis


def _render_frame(raster, sc, f, tri, oid, col, scale, shade=False, far=500.0):
    fr = sc["frames"][f]; fx, fy, cx, cy, W, H = camera_params(sc, fr, scale)
    c2w = np.array(fr["c2w"], float); w2c = np.linalg.inv(c2w)
    R = torch.tensor(w2c[:3, :3], device=raster.dev, dtype=torch.float64); t = torch.tensor(w2c[:3, 3], device=raster.dev, dtype=torch.float64)
    z = (tri @ R.T + t)[..., 2]
    keep = ((z > 0.05).any(1) & (z < far).any(1)).nonzero()[:, 0]
    depth, tri_of, hit = raster.render(tri, oid, w2c, fx, fy, cx, cy, W, H, far=far)
    gi = keep[tri_of] if len(keep) else torch.zeros_like(tri_of)   # winning triangle in the full list; nothing in front of the camera -> hit is all False, index 0 is never shown
    idx = torch.where(hit, oid[gi] + 1, torch.zeros((), dtype=torch.long, device=raster.dev))
    rgb = None
    if shade:
        outdoor = bool(sc.get("outdoor"))
        Tg = tri[gi]; n = torch.cross(Tg[..., 1, :] - Tg[..., 0, :], Tg[..., 2, :] - Tg[..., 0, :], dim=-1)
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cam = torch.tensor(c2w[:3, 3], device=raster.dev, dtype=torch.float64)
        view = Tg[..., 0, :] - cam; n = torch.where(((n * view).sum(-1) > 0)[..., None], -n, n)   # face the camera
        # cast shadows (colour only): world point of each pixel from the depth buffer, then a shadow-map lookup
        dev = raster.dev
        py_, px_ = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float64), torch.arange(W, device=dev, dtype=torch.float64), indexing="ij")
        Pc = torch.stack([(px_ + 0.5 - cx) / fx * depth, (py_ + 0.5 - cy) / fy * depth, depth], -1)
        Pw = Pc @ torch.tensor(c2w[:3, :3].T, device=dev, dtype=torch.float64) + cam
        caster = None
        if outdoor:   # flat ground slabs (road, sidewalk, markings, terrain) cannot occlude anything: keep them out of the map
            # and building window bands (0.4 % inflated copies of the footprint) add nothing but fill cost
            flat = torch.tensor([("poly" in o and o.get("height", 0.0) < 0.3) for o in sc["objects"]], device=dev)
            bld = torch.tensor([("poly" in o and o.get("category") == "building") for o in sc["objects"]], device=dev)
            band = bld[oid] & ((col - torch.tensor(POLE, device=dev)).abs().max(-1).values < 1e-4)
            caster = ~flat[oid] & ~band
        vis = _shadow(raster, tri, Pw, n, hit, outdoor, c2w, depth, caster)
        if outdoor:
            L = torch.tensor(SUN, device=raster.dev, dtype=torch.float64)
            lam = 0.42 + 0.58 * (n * L).sum(-1).clamp_min(0) * vis + 0.12 * n[..., 2].clamp_min(0)
        else:  # headlight carried with the camera + soft sky term
            v = -view / view.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            lam = 0.5 + 0.5 * (n * v).sum(-1).clamp_min(0) * (0.6 + 0.4 * vis) + 0.1 * n[..., 2].clamp_min(0)
        c = col[gi].double() * lam[..., None]
        # people: darken their outline (silhouette vs background, and depth steps inside the figure such as one leg in
        # front of the other) so the two legs stay separable without shadows; colour only, depth / idx untouched
        hum = [i for i, o in enumerate(sc["objects"]) if "poly" not in o and (o.get("kind") == "human" or "pedestrian" in str(o.get("category", "")) or "person" in str(o.get("category", "")))]
        if hum:
            ish = torch.zeros(len(sc["objects"]) + 1, dtype=torch.bool, device=raster.dev); ish[torch.tensor(hum, device=raster.dev) + 1] = True
            hm = ish[idx] & hit
            if hm.any():
                dd = depth; e = torch.zeros_like(hm)
                for sh_ in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    nd = torch.roll(dd, sh_, (0, 1)); ni = torch.roll(idx, sh_, (0, 1))
                    e |= (ni != idx) | ((nd - dd) > torch.clamp(0.012 * dd, min=0.06))
                e &= hm
                c = torch.where(e[..., None], c * 0.45, c)
        sky = torch.tensor((0.62, 0.72, 0.86) if outdoor else (0.55, 0.57, 0.6), device=raster.dev, dtype=torch.float64)
        c = torch.where(hit[..., None], c, sky)
        c = 1 - torch.exp(-1.9 * c)                      # soft tone curve ~ Blender AgX: lifts dark ground / walls
        c = c.clamp(0, 1) ** (1 / 1.6)
        rgb = (c * 255 + 0.5).byte().cpu().numpy()
    return depth.float().cpu().numpy(), idx.int().cpu().numpy(), rgb


def find_poses(sc, scene_dir):
    """poses.json next to the scene file, else the dataset's original scene dir (refined versions live elsewhere)."""
    c = [os.path.join(scene_dir, "poses.json")] if scene_dir else []
    seq = str(sc.get("seq", ""))
    if seq:   # dataset names in scene.json ("waymo_v2", "av2") do not always match the directory names: match on seq
        import glob
        c += sorted(glob.glob(os.path.join((os.environ["V2B_PROJ"] + '/data/_unused/gt_blockout'), "*", seq, "poses.json")))
    return next((p for p in c if os.path.exists(p)), None)


def _prep(sc, mode, min_size, scene_dir):
    L0 = mode == "L0"
    if not L0:
        pj = find_poses(sc, scene_dir)
        if pj:
            Pz = json.load(open(pj))["objects"]
            for o in sc["objects"]:
                if str(o["id"]) in Pz and Pz[str(o["id"])]:
                    o["poses"] = Pz[str(o["id"])]
    outdoor = bool(sc.get("outdoor")); objs = []
    for i, o in enumerate(sc["objects"]):
        if "poly" in o:
            objs.append((i, "surf", o))
        elif not outdoor and o["kind"] != "stuff" and max(o["boxes"][0]["size"]) < min_size:
            continue
        else:
            dyn = not (len(o["boxes"]) == 1 and o["boxes"][0]["frame"] == -1) or bool(o.get("poses") and not L0)
            objs.append((i, "dyn" if dyn else "stat", o))
    return L0, outdoor, objs


def _collect(objs, kinds, f, outdoor, L0, cache):
    inst, slabs = {}, []
    for i, k, o in objs:
        if k not in kinds:
            continue
        if k == "surf":
            for V, F, c in surface_meshes(o, cache):
                slabs.append((V, F, i, c))
            continue
        dflt = None
        for mesh, M, c in object_instances(o, f, outdoor, L0, cache):
            if c is None:
                dflt = dflt or gray_for(o, outdoor); c = dflt
            d = inst.setdefault(mesh, ([], [], [])); d[0].append(M); d[1].append(i); d[2].append(c)
    return {m: (np.array(a), np.array(b), np.array(cc)) for m, (a, b, cc) in inst.items()}, slabs


def far_auto(sc, tri, floor=500.0, k=1.2):
    """far='auto': k x diagonal of the bounding box of the static geometry + all camera centres (scene units), at least `floor`."""
    pts = [np.array([np.array(fr["c2w"], float)[:3, 3] for fr in sc.get("frames", [])]).reshape(-1, 3)]
    if len(tri):
        pts += [tri.reshape(-1, 3).amin(0).cpu().numpy()[None], tri.reshape(-1, 3).amax(0).cpu().numpy()[None]]
    X = np.concatenate([p for p in pts if len(p)]) if any(len(p) for p in pts) else np.zeros((1, 3))
    return max(float(floor), float(k * np.linalg.norm(X.max(0) - X.min(0))))


def resolve_far(sc, tri, far):
    """far: None -> 500 (historic default, unchanged numbers); 'auto' -> far_auto; number -> that number (scene units)."""
    if far is None:
        return 500.0
    if isinstance(far, str):
        return far_auto(sc, tri) if far == "auto" else float(far)
    return float(far)


def passes(sc, frames, scale, mode="L1", min_size=0.12, device="cuda", raster=None, scene_dir=None, shade=False, far=None):
    """{frame: (depth float32, idx int32[, rgb uint8 if shade])} -- same contract as render_passes.py.
    far: far clipping plane in scene units; None = 500 (historic default), 'auto' = 1.2 x scene bbox diagonal (>= 500)."""
    L0, outdoor, objs = _prep(sc, mode, min_size, scene_dir)
    raster = raster or Raster(device); cache = {}
    st = raster.scene_tris(*_collect(objs, ("surf", "stat"), -1, outdoor, L0, cache))
    far = resolve_far(sc, st[0], far); passes.last_far = far
    out = {}
    for f in sorted(set(int(x) for x in frames)):
        dy = raster.scene_tris(*_collect(objs, ("dyn",), f, outdoor, L0, cache))
        tri, oid, col = (torch.cat([a, b]) for a, b in zip(st, dy))
        d, i, rgb = _render_frame(raster, sc, f, tri, oid, col, scale, shade, far=far)
        out[f] = (d, i, rgb) if shade else (d, i)
    return out


def serve():
    """Persistent worker: one JSON request per stdin line {scene, out, scale, frames, mode}; replies 'ok' / 'err ...'."""
    import sys, traceback
    raster = Raster("cuda")
    for line in sys.stdin:
        try:
            q = json.loads(line); sc = json.load(open(q["scene"]))
            res = passes(sc, q["frames"], q["scale"], q.get("mode", "L1"), q.get("min_size", 0.12), raster=raster,
                         scene_dir=q.get("scene_dir"), far=q.get("far"))
            for f, (d, i) in res.items():
                np.savez(os.path.join(q["out"], f"{f:04d}.npz"), depth=d, idx=i)
            print("ok", flush=True)
        except Exception:
            print("err " + traceback.format_exc().replace("\n", " | "), flush=True)


def main():
    import sys
    if "--serve" in sys.argv:
        return serve()
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.25); ap.add_argument("--frames", default="all")
    ap.add_argument("--mode", default="L1", choices=["L1", "L0"]); ap.add_argument("--min_size", type=float, default=0.12)
    ap.add_argument("--png", action="store_true", help="shaded preview frames <out>/####.png (like render_scene.py) instead of npz")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--far", default=None, help="far plane, scene units: number or 'auto' (1.2 x scene bbox diagonal, >= 500); default 500")
    a = ap.parse_args()
    sc = json.load(open(a.scene)); os.makedirs(a.out, exist_ok=True)
    n = len(sc["frames"])
    fr = list(range(a.start, min(n, a.end or n))) if a.frames == "all" else [int(x) for x in a.frames.split(",") if x != ""]
    sd = os.path.dirname(os.path.abspath(a.scene))
    if a.png:
        from PIL import Image
        raster = Raster("cuda")
        for k in range(0, len(fr), 32):                       # chunks keep the dynamic-geometry cache warm and memory low
            for f, (_, _, rgb) in passes(sc, fr[k:k + 32], a.scale, a.mode, a.min_size, raster=raster, scene_dir=sd, shade=True, far=a.far).items():
                Image.fromarray(rgb).save(os.path.join(a.out, f"{f:04d}.png"))
        print("rendered", len(fr), "frames")
        return
    res = passes(sc, fr, a.scale, a.mode, a.min_size, scene_dir=sd, far=a.far)
    for f, (d, i) in res.items():
        np.savez_compressed(os.path.join(a.out, f"{f:04d}.npz"), depth=d, idx=i)
    print("passes done", a.frames)


if __name__ == "__main__":
    main()

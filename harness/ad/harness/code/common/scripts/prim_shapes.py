"""Shaped parts shared by gpu_render.py (torch) and render_scene.py (Blender): pure numpy, no bpy.

An indoor object's o["parts"] entry is a world box {center, R, size} (the ENVELOPE of the part: hg_core.obj_boxes /
inside tests keep using it) plus an optional shape (schema.py PART_SHAPES):
  box    (default) the box itself
  cyl    solid cylinder along local axis `axis` (0/1/2, default 2); elliptic radii = the other two half sizes
  tray   hollow open box, open toward local +z: floor of thickness `floor` + four walls of thickness `t`
         (bathtub, sink basin, drawer, open bin)
  cup    hollow open cylinder (axis local z, open +z): wall `t`, floor `floor` (bin, bucket, round basin, pot)
  cone   solid cone, base on local -z face, apex at the +z face centre (elliptic base = x / y half sizes; tree crowns)
  ell    solid ellipsoid inscribed in the box (semi-axes = half sizes; tree crowns, vegetation; outdoor templates)
part_prims(p) -> [(mesh_key, world 4x4)]; mesh_key is "box", "cyl20" or ("tube", k, f) (unit_mesh builds it).
"""
import numpy as np

SHAPES = ("box", "cyl", "tray", "cup", "ell", "cone")


def _T(t):
    M = np.eye(4); M[:3, 3] = t; return M


def _S(s):
    return np.diag([*s, 1.0])


def _R4(R):
    M = np.eye(4); M[:3, :3] = np.array(R, float); return M


_CYC = {2: (0, 1), 0: (1, 2), 1: (2, 0)}       # unit (x, y) -> local axes for a cylinder whose unit z is local `axis`


def _axis_frame(a):
    u, v = _CYC[a]; M = np.eye(4); M[:3, :3] = 0
    M[u, 0] = M[v, 1] = M[a, 2] = 1.0
    return M


def cyl_ring(n):
    a = np.arange(n) * 2 * np.pi / n
    return np.stack([np.sin(a), np.cos(a)], 1)


def _cyl(n):  # identical to gpu_render._cyl: radius 1, depth 1 (z in [-.5,.5])
    ring = cyl_ring(n)
    v = np.concatenate([np.c_[ring, np.full(n, -.5)], np.c_[ring, np.full(n, .5)]]).astype(np.float32)
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, n + j), (i, n + j, n + i)]
    f += [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i, n + i + 1) for i in range(1, n - 1)]
    return v, np.array(f, np.int64)


def _tube(k, fl, n=24):
    """Open cup of radius 1, depth 1 (z in [-.5,.5]): outer wall, rim annulus, inner wall (radius k) down to the
    inner floor at z = -.5 + fl, inner floor disc, outer bottom disc."""
    ring = cyl_ring(n); zf = -.5 + fl
    rings = [np.c_[ring, np.full(n, -.5)], np.c_[ring, np.full(n, .5)], np.c_[k * ring, np.full(n, .5)], np.c_[k * ring, np.full(n, zf)]]
    v = np.concatenate(rings + [[[0, 0, -.5]], [[0, 0, zf]]]).astype(np.float32)
    f = []
    for r0, r1 in ((0, 1), (1, 2), (2, 3)):
        for i in range(n):
            j = (i + 1) % n
            f += [(r0 * n + i, r0 * n + j, r1 * n + j), (r0 * n + i, r1 * n + j, r1 * n + i)]
    cb, cf = 4 * n, 4 * n + 1
    f += [(cb, (i + 1) % n, i) for i in range(n)] + [(cf, 3 * n + i, 3 * n + (i + 1) % n) for i in range(n)]
    return v, np.array(f, np.int64)


def _sphere(seg=20, rings=10):  # identical to gpu_render._sphere: radius 1 uv sphere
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


def _cone(n=16):  # identical to gpu_render._cone: radius 1, depth 1, apex at +z
    a = np.arange(n) * 2 * np.pi / n
    v = np.concatenate([np.c_[np.sin(a), np.cos(a), np.full(n, -.5)], [[0, 0, .5]]]).astype(np.float32)
    f = [(i, (i + 1) % n, n) for i in range(n)] + [(0, i, i + 1) for i in range(1, n - 1)]
    return v, np.array(f, np.int64)


def unit_mesh(key):
    if key == "cone16":
        return _cone(16)
    if key == "sph":
        return _sphere()
    if key == "cyl20":
        return _cyl(20)
    if key == "box":
        v = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], np.float32)
        q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return v, np.array([t for a, b, c, d in q for t in ((a, b, c), (a, c, d))], np.int64)
    if isinstance(key, tuple) and key[0] == "tube":
        return _tube(float(key[1]), float(key[2]))
    raise KeyError(key)


def part_prims(p):
    """[(mesh_key, world 4x4)] of one part."""
    B = _T(p["center"]) @ _R4(p["R"]); s = [float(x) for x in p["size"]]
    sh = p.get("shape", "box")
    if sh == "cyl":
        a = int(p.get("axis", 2)); u, v = _CYC[a]
        return [("cyl20", B @ _axis_frame(a) @ _S((s[u] / 2, s[v] / 2, s[a])))]
    if sh == "tray":
        L, W, H = s; t = min(float(p.get("t", 0.05)), 0.45 * min(L, W)); fl = min(float(p.get("floor", 0.05)), H)
        bx = [((0, 0, -H / 2 + fl / 2), (L, W, fl)),
              ((L / 2 - t / 2, 0, 0), (t, W, H)), ((-L / 2 + t / 2, 0, 0), (t, W, H)),
              ((0, W / 2 - t / 2, 0), (L - 2 * t, t, H)), ((0, -W / 2 + t / 2, 0), (L - 2 * t, t, H))]
        return [("box", B @ _T(c) @ _S(d)) for c, d in bx]
    if sh == "cup":
        L, W, H = s; r = min(L, W) / 2
        k = round(float(np.clip(1 - float(p.get("t", 0.03)) / max(r, 1e-3), 0.3, 0.97)), 2)
        f = round(float(np.clip(float(p.get("floor", 0.03)) / max(H, 1e-3), 0.02, 0.95)), 2)
        return [(("tube", k, f), B @ _S((L / 2, W / 2, H)))]
    if sh == "cone":
        return [("cone16", B @ _S([s[0] / 2, s[1] / 2, s[2]]))]
    if sh == "ell":
        return [("sph", B @ _S([x / 2 for x in s]))]
    return [("box", B @ _S(s))]

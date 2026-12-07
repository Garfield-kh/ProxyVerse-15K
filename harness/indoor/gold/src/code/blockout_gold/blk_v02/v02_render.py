"""Render v0.2 scenes: compiled primitives -> triangles -> gpu_render.Raster (same rasteriser / camera model / shading
as the old gt_blockout renderer, code/common/scripts/gpu_render.py), CUDA if available else CPU torch.

  R = Renderer(device=None)                      # picks cuda if torch sees a GPU
  out = R.passes(sc, cams, frames, scale, shade=False)  -> {f: (depth float32 m (0 = nothing), idx int32 (0 = nothing,
                                                         else 1 + entity index), rgb uint8 | None)}
cams: {"width", "height", "frames": [{"K", "c2w"}, ...]} (package cameras.json layout, global frame index).
Entity colours / shading stubs follow the old renderer (ground dark, buildings light, people outlined).
"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import os, sys
import numpy as np

P = (V2B_PROJ)
sys.path.insert(0, f"{P}/code/common/scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import gpu_render as GR
import prim_shapes as PS
import v02_lib as L

SURF_SHADE = {"road": 0.16, "sidewalk": 0.42, "crosswalk": 0.85, "road_marking": 0.9, "curb": 0.5, "ground": 0.12,
              "terrain": 0.28, "floor": 0.45, "ceiling": 0.6, "wall": 0.62}
SURF_RGB = {"water": (0.10, 0.15, 0.22)}
FLAT = ("road", "sidewalk", "crosswalk", "road_marking", "curb", "ground", "terrain", "water", "floor")


def ent_color(e):
    c = e.get("class", "")
    if c in SURF_RGB:
        return SURF_RGB[c]
    if c in SURF_SHADE:
        v = SURF_SHADE[c]; return (v, v, v)
    if c == "building":
        g = 0.62 + 0.2 * GR.h01(str(e.get("id"))); return (g, g, g)
    if c in ("tree", "shrub", "hedge", "vegetation", "potted_plant"):
        g = 0.5 + 0.2 * GR.h01(str(e.get("id"))); return (0.30 * g, 0.55 * g, 0.28 * g)
    if c == "person":
        return GR.SHIRTS[int(GR.h01(str(e.get("id"))) * len(GR.SHIRTS))]
    if c in ("car", "vehicle", "truck", "bus", "trailer", "other_vehicle"):
        return GR.CAR_COLORS[int(GR.h01(str(e.get("id"))) * len(GR.CAR_COLORS))]
    g = 0.68 + 0.27 * GR.h01(c); return (g, g, g)


def prim_meshes(p):
    """-> ("inst", key, M4) list or ("tri", V, F) list for one primitive."""
    sh = p["shape"]
    if sh == "prism":
        V, F = L.prism_mesh(p); return [("tri", V, F)]
    if sh == "mesh":
        return [("tri", np.asarray(p["V"], float), np.asarray(p["F"], np.int64))]
    q = dict(center=p["center"], size=p["size"], R=p["R"], shape={"ell": "ell"}.get(sh, sh))
    for k in ("axis", "t", "floor"):
        if k in p:
            q[k] = p[k]
    return [("inst", k, M) for k, M in PS.part_prims(q)]


def prims_to_tris(prims):
    """World triangles (m,3,3) numpy of a list of prims (grounding ray casts)."""
    out = []
    for p in prims:
        for m in prim_meshes(p):
            if m[0] == "tri":
                out.append(m[1][m[2]])
            else:
                v, f = PS.unit_mesh(m[1]); M = m[2]
                W = v @ M[:3, :3].T + M[:3, 3]; out.append(W[f])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


class Renderer:
    def __init__(self, device=None):
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.raster = GR.Raster(dev); self.dev = dev

    def _collect(self, prims, ents):
        inst, slabs = {}, []
        for p in prims:
            if not p.get("render", True):
                continue
            i = p["ent"]; col = ent_color(ents[i])
            for m in prim_meshes(p):
                if m[0] == "tri":
                    if len(m[2]):
                        slabs.append((m[1], m[2], i, col))
                else:
                    d = inst.setdefault(m[1], ([], [], [])); d[0].append(m[2]); d[1].append(i); d[2].append(col)
        return {k: (np.array(a), np.array(b), np.array(c)) for k, (a, b, c) in inst.items()}, slabs

    def stub(self, sc, cams):
        objs = []
        for e in sc.get("entities", []):
            c = e.get("class", "")
            o = dict(id=e.get("id"), category=c, kind="human" if c == "person" else "static")
            if c in FLAT:
                o["poly"] = [[0, 0, 0]] * 3; o["height"] = 0.0
            if c == "building":
                o["poly"] = [[0, 0, 0]] * 3; o["height"] = 10.0
            objs.append(o)
        return dict(width=cams["width"], height=cams["height"], frames=cams["frames"], objects=objs,
                    outdoor=bool(cams.get("outdoor", sc.get("outdoor", False))))

    def passes(self, sc, cams, frames, scale, shade=False, comp=None):
        comp = comp or L.Compiled(sc); ents = sc.get("entities", [])
        stub = self.stub(sc, cams)
        st = self.raster.scene_tris(*self._collect(comp.static, ents))
        out = {}
        for f in sorted(set(int(x) for x in frames)):
            dprims = []
            for i in comp.dyn_idx:
                try:
                    dprims += L.compile_dynamic(ents[i], i, f, comp.cache)
                except Exception:
                    pass
            dy = self.raster.scene_tris(*self._collect(dprims, ents))
            tri, oid, col = (torch.cat([a, b]) for a, b in zip(st, dy))
            res = None
            if len(tri):
                try:
                    res = GR._render_frame(self.raster, stub, f, tri, oid, col, scale, shade)
                except IndexError:          # nothing in front of the camera
                    res = None
            if res is None:
                fx, fy, cx, cy, W, H = GR.camera_params(stub, stub["frames"][f], scale)
                rgb = np.full((H, W, 3), 140, np.uint8) if shade else None
                out[f] = (np.zeros((H, W), np.float32), np.zeros((H, W), np.int32), rgb)
                continue
            d, i, rgb = res
            out[f] = (d, i, rgb)
        return out

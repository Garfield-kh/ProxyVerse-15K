#!/usr/bin/env python
"""v0.3 (teacher pipeline replay, scene_auto_replay.json) -> OLD gt_blockout format (FORMAT.md), for the strict1 arm's
three datasets without an old-format init (dl3dv / spatialvid / oxspires).

Geometry comes from the v0.2/v0.3 compiler itself (v02_lib.Compiled(normalize(sc))), so templates are expanded exactly as the
teacher's renderer does; each compiled primitive is then written in the old format:
  box / cyl / ell / cone / tray / cup prim  -> old object (one per entity) with "parts" (same shape, centre, size, R, axis/t/floor),
                                               boxes[0] = world AABB envelope of the parts
  prism, extrusion axis ~ world z          -> old "poly" (outline at the top face, holes bridged) + "thickness" (= prism depth)
  prism, extrusion axis horizontal (walls/facades: outline in a vertical plane, thin) -> rectangles exact = one box part;
                                               other outlines = adaptive vertical strips (one box per strip x interval), max
                                               silhouette step tol = 2 % of the outline height
  mesh (ground / floor surfaces)           -> one old "poly" triangle tile per mesh face (+ thickness), category kept
  dynamic entities (motion R, rigid tracks) -> old kind "dynamic" objects: one oriented envelope box per frame + "lparts" (the
                                               compiled parts in the box frame; gpu_render.local_parts applies each frame's box
                                               pose), so people / bicycles keep their v0.3 shape; rule 5 keeps them unchanged
World, units and frames are the package's (relative-scale datasets stay in dataset units, as the teacher kept them).

  python conv_v03_old.py --replay R.json --frames referee/frames.json --images DIR --outdoor 0|1 --out init_scene.json
"""
import os
import argparse, json, math, sys
import numpy as np
P = (__import__("os").environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v02"); sys.path.insert(0, f"{P}/code/blockout_gold/blk_teacher")
import v02_lib as L
from srv_teacher import normalize

STUFF = ("floor", "ceiling", "wall", "ground", "road", "sidewalk", "terrain", "water", "building", "curb", "crosswalk", "grass")


def corners(c, s, R):
    c = np.asarray(c, float); s = np.asarray(s, float); R = np.asarray(R, float)
    g = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
    return c + (g * s) @ R.T


def aabb(pts):
    lo, hi = pts.min(0), pts.max(0)
    return dict(frame=-1, center=((lo + hi) / 2).tolist(), size=np.maximum(hi - lo, 1e-4).tolist(), R=np.eye(3).tolist())


def part_of(p):
    q = dict(shape=p["shape"], center=[float(x) for x in p["center"]], size=[float(x) for x in p["size"]],
             R=np.asarray(p["R"], float).tolist())
    for k in ("axis", "t", "floor"):
        if k in p:
            q[k] = p[k]
    return q


def ring_of(p):
    return np.asarray(L.bridge_holes(p["outer"], p["holes"]) if p["holes"] else p["outer"], float)


def is_rect(r, tol=1e-3):
    if len(r) != 4:
        return False
    e = [r[(i + 1) % 4] - r[i] for i in range(4)]
    n = max(np.linalg.norm(x) for x in e)
    return all(abs(np.dot(e[i], e[(i + 1) % 4])) < tol * n * n for i in range(4))


def intervals(rings, x):
    """v-intervals of the polygon (outer + holes, even-odd) on the vertical line u = x."""
    ys = []
    for r in rings:
        n = len(r)
        for i in range(n):
            a, b = r[i], r[(i + 1) % n]
            if (a[0] <= x < b[0]) or (b[0] <= x < a[0]):
                ys.append(a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0]))
    ys.sort()
    return [(ys[i], ys[i + 1]) for i in range(0, len(ys) - 1, 2)]


def strip_boxes(p, tol_frac=0.03, max_strips=12, ns=240):
    """Vertical-plane prism -> box parts (world): the outline is re-expressed in a world-vertical in-plane basis (h horizontal,
    z' up), near-rectangles become one box, other outlines vertical strips (one box per strip x interval) whose silhouette
    step is <= tol (3 % of the outline height, raised x1.5 until <= max_strips strips)."""
    o, u, v, w = (np.asarray(p[k], float) for k in ("o", "u", "v", "w"))
    wn = w / np.linalg.norm(w)
    h = np.cross(wn, [0, 0, 1.0]); h = h / max(np.linalg.norm(h), 1e-12); zp = np.cross(h, wn)
    if zp[2] < 0:
        h, zp = -h, -zp
    def to2(r):
        X = np.asarray(r, float)[:, :1] * u + np.asarray(r, float)[:, 1:2] * v
        return np.stack([X @ h, X @ zp], 1)
    rings = [to2(p["outer"])] + [to2(hh) for hh in p["holes"]]
    w0, w1 = p["w0"], p["w1"]; R = np.stack([h, zp, wn], 1); wl = float(np.linalg.norm(w))
    base = o + (w0 + w1) / 2 * w
    def box(a0, a1, b0, b1):
        c = base + (a0 + a1) / 2 * h + (b0 + b1) / 2 * zp
        return dict(shape="box", center=c.tolist(), size=[float(a1 - a0), float(b1 - b0), float(max(abs(w1 - w0) * wl, 1e-4))], R=R.tolist())
    allp = np.concatenate(rings); umin, umax = allp[:, 0].min(), allp[:, 0].max(); H = allp[:, 1].max() - allp[:, 1].min()
    xs = np.linspace(umin, umax, ns + 1); mids = (xs[:-1] + xs[1:]) / 2
    ivs = [intervals(rings, x) for x in mids]
    tol = tol_frac * max(H, 1e-6)
    for _ in range(12):
        boxes = []; i = 0; nstrip = 0
        while i < ns:
            if not ivs[i]:
                i += 1; continue
            j = i + 1
            while j < ns and len(ivs[j]) == len(ivs[i]) and all(abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol for a, b in zip(ivs[i], ivs[j])):
                j += 1
            seg = ivs[i:j]; nstrip += 1
            for k in range(len(ivs[i])):
                v0 = float(np.mean([s[k][0] for s in seg])); v1 = float(np.mean([s[k][1] for s in seg]))
                if v1 - v0 > 1e-6:
                    boxes.append(box(xs[i], xs[j], v0, v1))
            i = j
        if nstrip <= max_strips:
            break
        tol *= 1.5
    return boxes


def convert(sc, F, images, outdoor):
    n, _ = L.FORMAT, None
    ns, _ = normalize(sc); comp = L.Compiled(ns); E = ns["entities"]
    nf = len(F["frames"])
    frames = [dict(frame=i, t=fr.get("t", 0.0), image=f"{images}/{i:05d}.jpg", K=fr["K"], c2w=fr["c2w"]) for i, fr in enumerate(F["frames"])]
    objs = []; stats = dict(parts=0, poly_prism=0, strip_boxes=0, rect_boxes=0, tiles=0, dynamic=0, skipped=0)
    by_ent = {}
    for p in comp.static:
        if not p.get("render", True):
            stats["skipped"] += 1; continue
        by_ent.setdefault(p["ent"], []).append(p)
    for ei, prims in sorted(by_ent.items()):
        e = E[ei]; cls = str(e.get("class", "object")); eid = str(e.get("id", f"e{ei}"))
        kind = "stuff" if (e.get("layer") == "structure" or cls in STUFF) else "static"
        parts = []
        for k, p in enumerate(prims):
            sh = p["shape"]
            if sh == "mesh":
                V = np.asarray(p["V"], float); Fc = np.asarray(p["F"], int)
                th = 0.02
                for j, t in enumerate(Fc):
                    objs.append(dict(id=f"{eid}__m{k}_t{j}", category=cls, kind="stuff", poly=V[t].round(5).tolist(), thickness=th,
                                     src="v03_replay_mesh_tile", v03_entity=eid))
                    stats["tiles"] += 1
            elif sh == "prism":
                w = np.asarray(p["w"], float)
                if abs(w[2]) > 0.9:
                    o, u, v = (np.asarray(p[x], float) for x in ("o", "u", "v")); r = ring_of(p)
                    top = max(p["w0"], p["w1"]) if w[2] > 0 else min(p["w0"], p["w1"])
                    W3 = o + r[:, :1] * u + r[:, 1:2] * v + top * w
                    objs.append(dict(id=f"{eid}__p{k}", category=cls, kind=kind, poly=W3.round(5).tolist(),
                                     thickness=float(max(abs(p["w1"] - p["w0"]), 1e-4)), src="v03_replay_prism", v03_entity=eid))
                    stats["poly_prism"] += 1
                else:
                    bx = strip_boxes(p); parts += bx
                    stats["rect_boxes" if len(bx) == 1 else "strip_boxes"] += len(bx)
            else:
                parts.append(part_of(p)); stats["parts"] += 1
        if parts:
            C = np.concatenate([corners(q["center"], q["size"], q["R"]) for q in parts])
            objs.append(dict(id=eid, category=cls, kind=kind, boxes=[aabb(C)], parts=parts, src="v03_replay", v03_entity=eid))
    for ei in comp.dyn_idx:
        e = E[ei]; cls = str(e.get("class", "object")); eid = str(e.get("id", f"e{ei}")); boxes = []; lparts = None; lsize = None
        for f in range(nf):
            try:
                pr = [p for p in L.compile_dynamic(e, ei, f, comp.cache) if p.get("render", True) and p["shape"] not in ("mesh", "prism")]
            except Exception:
                pr = []
            if not pr:
                continue
            big = max(pr, key=lambda q: float(np.prod(q["size"]))); R = np.asarray(big["R"], float)
            C = np.concatenate([corners(q["center"], q["size"], q["R"]) for q in pr]); loc = C @ R
            lo, hi = loc.min(0), loc.max(0); c = R @ ((lo + hi) / 2); sz = np.maximum(hi - lo, 1e-4)
            boxes.append(dict(frame=f, center=c.tolist(), size=sz.tolist(), R=R.tolist()))
            if lparts is None:          # rigid parts in the box frame of the first visible frame (motion R = rigid track)
                lparts = []; lsize = sz.tolist()
                for q in pr:
                    lq = part_of(q); lq["center"] = (R.T @ (np.asarray(q["center"], float) - c)).tolist()
                    lq["R"] = (R.T @ np.asarray(q["R"], float)).tolist(); lparts.append(lq)
        if boxes:
            objs.append(dict(id=eid, category=cls, kind="dynamic", boxes=boxes, lparts=lparts, lparts_size=lsize,
                             src="v03_replay_dynamic", v03_entity=eid, v03_motion=e.get("motion")))
            stats["dynamic"] += 1
    W, H = F["width"], F["height"]
    out = dict(dataset=sc.get("dataset"), seq=sc.get("scene_id"), width=W, height=H, up="z", camera_axes="opencv", outdoor=bool(outdoor),
               frames=frames, objects=objs,
               units=("m" if sc.get("scale_mode") == "metric" else "dataset units (relative scale, as in the teacher package)"),
               scale_mode=sc.get("scale_mode"), scale_ref=sc.get("scale_ref"),
               converted_from=dict(file="scene_auto_replay.json (v2b-blockout-0.3, teacher pipeline replay)", converter="conv_v03_old.py",
                                   stats=stats))
    return out, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True); ap.add_argument("--frames", required=True); ap.add_argument("--images", required=True)
    ap.add_argument("--outdoor", type=int, required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = json.load(open(a.replay)); F = json.load(open(a.frames))
    out, st = convert(sc, F, a.images, a.outdoor)
    json.dump(out, open(a.out, "w"))
    print(json.dumps(dict(objects=len(out["objects"]), **st)))

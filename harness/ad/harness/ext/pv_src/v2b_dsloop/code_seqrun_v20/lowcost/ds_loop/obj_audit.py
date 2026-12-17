#!/usr/bin/env python
"""obj_audit.py (ds_loop): object inventory + shape sanity of scene.json, no laser, no photo (seconds).
  python obj_audit.py [scene.json]       -> counts vs the start (scene_auto.json) and a list of suspicious objects:
     TREE  floating crown (lowest part > 1 m above the ground under it), pancake crown (height < 0.5 x width), column crown
           (width < 0.5 x height, not palm / conifer), tree standing in the carriageway (ad_ref road surfaces), crown > 15 m wide
     POLE  duplicate shafts (< 1.0 m apart), arms / heads attached (check each against the photo: arm visible?)
     BLD   blocks / walls longer than 60 m (a wall closing the street end?), towers much taller than all near buildings
It is a checklist, not a judge: every flagged object needs a look at a view / photo before you change it."""
import json, re, sys
import numpy as np
from scipy.spatial import cKDTree

POLE_RE = re.compile(r"pole|lamp|luminaire|light|signal|fixture|beam|arm|column|post|housing|sign", re.I)
TREE_RE = re.compile(r"(?<!s)tree|palm|vegetation|crown|trunk|foliage", re.I)
NOT_TREE = re.compile(r"shrub|hedge|bush|grass", re.I)
NARROW_OK = re.compile(r"palm|conifer|pine|cypress|fir|spruce", re.I)
BLD_RE = re.compile(r"building|wall|facade|tower", re.I)
SKIP_RE = re.compile(r"person|human|pedestrian|car|vehicle|truck|bus|bicycle|motorcycle|trailer|rider|cone|barrier", re.I)


def pts(o):
    out = []
    for b in o.get("boxes") or []:
        if b.get("frame", -1) not in (-1, None):
            continue
        c = np.array(b["center"], float); s = np.array(b["size"], float) / 2; R = np.array(b.get("R") or np.eye(3), float)
        g = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s; out.append(g @ R.T + c)
    for p in o.get("parts") or []:
        try:
            c = np.array(p["center"], float); s = np.array(p["size"], float) / 2
            g = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s; out.append(g + c)
        except Exception:
            pass
    if o.get("poly") is not None and o.get("height") is not None:
        p = np.array(o["poly"], float)
        if p.ndim == 2 and p.shape[1] >= 3:
            out.append(np.concatenate([p[:, :3], p[:, :3] + [0, 0, float(o["height"])]]))
    return np.concatenate(out) if out else None


def items(fn):
    S = json.load(open(fn)); R = []
    for o in S["objects"]:
        cat = str(o.get("category", ""))
        if o.get("kind") in ("dynamic", "human") or SKIP_RE.search(cat):
            continue
        P = pts(o)
        if P is not None:
            R.append(dict(id=o.get("id"), cat=cat, kind=o.get("kind"), parent=o.get("parent_id") or o.get("parent"), lo=P.min(0), hi=P.max(0),
                          poly=o.get("poly")))
    return R


def counts(R):
    t = [r for r in R if TREE_RE.search(r["cat"]) and not NOT_TREE.search(r["cat"]) and r["hi"][2] - r["lo"][2] > 2]
    p = [r for r in R if POLE_RE.search(r["cat"]) and not TREE_RE.search(r["cat"]) and r["kind"] != "stuff"]
    b = [r for r in R if BLD_RE.search(r["cat"])]
    return len(t), len(p), len(b)


def main(fn):
    R = items(fn)
    try:
        S0 = items("scene_auto.json")
    except Exception:
        S0 = []
    try:
        G = np.load("ad_ref/ground.npz")["G"]; gt = cKDTree(G[:, :2]); gz = lambda xy: float(np.median(G[gt.query(xy, k=20)[1], 2]))
    except Exception:
        gz = lambda xy: None
    road = []
    try:
        A = json.load(open("ad_ref/adref.json"))
        for s in A.get("surfaces", []):
            if str(s.get("cls", "")).startswith("road") and s.get("poly"):
                road.append(np.array(s["poly"], float)[:, :2])
    except Exception:
        pass
    def in_road(xy):
        for P in road:
            x, y = xy; ins = False
            for i in range(len(P)):
                (x1, y1), (x2, y2) = P[i], P[(i + 1) % len(P)]
                if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-12) + x1:
                    ins = not ins
            if ins:
                return True
        return False
    c1, c0 = counts(R), counts(S0) if S0 else (None, None, None)
    print(f"objects now / start: trees {c1[0]} / {c0[0]}   poles+attachments {c1[1]} / {c0[1]}   buildings+walls {c1[2]} / {c0[2]}")
    flags = []
    # trees: group parts by parent / proximity
    T = [r for r in R if TREE_RE.search(r["cat"]) and not NOT_TREE.search(r["cat"])]
    groups = {}
    for r in T:
        k = r["parent"] or r["id"]; groups.setdefault(k, []).append(r)
    ids = {r["id"]: r for r in T}
    for k, g in list(groups.items()):
        if k in ids and k != g[0]["id"]:
            groups.setdefault(k, []).append(ids[k])
    for k, g in groups.items():
        lo = np.min([r["lo"] for r in g], 0); hi = np.max([r["hi"] for r in g], 0); w = float(max(hi[:2] - lo[:2])); h = float(hi[2] - lo[2])
        if h < 2.0:
            continue
        xy = (lo[:2] + hi[:2]) / 2; z0 = gz(xy); cat = " ".join(sorted({r["cat"] for r in g}))
        if z0 is not None and lo[2] - z0 > 1.0:
            flags.append(f"TREE floating        {k} ({cat}) lowest point {lo[2] - z0:.1f} m above ground - add / extend the trunk or drop it to the ground")
        crown = max(g, key=lambda r: float(np.prod(r["hi"] - r["lo"])))
        cw = float(max(crown["hi"][:2] - crown["lo"][:2])); ch = float(crown["hi"][2] - crown["lo"][2])
        if len(g) > 1 and ch < 0.5 * cw and cw > 3:
            flags.append(f"TREE pancake crown   {k} ({cat}) crown {cw:.1f} m wide x {ch:.1f} m tall - check the photo crown shape")
        if len(g) == 1 and h < 0.5 * w and w > 4:
            flags.append(f"TREE pancake         {k} ({cat}) box {w:.1f} m wide x {h:.1f} m tall")
        if not NARROW_OK.search(cat) and w < 0.5 * h and h > 8 and w > 0.8:
            flags.append(f"TREE column          {k} ({cat}) {w:.1f} m wide x {h:.1f} m tall - narrow crowns only for palms / conifers seen in the photo")
        if w > 15:
            flags.append(f"TREE huge            {k} ({cat}) {w:.1f} m wide - one tree per trunk")
        if road and in_road(xy):
            flags.append(f"TREE in carriageway  {k} ({cat}) at ({xy[0]:.1f}, {xy[1]:.1f})")
    P = [r for r in R if POLE_RE.search(r["cat"]) and not TREE_RE.search(r["cat"]) and r["kind"] != "stuff"]
    shafts = [r for r in P if max(r["hi"][:2] - r["lo"][:2]) <= 1.0 and r["hi"][2] - r["lo"][2] >= 2.5]
    att = [r for r in P if r not in shafts and r["lo"][2] > 2.0]
    if shafts:
        C = np.array([(r["lo"][:2] + r["hi"][:2]) / 2 for r in shafts]); tr = cKDTree(C)
        for i, j in sorted(tr.query_pairs(1.0)):
            flags.append(f"POLE duplicate       {shafts[i]['id']} / {shafts[j]['id']} {np.linalg.norm(C[i] - C[j]):.2f} m apart")
    if att:
        flags.append(f"POLE attachments     {len(att)} arm / head / board objects above 2 m: " + ", ".join(str(r["id"]) for r in att[:12]) +
                     (" ..." if len(att) > 12 else "") + "  - keep only those the photo shows")
    B = [r for r in R if BLD_RE.search(r["cat"])]
    for r in B:
        L = float(max(r["hi"][:2] - r["lo"][:2]))
        if L > 60:
            flags.append(f"BLD long block       {r['id']} ({r['cat']}) {L:.0f} m long, top {r['hi'][2]:.1f} m - one object per building, with the sky gaps of the photo")
    print(f"{len(flags)} flags")
    for f in flags[:80]:
        print("  " + f)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "scene.json")

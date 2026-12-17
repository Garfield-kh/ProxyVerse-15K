"""Zero-token physics / template detectors for static objects (sceneevolve_ab), = SceneEvolve's check list
(size, support, interpenetration) on v2b scene.json.  Uses rel.py geometry helpers.
  python det_ab.py --out det.json name=scene.json ...
Per scene: counts by group; floating (> 0.3 m above the ground / any support top under it); sunk (> 0.3 m below ground);
interpenetration pairs (AABB overlap > 25% of the smaller box) incl. tree-in-building; vehicle size outliers (metres);
giant trees (> 25 m tall or crown > 15 m)."""
import json, sys, os, argparse, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rel as RL

VEH = ("car", "truck", "bus", "van", "vehicle", "trailer")
POLE = ("pole", "lamp", "light", "sign", "bollard", "hydrant", "post", "meter")
STRUCT = ("wall", "floor", "ceiling", "building", "road", "sidewalk", "ground", "terrain", "stair", "window", "door", "facade", "fence", "railing", "structure", "column", "pillar", "arch")   # i round: gold arcade arches (category arch) are structure like the P1 arch_p1; h round: other_structure (g5 ceiling_duct / wall_cladding) is structure


def grp(o):
    c = o.get("category", "").lower()
    if any(k in c for k in VEH): return "vehicle"
    if "tree" in c or "palm" in c or "shrub" in c or "bush" in c: return "tree"
    if "building" in c: return "building"
    if any(k in c for k in POLE): return "pole"
    if any(k in c for k in STRUCT): return "structure"
    return "other"


def run(path):
    s = json.load(open(path)); sc = RL.Scene(s, None); m = sc.m
    objs = [o for o in s["objects"] if o.get("boxes") and o.get("kind") not in ("stuff", "human", "dynamic")]
    G = {o["id"]: grp(o) for o in objs}; cnt = {}
    for g in G.values():
        cnt[g] = cnt.get(g, 0) + 1
    box = {o["id"]: (RL.obj_pts(o).min(0), RL.obj_pts(o).max(0)) for o in objs}
    floating, sunk = [], []
    for o in objs:
        if G[o["id"]] in ("building", "structure"):
            continue
        lo, hi = box[o["id"]]; c = (lo + hi) / 2; gz = sc.ground_z(c[0], c[1], below=lo[2] + 0.5 * m)
        if gz is None or getattr(sc, "last_src", "") != "ground_stuff":
            continue
        gap = (lo[2] - gz) / m
        if gap > 0.3:
            sup = any(p != o["id"] and box[p][0][0] <= c[0] <= box[p][1][0] and box[p][0][1] <= c[1] <= box[p][1][1] and abs(box[p][1][2] - lo[2]) < 0.15 * m
                      for p in box)
            if not sup:
                floating.append([o["id"], o["category"], round(gap, 2)])
        elif gap < -0.3:
            sunk.append([o["id"], o["category"], round(gap, 2)])
    pen, tree_bld = [], 0
    ids = list(box)
    for x, y in itertools.combinations(ids, 2):
        if G[x] == "structure" or G[y] == "structure":
            continue
        (al, ah), (bl, bh) = box[x], box[y]; inter = np.clip(np.minimum(ah, bh) - np.maximum(al, bl), 0, None).prod()
        if inter <= 0:
            continue
        sm = min(np.prod(ah - al), np.prod(bh - bl))
        if sm > 0 and inter > 0.25 * sm:
            pen.append([x, y, round(float(inter / sm), 2)])
            if {G[x], G[y]} == {"tree", "building"}:
                tree_bld += 1
    vbad, giant = [], []
    for o in objs:
        e = RL.env(o); sz = np.array(e["size"], float) / m; R = RL.R_of(e); up = max(range(3), key=lambda i: abs(R[2, i]))
        hz = sorted([sz[i] for i in range(3) if i != up], reverse=True); H = sz[up]
        if G[o["id"]] == "vehicle" and not (2.5 <= hz[0] <= 14 and 1.2 <= hz[1] <= 3.2 and 0.9 <= H <= 4.6 and hz[0] / max(hz[1], 1e-6) >= 1.3):
            vbad.append([o["id"], [round(hz[0], 2), round(hz[1], 2), round(H, 2)]])
        if G[o["id"]] == "tree" and (H > 25 or hz[0] > 15):
            giant.append([o["id"], [round(hz[0], 2), round(H, 2)]])
    return dict(counts=cnt, n_static=len(objs), floating=len(floating), sunk=len(sunk), interpen=len(pen), tree_in_building=tree_bld,
                vehicle_size_bad=len(vbad), giant_tree=len(giant), lists=dict(floating=floating[:40], sunk=sunk[:40], interpen=pen[:60], vehicle=vbad, giant=giant))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("scenes", nargs="+"); a = ap.parse_args()
    out = {}
    for t in a.scenes:
        n, p = t.split("=", 1); out[n] = run(p)
        print(n, {k: v for k, v in out[n].items() if k != "lists"}, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)

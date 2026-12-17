#!/usr/bin/env python3
"""qa_fr: float_count_v1 KEY SCENE -> one json line. Same rule as gold f16_ground step E (STATIC_FLOAT):
static non-building, non-flat entities clustered with f16 clusters(); cluster gap = min entity_gap; floating if gap > 0.2 m and
(not mounted or touching nothing). Read-only."""
import os
import sys, json
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix'))
import f16_ground as FG
key, sc = sys.argv[1:3]
S = json.load(open(sc)); sup = FG.Support(S)
items = []
for o in S["objects"]:
    if FG.G.is_flat_poly(o) or FG.is_bld(o) or str(o.get("kind", "")).lower() == "stuff" or FG.track(o): continue
    ps = FG._static_prims(o)
    if ps: items.append((o, ps))
VEG = ("veg", "tree", "shrub", "bush", "hedge", "palm", "plant")
POLE = ("pole", "post", "sign", "lamp", "light", "signal", "mast")
out = dict(key=key, n=len(items), float=0, f_small=0, f_large=0, no_ground=0, veg=0, pole=0, other=0, ids=[])
for cl in FG.clusters(items):
    mem = [items[i] for i in cl]; ids = {o["id"] for o, _ in mem}
    gaps = []
    for o, ps in mem:
        g, _ = FG.entity_gap(ps, sup, ids); gaps.append(g)
    fin = [g for g in gaps if g is not None]
    if not fin: out["no_ground"] += 1; continue
    g = min(fin)
    if g <= FG.GAP: continue
    if any(FG.mounted(o) for o, _ in mem) and any(FG.touches_other(ps, sup, ids) for o, ps in mem): continue
    out["float"] += 1; out["f_large" if g > 1.5 else "f_small"] += 1
    c = " ".join(FG.cat(o) for o, _ in mem)
    out["veg" if any(t in c for t in VEG) else ("pole" if any(t in c for t in POLE) else "other")] += 1
    out["ids"].append([str(i) for i in ids][:4] + [round(g, 2)])
print(json.dumps(out))

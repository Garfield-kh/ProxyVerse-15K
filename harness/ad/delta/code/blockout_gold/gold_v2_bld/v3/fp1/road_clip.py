

import sys, json, copy, numpy as np
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3")); sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld"))
import e_zone as EZ
K, IN, OUT, REP = sys.argv[1:5]
sc = json.load(open(IN))
bp = []
for o in sc["objects"]:
    if o.get("category") == "building":
        bp += [EZ.part_rect(p)[0] for p in EZ.parts_of(o)]
Z = EZ.Zone(K, bld_polys=bp)

cams = np.array([np.asarray(fr["c2w"], float)[:3, 3] for fr in sc.get("frames") or []])
XS = []; XLEN = 250.0
if len(cams) >= 4:
    hw = max(4.0, float(getattr(Z, "road_w", 8.0) or 8.0) / 2.0)
    for e0, e1 in ((cams[-4, :2], cams[-1, :2]), (cams[3, :2], cams[0, :2])):
        d = e1 - e0
        if np.linalg.norm(d) > 0.5:
            XS.append((e1, d / np.linalg.norm(d), hw))
def xcorr(p, step=0.5):
    if not XS:
        return 0.0
    q, z0, z1 = EZ.part_rect(p); lo, hi = q.min(0), q.max(0)
    g = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1e-6, step), np.arange(lo[1], hi[1] + 1e-6, step)), -1).reshape(-1, 2)
    g = g[EZ.pip(q, g)]
    if not len(g):
        return 0.0
    m = np.zeros(len(g), bool)
    for o_, d_, hw_ in XS:
        r_ = g - o_; t_ = r_ @ d_; c_ = np.abs(r_[:, 0] * d_[1] - r_[:, 1] * d_[0]); m |= (t_ >= 0) & (t_ <= XLEN) & (c_ <= hw_)
    return float(m.sum()) * step * step * max(0.0, z1 - z0)
def bad(p):
    r = Z.part_overlap(p); return r["road"] + r["corr"] + xcorr(p)
def env(parts):
    R = np.asarray(parts[0]["R"], float); pts = []
    for p in parts:
        c = np.asarray(p["center"]); s = np.asarray(p["size"]); Rp = np.asarray(p["R"], float)
        pts += [c + Rp @ (s * np.array([i, j, k]) / 2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    loc = np.array(pts) @ R; lo, hi = loc.min(0), loc.max(0)
    return dict(frame=-1, center=(R @ ((lo + hi) / 2)).tolist(), size=(hi - lo).tolist(), R=R.tolist())
rep = dict(key=K, rule=__doc__, changed=[], removed=[], poly_skipped=[], before=0.0, after=0.0)
out = copy.deepcopy(sc)
for o in out["objects"]:
    if o.get("category") != "building":
        continue
    mem = ((o.get("provenance") or {}).get("fp1") or {}).get("members") or [] if isinstance(o.get("provenance"), dict) else []
    far = str(o.get("id", "")).startswith("far") or any(str(m).startswith("far_") for m in mem)
    if not o.get("parts"):
        if far and "poly" in o:
            b = bad(EZ.parts_of(o)[0])
            if b > 0.2:
                rep["poly_skipped"].append(dict(id=o["id"], road_m3=round(b, 1)))
        continue
    new = []; ch = False
    for p in o["parts"]:
        if p.get("shape", "box") != "box" or "center" not in p or not (far or p.get("provenance") == "inferred"):
            new.append(p); continue
        b0 = bad(p)
        if b0 <= 0.2:
            new.append(p); continue
        rep["before"] += b0; R = np.asarray(p["R"], float); su, sv, sz = [abs(x) for x in p["size"]]; best = None
        for ax, sg in ((0, 1), (0, -1), (1, 1), (1, -1)):
            ext = su if ax == 0 else sv
            for d in np.arange(0.25, ext - 1.0 + 1e-6, 0.25):
                p2 = dict(p); s2 = [su, sv, sz]; s2[ax] = ext - d; p2["center"] = (np.asarray(p["center"], float) - sg * R[:, ax] * d / 2).tolist(); p2["size"] = s2
                if bad(p2) <= 0.2:
                    cost = d * (sv if ax == 0 else su)
                    if best is None or cost < best[0]:
                        best = (cost, p2, dict(axis=ax, side=sg, d=round(float(d), 2)))
                    break
        ch = True
        if best is None:
            rep["removed"].append(dict(id=o["id"], part=p.get("name"), road_m3=round(b0, 1), far=far)); continue
        p2 = best[1]; p2["evidence"] = dict(p2.get("evidence") or {}, road_clip=dict(inferred=True, **best[2])); p2["name"] = f"{p.get('name', 'p')}_rc"
        rep["after"] += bad(p2); new.append(p2); rep["changed"].append(dict(id=o["id"], part=p.get("name"), road_m3=round(b0, 1), far=far, **best[2]))
    if ch:
        if new:
            o["parts"] = new; o["boxes"] = [env([x for x in new if "center" in x])]
        else:
            o["parts"] = []; o["_drop"] = True
dropped = [o["id"] for o in out["objects"] if o.get("_drop")]
out["objects"] = [o for o in out["objects"] if not o.get("_drop")]
rep["dropped_entities"] = dropped; rep["before"] = round(rep["before"], 1); rep["after"] = round(rep["after"], 1)
rep["n_changed"] = len(rep["changed"]); rep["n_removed"] = len(rep["removed"])
if rep["changed"] or rep["removed"]:
    json.dump(out, open(OUT, "w"))
json.dump(rep, open(REP, "w"), indent=1)
print(K, "changed", rep["n_changed"], "removed", rep["n_removed"], "dropped", len(dropped), "road m3", rep["before"], "->", rep["after"], "poly_skipped", len(rep["poly_skipped"]))

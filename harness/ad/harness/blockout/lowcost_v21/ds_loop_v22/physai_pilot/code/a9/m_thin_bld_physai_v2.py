

import argparse, json, math, os, sys
import numpy as np
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD); os.chdir(MOD)
import m_thin_bld as M
import w7lib as L7
import w2lib as W
import m_slab_thin as MS
from scipy.spatial import cKDTree

NPTS, SUP_BUF = 30, 0.3
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--no_b", action="store_true"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
S0 = json.load(open(a.inp)); ctx = dict(key=a.key)
n0 = len(M.detect(S0, ctx)); S2, log = M.fix(S0, ctx)
Ld = M.lidar(a.key); X = Ld.Xa if Ld.ok else np.zeros((0, 3)); kx = cKDTree(X[:, :2]) if len(X) > 10 else None

def support(C, zb, zt):
    if kx is None:
        return 0
    from shapely import contains_xy
    G_ = C.buffer(SUP_BUF); x0, y0, x1, y1 = G_.bounds
    idx = kx.query_ball_point([(x0 + x1) / 2, (y0 + y1) / 2], 0.5 * math.hypot(x1 - x0, y1 - y0) + 0.1)
    if not idx:
        return 0
    P = X[idx]; m = (P[:, 2] >= zb) & (P[:, 2] <= zt)
    return int(contains_xy(G_, P[m, 0], P[m, 1]).sum())

by_id = {str(o.get("id")): o for o in S0["objects"]}; restore = set(); log["restored"] = []
for it in log["items"]:
    if not str(it.get("action", "")).startswith("removed"):
        continue
    o = by_id.get(str(it["id"]))
    if o is None:
        continue
    cs, _ = L7.components(o)
    c = next((c for c in cs if abs(c["C"].centroid.x - it["xy"][0]) < 0.6 and abs(c["C"].centroid.y - it["xy"][1]) < 0.6), None)
    if c is None:
        continue
    ns = support(c["C"], c["zb"], c["zt"])
    it["lidar_support"] = ns
    if ns >= NPTS:
        restore.add(str(it["id"])); log["restored"].append(dict(id=it["id"], pts=ns))
if restore:
    cur = {str(o.get("id")): k for k, o in enumerate(S2["objects"])}
    for oid in restore:
        if oid in cur:
            S2["objects"][cur[oid]] = json.loads(json.dumps(by_id[oid]))
        else:
            S2["objects"].append(json.loads(json.dumps(by_id[oid])))

log["gate_min"] = dict(applied=0, no_fit=0, free_space=0, rejected=0, items=[])
if not a.no_b:
    hits = M.detect(S2, ctx)
    SC = L7.Scene(S2, a.key)
    for h in hits:
        i = h["i"]; o = S2["objects"][i]
        cs, body = L7.components(o)
        c = next((c for c in cs if L7.gate_kind(c) and abs(c["C"].centroid.x - h["xy"][0]) < 0.6 and abs(c["C"].centroid.y - h["xy"][1]) < 0.6), None)
        if c is None:
            continue
        C = c["C"]; u, n, ur, nr = L7.axes(C); Win = nr[1] - nr[0]
        need = max(L7.THIN_W, min(c["H"] / L7.SLAB_HW, L7.SLAB_W)) + 0.1
        if need <= Win:
            continue
        side = L7.away_side(SC, C, n); forb = SC.forbidden(C, i, inferred=not W.measured_entity(o))
        gd = MS._ground_density(Ld, C)
        dc, why = L7.free_space_depth(Ld, C, u, n, ur, nr, side, need, Win, gd)
        rec = dict(id=h["id"], gate=h["gate"], W=round(Win, 2), H=round(c["H"], 1), need=round(need, 2))
        if dc < need:
            log["gate_min"]["free_space"] += 1; rec["res"] = "free_space"; log["gate_min"]["items"].append(rec); continue
        if "poly" in o:
            dfit, ext = L7.clip_ext(C, u, n, ur, nr, side, need, forb, None)
        else:
            dfit, ext = L7.fit_depth(C, u, n, ur, nr, side, need, forb, Win)
        if dfit is None or dfit < need - 0.05:
            log["gate_min"]["no_fit"] += 1; rec["res"] = "no_fit"; log["gate_min"]["items"].append(rec); continue
        bak = json.dumps(o); t0 = M._teeth_n(o); ok = False
        nlo, nhi = ((nr[0], nr[0] + dfit) if side > 0 else (nr[1] - dfit, nr[1]))
        if "poly" in o:
            ok = M._extend_poly(o, C, ext, forb)
        else:
            pm = M._part_map(o)
            if pm is not None and len(pm) == len(body):
                ok = M._extend_parts(o, pm, c["idx"], n, nlo, nhi, forb) > 0
        if ok:
            cs2, _ = L7.components(o)
            if any(L7.gate_kind(x) for x in cs2 if x["C"].buffer(0.05).intersects(C)):
                ok = False; rec["res"] = "still_flagged"
            elif M._teeth_n(o) >= M.TEETH_GATE and M._teeth_n(o) > t0:
                ok = False; rec["res"] = "new_teeth"
        if not ok:
            S2["objects"][i] = json.loads(bak); log["gate_min"]["rejected"] += 1; rec.setdefault("res", "not_extended")
        else:
            o.setdefault("w7_fix", []).append(f"m_thin_bld_physai_v2 gate-min depth {Win:.2f} -> {dfit:.2f} m")
            log["gate_min"]["applied"] += 1; rec["res"] = "applied"; rec["d"] = round(dfit, 2)
        log["gate_min"]["items"].append(rec)

n1 = len(M.detect(S2, ctx))
json.dump(S2, open(f"{a.out}/scene.json", "w"))
log = dict(module="m_thin_bld_physai_v2", thin_before=n0, thin_after=n1, **log); json.dump(log, open(f"{a.out}/thin_bld.json", "w"), default=str)
print(dict(thin_before=n0, thin_after=n1, thickened=log["thickened"], removed_e=log["removed_entities"], removed_p=log["removed_parts"],
           restored=len(log["restored"]), gate_min={k: v for k, v in log["gate_min"].items() if k != "items"}))

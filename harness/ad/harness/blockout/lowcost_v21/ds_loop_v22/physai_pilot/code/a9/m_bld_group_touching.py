

import argparse, json, os, sys
import numpy as np
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD); os.chdir(MOD)
import m_thin_bld as M
import w7lib as L7
from w2lib import G
from shapely.ops import unary_union
from shapely import STRtree

ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--touch", type=float, default=0.05); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
S = json.load(open(a.inp)); ctx = dict(key=a.key); n0 = len(M.detect(S, ctx))

def nflag(o):
    cs, _ = L7.components(o)
    return sum(1 for c in cs if L7.gate_kind(c))

def as_parts(o):
    out = []
    for p in G.prims_of(o, static_only=False):
        if p.get("shape", "box") != "box":
            return None
        q = dict(shape="box", center=np.asarray(p["c"]).tolist(), size=np.asarray(p["s"]).tolist(), R=np.asarray(p["R"]).tolist(), role=p.get("role", "body"))
        if p.get("sub"):
            q["sub"] = p["sub"]
        if p.get("prov") is not None:
            q["provenance"] = p["prov"]
        out.append(q)
    return out

cand, fps, zr = [], [], []
for i, o in enumerate(S["objects"]):
    if G.is_flat_poly(o) or str(o.get("category", "")).lower() not in G.BLD_CATS or "poly" in o:
        continue
    body = L7.body_prims(o)
    if not body:
        continue
    F = unary_union([G.footprint(p).buffer(0) for p in body]).buffer(0)
    if F.is_empty:
        continue
    z = [G.prim_zrange(p) for p in body]
    cand.append(i); fps.append(F); zr.append((min(x[0] for x in z), max(x[1] for x in z)))
tr = STRtree([f.buffer(a.touch / 2) for f in fps]); par = list(range(len(cand)))

def find(x):
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x

for k, f in enumerate(fps):
    for j in tr.query(f.buffer(a.touch / 2), predicate="intersects"):
        j = int(j)
        if j <= k or fps[k].distance(fps[j]) > a.touch:
            continue
        ov = min(zr[k][1], zr[j][1]) - max(zr[k][0], zr[j][0])
        if ov <= 0.5 * min(zr[k][1] - zr[k][0], zr[j][1] - zr[j][0]):
            continue
        par[find(k)] = find(j)
groups = {}
for k in range(len(cand)):
    groups.setdefault(find(k), []).append(k)
log = dict(module="m_bld_group_touching", groups_seen=0, merged=0, members_merged=0, rejected_nogain=0, rejected_teeth=0, rejected_prism=0, items=[])
drop = set()
for g in groups.values():
    if len(g) < 2:
        continue
    ms = [S["objects"][cand[k]] for k in g]; f0 = sum(nflag(o) for o in ms)
    if f0 == 0:
        continue
    log["groups_seen"] += 1
    prim = max(range(len(g)), key=lambda t: fps[g[t]].area)
    parts = []
    for o in ms:
        pp = as_parts(o)
        if pp is None:
            parts = None; break
        parts += pp
    if parts is None:
        log["rejected_prism"] += 1; continue
    o2 = json.loads(json.dumps(ms[prim])); o2["parts"] = parts
    o2.setdefault("provenance_a9", {}) if isinstance(o2.get("provenance_a9", {}), dict) else None
    if isinstance(o2.get("provenance_a9"), dict):
        o2["provenance_a9"]["bld_group"] = "merged touching building entities: " + ",".join(str(o.get("id")) for o in ms)[:400]
    o2["bld_group_members"] = [str(o.get("id")) for o in ms]
    f1 = nflag(o2)
    t0 = max(M._teeth_n(o) for o in ms); t1 = M._teeth_n(o2)
    rec = dict(ids=[str(o.get("id")) for o in ms][:20], n=len(ms), flagged_before=f0, flagged_after=f1, teeth=[t0, t1])
    if f1 >= f0:
        log["rejected_nogain"] += 1; rec["res"] = "no_gain"; log["items"].append(rec); continue
    if t1 >= M.TEETH_GATE and t1 > t0:
        log["rejected_teeth"] += 1; rec["res"] = "new_teeth"; log["items"].append(rec); continue
    S["objects"][cand[g[prim]]] = o2
    drop |= {cand[k] for t, k in enumerate(g) if t != prim}
    log["merged"] += 1; log["members_merged"] += len(g); rec["res"] = "merged"; log["items"].append(rec)
S["objects"] = [o for i, o in enumerate(S["objects"]) if i not in drop]
n1 = len(M.detect(S, ctx))
json.dump(S, open(f"{a.out}/scene.json", "w"))
log.update(thin_before=n0, thin_after=n1); json.dump(log, open(f"{a.out}/bld_group.json", "w"), indent=1, default=str)
print({k: v for k, v in log.items() if k != "items"})



import argparse, copy, json, os, sys, time
import numpy as np
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/modules'))
import _w1_ground as W
F16 = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix")
sys.path.insert(0, F16)
import f16_ground as FG
G = FG.G
TOL = 0.2

def _ground(S):
    return G.Raster(dict(S, objects=[o for o in S["objects"] if W.is_ground(o)]), res=0.25)

def sunk(S, ref):
    if ref is None:
        return []
    Rn, Ro = _ground(S), _ground(ref); out = []
    for k, o in enumerate(S["objects"]):
        if G.is_flat_poly(o) or FG.is_bld(o) or FG.track(o) or str(o.get("kind", "")).lower() in ("stuff", "human") or FG.mounted(o):
            continue
        ps = FG._static_prims(o)
        if not ps:
            continue
        V = np.vstack([G.prim_vertices(p) for p in ps]); zb = float(V[:, 2].min())
        low = V[V[:, 2] <= zb + 0.3][:, :2]
        gn, go = Rn.ground_z(low), Ro.ground_z(low)
        if not np.isfinite(gn).any():
            continue
        gnm = float(np.nanmax(gn)); gom = float(np.nanmax(go)) if np.isfinite(go).any() else -np.inf
        if zb >= gom - TOL and zb < gnm - TOL:
            out.append((k, gnm - zb))
    return out

def detect(scene, ctx=None):
    ref = (ctx or {}).get("ref")
    return [dict(id=scene["objects"][k]["id"], kind="STATIC_SUNK", dz=round(dz, 2)) for k, dz in sunk(scene, ref)]

def fix(scene, ctx=None):
    t0 = time.time(); ctx = ctx or {}; S = copy.deepcopy(scene); log = dict(module="m_ground_reland")
    up = sunk(S, ctx.get("ref"))
    for k, dz in up:
        FG.shift_static(S["objects"][k], dz)
    log["sunk_raised"] = len(up); log["sunk_dz_max"] = round(max([d for _, d in up], default=0.0), 2)
    L = []; n = FG.land_all(S, L, ctx.get("key", ""))
    log["land_all"] = n; log["after_sunk"] = len(sunk(S, ctx.get("ref"))); log["secs"] = round(time.time() - t0, 1)
    return S, log

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--ref", default=""); ap.add_argument("--detect-only", action="store_true")
    ap.add_argument("--frozen", action="store_true")
    a = ap.parse_args(); sc = W.load(a.inp); ctx = dict(key=a.key, ref=W.load(a.ref) if a.ref else None)
    if a.detect_only:
        print(json.dumps(dict(key=a.key, module="m_ground_reland", n=len(detect(sc, ctx))))); return
    W.save_guard(a.out)
    sc2, log = fix(sc, ctx); log.update(key=a.key, inp=a.inp, ref=a.ref, frozen=a.frozen)
    json.dump(sc2, open(os.path.join(a.out, "scene.json"), "w"))
    json.dump(log, open(os.path.join(a.out, "m_ground_reland_log.json"), "w"), indent=1, default=str)
    print(json.dumps({k: log[k] for k in ("key", "sunk_raised", "sunk_dz_max", "land_all", "after_sunk", "secs")}, default=str))

if __name__ == '__main__':
    import sys as _ds_boundary_sys
    _ds_boundary_sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
    main()

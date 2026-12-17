#!/usr/bin/env python
"""FINAL121_v2 W1 module m_ground_reland: after the ground surface changed (m_ground_z / m_ground_tri / m_ground_edge), the entities
that stood on the old ground must stand on the new one.
  floating (ground lowered under them)  -> final16_fix f16_ground.land_all (= f16 step E, unchanged code, imported): static entities
                                           translated down, tracks per frame, clusters together, mounted fixtures exempt;
  sunk (ground raised over their bottom) -> static non-building entities whose bottom was on / above the old ground (>= old - 0.2 m)
                                           and is now > 0.2 m under the new ground top: translated up onto it (only z changes).
Buildings / walls are never moved (frozen 16 safe).  --ref = the scene before the ground modules (old ground); without it only land_all.
detect: STATIC_SUNK (as above) + f16_detect-style counts from land_all's dry run are not repeated here (check_all F16_* / SUP_* cover them).
CLI: python m_ground_reland.py --in IN/scene.json --out OUTDIR --key K [--ref OLD/scene.json] [--detect-only] [--frozen]
"""
import argparse, copy, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _w1_ground as W
F16 = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
sys.path.insert(0, F16)
import f16_ground as FG          # noqa: E402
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


if __name__ == "__main__":
    main()

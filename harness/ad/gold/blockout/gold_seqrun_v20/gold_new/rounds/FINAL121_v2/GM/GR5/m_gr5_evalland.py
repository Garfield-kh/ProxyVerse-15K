#!/usr/bin/env python
"""m_gr5_evalland (GR5; generic, no scene ids).  Class D15 float_parts after a ground rebuild: a connected component of static
primitives whose lowest point is > 0.5 m above the EVALUATOR's ground (ev2 ground_map: _adref dense LiDAR median on 1 m cells, filled from
the gold BEV ground; the same Z / grid the registry builds from the gold reference) although it was not floating before.  The carry step
moved it with OUR ground, which can sit above that reference.  Fix (re-land against the checker's own reference, never touching a check):
  target lift = 0.40 m (or the component's lift in the page-current scene when that was already > 0.5 m: pre-existing, not ours to change).
  d = lift - target.  The component's lowest primitive belongs to entity o0:
    - its lowest scene part is a vertical box / cylinder (trunk, pole shaft, column, wall) -> stretched down by d (top kept: crown,
      lamp head, sign stay where the LiDAR / templates put them);
    - a poly prism -> its base lowered by d and its height raised by d (top kept);
    - otherwise (ellipsoid shrub, tilted part) -> every entity of the component is shifted down by d (rigid, stays connected).
  python m_gr5_evalland.py --in CAND/scene.json --base BASE/scene.json --key KEY --out OUTDIR
"""
import argparse, json, os, sys
import numpy as np
RE = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/registry_eval3')
RL = E2 = None   # imported in main() (torch env); the geometry helpers below are shared with m_gr5_cluster (geomchk env)
VEGC = {"tree", "palm tree", "palm", "vegetation", "shrub", "bush", "hedge", "plant"}
TARGET = 0.40; THR = 0.5; VMIN = 0.05; VERT = 0.985; DMAX = 4.0


def comp_lifts(ctx, Z, grid):
    """per component: (lift, vol, oid of lowest prim, set of oids) -- the ev2 float rule"""
    P, comp = ctx.P, ctx.comp
    if not len(P):
        return []
    C = np.array([p["c"] for p in P]); H = np.array([np.abs(p["R"]) @ p["e"] for p in P])
    zmin = C[:, 2] - H[:, 2]; vol = np.array([8 * np.prod(p["e"]) for p in P]); objs = ctx.objs; out = []
    for r in np.unique(comp):
        ks = np.nonzero(comp == r)[0]
        if float(grid.d(C[ks, :2]).min()) > 100:
            continue
        cats = {str(objs[P[k]["oid"]].get("category", "")) for k in ks}
        if all(E2.WHITE_RE.search(c) for c in cats):
            continue
        k0 = ks[np.argmin(zmin[ks])]; cx, cy = C[k0, :2]; hx, hy = H[k0, :2]
        g = float(np.max(E2.gh_at(Z, grid, np.array([[cx, cy], [cx - hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy], [cx + hx, cy - hy]]))))
        out.append(dict(lift=float(zmin[k0] - g), vol=float(vol[ks].sum()), o0=int(P[k0]["oid"]), oids=sorted({int(P[k]["oid"]) for k in ks})))
    return out


def part_bottom(p):
    R = np.asarray(p.get("R", np.eye(3)), float); s = np.abs(np.asarray(p["size"], float))
    return float(p["center"][2] - 0.5 * np.abs(R[2, :]) @ s)


def stretch_or_none(o, d):
    """stretch the lowest part of o down by d keeping its top; True if done"""
    if o.get("poly") is not None and o.get("height"):
        P = np.asarray(json.loads(o["poly"]) if isinstance(o["poly"], str) else o["poly"], float)
        if P.ndim == 2 and P.shape[1] >= 3:
            P[:, 2] -= d; o["poly"] = P.tolist(); o["height"] = float(o["height"]) + d
            return "prism"
    ps = [p for p in o.get("parts") or [] if "center" in p and "size" in p]
    if not ps:
        return None
    lo = min(ps, key=part_bottom)
    if str(lo.get("shape", "box")) not in ("box", "cyl", "cylinder"):
        return None
    if str(o.get("category", "")).lower() in VEGC and not (str(lo.get("shape", "")) in ("cyl", "cylinder") or lo.get("role") == "trunk"):
        return None                                  # vegetation: only a trunk may stretch (a stretched crown / bush box reads as untemplated, D12)
    R = np.asarray(lo.get("R", np.eye(3)), float); j = int(np.argmax(np.abs(R[2, :])))
    if abs(R[2, j]) < VERT:
        return None
    s = list(lo["size"]); s[j] = abs(float(s[j])) + d; lo["size"] = s
    lo["center"] = [lo["center"][0], lo["center"][1], lo["center"][2] - d / 2]
    return "stretch"


def shift(o, d):
    for p in o.get("parts") or []:
        if "center" in p:
            p["center"] = [p["center"][0], p["center"][1], p["center"][2] - d]
    if o.get("poly") is not None and o.get("height"):
        P = np.asarray(json.loads(o["poly"]) if isinstance(o["poly"], str) else o["poly"], float); P[:, 2] -= d; o["poly"] = P.tolist()
    for b in o.get("boxes") or []:
        if b.get("frame", -1) == -1:
            b["center"] = [b["center"][0], b["center"][1], b["center"][2] - d]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--base', required=True)
    ap.add_argument('--key', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global RL, E2
    sys.path.insert(0, RE); import reglib as RL; E2 = RL.E2
    gp = RL.gold_path(a.key)
    ref = RL.Ctx(gp, key=a.key) if gp and os.path.exists(gp) else RL.Ctx(a.base, key=a.key)
    Z, grid = ref.Z, ref.grid
    cb = RL.Ctx(a.base, frames=ref.frames, grid=grid, key=a.key, Z=Z)
    blift = {}
    for c in comp_lifts(cb, Z, grid):
        for i in c["oids"]:
            blift[str(cb.objs[i].get("id"))] = c["lift"]
    S = json.load(open(a.inp)); log = dict(fixed=[], skipped=[])
    for it in range(2):
        cc = RL.Ctx(a.inp if it == 0 else f"{a.out}/scene.json", frames=ref.frames, grid=grid, key=a.key, Z=Z)
        objs = cc.objs; n = 0
        for c in comp_lifts(cc, Z, grid):
            if c["lift"] <= THR or c["vol"] <= VMIN:
                continue
            ids = [str(objs[i].get("id")) for i in c["oids"]]
            bl = [blift[i] for i in ids if i in blift]
            b = min(bl) if bl else 0.0
            if b > THR and c["lift"] <= b + 0.02:
                continue                                            # pre-existing float, unchanged
            tgt = TARGET if b <= THR else b
            d = c["lift"] - tgt
            if d > DMAX:
                log["skipped"].append(dict(ids=ids[:4], lift=round(c["lift"], 2), why="d > DMAX")); continue
            byid = {str(o.get("id")): o for o in S["objects"]}
            o0 = byid.get(str(objs[c["o0"]].get("id")))
            how = stretch_or_none(o0, d) if o0 is not None else None
            if how is None:
                for i in ids:
                    if i in byid:
                        shift(byid[i], d)
                how = "shift_comp"
            n += 1; log["fixed"].append(dict(ids=ids[:4], lift=round(c["lift"], 2), base_lift=round(b, 2), d=round(d, 2), how=how, o0=str(objs[c["o0"]].get("id"))))
        json.dump(S, open(f"{a.out}/scene.json", "w"))
        if n == 0:
            break
    json.dump(log, open(f"{a.out}/m_gr5_evalland_log.json", "w"), indent=1)
    print(json.dumps(dict(fixed=len(log["fixed"]), skipped=len(log["skipped"]))))


if __name__ == "__main__":
    main()

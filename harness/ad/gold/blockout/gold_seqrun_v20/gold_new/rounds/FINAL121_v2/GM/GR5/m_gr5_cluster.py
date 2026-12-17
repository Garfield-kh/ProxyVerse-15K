#!/usr/bin/env python
"""m_gr5_cluster (GR5; generic, no scene ids).  Object-level classes left by a ground rebuild + carry:
 (1) cluster split (D31 / D52 / D53 / SUP_FLOAT heads, boards, arms): entities that touch (5 cm) or stack in the page-current scene are one
     assembly (f16_ground.clusters, the same rule the carry family uses).  The carry moves entities one by one, so a pole can move while
     its head / board / arm does not.  Fix: every member gets the vertical shift of the assembly's lowest member (the grounded one).
 (2) lost contact (SUP_FLOAT / pole_base_gap on standing things, incl. buildings and walls, which the carry never moves): an entity whose
     lowest part touched its own ground (gap <= TOUCH) in the page-current scene but hovers in the rebuilt one (check_all prim_ground_gap,
     same raster as SUP) -> its lowest part is stretched down to the ground (vertical box / cyl / prism: top kept), else the whole
     assembly is shifted down.  Only gaps <= GAP_MAX are closed (bigger ones are reported).
  python m_gr5_cluster.py --in CAND/scene.json --base BASE/scene.json --out OUTDIR
"""
import argparse, json, os, sys
import numpy as np
F16 = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
GCD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks')
sys.path.insert(0, GCD); sys.path.insert(0, F16)
import gclib as G
import f16_ground as FG
import check_all as CA
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m_gr5_evalland import stretch_or_none, shift
VEG = CA.VEG | {"palm", "plant"}
TOUCH = 0.05; LOST = 0.10; VIS = 0.30; ELEV = 1.5; HANG = 0.3; GAP_MAX = 2.0; SPREAD = 0.01   # LOST > the carry landing gap (5 cm)


def cat(o):
    return str(o.get("category", "")).lower()


def movable(o):
    return not (G.is_flat_poly(o) or FG.track(o) or str(o.get("kind", "")).lower() in ("stuff", "human"))


def standing(o):
    """(2) also covers extruded stuff prisms (walls / buildings as poly + height): they stand on the ground too"""
    return not (G.is_flat_poly(o) or FG.track(o) or str(o.get("kind", "")).lower() == "human") and bool(G.prims_of(o))


def zmin(o):
    ps = FG._static_prims(o)
    return float(np.vstack([G.prim_vertices(p, 12) for p in ps])[:, 2].min()) if ps else np.nan


def gap(o, R):
    ps = G.prims_of(o)
    g = [CA.prim_ground_gap(p, R)[0] for p in ps]
    g = [x for x in g if np.isfinite(x)]
    return min(g) if g else np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--base', required=True)
    ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.inp)); B = json.load(open(a.base))
    byid = {str(o.get("id")): o for o in S["objects"]}
    log = dict(clusters_fixed=0, members_shifted=0, contact_fixed=[], contact_skipped=[])
    # (1) assemblies of the page-current scene (non-vegetation, non-building statics)
    items = [(o, FG._static_prims(o)) for o in B["objects"] if movable(o) and cat(o) not in VEG and not FG.is_bld(o) and str(o.get("id")) in byid]
    items = [(o, ps) for o, ps in items if ps]
    cl = FG.clusters(items) if items else []
    # elevated parts (bottom > ELEV m over the lowest point of the scene's statics nearby: arms, beams, heads, boards) that sit within
    # HANG m of another static but not within the 5 cm contact rule join that assembly (they hang on it; the carry moves them separately)
    if items:
        V = [np.vstack([G.prim_vertices(p, 12) for p in ps]) for _, ps in items]
        lo = np.array([v.min(0) for v in V]); hi = np.array([v.max(0) for v in V])
        cid = {i: ci for ci, c in enumerate(cl) for i in c}
        for ia in range(len(items)):
            if lo[ia, 2] - np.min(lo[:, 2][np.all((lo[:, :2] <= hi[ia, :2] + 3) & (hi[:, :2] >= lo[ia, :2] - 3), axis=1)]) < ELEV:
                continue
            near = np.flatnonzero(np.all((lo <= hi[ia] + HANG) & (hi >= lo[ia] - HANG), axis=1))
            best = None
            for b in near:
                if b == ia or cid[b] == cid[ia]:
                    continue
                d = float(np.min(np.linalg.norm(V[ia][:, None, :] - V[b][None, :, :], axis=2)))
                if d <= HANG and (best is None or d < best[0]):
                    best = (d, b)
            if best is not None:
                ca, cb = cid[ia], cid[best[1]]
                cl[cb] = cl[cb] + cl[ca]; cl[ca] = []
                for i in cl[cb]:
                    cid[i] = cb
        cl = [c for c in cl if c]
    member_of = {}
    for ci, c in enumerate(cl):
        for i in c:
            member_of[str(items[i][0].get("id"))] = ci
        if len(c) < 2:
            continue
        ids = [str(items[i][0].get("id")) for i in c]
        zb = np.array([zmin(items[i][0]) for i in c]); zc = np.array([zmin(byid[i]) for i in ids]); dz = zc - zb
        if not np.isfinite(dz).all() or np.ptp(dz) <= SPREAD:
            continue
        k = int(np.argmin(zb))
        for i, d in zip(ids, dz):
            delta = dz[k] - d
            if abs(delta) > SPREAD:
                FG.shift_static(byid[i], -delta); log["members_shifted"] += 1
        log["clusters_fixed"] += 1
    # (2) lost contact with the own ground
    Rb, Rc = G.Raster(B, res=0.25), G.Raster(S, res=0.25)
    bmap = {str(o.get("id")): o for o in B["objects"]}
    done = set()
    for o in S["objects"]:
        i = str(o.get("id"))
        if not standing(o) or i not in bmap or i in done:
            continue
        gb = gap(bmap[i], Rb)
        if not (np.isfinite(gb) and gb <= VIS):
            continue
        gc = gap(o, Rc)
        if not np.isfinite(gc):
            continue
        if not ((gb <= TOUCH and gc > max(LOST, gb + 0.05)) or gc > VIS):   # lost contact, or newly visible hovering (SUP gate > 0.3 m)
            continue
        d = gc - max(gb, 0.0)
        if d > GAP_MAX:
            log["contact_skipped"].append(dict(id=i, cat=cat(o), gap=round(gc, 2))); continue
        how = stretch_or_none(o, d)
        if how is None:
            ci = member_of.get(i); grp = [str(items[j][0].get("id")) for j in cl[ci]] if ci is not None else [i]
            for j in grp:
                if j in byid and j not in done:
                    shift(byid[j], d); done.add(j)
            how = "shift_assembly"
        done.add(i); log["contact_fixed"].append(dict(id=i, cat=cat(o), gap_base=round(gb, 3), gap=round(gc, 3), how=how))
    json.dump(S, open(f"{a.out}/scene.json", "w"))
    json.dump(log, open(f"{a.out}/m_gr5_cluster_log.json", "w"), indent=1)
    print(json.dumps(dict(clusters_fixed=log["clusters_fixed"], members_shifted=log["members_shifted"], contact_fixed=len(log["contact_fixed"]), contact_skipped=len(log["contact_skipped"]))))


if __name__ == "__main__":
    main()

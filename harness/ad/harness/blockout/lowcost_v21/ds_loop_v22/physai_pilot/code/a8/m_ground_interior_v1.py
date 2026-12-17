

import argparse, json, os, sys
import numpy as np
import shapely
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy import ndimage
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
sys.path.insert(0, f"{PP}/code/road45"); import m_road45_v3 as R45
ZTOL, MIN_PTS, AMIN, CS = 0.5, 10, 4.0, 2.0

def ground_cells(key):
    G = np.asarray(np.load(f"{PP}/_adref/{key}/ground.npz")["G"], float)[:, :3]
    ij = np.floor(G[:, :2] / CS).astype(np.int64); u, inv, cnt = np.unique(ij, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
    o = np.argsort(inv, kind="stable"); br = np.r_[0, np.flatnonzero(np.diff(inv[o])) + 1, len(o)]
    z = np.array([np.median(G[o[a:b], 2]) for a, b in zip(br[:-1], br[1:])])
    ok = cnt >= MIN_PTS
    return {tuple(k): v for k, v in zip(u[ok], z[ok])}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.scene)); GC = ground_cells(a.key)
    gk = np.array(list(GC.keys())); gz = np.array(list(GC.values()))
    fz_lin = LinearNDInterpolator((gk + 0.5) * CS, gz); fz_nn = NearestNDInterpolator((gk + 0.5) * CS, gz)
    def zg(xy):
        xy = np.atleast_2d(xy); v = fz_lin(xy); bad = ~np.isfinite(v)
        if bad.any(): v[bad] = fz_nn(xy[bad])
        return v
    log = dict(key=a.key, thr=dict(ztol=ZTOL, min_pts=MIN_PTS, amin=AMIN), regions=[], carried=0)
    out, regs = [], []
    for o in S["objects"]:
        if not (o.get("kind") == "stuff" and o.get("category") == "terrain" and o.get("poly") and len(o["poly"]) >= 3):
            out.append(o); continue
        P = np.array(o["poly"], float); pg = Polygon(P[:, :2]).buffer(0)
        if pg.is_empty or pg.area < AMIN: out.append(o); continue
        x0, y0, x1, y1 = pg.bounds; I = np.arange(int(np.floor(x0 / CS)) - 1, int(np.ceil(x1 / CS)) + 1); J = np.arange(int(np.floor(y0 / CS)) - 1, int(np.ceil(y1 / CS)) + 1)
        cand = [(i, j) for i in I for j in J if (i, j) in GC]
        if not cand: out.append(o); continue
        C = np.array(cand); cxy = (C + 0.5) * CS
        ins = shapely.contains_xy(pg, cxy[:, 0], cxy[:, 1]); C, cxy = C[ins], cxy[ins]
        if not len(C): out.append(o); continue
        try: fp = LinearNDInterpolator(P[:, :2], P[:, 2]); zp = fp(cxy)
        except Exception: zp = np.full(len(cxy), np.nan)
        nn = ~np.isfinite(zp)
        if nn.any(): zp[nn] = NearestNDInterpolator(P[:, :2], P[:, 2])(cxy[nn])
        dz = np.array([GC[tuple(c)] for c in C]) - zp; bad = np.abs(dz) > ZTOL
        if bad.sum() * CS * CS < AMIN: out.append(o); continue
        lo = C.min(0); M = np.zeros(C.max(0) - lo + 1, bool); M[tuple((C[bad] - lo).T)] = True
        M = ndimage.binary_closing(M, iterations=1); lab, n = ndimage.label(M)
        rg = []
        for k in range(1, n + 1):
            ii = np.argwhere(lab == k) + lo
            r = unary_union([sbox(i * CS, j * CS, (i + 1) * CS, (j + 1) * CS) for i, j in ii]).intersection(pg)
            if r.area >= AMIN: rg.append(r)
        if not rg: out.append(o); continue
        R = unary_union(rg); rest = pg.difference(R)
        fpz = (lambda q: np.where(np.isfinite(fp(q)), fp(q), NearestNDInterpolator(P[:, :2], P[:, 2])(q))) if 'fp' in dir() else None
        for g in getattr(rest, "geoms", [rest]):
            if g.geom_type != "Polygon" or g.area < 0.05: continue
            xy = np.array(g.simplify(0.01).exterior.coords)[:-1]
            if len(xy) < 3: continue
            o2 = dict(o); o2["id"] = f"{o['id']}_gi{len(out)}"; o2["poly"] = [[round(float(x), 3), round(float(y), 3), round(float(e), 4)] for (x, y), e in zip(xy, fpz(xy))]
            out.append(o2)
        new = R45.tiles(R, f"{o['id']}_gil", "terrain", float(o.get("thickness", 0.3) or 0.3), zg)
        for t in new: t["provenance"] = dict(module="m_ground_interior_v1", note=f"terrain interior > {ZTOL} m off the LiDAR ground -> LiDAR ground (adref 1 m median)")
        out += new; regs.append((R, fpz))
        log["regions"].append(dict(id=o["id"], area=round(R.area, 1), dz_p50=round(float(np.median(dz[bad])), 2), dz_max=round(float(np.abs(dz[bad]).max()), 2), tiles=len(new)))

    if regs:
        for o in out:
            if o.get("kind") not in ("static", "dynamic"): continue
            for bx in o.get("boxes", []):
                c = np.array(bx["center"], float); sz = np.array(bx["size"], float); bot = c[2] - sz[2] / 2
                for R, fpz in regs:
                    if not R.contains(shapely.Point(c[0], c[1])): continue
                    zo = float(fpz(c[None, :2])[0]); zn = float(zg(c[:2])[0])
                    if abs(bot - zo) < 0.5 and abs(zn - zo) > 0.02:
                        bx["center"][2] = float(c[2] + zn - zo); log["carried"] += 1
                        if bx.get("frame", -1) == -1:
                            for p in o.get("parts", []): p["center"][2] = float(p["center"][2] + zn - zo)
                    break
    S["objects"] = out
    json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/ground_interior.json", "w"), indent=1)
    print(json.dumps(dict(n_regions=len(log["regions"]), area=round(sum(r["area"] for r in log["regions"]), 1), carried=log["carried"], top=sorted(log["regions"], key=lambda r: -r["area"])[:5])))

if __name__ == "__main__":
    main()

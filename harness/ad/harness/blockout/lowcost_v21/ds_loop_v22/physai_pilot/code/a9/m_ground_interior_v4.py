

import argparse, json, os, sys
import numpy as np
import shapely
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy import ndimage
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
sys.path.insert(0, f"{PP}/code/road45"); import m_road45_v4 as R45
ZTOL, MIN_PTS, AMIN, CS = 0.5, 10, 4.0, 2.0

def ground_fn(key):

    from scipy.spatial import cKDTree
    G = np.asarray(np.load(f"{PP}/_adref/{key}/ground.npz")["G"], float)[:, :3]; T = cKDTree(G[:, :2])
    def f(q):
        q = np.atleast_2d(q); out = np.full(len(q), np.nan)
        for i, nb in enumerate(T.query_ball_point(q, CS)):
            if len(nb) >= MIN_PTS: out[i] = float(np.median(G[nb, 2]))
        return out
    return f

def _steep(t, SLOPE_DEG=35.0, RISE=1.0):

    P = np.array(t["poly"], float)
    if len(P) < 3: return False
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]; (gx, gy, _), *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    return np.degrees(np.arctan(np.hypot(gx, gy))) > SLOPE_DEG and (P[:, 2].max() - P[:, 2].min()) > RISE

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.scene)); fg = ground_fn(a.key)
    def zg(xy):
        xy = np.atleast_2d(xy); v = fg(xy); bad = ~np.isfinite(v)
        if bad.any() and (~bad).any(): v[bad] = NearestNDInterpolator(xy[~bad], v[~bad])(xy[bad])
        return v
    log = dict(key=a.key, thr=dict(ztol=ZTOL, min_pts=MIN_PTS, amin=AMIN, r_lg=CS), regions=[], carried=0)
    out, regs, cand_regions = [], [], []
    VEH = ("car", "truck", "bus", "vehicle", "van", "trailer")
    anchors = []
    for o in S["objects"]:
        if any(t in str(o.get("category", "")).lower() for t in VEH):
            for bx in o.get("boxes", []):
                c = np.array(bx["center"], float); sz = np.array(bx["size"], float); anchors.append((c[0], c[1], c[2] - sz[2] / 2))
    anchors = np.array(anchors) if anchors else np.zeros((0, 3))
    if len(anchors):
        ga = fg(anchors[:, :2]); anchors = anchors[np.isfinite(ga) & (np.abs(anchors[:, 2] - ga) <= ZTOL)]
    for o in S["objects"]:
        if not (o.get("kind") == "stuff" and o.get("category") == "terrain" and o.get("poly") and len(o["poly"]) >= 3):
            out.append(o); continue
        P = np.array(o["poly"], float); pg = Polygon(P[:, :2]).buffer(0)
        if pg.is_empty or pg.area < AMIN: out.append(o); continue
        x0, y0, x1, y1 = pg.bounds; gx, gy = np.meshgrid(np.arange(x0 + 0.5, x1, 1.0), np.arange(y0 + 0.5, y1, 1.0)); Q = np.c_[gx.ravel(), gy.ravel()]
        Q = Q[shapely.contains_xy(pg, Q[:, 0], Q[:, 1])]
        if len(Q) < AMIN: out.append(o); continue
        zl = fg(Q); meas = np.isfinite(zl)
        if meas.sum() < AMIN: out.append(o); continue
        fpl = LinearNDInterpolator(P[:, :2], P[:, 2]); fpn = NearestNDInterpolator(P[:, :2], P[:, 2])
        fpz = lambda q, fpl=fpl, fpn=fpn: np.where(np.isfinite(fpl(q)), fpl(q), fpn(q))
        dz = zl[meas] - fpz(Q[meas]); bad = np.abs(dz) > ZTOL
        if bad.sum() < AMIN: out.append(o); continue
        Qb = Q[meas][bad]
        R = unary_union([sbox(x - 0.5, y - 0.5, x + 0.5, y + 0.5) for x, y in Qb]).buffer(0.5).buffer(-0.5).intersection(pg)
        R = unary_union([g for g in getattr(R, "geoms", [R]) if g.geom_type == "Polygon" and g.area >= AMIN]) if not R.is_empty else R
        if R.is_empty: out.append(o); continue
        cand_regions.append((o, pg, R, fpz, dz, bad)); continue
        rest = pg.difference(R)
        for g in getattr(rest, "geoms", [rest]):
            if g.geom_type != "Polygon" or g.area < 0.05: continue
            xy = np.array(g.simplify(0.01).exterior.coords)[:-1]
            if len(xy) < 3: continue
            o2 = dict(o); o2["id"] = f"{o['id']}_gi{len(out)}"; o2["poly"] = [[round(float(x), 3), round(float(y), 3), round(float(e), 4)] for (x, y), e in zip(xy, fpz(xy))]
            out.append(o2)
        new = R45.tiles(R, f"{o['id']}_gil", "terrain", float(o.get("thickness", 0.3) or 0.3), zg)
        for t in new: t["provenance"] = dict(module="m_ground_interior_v2", note=f"terrain interior > {ZTOL} m off the LiDAR ground -> LiDAR ground (adref, {CS} m radius median)")
        out += new; regs.append((R, fpz))
        log["regions"].append(dict(id=o["id"], area=round(R.area, 1), dz_p50=round(float(np.median(dz[bad])), 2), dz_max=round(float(np.abs(dz[bad]).max()), 2), tiles=len(new)))

    if cand_regions:
        U = unary_union([r for _, _, r, _, _, _ in cand_regions]).buffer(0.6)
        keepc = []
        for g in getattr(U, "geoms", [U]):
            for x, y, zb in anchors:
                if g.contains(shapely.Point(x, y)):
                    zo = None
                    for o_, pg_, r_, fpz_, _, _ in cand_regions:
                        if pg_.contains(shapely.Point(x, y)): zo = float(fpz_(np.array([[x, y]]))[0]); break
                    if zo is not None and zb - zo > ZTOL: keepc.append(g); break
        K = unary_union(keepc) if keepc else None
        log["anchor_components"] = len(keepc); log["anchors_on_lidar_ground"] = int(len(anchors))
        for o, pg, R, fpz, dz, bad in cand_regions:
            R2 = R.intersection(K) if K is not None else None
            if R2 is None or R2.is_empty or R2.area < AMIN: out.append(o); continue
            st = [t for t in R45.tiles(R2, "chk", "terrain", 0.3, zg) if _steep(t)]
            if st:
                R2 = R2.difference(unary_union([Polygon(np.array(t["poly"])[:, :2]).buffer(0.01) for t in st])).buffer(0)
                R2 = unary_union([g for g in getattr(R2, "geoms", [R2]) if g.geom_type == "Polygon" and g.area >= AMIN]) if not R2.is_empty else R2
                log.setdefault("steep_tiles_removed", 0); log["steep_tiles_removed"] += len(st)
                if R2.is_empty or R2.area < AMIN: out.append(o); continue
            rest = pg.difference(R2)
            for g in getattr(rest, "geoms", [rest]):
                if g.geom_type != "Polygon" or g.area < 0.05: continue
                if len(g.interiors) or not g.is_valid:
                    for t_ in R45.tiles(g, f"{o['id']}_gi{len(out)}", o.get("category", "terrain"), float(o.get("thickness", 0.3) or 0.3), fpz):
                        out.append(dict(o, id=t_["id"], poly=t_["poly"]))
                    continue
                xy = np.array(g.simplify(0.01).exterior.coords)[:-1]
                if len(xy) < 3: continue
                o2 = dict(o); o2["id"] = f"{o['id']}_gi{len(out)}"; o2["poly"] = [[round(float(x), 3), round(float(y), 3), round(float(e), 4)] for (x, y), e in zip(xy, fpz(xy))]
                out.append(o2)
            th = float(o.get("thickness", 0.3) or 0.3) + float(np.abs(dz[bad]).max())
            new = R45.tiles(R2, f"{o['id']}_gil", "terrain", th, zg)
            for t in new: t["provenance"] = dict(module="m_ground_interior_v4", note=f"terrain interior > {ZTOL} m off the LiDAR ground under LiDAR-grounded vehicles -> LiDAR ground; thickness closes the step")
            out += new; regs.append((R2, fpz))
            log["regions"].append(dict(id=o["id"], area=round(R2.area, 1), dz_p50=round(float(np.median(dz[bad])), 2), dz_max=round(float(np.abs(dz[bad]).max()), 2), tiles=len(new)))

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

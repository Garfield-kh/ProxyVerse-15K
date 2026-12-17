#!/usr/bin/env python
"""FINAL121_v2 W1 module m_ground_z: ground slab vertices far from the measured (LiDAR) ground.

Seen on FINAL121: 'robust LiDAR fit' sidewalks with vertices 40-55 m below the street (0230), ground_fill pieces 1-8 m under the LiDAR
ground (1887); the H apron then interpolates those heights outward.  Rendered: dark pits / holes / tilted sheets in the ground.
LiDAR ground = f16_ground.LidarGround (ground-class points of materials/points_static_sem.npz, 10th percentile z within 2 m, >= 10 pts).
detect: per flat ground / overlay slab (terrain road sidewalk ... crosswalk marking curb), vertices with LiDAR ground and |z - lidar| > ZTOL
        -> hit per slab (kind Z_OFF_LIDAR, n vertices, max |dz|).
fix:    those vertices get z = lidar (+ the slab's own median offset to the LiDAR on its good vertices, so markings stay 1-2 cm proud);
        vertices without LiDAR keep z.  Only z changes; nothing is added or removed.
CLI: python m_ground_z.py --in IN/scene.json --out OUTDIR --key K [--detect-only] [--frozen]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _w1_ground as W
F16 = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
ZTOL = 0.5; R_LG = 2.0; MIN_PTS = 10; PCT = 10; DECK_R = 15.0; DECK_DZ = 3.0; DECK_R2 = 30.0
OVERLAY_DRAPE = {"marking", "crosswalk", "ped_crossing", "lane_marking"}; OV_TOL = 0.3; OV_UP = 0.02
GHOST_R = 2.0; GHOST_DZ = float(os.environ.get("W1_GHOST_DZ", "1.5")); GHOST_N = 5   # I2: ghost ground returns (see LG)


def _slab(o):
    c = str(o.get("category", "")).lower()
    return o.get("kind") == "stuff" and "poly" in o and not o.get("height") and (c in W.GROUND_CATS or c in W.OVERLAY_CATS) and c not in OVERLAY_DRAPE


class LG:
    def __init__(self, key):
        sys.path.insert(0, F16)
        import f16_ground as FG
        g = FG.LidarGround(key); self.kd = g.kd; self.X = getattr(g, "X", None); self.n_ghost = 0
        if self.kd is not None and GHOST_DZ > 0:          # I2: drop ground-class returns floating > GHOST_DZ above the lowest
            from scipy.spatial import cKDTree               # ground return within GHOST_R (rain / canopy ghosts labelled road: 0456
            X = self.X; keep = np.ones(len(X), bool)        # 'road' points 4-6 m over the measured road lifted terrain into 4 m cliffs, D46)
            for s0 in range(0, len(X), 20000):
                nb = self.kd.query_ball_point(X[s0:s0 + 20000, :2], GHOST_R)
                for j, idx in enumerate(nb):
                    if len(idx) >= GHOST_N and X[s0 + j, 2] - np.percentile(X[idx, 2], 5) > GHOST_DZ:
                        keep[s0 + j] = False
            self.n_ghost = int((~keep).sum())
            if keep.sum() > 100:
                self.X = X[keep]; self.kd = cKDTree(self.X[:, :2])

    def z(self, xy, zcur):
        """xy (n,2), current z (n,) -> (lidar ground z or nan, tolerance).  Discs 2 m (tol ZTOL), else 6 m (2x), else 15 m (4x).
        A disc is used only when its ground returns form one surface (p90 - p10 <= 0.5 + 0.1 r) and none of them (<= 2) lies within
        0.5 m of the current z (the slab is not on any measured surface there): under an overpass / next to a ramp the returns of the
        deck and of the road disagree -> no correction."""
        out = np.full(len(xy), np.nan); tol = np.full(len(xy), np.nan)
        if self.kd is None or not len(xy):
            return out, tol
        xy = np.asarray(xy, float)
        for r, f in ((R_LG, 1.0), (6.0, 2.0), (15.0, 4.0)):
            m = np.flatnonzero(~np.isfinite(out))
            if not len(m):
                break
            res = self.kd.query_ball_point(xy[m], r)
            for i, idx in zip(m, res):
                if len(idx) < MIN_PTS:
                    continue
                zz = self.X[idx, 2]; p10, p90 = np.percentile(zz, [PCT, 90])
                if p90 - p10 > 0.5 + 0.1 * r:
                    out[i] = np.inf; continue            # mixed surfaces: decided (no correction), do not widen
                if np.sum(np.abs(zz - zcur[i]) < 0.5) > 2:
                    out[i] = zcur[i]; tol[i] = ZTOL; continue    # the slab lies on measured ground here (confirmed, d = 0)
                if r > R_LG and p10 < zcur[i]:
                    out[i] = np.inf; continue            # wide discs only lift slabs sunk under the ground (on a slope / next to a
                                                         # planter the wide-disc p10 lies below a correct slab)
                if p10 > zcur[i] + ZTOL:                  # lifting: not onto an elevated deck / bridge -- the lowest ground returns
                    j15 = self.kd.query_ball_point(xy[i], DECK_R)  # within 15 m must not lie > 3 m under the target surface
                    if len(j15) >= MIN_PTS and p10 - np.percentile(self.X[j15, 2], 2) > DECK_DZ:
                        out[i] = np.inf; continue
                    if r > R_LG:                          # I2: a wide-disc lift (no ground return within 2 m) must also not stand
                        j30 = self.kd.query_ball_point(xy[i], DECK_R2)   # > 3 m over the lowest returns within 30 m: 0456 terrain at the
                        if len(j30) >= MIN_PTS and p10 - np.percentile(self.X[j30, 2], 2) > DECK_DZ:   # road level (-1.4) was lifted onto
                            out[i] = np.inf; continue     # 'road'-labelled returns 4-6 m up, 6-15 m away -> 4 m cliffs (D46 4 -> 220)
                out[i] = p10; tol[i] = ZTOL * f
        out[np.isinf(out)] = np.nan
        return out, tol


def _scan(scene, lg):
    rows = []
    for k, o in enumerate(scene["objects"]):
        if not _slab(o):
            continue
        P = W.poly3(o)
        if P.shape[1] < 3:
            continue
        zl, tol = lg.z(P[:, :2], P[:, 2]); d = P[:, 2] - zl; bad = np.isfinite(d) & (np.abs(d) > tol)
        if bad.any():
            rows.append((k, P, zl, d, bad))
    return rows


def detect(scene, ctx=None):
    lg = (ctx or {}).get("lg") or LG((ctx or {}).get("key", ""))
    return [dict(id=scene["objects"][k]["id"], kind="Z_OFF_LIDAR", category=scene["objects"][k]["category"], n_bad=int(bad.sum()),
                 n_vert=len(P), max_dz=round(float(np.nanmax(np.abs(d[bad]))), 2), xy=[round(float(v), 1) for v in P[bad, :2].mean(0)])
            for k, P, zl, d, bad in _scan(scene, lg)]


def fix(scene, ctx=None):
    t0 = time.time(); ctx = dict(ctx or {}); ctx["lg"] = ctx.get("lg") or LG(ctx.get("key", ""))
    lg = ctx["lg"]; rows = _scan(scene, lg); objs = list(scene["objects"]); nv = 0; dzs = []
    for k, P, zl, d, bad in rows:
        good = np.isfinite(d) & ~bad
        off = float(np.median(d[good])) if good.sum() >= 3 else 0.0
        off = float(np.clip(off, -0.1, 0.1))                           # proud markings / curbs keep their few cm, nothing more
        Q = P.copy(); Q[bad, 2] = zl[bad] + off
        meas = np.isfinite(d)                                          # vertices without LiDAR in a slab that had to be corrected:
        if (~meas).any() and meas.any():                               # > 2 m off the slab's corrected measured vertices -> nearest of those
            ref = np.median(Q[meas, 2]); far = ~meas & (np.abs(Q[:, 2] - ref) > 4 * ZTOL)
            if far.any():
                mi = np.flatnonzero(meas); dd = np.hypot(*(P[far, None, :2] - P[None, mi, :2]).transpose(2, 0, 1))
                Q[far, 2] = Q[mi[dd.argmin(1)], 2]; bad = bad | far
        dzs += list(np.abs(Q[bad, 2] - P[bad, 2])); nv += int(bad.sum())
        o = dict(objs[k]); o["poly"] = [[float(a), float(b), round(float(c), 4)] for a, b, c in Q]
        prov = o.get("provenance"); prov = dict(prov) if isinstance(prov, dict) else {"orig": prov}
        prov["w1_z"] = f"m_ground_z: {int(bad.sum())} vertices > {ZTOL} m off the LiDAR ground set to it"; o["provenance"] = prov
        objs[k] = o
    # overlays (paint: marking / crosswalk) are drapes: a vertex > OV_TOL off the ground top under it goes to that top + OV_UP
    top = W.top_sampler([o for o in objs if W.is_ground(o)]); nov = 0; nov_slabs = 0
    for k, o in enumerate(objs):
        if not (o.get("kind") == "stuff" and "poly" in o and str(o.get("category", "")).lower() in OVERLAY_DRAPE):
            continue
        P = W.poly3(o)
        if P.shape[1] < 3:
            continue
        zt = top(P[:, :2]); bad = np.isfinite(zt) & (np.abs(P[:, 2] - zt - OV_UP) > OV_TOL)
        if not bad.any():
            continue
        Q = P.copy(); Q[bad, 2] = zt[bad] + OV_UP; nov += int(bad.sum()); nov_slabs += 1
        o = dict(o); o["poly"] = [[float(a), float(b), round(float(c), 4)] for a, b, c in Q]
        prov = o.get("provenance"); prov = dict(prov) if isinstance(prov, dict) else {"orig": prov}
        prov["w1_drape"] = f"m_ground_z: {int(bad.sum())} vertices draped onto the ground top"; o["provenance"] = prov; objs[k] = o
    scene = dict(scene, objects=objs)
    log = dict(module="m_ground_z", overlay_slabs_draped=nov_slabs, overlay_vertices_draped=nov, lidar=lg.kd is not None, lidar_ghost_dropped=getattr(lg, "n_ghost", 0), slabs_hit=len(rows), vertices_fixed=nv,
               dz_p50=round(float(np.median(dzs)), 2) if dzs else 0, dz_max=round(float(max(dzs)), 2) if dzs else 0,
               after=len(detect(scene, ctx)), secs=round(time.time() - t0, 1))
    return scene, log


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--detect-only", action="store_true"); ap.add_argument("--frozen", action="store_true")
    a = ap.parse_args(); sc = W.load(a.inp); ctx = dict(key=a.key)
    if a.detect_only:
        h = detect(sc, ctx); print(json.dumps(dict(key=a.key, module="m_ground_z", n=len(h), vertices=sum(x["n_bad"] for x in h)))); return
    W.save_guard(a.out)
    sc2, log = fix(sc, ctx); log.update(key=a.key, inp=a.inp, frozen=a.frozen)
    json.dump(sc2, open(os.path.join(a.out, "scene.json"), "w"))
    json.dump(log, open(os.path.join(a.out, "m_ground_z_log.json"), "w"), indent=1)
    print(json.dumps(log))


if __name__ == "__main__":
    main()

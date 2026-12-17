import sys

import argparse, json, os, sys, time
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import contains_xy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r45_common import smooth_ref, R45, CELL
import road_reg as RR, road_reg2 as R2
import m_road45_v5 as V5

CURB_W, SW_MIN, SW_MAX, SW_MED, H_MIN, H_MAX, H_DEF, H_EV = 0.2, 1.75, 3.4, 2.25, 0.06, 0.25, 0.12, 0.40
EV_START, EV_MAXW, PRES_W = 1.0, 6.0, 1.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--key", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); K = a.key
    S = json.load(open(a.inp))
    if any(str(o.get("id", "")).startswith("xs_") for o in S["objects"]):
        json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(dict(module="m_road_xsec_v3", key=K, skip="already has xs_ tiles"), open(f"{a.out}/xsec.json", "w")); return
    b = np.load(f"{R45}/bev/{K}.npz"); lo = b["lo"]
    road = [Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in S["objects"] if o.get("kind") == "stuff" and o.get("category") == "road" and len(o.get("poly") or []) >= 3]
    log = dict(module="m_road_xsec", key=K)
    if not road:
        log["skip"] = "no road"; json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/xsec.json", "w")); print(log); return
    R = unary_union(road).buffer(0.05).buffer(-0.05)
    RV = np.array([p for o in S["objects"] if o.get("kind") == "stuff" and o.get("category") == "road" for p in o["poly"]], float); rt = cKDTree(RV[:, :2])
    zroad = lambda xy: RV[rt.query(xy)[1], 2]
    cams = np.array([np.array(f["c2w"])[:3, 3] for f in S["frames"]])
    ref = smooth_ref(cams[:, :2], step=0.5, sigma_m=15.0, extend_m=0.0); xy, nrm = ref["xy"], ref["nrm"]
    dd = np.arange(-RR.D_MAX, RR.D_MAX + 1e-6, RR.DD); n, m = len(xy), len(dd); d0 = int(RR.D_MAX / RR.DD)
    P = xy[:, None, :] + dd[None, :, None] * nrm[:, None, :]
    I = contains_xy(R, P[..., 0], P[..., 1]); L, Rr = R2._runs(I, dd, d0)

    ii = np.clip(((P[..., 0] - lo[0]) / CELL).astype(int), 0, b["zg"].shape[0] - 1); jj = np.clip(((P[..., 1] - lo[1]) / CELL).astype(int), 0, b["zg"].shape[1] - 1)
    sv, rv, zg = b["side_v"][ii, jj], b["road_v"][ii, jj], b["zg"][ii, jj]

    sol = []
    for o in S["objects"]:
        if o.get("category") in ("building", "wall", "fence") and o.get("parts"):
            for q in o["parts"]:
                if "center" in q and "size" in q:
                    c = np.array(q["center"], float); s = np.array(q["size"], float); Rm = np.array(q.get("R", np.eye(3)), float)
                    sol.append(Polygon(np.array([c + Rm @ (s * np.array([u, v, 0.0])) for u, v in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))])[:, :2]).buffer(0))
        elif o.get("category") == "building" and o.get("poly"):
            sol.append(Polygon(np.array(o["poly"])[:, :2]).buffer(0))
    SOL = unary_union(sol) if sol else Polygon()
    Isol = contains_xy(SOL, P[..., 0], P[..., 1]) if not SOL.is_empty else np.zeros_like(I)
    side = {}; zr_row = {"left": np.full(n, np.nan), "right": np.full(n, np.nan)}
    for nm_, E, sg in (("left", L, 1), ("right", Rr, -1)):
        ew = np.full(n, np.nan); hh = np.full(n, np.nan)
        for i in range(n):
            if not np.isfinite(E[i]): continue
            j = int(round((E[i] + RR.D_MAX) / RR.DD)); zr = zroad(P[i, j][None])[0]
            k = j + sg; run = 0; started = False; hs = []
            while 0 <= k < m and abs(k - j) * RR.DD <= EV_START + EV_MAXW:
                rise = zg[i, k] - zr if np.isfinite(zg[i, k]) else np.nan
                ev = ((sv[i, k] >= 2) and (sv[i, k] >= rv[i, k])) or (np.isfinite(rise) and H_MIN <= rise <= H_EV)
                if Isol[i, k] or I[i, k] and started: break
                if ev:
                    started = True; run += 1
                    if np.isfinite(rise) and H_MIN <= rise <= H_EV: hs.append(rise)
                elif started: break
                elif abs(k - j) * RR.DD > EV_START: break
                k += sg
            ew[i] = run * RR.DD; hh[i] = np.median(hs) if hs else np.nan; zr_row[nm_][i] = zr
        pres = median_filter((np.nan_to_num(ew) >= PRES_W).astype(np.uint8), size=int(21 / 0.5) | 1, mode="nearest").astype(bool) & np.isfinite(E)
        wm = np.where(np.nan_to_num(ew) >= PRES_W, ew, np.nan)
        wi = np.interp(np.arange(n), np.where(np.isfinite(wm))[0], wm[np.isfinite(wm)]) if np.isfinite(wm).any() else np.full(n, SW_MED)
        w = np.clip(median_filter(wi, size=int(41 / 0.5) | 1, mode="nearest"), SW_MIN, SW_MAX)
        hm = np.nanmedian(hh) if np.isfinite(hh).any() else H_DEF
        side[nm_] = dict(E=E, sg=sg, pres=pres, w=w, h=float(np.clip(hm, H_MIN, H_MAX)), rows_ev=int(np.sum(np.nan_to_num(ew) >= PRES_W)), rows=int(np.isfinite(E).sum()))

    Ic = np.zeros_like(I); Isw = np.zeros_like(I)
    for snm, sd in side.items():
        for i in np.where(sd["pres"])[0]:
            e = sd["E"][i]; sg = sd["sg"]
            for k in range(m):
                d = (dd[k] - e) * sg
                if d <= 0 or I[i, k] or Isol[i, k]: continue
                if d <= CURB_W + RR.DD / 2: Ic[i, k] = True
                elif d <= CURB_W + sd["w"][i]:
                    if np.isfinite(zg[i, k]) and np.isfinite(zr_row[snm][i]) and abs(zg[i, k] - (zr_row[snm][i] + sd["h"])) > 0.3: continue
                    Isw[i, k] = True

    W = R2._to_poly(Isw, xy, nrm, dd)
    W = W.buffer(CURB_W + RR.DD, join_style="mitre").difference(R).difference(SOL) if W is not None else Polygon()
    C = W.intersection(R.buffer(CURB_W, join_style="mitre")) if not W.is_empty else Polygon()
    W = W.difference(C)
    log["sides"] = {k: dict(rows=v["rows"], rows_evidence=v["rows_ev"], rows_sidewalk=int(v["pres"].sum()), h=round(v["h"], 3), w_p50=round(float(np.median(v["w"][v["pres"]])), 2) if v["pres"].any() else None) for k, v in side.items()}
    log.update(curb_m2=round(C.area, 1), sidewalk_m2=round(W.area, 1), road_m2=round(R.area, 1))
    if W.area < 5.0:
        log["skip"] = "no sidewalk evidence"; json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/xsec.json", "w"), indent=1); print(json.dumps(log)); return
    h = np.mean([v["h"] for v in side.values()])
    told, zold = V5.old_ground_z(S); f_old = lambda q: zold[told.query(q)[1]]
    XS = unary_union([C, W]); new = []; clipped = 0
    for o in S["objects"]:
        c = o.get("category")
        if o.get("kind") == "stuff" and c in ("terrain", "sidewalk", "curb") and o.get("poly") and len(o["poly"]) >= 3:
            pg = Polygon(np.array(o["poly"])[:, :2]).buffer(0)
            if not pg.intersects(XS): new.append(o); continue
            rest = pg.difference(XS); clipped += 1
            P3 = np.array(o["poly"], float); tz = cKDTree(P3[:, :2])
            for k, g in enumerate(getattr(rest, "geoms", [rest])):
                if g.geom_type != "Polygon" or g.area < 0.01 or g.is_empty: continue
                for t_ in V5.tiles(g, f"{o['id']}_xs{k}", c, o.get("thickness", 0.3), lambda q, P3=P3, tz=tz: P3[tz.query(q)[1], 2]):
                    new.append(dict(o, id=t_["id"], poly=t_["poly"]))
            continue
        new.append(o)
    zx = lambda q: zroad(q) + h
    tl = lambda G, p, c: V5.tiles(G, p, c, 0.3, zx) if (G is not None and not G.is_empty and G.area > 0.01) else []
    ct = tl(C, "xs_curb", "curb"); st = tl(W, "xs_sidewalk", "sidewalk")
    for t_ in ct + st: t_["provenance"] = dict(module="m_road_xsec", note=f"no-map cross-section: curb {CURB_W} m + sidewalk (evidence: camera sidewalk votes / LiDAR raised ground), top = road edge + {h:.2f} m")
    GRc = ("road", "terrain", "curb", "sidewalk")
    oldg = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in S["objects"] if o.get("kind") == "stuff" and o.get("category") in GRc and len(o.get("poly") or []) >= 3])
    cover = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in new + ct + st if o.get("kind") == "stuff" and o.get("category") in GRc and len(o.get("poly") or []) >= 3])
    gap = oldg.difference(cover); gp = [g.buffer(0.02, join_style="mitre") for g in getattr(gap, "geoms", [gap]) if g.geom_type == "Polygon" and g.area > 0.005]
    gap = unary_union([g for g in gp if g.is_valid and g.area > 0.01]).difference(R) if gp else Polygon()
    gt = V5.tiles(gap, "xs_gap", "terrain", 0.3, f_old) if not gap.is_empty else []
    log["gap_m2"] = round(gap.area, 2) if not gap.is_empty else 0.0; log["gap_tiles"] = len(gt)
    out = dict(S); out["objects"] = new + ct + st + gt

    def _steep(t, SLOPE_DEG=35.0, RISE=1.0):
        P = np.array(t.get("poly") or [], float)
        if len(P) < 3 or P.shape[1] < 3: return False
        A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]; (ax, ay, _), *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
        return np.degrees(np.arctan(np.hypot(ax, ay))) > SLOPE_DEG and (P[:, 2].max() - P[:, 2].min()) > RISE
    fl = 0
    for o in out["objects"]:
        if o.get("kind") == "stuff" and ("_xs" in str(o.get("id", "")) or str(o.get("id", "")).startswith("xs_")) and _steep(o):
            P = np.array(o["poly"], float); P[:, 2] = float(np.median(P[:, 2])); o["poly"] = P.tolist(); fl += 1
    log["d46_flattened"] = fl
    sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/modules"))
    try:
        import m_ground_z as GZ
        out, zlog = GZ.fix(out, dict(key=K))
    except Exception as ex:
        zlog = dict(error=repr(ex))
    log["ground_z_fix"] = zlog if isinstance(zlog, dict) else str(zlog)[:300]
    gv = np.array([p for o in out["objects"] if o.get("kind") == "stuff" and o.get("category") in ("road", "terrain", "curb", "sidewalk") and o.get("poly") for p in o["poly"]], float)
    tn = cKDTree(gv[:, :2])

    f_new = lambda q: np.where(contains_xy(XS, q[:, 0], q[:, 1]), gv[tn.query(q)[1], 2], f_old(q))
    nmv = sum(V5.carry(o, f_old, f_new) for o in out["objects"] if o.get("kind") in ("static", "dynamic"))
    log.update(curb_tiles=len(ct), sidewalk_tiles=len(st), terrain_clipped=clipped, carried=nmv, h=round(float(h), 3), secs=round(time.time() - t0, 1))
    json.dump(out, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/xsec.json", "w"), indent=1); print(json.dumps(log))

if __name__ == "__main__":
    main()

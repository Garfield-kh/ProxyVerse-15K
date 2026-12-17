#!/usr/bin/env python3
"""oh_fix.py SCENE_IN KEY DET.json VLM.json SCENE_OUT -- add overpass / footbridge (rule template, overhead_v40)
Only add candidates that pass all D1 LiDAR rules + Qwen two views (camera separation ≥5 m) both answering bridge/footbridge; observed span ≥10 m.
One object = one bridge (category "bridge"), parts carry rgb, boxes = static bounding boxes.
  Deck: bottom = p10 of lowest core cell in world frame; lateral = continuous same-height LiDAR band, with both ends at least 7 m from trajectory (display prior);
        Along road: bridge = grown same-height band range (not visible between Waymo front/back edges; use continuous growth of same-height band points, gap ≤6 m);
              footbridge = core point 60% interval (clamped to 2.5–6 m); subclass conflict (bridge_unsure) = core 60% interval clamped to 2.5–10 m, slab thickness 0.8
  Slab thickness bridge 1.2 / footbridge 0.6; side parapets 0.3×1.0 / railings 0.1×1.1.
  Supports: no longer use LiDAR "piers" (false piers); only place columns at both deck ends: bridge 2 × 1.0 m square columns per end, footbridge 2 × 0.5 m per end;
        Column bottom = lowest dense-enough LiDAR layer within 1.5 m of column position (use road height if absent); horizontal distance from column box to camera trajectory polyline (per-frame segments, densified at 0.5 m) ≥1.5 m, otherwise drop that column;
        If either end cannot be placed -> do not add the whole bridge (no floating).
Final geometry check: if >20% of deck sample points fall inside existing v6 solids (non-ground classes) -> do not add; camera height +1.0 m where the trajectory polyline crosses the deck footprint must be below deck bottom.
Idempotent: if the scene already has objects whose id starts with oh_, do not add again; VLM results are checked against candidate s."""
import json, os, sys, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oh_detect import solid_boxes, ST, cam_path

CONC = [0.62, 0.62, 0.60]; RAIL = [0.45, 0.45, 0.47]
OK = ("bridge", "footbridge", "bridge_unsure")


def box(c, s, R, role, rgb=CONC):
    return dict(shape="box", center=[float(v) for v in c], size=[float(v) for v in s], R=R, role=role, rgb=rgb)


def aabb_box(parts):
    P = []
    for p in parts:
        c = np.asarray(p["center"]); e = np.abs(np.asarray(p["R"], float)) @ (np.asarray(p["size"]) / 2); P += [c - e, c + e]
    P = np.array(P); lo, hi = P.min(0), P.max(0)
    return [dict(frame=-1, center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=np.eye(3).tolist())]


def dense_traj(cams):
    out = [cams[0]]
    for a, b in zip(cams[:-1], cams[1:]):
        n = int(np.ceil(np.linalg.norm(b[:2] - a[:2]) / 0.5))
        for t in np.linspace(0, 1, n + 1)[1:]: out.append(a + (b - a) * t)
    return np.array(out)


def obb_dist(xy, half, ax, pts):
    """Distance from points pts to horizontal OBB (center xy, half size half, local x axis ax)"""
    ay = np.array([-ax[1], ax[0]]); r = pts[:, :2] - xy
    u = np.abs(r @ ax) - half[0]; v = np.abs(r @ ay) - half[1]
    return np.hypot(np.maximum(u, 0), np.maximum(v, 0))


def main(sin, key, detp, vlmp, sout):
    S = json.load(open(sin)); D = json.load(open(detp)); V = json.load(open(vlmp)) if os.path.exists(vlmp) else []
    if os.path.realpath(sout) == os.path.realpath(sin): raise SystemExit("refuse: output == input")
    cams = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]]); TR = dense_traj(cams)
    new = []; log = []
    if any(str(o.get("id", "")).startswith("oh_") for o in S["objects"]):
        log.append("already has oh_ objects, skip")
    else:
        zP = np.load(ST + key + "/materials/points.npz"); L_ = zP["P"].astype(np.float64); kd = cKDTree(L_[:, :2])
        seg_ = zP["lidar_seg"] if key.startswith("waymo") else None
        _, PX, PT, Pss, _, _ = cam_path(S)
        sol = solid_boxes(S); cat = {o.get("id"): o.get("category") for o in S["objects"]}
        topz = {}
        for oid, cc, sz, R in sol:
            R = np.eye(3) if R is None else np.asarray(R, float)
            topz[oid] = max(topz.get(oid, -1e9), float(cc[2] + (np.abs(R) @ (np.asarray(sz, float) / 2))[2]))
        ans = {r["n"]: r for r in V}; added = []
        for n, c in enumerate(D["cands"]):
            r = ans.get(n)
            if c["rej"] or r is None or r.get("ans") not in OK: continue
            if r.get("s") != c["s"]: log.append(f"vlm/det mismatch n={n}"); continue
            dk = c["deck"]
            if dk["span"] < 10: continue
            t = r["ans"]
            sp = np.array(dk["span_dir"]); al = np.array(dk["along_dir"])
            Rm = np.stack([np.r_[sp, 0], np.r_[al, 0], [0, 0, 1.]], 1).tolist()     # local x = span direction, y = along road
            zb = c["z_bottom_world"]; zg = dk["z_ground"]
            d0 = min(c["d"][0], -4.0); d1 = max(c["d"][1], 4.0); L = d1 - d0   # ±7 m changed to only ensure this lane ±4 m coverage; rest follows observations
            if t == "bridge":
                lo, hi = c["s_grown"]; w = max(hi - lo, 4.0)
            else:
                lo, hi = c["s_core60"]; w = float(np.clip(hi - lo, 2.5, 6.0 if t == "footbridge" else 10.0))
            sc = (lo + hi) / 2; smid = dk["s_mid"]
            # take X(sc) directly on the trajectory (arc length ≠ straight displacement on curves); span direction still uses normal at s_mid (remaining issue: skew bridge)
            kk = int(np.argmin(np.abs(Pss - sc))); base = PX[kk]
            ctr = base + sp * (d0 + d1) / 2
            thk = {"bridge": 1.2, "footbridge": 0.6}.get(t, 0.8)
            # v6 already has bridge-like objects within 30 m (gold help / DS-step bridge/canopy/pier or id containing bridge/overpass/viaduct/deck) -> do not duplicate (those are "wrong" cases, handled separately)
            near_br = []
            for o2 in S["objects"]:
                tag = (str(o2.get("id", "")) + " " + str(o2.get("category", ""))).lower()
                if not (o2.get("category") in ("bridge", "pier") or any(w in tag for w in ("bridge", "overpass", "viaduct", "deck", "skywalk"))): continue
                if str(o2.get("id", "")).startswith("oh_") or o2.get("category") == "building": continue   # building class (e.g. 8454 overpass_bridge: LoD1 building left with only pier blocks) does not count as existing deck
                cs = [p["center"] for p in (o2.get("parts") or [])]
                bx = o2.get("boxes")
                if isinstance(bx, str):
                    try: bx = json.loads(bx)
                    except Exception: bx = None
                cs += [b["center"] for b in (bx or []) if isinstance(b, dict) and b.get("center") is not None]
                if cs and np.min(np.linalg.norm(np.asarray(cs, float)[:, :2] - ctr, axis=1)) < 30: near_br.append(o2.get("id"))
            if near_br: log.append(f"skip {t} s={sc:.1f}: v6 already has bridge-like objects {near_br[:3]}"); continue
            # dedup: the two candidates grown from the front and back edges of the same bridge land in the same place
            if any(obb_dist(a_c, (a_L / 2, a_w / 2), a_sp, np.array([[*ctr, 0]]))[0] <= 1.0 for a_c, a_L, a_w, a_sp in added):
                log.append(f"dup {t} s={sc:.1f}"); continue
            # camera height where trajectory crosses the footprint
            ins = obb_dist(ctr, (L / 2, w / 2), sp, TR) <= 0.5
            if ins.any() and zb < TR[ins, 2].max() + 1.0:
                log.append(f"skip {t} s={sc:.1f}: deck bottom {zb:.2f} < cam {TR[ins, 2].max():.2f}+1"); continue
            # overlap with existing v6 solids
            gu, gv = np.meshgrid(np.linspace(-L / 2, L / 2, 12), np.linspace(-w / 2, w / 2, 5))
            Q2 = ctr + np.outer(gu.ravel(), sp) + np.outer(gv.ravel(), al)
            Q = np.vstack([np.c_[Q2, np.full(len(Q2), zz_)] for zz_ in (zb + 0.05, zb + thk / 2, zb + thk - 0.05)])   # three-layer sampling
            hit = np.zeros(len(Q), bool)
            for oid, cc, sz, R in sol:
                R = np.eye(3) if R is None else np.asarray(R, float)
                hit |= np.all(np.abs((Q - np.asarray(cc, float)) @ R) <= np.asarray(sz, float) / 2, axis=1)
            if hit.mean() > 0.2: log.append(f"skip {t} s={sc:.1f}: deck {hit.mean():.0%} inside existing v6 solids"); continue
            parts = [box([*ctr, zb + thk / 2], [L, w, thk], Rm, "deck")]
            ph = 1.0 if t == "bridge" else 1.1; pt = 0.3 if t == "bridge" else 0.1
            for sgn in (-1, 1):
                parts.append(box([*(ctr + al * sgn * (w / 2 - pt / 2)), zb + thk + ph / 2], [L, pt, ph], Rm,
                                 "parapet" if t == "bridge" else "railing", CONC if t == "bridge" else RAIL))
            cw = 1.0 if t == "bridge" else 0.5
            # supports: accept only evidence -- (1) end touches v6 building (corridor connects to building, no column); (2) LiDAR near end has vertically continuous column/pier (1 m grid, radius 0.6 m,
            # 0.5 m height bins occupied ≥60%), found by 2D position. If neither exists -> no support at that end -> do not add the bridge (no floating, no invented columns).
            # root cause: template columns were always placed at ends; nus 0092 corridor (both ends attach to buildings, no columns) got an extra column on the sidewalk.
            ends_ok = []; ends_how = []
            bld = [(cc, sz, R) for oid, cc, sz, R in sol if cat.get(oid) == "building"]
            for dd in (d0, d1):
                endxy = ctr + sp * (dd - (d0 + d1) / 2)
                att = False
                for cc, sz, R in bld:
                    R = np.eye(3) if R is None else np.asarray(R, float)
                    loc = (np.array([*endxy, zb + 0.3]) - np.asarray(cc, float)) @ R
                    if np.all(np.abs(loc) <= np.asarray(sz, float) / 2 + np.array([0.5, 0.5, 0.3])): att = True; break   # within 0.5 m of building and building rises to deck
                if att: ends_ok.append(1); ends_how.append("building"); continue
                best = None
                for du in np.arange(-(abs(dd) - 3.0), -cw / 2 + 0.01, 1.0):  # search only under deck footprint (column top must touch deck bottom)
                    for dv in np.arange(-(w / 2 - cw / 2), w / 2 - cw / 2 + 0.01, 1.0):
                        xy = endxy + sp * np.sign(dd) * du + al * dv
                        if obb_dist(xy, (cw / 2, cw / 2), sp, TR).min() < 1.5: continue
                        idx = kd.query_ball_point(xy, 0.6)
                        if len(idx) < 15: continue
                        zz = L_[idx, 2]; zz = zz[(zz > zg - 3) & (zz < zb + 0.5)]
                        if len(zz) < 15: continue
                        gl = float(np.percentile(zz, 2)); H = zb - gl
                        if abs(gl - zg) > 1.5: continue   # column bottom must be near road height (local lowest return >1.5 m above road = ground not seen, possibly floating)
                        ii = np.asarray(idx); ii = ii[(L_[ii, 2] > gl + 0.3) & (L_[ii, 2] < zb - 0.3)]
                        if seg_ is not None:
                            sg = seg_[ii]; sg = sg[sg > 0]
                            if len(sg) >= 10 and np.isin(sg, [8, 9, 10, 15, 16]).mean() > 0.3: continue   # Waymo labels as sign/light/pole/vegetation/trunk
                        xy_ = L_[ii, :2] - xy
                        if len(xy_) < 10 or min(np.ptp(xy_ @ sp), np.ptp(xy_ @ al)) < 0.5: continue        # cross-section <0.5 m = thin pole/trunk, not a bridge pier
                        if H < 2.0: continue
                        bins = np.arange(gl + 0.5, zb - 0.5, 0.5)
                        if len(bins) < 3: continue
                        hits = [((zz >= z0) & (zz < z0 + 0.5)).any() for z0 in bins]
                        occ = float(np.mean(hits))
                        if not (hits[0] and hits[-1]): continue   # must reach from ground all the way to deck bottom (parked large vehicle cannot reach)
                        if occ < 0.6: continue
                        # column location inside existing v6 solid: building/wall = end attaches to building (counts as support, no column); tree/pole etc = not a pier
                        inobj = None
                        for oid, cc2, sz2, R2 in sol:
                            R2 = np.eye(3) if R2 is None else np.asarray(R2, float)
                            loc = (np.array([*xy, gl + H / 2]) - np.asarray(cc2, float)) @ R2
                            if np.all(np.abs(loc) <= np.asarray(sz2, float) / 2 + np.array([0.5, 0.5, 0.0])): inobj = cat.get(oid); oid_hit = oid; break
                        if inobj is not None:
                            if inobj in ("building", "wall") and best is None and topz.get(oid_hit, -1e9) >= zb - 0.3: best = (occ, None, gl, H)   # building/wall must reach deck bottom
                            continue
                        if best is None or best[1] is None or occ > best[0] + 1e-6: best = (occ, xy, gl, H)
                if best is None: ends_ok.append(0); ends_how.append("none"); continue
                occ, xy, gl, H = best
                if xy is None: ends_ok.append(1); ends_how.append("building_lidar"); continue
                parts.append(box([*xy, gl + H / 2], [cw, cw, H], Rm, "column")); ends_ok.append(1); ends_how.append(f"lidar_col{occ:.2f}")
            if min(ends_ok) == 0:
                log.append(f"skip {t} s={sc:.1f}: an end has no support evidence {ends_how}"); continue
            o = dict(id=f"oh_{t}_s{int(round(sc))}", category="bridge", kind="static", parts=parts, boxes=aabb_box(parts),
                     provenance=f"overhead_v40: LiDAR overhead slab s={c['s']} grown {c.get('s_grown')} d=[{d0:.0f},{d1:.0f}] "
                                f"bottom z {zb:.2f} (world p10 of cell minima; {c['h_bottom']} m above road; flat std {c['bottom_std']}; "
                                f"clear-below {c['under_frac']}) + Qwen 2 views {r.get('per')} -> {t} template; "
                                f"span extended to >=7 m each side of trajectory (prior); supports {ends_how} (building attach / LiDAR column)")
            added.append((ctr, L, w, sp)); new.append(o); log.append(f"add {t} s={sc:.1f} L={L:.1f} w={w:.1f} zb={zb:.2f} supports={ends_how}")
    S["objects"] = S["objects"] + new
    json.dump(S, open(sout + ".new", "w"), allow_nan=False); os.replace(sout + ".new", sout)
    print(key, len(new), " | ".join(log))


if __name__ == "__main__": main(*sys.argv[1:])

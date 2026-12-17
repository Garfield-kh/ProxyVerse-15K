#!/usr/bin/env python
"""object_tmpl step A (CPU): for one scene variant (gold pick_scene or a DS result) of a key
  1. items (items.py: trees, sign panels, light heads, furniture, tall poles) with their focus boxes
  2. LiDAR measures per tree (points.npz, Waymo lidar_seg 15 vegetation / 16 trunk): ground z, crown base, trunk xy / diameter,
     width profile (conical / round), trunk-label share in the crown (leafless trees), point counts; per tall pole the horizontal
     spread of the points near its top (crossarm)
  3. photo views: frames (every 2nd) where the focus box projects inside the image, big enough, and is not hidden: sensor depth
     inside the projected box mostly at or behind the box's near face (>= VIS_MIN of the depth pixels); best 3 by visible area,
     >= GAP frames apart -> crops of frames_all (margin by family) with the projected focus box drawn in red, for the VLM.
  python collect_ot.py --key K --scene S.json --tag gold|ds  ->  $W/crops/<key>/<tag>/index.json (+ jpgs)"""
import argparse, json, math, os, sys, time
import numpy as np, cv2
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import items as IT

P_ = IT.P_; ST = IT.ST; W = f"{P_}/blockout/gold_seqrun_v20/object_tmpl"
MIN_PX = {"tree": 30, "sign": 14, "light": 12, "furniture": 16}       # min projected box height (px, full-res image)
MARGIN = {"tree": 0.12, "sign": 0.6, "light": 0.6, "furniture": 0.35}
VIS_MIN, GAP, NV = {"tree": 0.4, "sign": 0.55, "light": 0.55, "furniture": 0.55}, 8, 3
INSIDE = {"tree": 0.55, "sign": 0.85, "light": 0.85, "furniture": 0.8}


def load_points(key):
    d = np.load(f"{ST}/{key}/materials/points.npz"); P = d["P"].astype(np.float64)
    seg = d["lidar_seg"] if "lidar_seg" in d.files else None
    if seg is not None and (seg >= 0).sum() == 0:
        seg = None
    return P, seg


class Pts:
    def __init__(self, key):
        self.P, self.seg = load_points(key); self.t = cKDTree(self.P[:, :2])
        self.gmask = None if self.seg is None else np.isin(self.seg, [17, 18, 19, 20, 21, 22])

    def ground_z(self, xy, r=3.0):
        idx = self.t.query_ball_point(xy, r)
        if not idx:
            idx = self.t.query_ball_point(xy, 6.0)
        if not idx:
            return None
        idx = np.asarray(idx)
        if self.gmask is not None and self.gmask[idx].sum() >= 5:
            return float(np.median(self.P[idx[self.gmask[idx]], 2]))
        return float(np.percentile(self.P[idx, 2], 3))

    def in_box(self, box, pad=0.3, zpad=(0.0, 0.3)):
        c = np.array(box["center"], float); s = np.array(box["size"], float); R = np.array(box["R"], float)
        r = math.hypot(s[0], s[1]) / 2 + pad; idx = np.asarray(self.t.query_ball_point(c[:2], r), int)
        if not len(idx):
            return idx
        loc = (self.P[idx] - c) @ R
        m = (np.abs(loc[:, 0]) <= s[0] / 2 + pad) & (np.abs(loc[:, 1]) <= s[1] / 2 + pad) & (loc[:, 2] <= s[2] / 2 + zpad[1])
        return idx[m]


def tree_measure(pts, o, box):
    c = np.array(box["center"], float); s = np.array(box["size"], float)
    gz = pts.ground_z(c[:2]); top = c[2] + s[2] / 2
    ps = o.get("parts") or []
    trunk = next((p for p in ps if IT.is_vert_cyl(p)), None); crown = next((p for p in ps if p.get("shape") in ("ell", "cone")), None)
    m = dict(ground=gz, top=top, box_bottom=c[2] - s[2] / 2, existing=dict(
        trunk=None if trunk is None else dict(center=trunk["center"], size=trunk["size"]),
        crown=None if crown is None else dict(center=crown["center"], size=crown["size"], shape=crown.get("shape"))))
    if gz is None:
        return m
    idx = pts.in_box(box)
    if len(idx):
        Q = pts.P[idx]; h = Q[:, 2] - gz; keep = (h > 0.3) & (h < top - gz + 0.3)
        idx = idx[keep]; Q = Q[keep]; h = h[keep]
    m["n_pts"] = int(len(idx))
    if len(idx) < 15:
        return m
    sg = pts.seg[idx] if pts.seg is not None else None
    txy = None
    if sg is not None and (sg == 16).sum() >= 5:
        tq = Q[sg == 16]; low = tq[tq[:, 2] - gz < np.percentile(tq[:, 2] - gz, 50) + 0.5]; txy = np.median(low[:, :2], 0); m["trunk_src"] = "lidar_seg16"
    elif trunk is not None:
        txy = np.array(trunk["center"][:2], float); m["trunk_src"] = "existing_part"
    else:
        txy = c[:2].copy(); m["trunk_src"] = "box_centre"
    m["trunk_xy"] = txy.tolist()
    rr = np.hypot(Q[:, 0] - txy[0], Q[:, 1] - txy[1])
    Ht = top - gz; nb = max(4, int(math.ceil(Ht / 0.5))); prof = []
    for i in range(nb):
        mm = (h >= i * 0.5) & (h < (i + 1) * 0.5)
        prof.append((round(i * 0.5 + 0.25, 2), int(mm.sum()), float(np.percentile(rr[mm], 90)) if mm.sum() >= 4 else None))
    m["profile"] = prof
    half = max(0.5, 0.5 * min(s[0], s[1]))
    zb = None
    for z, n, r in prof:
        if z < 0.5 or r is None:
            continue
        if r >= max(0.6, 0.35 * half) and n >= 5:
            zb = z - 0.25; break
    m["zb_lidar"] = zb
    # trunk diameter: points below the crown base within 0.6 m of the trunk axis (2 x p75 radius), Waymo trunk label preferred
    if zb is not None and zb > 0.8:
        mm = (h < zb) & (h > 0.3) & (rr < 0.6)
        if sg is not None and ((sg == 16) & mm).sum() >= 5:
            mm = mm & (sg == 16)
        if mm.sum() >= 5:
            m["trunk_d_lidar"] = float(np.clip(2 * np.percentile(rr[mm], 75), 0.12, 1.0))
    # crown shape features (above the crown base)
    zc = zb if zb is not None else 0.0; cz = [(z, r) for z, n, r in prof if z >= zc and r is not None and n >= 4]
    if len(cz) >= 4:
        zs = np.array([z for z, _ in cz]); rs = np.array([r for _, r in cz]); ch = max(Ht - zc, 0.5)
        f = (zs - zc) / ch; imax = int(np.argmax(rs))
        up = rs[f >= 0.72]; m["shape"] = dict(fmax=round(float(f[imax]), 2), r_max=round(float(rs.max()), 2),
                                                r_top_ratio=round(float(up.mean() / rs.max()), 2) if len(up) else None,
                                                crown_frac=round(ch / max(Ht, 0.5), 2))
        m["conical"] = bool(m["shape"]["r_top_ratio"] is not None and m["shape"]["r_top_ratio"] < 0.55 and m["shape"]["fmax"] < 0.5)
    if sg is not None:
        vh = h[(sg == 15) & (rr <= max(0.8, 0.45 * min(s[0], s[1])))]   # Waymo vegetation-labelled points over the inner footprint
        m["n_veg"] = int(len(vh))
        if len(vh) >= 40:
            m["veg_z5"] = float(np.percentile(vh, 5)); m["veg_z99"] = float(np.percentile(vh, 99))
        tm = (sg == 16) & (rr < 1.2) & (h < m.get("veg_z5", 0.6 * Ht))   # trunk-labelled points below the foliage: stem width
        if tm.sum() >= 8:
            m["trunk_d_seg"] = float(np.clip(2 * np.percentile(rr[tm], 75), 0.12, 1.6))
        cm = h >= (zb if zb is not None else 0.6 * Ht)
        nv = int(((sg == 15) & cm).sum()); nt = int(((sg == 16) & cm).sum()); m["crown_veg"] = nv; m["crown_trunk"] = nt
        m["crown_trunk_share"] = round(nt / max(nv + nt, 1), 3) if nv + nt >= 20 else None
    return m


def pole_measure(pts, box):
    c = np.array(box["center"], float); s = np.array(box["size"], float); top = c[2] + s[2] / 2
    idx = np.asarray(pts.t.query_ball_point(c[:2], 2.0), int)
    if not len(idx):
        return dict(n_top=0)
    Q = pts.P[idx]; mm = (Q[:, 2] > top - 1.5) & (Q[:, 2] < top + 0.5); Q = Q[mm]
    if len(Q) < 8:
        return dict(n_top=int(len(Q)))
    r = np.hypot(Q[:, 0] - c[0], Q[:, 1] - c[1])
    X = Q[:, :2] - c[:2]; ev, evec = np.linalg.eigh(np.cov(X.T)); ax = evec[:, -1]; proj = X @ ax
    return dict(n_top=int(len(Q)), r95=float(np.percentile(r, 95)), span=float(np.percentile(proj, 97) - np.percentile(proj, 3)),
                axis_yaw=float(math.atan2(ax[1], ax[0])))


def views(cams, sd_dir, key, it, fam):
    C = IT.corners(it["box"]); Wd, Hd = cams["width"], cams["height"]; cand = []
    for fr in cams["frames"][::2]:
        f = int(fr["frame"]); M = np.linalg.inv(np.array(fr["c2w"], float)); K = np.array(fr["K"], float)
        Xc = C @ M[:3, :3].T + M[:3, 3]
        if (Xc[:, 2] < 1.0).any():
            continue
        uv = Xc @ K.T; uv = uv[:, :2] / uv[:, 2:3]
        x0, y0 = uv.min(0); x1, y1 = uv.max(0)
        if y1 - y0 < MIN_PX[fam] or x1 - x0 < 6:
            continue
        ix0, iy0, ix1, iy1 = max(0, x0), max(0, y0), min(Wd, x1), min(Hd, y1)
        if ix1 <= ix0 or iy1 <= iy0 or (ix1 - ix0) * (iy1 - iy0) < INSIDE[fam] * (x1 - x0) * (y1 - y0):
            continue
        p = f"{sd_dir}/{f:05d}.png"
        if not os.path.exists(p):
            continue
        d = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        sx = d.shape[1] / Wd; sy = d.shape[0] / Hd
        sub = d[int(iy0 * sy):int(math.ceil(iy1 * sy)), int(ix0 * sx):int(math.ceil(ix1 * sx))].astype(np.float32) * 0.001
        v = sub[sub > 0]
        if len(v) < 3:
            continue
        near = float(Xc[:, 2].min()); vis = float((v >= near - 0.5).mean())
        if vis < VIS_MIN[fam]:
            continue
        cand.append(dict(frame=f, bbox=[float(x0), float(y0), float(x1), float(y1)], area=float((x1 - x0) * (y1 - y0)), vis=round(vis, 3),
                         dist=round(float(np.linalg.norm(np.array(fr["c2w"], float)[:3, 3] - np.array(it["box"]["center"], float))), 2),
                         cam=np.array(fr["c2w"], float)[:3, 3].tolist()))
    cand.sort(key=lambda d: -d["area"] * d["vis"]); pick = []
    for d in cand:
        if all(abs(d["frame"] - q["frame"]) >= GAP for q in pick):
            pick.append(d)
        if len(pick) >= NV:
            break
    return pick, len(cand)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True)
    ap.add_argument("--tag", required=True); a = ap.parse_args(); t0 = time.time()
    sc = json.load(open(a.scene)); M = f"{ST}/{a.key}/materials"; cams = json.load(open(f"{M}/cameras.json"))
    its = IT.items_of(sc, a.key); pts = Pts(a.key); out = f"{W}/crops/{a.key}/{a.tag}"; os.makedirs(out, exist_ok=True)
    objs = sc["objects"]; idx = {}
    for it in its:
        o = objs[it["idx"]]; fam = it["fam"]
        if fam == "tree":
            it["measure"] = tree_measure(pts, o, it["box"])
        elif fam == "furniture" and it["kindf"] == "pole":
            it["measure"] = pole_measure(pts, it["box"])
        else:
            c = np.array(it["box"]["center"], float); it["measure"] = dict(ground=pts.ground_z(c[:2]))
        vit = it
        if fam == "furniture" and it["kindf"] == "pole":           # crossarm question: look at the top 3 m of the pole, 1.5 m around it
            b = it["box"]; top = b["center"][2] + b["size"][2] / 2
            vit = dict(it, box=dict(center=[b["center"][0], b["center"][1], top - 1.5], size=[3.0, 3.0, 3.0], R=np.eye(3).tolist()))
        pick, ncand = views(cams, f"{M}/sensor_depth", a.key, vit, fam)
        vs = []
        for d in pick:
            im = cv2.imread(f"{M}/frames_all/{d['frame']:05d}.jpg")
            if im is None:
                continue
            s = im.shape[1] / cams["width"]; x0, y0, x1, y1 = [v * s for v in d["bbox"]]
            mg = MARGIN[fam]; mx, my = (x1 - x0) * mg, (y1 - y0) * mg
            if fam in ("sign", "light"):
                mx = max(mx, 24 * s); my = max(my, 24 * s)
            cx_, hw_ = (x0 + x1) / 2, (x1 - x0) / 2 + mx; hh_ = (y1 - y0) / 2 + my
            hw_ = max(hw_, 0.35 * hh_)                                # no needle crops: width >= 0.7 x height
            X0, Y0 = int(max(0, cx_ - hw_)), int(max(0, y0 - my)); X1, Y1 = int(min(im.shape[1], cx_ + hw_)), int(min(im.shape[0], y1 + my))
            cr = im[Y0:Y1, X0:X1].copy(); f_ = 1.0
            if min(cr.shape[:2]) < 160:
                f_ = 160 / min(cr.shape[:2]); cr = cv2.resize(cr, None, fx=f_, fy=f_, interpolation=cv2.INTER_CUBIC)
            # red box = the projected focus box (the VLM is asked about the object inside it)
            bx = [int(round((x0 - X0) * f_)), int(round((y0 - Y0) * f_)), int(round((x1 - X0) * f_)), int(round((y1 - Y0) * f_))]
            cv2.rectangle(cr, (max(bx[0], 1), max(bx[1], 1)), (min(bx[2], cr.shape[1] - 2), min(bx[3], cr.shape[0] - 2)), (0, 0, 255), 2)
            safe = it["item"].replace("#", "_").replace("/", "_").replace(":", "_")
            fn = f"{out}/{safe}_{d['frame']}.jpg"; cv2.imwrite(fn, cr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            vs.append(dict(d, file=fn, crop=[X0, Y0, X1, Y1]))
        it["views"] = vs; it["n_cand_views"] = ncand
        idx[it["item"]] = {k: v for k, v in it.items()}
    json.dump(dict(key=a.key, tag=a.tag, scene=a.scene, rule=__doc__, items=idx), open(f"{out}/index.json", "w"), indent=1, default=float)
    from collections import Counter
    print(a.key, a.tag, "items", len(idx), dict(Counter(v["fam"] for v in idx.values())), "with views", sum(1 for v in idx.values() if v["views"]),
          round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()

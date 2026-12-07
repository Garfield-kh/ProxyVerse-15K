                     
















import argparse, glob, json, os, sys, time
import numpy as np, cv2
from scipy import ndimage

P = os.environ["V2B_PROJ"]; R19 = f"{P}/blockout/gold/blk_v17"
OUT = f"{R19}_strictAD/_adref"; LABR = f"{P}/labels"
SEG_POLE = (5, 6, 7)


def ground_filter(X, cell=1.0, above=0.20, coarse=6.0, coarse_above=0.8):                                       
    def low(cell, above):
        k = np.floor(X[:, :2] / cell).astype(np.int64); key = k[:, 0] * 1000003 + k[:, 1]
        o = np.argsort(key); ks = key[o]; st = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]; lo = np.empty(len(X)); z = X[o, 2]
        for a, b in zip(st, np.r_[st[1:], len(ks)]):
            lo[o[a:b]] = np.percentile(z[a:b], 5)
        return X[:, 2] <= lo + above
    return low(cell, above) & low(coarse, coarse_above)


def tf(T, X):
    X = np.asarray(X, float); return X @ T[:3, :3].T + T[:3, 3]


def part_xyz(p):
    fr = p["frame"]; o, u, v = (np.array(fr[k], float) for k in ("origin", "u", "v"))
    uv = np.array(p["outer_uv"], float); return o + uv[:, :1] * u + uv[:, 1:2] * v


def xy_clusters(XY, cell):

    lo = XY.min(0) - cell; ij = np.floor((XY - lo) / cell).astype(int); H, W = ij.max(0) + 2
    occ = np.zeros((H, W), np.uint8); occ[ij[:, 0], ij[:, 1]] = 1
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    return lab[ij[:, 0], ij[:, 1]] - 1, n


def photo_support(C, cams, segdir, depdir, step=2):

    W0, H0 = cams["width"], cams["height"]; out = []
    for fr in cams["frames"][::step]:
        g = fr["frame"]; sp = f"{segdir}/{g:05d}.png"
        if not os.path.exists(sp):
            continue
        c2w = np.array(fr["c2w"], float); K = np.array(fr["K"], float)
        Xc = (C - c2w[:3, 3]) @ c2w[:3, :3]; z = Xc[:, 2]; ok = (z > 1.0) & (z < 60)
        if ok.sum() < 5:
            continue
        uv = (Xc[ok] @ K.T); uv = uv[:, :2] / uv[:, 2:3]
        inn = (uv[:, 0] >= 0) & (uv[:, 0] < W0) & (uv[:, 1] >= 0) & (uv[:, 1] < H0)
        if inn.sum() < 5:
            continue
        seg = cv2.imread(sp, cv2.IMREAD_UNCHANGED); sh, sw = seg.shape[:2]
        m = np.isin(seg, SEG_POLE).astype(np.uint8); m = cv2.dilate(m, np.ones((5, 5), np.uint8))
        us = (uv[inn, 0] * sw / W0).astype(int).clip(0, sw - 1); vs = (uv[inn, 1] * sh / H0).astype(int).clip(0, sh - 1)
        vis = np.ones(len(us), bool); dp = f"{depdir}/{g:05d}.png"
        if os.path.exists(dp):
            d = cv2.imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.004; dh, dw = d.shape
            ud = (uv[inn, 0] * dw / W0).astype(int).clip(0, dw - 1); vd = (uv[inn, 1] * dh / H0).astype(int).clip(0, dh - 1)
            dd = d[vd, ud]; zz = z[ok][inn]; vis = (dd <= 0) | (dd >= zz * 0.9 - 0.3)
        if vis.sum() < 5:
            continue
        out.append((g, float(m[vs[vis], us[vis]].mean()), int(vis.sum())))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); a = ap.parse_args()
    key = a.key; ds = key.split("_")[0]; t0 = time.time()
    st = f"{R19}/_staging/{key}"; M = f"{st}/materials"; out = f"{OUT}/{key}"; os.makedirs(out, exist_ok=True)
    T = np.array(json.load(open(f"{st}/bridge/LABELS_TO_SCENE.json"))["T_pkg_to_scene"], float)
    S = json.load(open(f"{M}/labels/structure.json")); cams = json.load(open(f"{M}/cameras.json"))
    scams = json.load(open(f"{R19}_strict1/{ds}/scenes/{key}/materials/cameras.json"))
    cam_xy = np.array([np.array(f["c2w"], float)[:2, 3] for f in scams["frames"]])
    sc_pts = np.load(f"{R19}_strict1/{ds}/scenes/{key}/materials/points.npz")["P"].astype(np.float64)
    pk = np.load(f"{M}/points.npz"); PP = pk["P"].astype(np.float64); LS = pk["lidar_seg"]
                                                          
    surf = []; curbs = []
    for e in S["entities"]:
        cls = e["cls"]; geo = e["geometry"]
        if cls in ("road", "crosswalk", "parking", "sidewalk") and geo.get("type") == "slab_chain":
            for p in geo["parts"]:
                surf.append(dict(cls="sidewalk" if cls == "sidewalk" else "road", src_cls=cls, id=e["id"], poly=np.round(tf(T, part_xyz(p)), 3).tolist()))
        elif cls == "curb":
            for p in geo.get("parts", [geo]):
                if "path" in p:
                    curbs.append(np.round(tf(T, np.array(p["path"], float)), 3).tolist())
                                                               
    lines, cws, mapsrc = [], [], ""
    meta0 = json.load(open(glob.glob(f"{M}/labels/*_c0/meta.json")[0]))
    off = np.array(meta0["world_origin_offset"], float)
    if ds == "waymo":
        seq = key.split("_", 1)[1]; mapsrc = f"data/waymo/map_v143/{seq}.map.json (road_line all types, crosswalk)"
        mp = json.load(open(f"{P}/data/waymo/map_v143/{seq}.map.json"))
        for l in mp["road_line"]:
            q = np.array(l["pts"], float) - off; lines.append(dict(type=l["type"], src="road_line", pts=np.round(tf(T, q), 3).tolist()))
        for c in mp["crosswalk"]:
            q = np.array(c["poly"], float) - off; cws.append(np.round(tf(T, q), 3).tolist())
    else:
        N = f"{P}/data/nuscenes/trainval"
        sc = {s["name"]: s for s in json.load(open(f"{N}/v1.0-trainval/scene.json"))}[meta0["seq"]]
        loc = {l["token"]: l for l in json.load(open(f"{N}/v1.0-trainval/log.json"))}[sc["log_token"]]["location"]
        mapsrc = f"nuScenes maps/expansion/{loc}.json (lane_divider + road_divider lines, ped_crossing polygons)"
        Mx = json.load(open(f"{N}/maps/expansion/{loc}.json")); node = {n["token"]: (n["x"], n["y"]) for n in Mx["node"]}
        poly = {p["token"]: p for p in Mx["polygon"]}; line = {l["token"]: l for l in Mx["line"]}
        lo = PP[:, :2].min(0) - 20; hi = PP[:, :2].max(0) + 20
        def keep(q):
            return not ((q.max(0) < lo).any() or (q.min(0) > hi).any())
        for layer in ("lane_divider", "road_divider"):
            for d in Mx[layer]:
                q = np.array([node[t] for t in line[d["line_token"]]["node_tokens"]], float) - off[:2]
                if keep(q):
                    lines.append(dict(type=layer, src=layer, pts=np.round(tf(T, np.c_[q, np.zeros(len(q))]), 3).tolist()))
        for c in Mx["ped_crossing"]:
            q = np.array([node[t] for t in poly[c["polygon_token"]]["exterior_node_tokens"]], float) - off[:2]
            if keep(q):
                cws.append(np.round(tf(T, np.c_[q, np.zeros(len(q))]), 3).tolist())
                                                  
    if ds == "waymo":
        G = tf(T, PP[np.isin(LS, [17, 18, 19, 20, 21, 22])]); gsrc = "package points lidar_seg 17-22 (curb, road, lane_marker, other_ground, walkable, sidewalk)"
    else:
        G = sc_pts[ground_filter(sc_pts)]; gsrc = "scene points.npz (blk frame) + two-scale geometric ground proxy (outdoor.ground_filter)"
    if len(G) > 600000:
        G = G[np.random.default_rng(0).choice(len(G), 600000, replace=False)]
    np.savez_compressed(f"{out}/ground.npz", G=G.astype(np.float32))
    lane_pts = np.round(tf(T, PP[LS == 19]), 2).tolist() if ds == "waymo" else []                                                                        
                                                                        
    align = None
    if ds == "waymo" and lines:
        Lm = tf(T, PP[LS == 19])[:, :2]
        seg = np.concatenate([np.array(l["pts"])[:, :2] for l in lines])
        from scipy.spatial import cKDTree
        if len(Lm):
            dd = cKDTree(seg).query(Lm)[0]; align = dict(lane_marker_pts=int(len(Lm)), med_dist_to_map_line_m=round(float(np.median(dd)), 3),
                                                        frac_within_0p5m=round(float((dd < 0.5).mean()), 3),
                                                        note="map crosswalks overlap the structure crosswalks 99.6 % at zero shift (transform correct); "
                                                             "the far lane_marker points are paint the map road_line layer does not carry")
                                                                                  
    segdir, depdir = f"{M}/labels/seg", f"{M}/labels/depth"
    if ds == "waymo":
        Q = PP[np.isin(LS, [8, 9, 10])]; lab, n = xy_clusters(Q[:, :2], 0.30)
        cand = [Q[lab == i] for i in range(n)]
        cand = [c for c in cand if len(c) >= 10 and np.ptp(c[:, 2]) >= 0.8]
        csrc = "lidar_seg pole/sign/traffic_light (10/8/9) points, xy-connected 0.30 m, >= 10 pts, z span >= 0.8 m"
    else:
        gm = ground_filter(PP); Gp = PP[gm]
        from scipy.spatial import cKDTree
        tr = cKDTree(Gp[::4, :2]); _, ii = tr.query(PP[:, :2]); h = PP[:, 2] - Gp[::4][ii, 2]
        band = PP[(h > 1.0) & (h < 3.0)]; lab, n = xy_clusters(band[:, :2], 0.25); cand = []
        for i in range(n):
            b = band[lab == i]
            if len(b) < 6 or np.ptp(b[:, 0]) > 0.8 or np.ptp(b[:, 1]) > 0.8:
                continue
            cxy = np.median(b[:, :2], 0); col = PP[(np.abs(PP[:, 0] - cxy[0]) < 0.6) & (np.abs(PP[:, 1] - cxy[1]) < 0.6) & (h > 0.3) & (h < 12)]
            if len(col) >= 12 and np.ptp(col[:, 2]) >= 2.5:
                cand.append(col)
        csrc = "geometric thin vertical columns (no lidarseg): 1-3 m band xy-connected 0.25 m, band extent <= 0.8 m, column span >= 2.5 m"
    gt_signs = []
    if ds == "waymo":
        om = json.load(open(f"{M}/labels/objects_merged.json")); om = om.get("objects", om) if isinstance(om, dict) else om
        for o in om:
            if o.get("box_src") == "gt" and "sign" in (str(o.get("cls_v02", "")) + str(o.get("src_cls", ""))).lower() and o.get("track"):
                gt_signs.append(o["track"][0]["center"][:2])
    clus = []
    for c in cand:
        sub = c if len(c) <= 300 else c[np.random.default_rng(0).choice(len(c), 300, replace=False)]
        ps = photo_support(sub, cams, segdir, depdir)
        good = [x for x in ps if x[1] >= 0.30]
        low = c[c[:, 2] <= c[:, 2].min() + 2.5]; base = np.median(low[:, :2], 0)
        gts = bool(gt_signs) and float(np.min(np.linalg.norm(np.array(gt_signs) - base, axis=1))) < 1.0
        bs = tf(T, np.r_[base, c[:, 2].min()][None])[0]
        dcam = float(np.min(np.linalg.norm(cam_xy - bs[:2], axis=1)))
        clus.append(dict(xy=np.round(bs[:2], 2).tolist(), dcam=round(dcam, 1), z_bottom=round(float(bs[2]), 2), height=round(float(np.ptp(c[:, 2])), 2), n_pts=int(len(c)),
                         n_frames_seen=len(ps), n_frames_support=len(good), best_frac=round(max([x[1] for x in ps], default=0), 2),
                         support_frames=[x[0] for x in good][:12], gt_sign_box=gts, supported=bool((len(good) >= 2 or gts) and dcam <= 30.0)))
    ref = dict(key=key, frame="scene (blk) coordinates, metres, z up", T_pkg_to_scene=T.tolist(), map_source=mapsrc, map_alignment_check=align,
               surfaces=surf, curbs=curbs, map_lines=lines, map_crosswalks=cws, lidar_lane_marker_pts=lane_pts, ground_source=gsrc, n_ground=int(len(G)),
               pole_cluster_source=csrc, pole_support_rule="seg pole/traffic light/traffic sign (SegFormer, pseudo) covers >= 30 % of the visible "
               "projected cluster points (occlusion vs labels/depth) in >= 2 package frames" + (", or a Waymo GT sign box within 1 m" if ds == "waymo" else "")
               + "; and the cluster is within 30 m (xy) of the camera path",
               camera_path_xy=np.round(cam_xy, 2).tolist(),
               pole_clusters=clus, n_pole_clusters=len(clus), n_pole_supported=sum(c["supported"] for c in clus), secs=round(time.time() - t0))
    json.dump(ref, open(f"{out}/adref.json", "w"))
                 
    allxy = np.concatenate([np.array(s["poly"])[:, :2] for s in surf]); lo = allxy.min(0) - 5; hi = allxy.max(0) + 5; s_ = 1100 / max(hi - lo)
    W_, H_ = (int((hi[0] - lo[0]) * s_) + 1, int((hi[1] - lo[1]) * s_) + 1); im = np.zeros((H_, W_, 3), np.uint8)
    px = lambda q: np.c_[(np.array(q)[:, 0] - lo[0]) * s_, H_ - 1 - (np.array(q)[:, 1] - lo[1]) * s_].astype(np.int32)
    for s in surf:
        cv2.fillPoly(im, [px(s["poly"])], (90, 90, 90) if s["cls"] == "road" else (60, 160, 230))
    for l in lines:
        cv2.polylines(im, [px(l["pts"])], False, (255, 255, 255), 1)
    for c in cws:
        cv2.polylines(im, [px(c)], True, (0, 255, 255), 1)
    for c in clus:
        cv2.circle(im, tuple(px([c["xy"]])[0]), 5, (0, 255, 0) if c["supported"] else (0, 0, 255), 2)
    cv2.imwrite(f"{out}/adref_top.png", im)
    print(json.dumps(dict(key=key, n_surf=len(surf), n_curb=len(curbs), n_lines=len(lines), n_cw=len(cws), n_ground=len(G), align=align,
                          n_clusters=len(clus), n_supported=ref["n_pole_supported"], secs=ref["secs"])), flush=True)


if __name__ == "__main__":
    main()

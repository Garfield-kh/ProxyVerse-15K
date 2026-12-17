#!/usr/bin/env python
"""blk_b: data package for teacher (CPU).  python prep_data.py KEY START_SCENE OUTDIR
OUTDIR/data/: bld_pts.npy (building/structure LiDAR, 0.15 m voxels, float32 xyz), ground_pts.npy (0.5 m), zone.npz (road / sidewalk / corridor /
  forb_inf masks at 0.25 m: cell (i,j) <-> xy = lo + (i+0.5, j+0.5)*res), forbid.json (polygons + camera path + corridor half width),
  others.json (non-building static objects: id, category, centre, size, yaw / poly; obstacles), cams.json (all frames: c2w, K, W, H)
OUTDIR/views/: lidar_bev.png (height-coloured building LiDAR + forbidden zone + building outlines/ids), lidar_side_L.png / lidar_side_R.png
  (elevations along the drive: x = arc length along the camera path, y = height, colour = distance from the path), forbid_diag.png"""
import sys, json, math, os
import numpy as np, cv2
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3'))
os.environ.setdefault("E_SWBEHIND", "1")
import e_zone_e2 as EZ
from scipy.spatial import cKDTree
GS = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20')
K, SC, OUT = sys.argv[1:4]
os.makedirs(f"{OUT}/data", exist_ok=True); os.makedirs(f"{OUT}/views", exist_ok=True)
S = json.load(open(SC))
st = f"{GS}/v2far/_staging/{K}"; ar = f"{GS}/v2far/_adref/{K}"


def vox(X, r):
    k = np.floor(X / r).astype(np.int64); _, i = np.unique(k, axis=0, return_index=True); return X[np.sort(i)]


z2 = np.load(f"{st}/materials/points_static_sem.npz", allow_pickle=True)
Bp = [z2["xyz"][np.isin(z2["sem"], (2, 3))].astype(np.float64)]
z = np.load(f"{st}/materials/points.npz")
if "lidar_seg" in z.files and (z["lidar_seg"] == 14).sum() > 1000:
    Bp.append(z["P"].astype(np.float64)[z["lidar_seg"] == 14])
Bp = vox(np.concatenate(Bp), 0.15).astype(np.float32)
Gp = vox(np.load(f"{ar}/ground.npz")["G"].astype(np.float64), 0.5).astype(np.float32)
np.save(f"{OUT}/data/bld_pts.npy", Bp); np.save(f"{OUT}/data/ground_pts.npy", Gp)

bp = []
for o in S["objects"]:
    if o.get("category") == "building":
        bp += [EZ.part_rect(p)[0] for p in EZ.parts_of(o)]
Z = EZ.Zone(K, bld_polys=bp)
np.savez_compressed(f"{OUT}/data/zone.npz", road=Z.road, sidewalk=Z.sw, corridor=Z.corr, forb_inf=Z.forb_inf, lo=Z.lo, res=np.float64(Z.res))
A = json.load(open(f"{ar}/adref.json"))
fj = dict(note="forbidden for building volumes: carriageway (road + crosswalks) and the camera corridor; sidewalk: only observed facades may touch it, never inferred volume",
          road=[r.tolist() for r in Z.roads], sidewalk=[r.tolist() for r in Z.side], camera_path_xy=Z.cp.tolist(), corridor_half_width=Z.road_hw,
          corridor_forward_extension_m=Z.ext, zone_res=Z.res, zone_lo=Z.lo.tolist())
json.dump(fj, open(f"{OUT}/data/forbid.json", "w"))
oth = []
for o in S["objects"]:
    if o.get("category") in ("building", "wall") or o.get("kind") in ("dynamic", "human"):
        continue
    if o.get("category") in ("road", "sidewalk", "crosswalk", "terrain", "marking", "curb", "ground", "parking", "lane"):
        continue
    r = dict(id=str(o.get("id")), category=o.get("category"))
    bx = (o.get("boxes") or [None])[0]
    if bx and "center" in bx:
        r.update(center=[round(v, 2) for v in bx["center"]], size=[round(abs(v), 2) for v in bx["size"]],
                 yaw=round(math.atan2(bx["R"][1][0], bx["R"][0][0]), 3))
    elif "poly" in o:
        r.update(poly=np.round(np.asarray(o["poly"], float), 2).tolist(), height=o.get("height"))
    else:
        continue
    oth.append(r)
json.dump(oth, open(f"{OUT}/data/others.json", "w"))
json.dump(dict(width=S["width"], height=S["height"], frames=[dict(frame=f.get("frame", i), c2w=f["c2w"], K=f.get("K")) for i, f in enumerate(S["frames"])]),
          open(f"{OUT}/data/cams.json", "w"))

# ---------------- BEV
blds = [o for o in S["objects"] if o.get("category") in ("building", "wall")]
allxy = [Bp[:, :2]] + [EZ.part_rect(p)[0] for o in blds for p in EZ.parts_of(o)]
cp = Z.cp if len(Z.cp) else np.zeros((1, 2))
lo = np.maximum(np.concatenate(allxy).min(0), cp.min(0) - 80) - 5; hi = np.minimum(np.concatenate(allxy).max(0), cp.max(0) + 80) + 5
ppm = min(6.0, 3600.0 / max(hi - lo))
Wd, Hd = int((hi[0] - lo[0]) * ppm), int((hi[1] - lo[1]) * ppm)
px = lambda xy: np.c_[(np.asarray(xy)[:, 0] - lo[0]) * ppm, (hi[1] - np.asarray(xy)[:, 1]) * ppm].astype(np.int32)
im = np.full((Hd, Wd, 3), 255, np.uint8)
for r in Z.side:
    cv2.fillPoly(im, [px(r)], (205, 235, 205))
for r in Z.roads:
    cv2.fillPoly(im, [px(r)], (200, 200, 200))
# corridor
if len(Z.cp) >= 2:
    cv2.polylines(im, [px(Z.cp)], False, (255, 210, 160), max(1, int(2 * Z.road_hw * ppm)))
    cv2.polylines(im, [px(Z.cp)], False, (200, 80, 0), 2)
gz = cKDTree(Gp[:, :2]); _, gi = gz.query(Bp[:, :2]); hgt = Bp[:, 2] - Gp[gi, 2]
q = px(Bp); ok = (q[:, 0] >= 0) & (q[:, 0] < Wd) & (q[:, 1] >= 0) & (q[:, 1] < Hd)
cm = cv2.applyColorMap(np.clip(hgt / 30 * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]
o_ = np.argsort(hgt)
ix = o_[ok[o_]]; im[q[ix, 1], q[ix, 0]] = cm[ix]
for o in blds:
    col = (0, 0, 0) if o.get("category") == "building" else (0, 120, 0)
    for p in EZ.parts_of(o):
        if p.get("sub") == "window_panel":
            continue
        cv2.polylines(im, [px(EZ.part_rect(p)[0])], True, (180, 0, 180) if p.get("provenance") == "inferred" else col, 1, cv2.LINE_AA)
    rr = np.concatenate([EZ.part_rect(p)[0] for p in EZ.parts_of(o)]); c = px(rr.mean(0)[None])[0]
    cv2.putText(im, str(o["id"])[:28], (int(c[0]), int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
for xm in range(int(math.floor(lo[0] / 20) * 20), int(hi[0]), 20):
    cv2.line(im, tuple(px([[xm, lo[1]]])[0]), tuple(px([[xm, hi[1]]])[0]), (230, 230, 230), 1)
    cv2.putText(im, str(xm), tuple(px([[xm, hi[1]]])[0] + [2, 12]), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)
for ym in range(int(math.floor(lo[1] / 20) * 20), int(hi[1]), 20):
    cv2.line(im, tuple(px([[lo[0], ym]])[0]), tuple(px([[hi[0], ym]])[0]), (230, 230, 230), 1)
    cv2.putText(im, str(ym), tuple(px([[lo[0], ym]])[0] + [2, -2]), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)
im = np.vstack([np.full((44, Wd, 3), 255, np.uint8), im])
cv2.putText(im, f"{K} BEV  x right, y up, grid 20 m (numbers = world m), {ppm:.1f} px/m. LiDAR colour = height above ground (blue 0 .. red 30 m).", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
cv2.putText(im, "grey = carriageway, green = sidewalk, light orange band = camera corridor (dark line = camera path), black outline = building, green outline = wall, magenta = inferred part", (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
cv2.imwrite(f"{OUT}/views/lidar_bev.png", im)
json.dump(dict(lo=lo.tolist(), hi=hi.tolist(), ppm=ppm, header_px=44, note="pixel (u,v) = ((x-lo0)*ppm, header_px + (hi1-y)*ppm)"), open(f"{OUT}/views/lidar_bev.json", "w"))

# ---------------- side elevations along the drive
if len(Z.cp) >= 2:
    cpd = np.r_[Z.cp]
    d0 = cpd[0] - cpd[min(5, len(cpd) - 1)]; d1 = cpd[-1] - cpd[max(0, len(cpd) - 6)]
    d0 = d0 / max(1e-6, np.linalg.norm(d0)); d1 = d1 / max(1e-6, np.linalg.norm(d1))
    cpd = np.r_[[cpd[0] + 60 * d0], cpd, [cpd[-1] + 60 * d1]]; seg = np.diff(cpd, axis=0); sl = np.linalg.norm(seg, axis=1); keep = sl > 1e-3
    a0 = cpd[:-1][keep]; sg = seg[keep]; L = sl[keep]; s0 = np.r_[0, np.cumsum(L)[:-1]]
    # nearest segment per point (chunked)
    X = Bp[:, :2].astype(np.float64); best = np.full(len(X), np.inf); S_ = np.zeros(len(X)); D_ = np.zeros(len(X))
    for k in range(len(a0)):
        t = np.clip(((X - a0[k]) @ sg[k]) / (L[k] ** 2), 0, 1); Q = a0[k] + t[:, None] * sg[k]; d = np.linalg.norm(X - Q, axis=1)
        m = d < best; best[m] = d[m]; S_[m] = s0[k] + t[m] * L[k]
        cr = sg[k][0] * (X[:, 1] - a0[k][1]) - sg[k][1] * (X[:, 0] - a0[k][0]); D_[m] = np.sign(cr[m]) * d[m]
    smax = float(np.sum(L)); sm = 6.0
    for side, sgn in (("L", 1), ("R", -1)):
        m = (sgn * D_ > 0) & (np.abs(D_) < 45)
        zmax = 40.0; w = int((smax + 20) * sm); h = int((zmax + 4) * sm * 2)
        img = np.full((h, w, 3), 255, np.uint8)
        zz = hgt[m]; ss = S_[m]; dd = np.abs(D_[m])
        u = ((ss + 10) * sm).astype(int); v = (h - 1 - (zz + 2) * sm * 2).astype(int); ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if len(dd):
            cmap = cv2.applyColorMap(np.clip(dd / 45 * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
            o_ = np.argsort(-dd)
            ix = o_[ok[o_]]; img[v[ix], u[ix]] = cmap[ix]
        for sx in range(0, int(smax) + 1, 10):
            cv2.line(img, (int((sx + 10) * sm), h - 1), (int((sx + 10) * sm), h - 8), (0, 0, 0), 1)
            cv2.putText(img, str(sx), (int((sx + 10) * sm) + 2, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
        for zv in range(0, int(zmax) + 1, 5):
            yv = int(h - 1 - (zv + 2) * sm * 2); cv2.line(img, (0, yv), (w, yv), (225, 225, 225), 1); cv2.putText(img, f"{zv}m", (2, yv - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)
        cv2.putText(img, f"{K} side elevation {'LEFT' if sgn > 0 else 'RIGHT'} of the drive: x = arc length along the camera path (m; 0..60 = 60 m before frame 0),"
                    " y = height above ground, colour = distance from the path (blue near .. red 45 m)", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(f"{OUT}/views/lidar_side_{side}.png", img)
print("prep_data ok", K, len(Bp), len(Gp))

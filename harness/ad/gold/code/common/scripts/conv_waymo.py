

import argparse, io, json, os, subprocess
import numpy as np
import pandas as pd
from PIL import Image

FF = os.environ.get("FFMPEG") or __import__("shutil").which("ffmpeg") or __import__("sys").exit("ffmpeg not found: set FFMPEG to the ffmpeg binary (see README) or put ffmpeg on PATH")
RAW = (__import__('os').environ['V2B_PROJ'] + "/data/waymo")
CAMS = dict(FRONT=1, FRONT_LEFT=2, FRONT_RIGHT=3, SIDE_LEFT=4, SIDE_RIGHT=5)
TYPES = {1: ("vehicle", "dynamic"), 2: ("pedestrian", "human"), 3: ("sign", "static"), 4: ("cyclist", "dynamic")}

CV2WAYMO = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)

def rd(comp, seg, **kw):
    return pd.read_parquet(f"{RAW}/{comp}/{seg}.parquet", **kw)

def m44(v):
    return np.asarray(v, float).reshape(4, 4)

def rotz(h):
    c, s = np.cos(h), np.sin(h)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def box_corners(c, s, R):
    o = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * s
    return c + o @ R.T

def in_view(P, w2c, K, W, H, dmax):

    pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    ok = z > 0.5
    if not ok.any() or np.linalg.norm(pc.mean(0)) > dmax:
        return False
    u = K[0, 0] * pc[ok, 0] / z[ok] + K[0, 2]
    v = K[1, 1] * pc[ok, 1] / z[ok] + K[1, 2]
    return bool(((u >= 0) & (u < W) & (v >= 0) & (v < H)).any())

def ground_tiles(frames, ego_pts, obj_pts, K, W, H, cell, dmax, radius):

    allp = np.concatenate([ego_pts, obj_pts]) if len(obj_pts) else ego_pts

    foot = []
    us, vs = np.meshgrid(np.linspace(0, W, 40), np.linspace(K[1, 2] + 5, H, 30))
    rays = np.stack([(us.ravel() - K[0, 2]) / K[0, 0], (vs.ravel() - K[1, 2]) / K[1, 1], np.ones(us.size)])
    for i in range(0, len(frames), 5):
        c2w = np.array(frames[i]["c2w"]); gz = frames[i]["_ground_z"]
        d = c2w[:3, :3] @ rays; o = c2w[:3, 3]
        t = (gz - o[2]) / np.where(np.abs(d[2]) < 1e-6, -1e-6, d[2])
        hit = o[:, None] + d * t
        ok = (t > 0) & (np.linalg.norm(hit[:2] - o[:2, None], axis=0) < dmax)
        foot.append(hit[:2, ok].T)
    foot = np.concatenate(foot)
    ij = set(map(tuple, np.floor(foot / cell).astype(int)))
    ij = {(a + da, b + db) for a, b in ij for da in (-1, 0, 1) for db in (-1, 0, 1)}

    w_all = np.concatenate([np.full(len(ego_pts), 3.0), np.ones(len(allp) - len(ego_pts))])
    tiles = []
    for a, b in sorted(ij):
        c = (np.array([a, b]) + 0.5) * cell
        dd = np.linalg.norm(allp[:, :2] - c, axis=1)
        r = radius
        m = dd < r
        while (m.sum() < 30 or np.ptp(allp[m, 0]) < cell or np.ptp(allp[m, 1]) < cell) and r < 300:
            r *= 1.4; m = dd < r
        X = np.c_[allp[m, :2] - c, np.ones(m.sum())]; z = allp[m, 2]
        w0 = w_all[m] * np.exp(-(dd[m] / r) ** 2)
        w = w0.copy()
        lam = np.diag([1.0, 1.0, 0.0]) * w0.sum() * 4.0
        for _ in range(8):
            A = (X * w[:, None]).T @ X + lam
            coef = np.linalg.solve(A, (X * w[:, None]).T @ z)
            res = np.abs(z - X @ coef)
            w = w0 * np.minimum(1, 0.1 / np.maximum(res, 1e-6))
        gx, gy, zc = coef
        lo, hi = np.percentile(z, [5, 95])
        zc = float(np.clip(zc, lo, hi))
        if dd[m].min() > 2 * cell:
            gx = gy = 0.0
        slope = np.hypot(gx, gy)
        if slope > 0.15:
            gx = gy = 0.0
        n = np.array([-gx, -gy, 1.0]); n /= np.linalg.norm(n)
        ex = np.array([1.0, 0, gx]); ex /= np.linalg.norm(ex)
        ey = np.cross(n, ex)
        tiles.append((c, float(zc), np.stack([ex, ey, n], 1)))
    return tiles

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", required=True)
    ap.add_argument("--camera", default="FRONT")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-dist", type=float, default=80.0)
    ap.add_argument("--cell", type=float, default=4.0)
    ap.add_argument("--no-synced", action="store_true")
    a = ap.parse_args()
    a.out = os.path.realpath(a.out)
    seg, cam = a.segment, CAMS[a.camera]
    os.makedirs(a.out, exist_ok=True)

    cal = rd("camera_calibration", seg)
    cal = cal[cal["key.camera_name"] == cam].iloc[0]
    g = lambda k: float(cal[f"[CameraCalibrationComponent].intrinsic.{k}"])
    K = np.array([[g("f_u"), 0, g("c_u")], [0, g("f_v"), g("c_v")], [0, 0, 1]])
    dist = {k: g(k) for k in ("k1", "k2", "p1", "p2", "k3")}
    W, H = int(cal["[CameraCalibrationComponent].width"]), int(cal["[CameraCalibrationComponent].height"])
    v_from_c = m44(cal["[CameraCalibrationComponent].extrinsic.transform"])

    ci = rd("camera_image", seg, filters=[("key.camera_name", "=", cam)])
    ci = ci.sort_values("key.frame_timestamp_micros").reset_index(drop=True)
    vp = rd("vehicle_pose", seg).set_index("key.frame_timestamp_micros")["[VehiclePoseComponent].world_from_vehicle.transform"]
    vpose = {int(k): m44(v) for k, v in vp.items()}
    ts = ci["key.frame_timestamp_micros"].astype(np.int64).to_numpy()
    img_pose = []
    for i, t in enumerate(ts):
        p = ci.at[i, "[CameraImageComponent].pose.transform"]
        img_pose.append(m44(p) if p is not None else vpose[int(t)])
    origin = vpose[int(ts[0])][:3, 3].copy()
    shift = np.eye(4); shift[:3, 3] = -origin
    dpose = [np.linalg.norm(img_pose[i][:3, 3] - vpose[int(t)][:3, 3]) for i, t in enumerate(ts) if int(t) in vpose]

    jpg_dir = f"{RAW}/_frames/{seg}/{a.camera}"
    os.makedirs(jpg_dir, exist_ok=True)
    frames = []
    for i, t in enumerate(ts):
        jp = f"{jpg_dir}/{t}.jpg"
        if not os.path.exists(jp):
            open(jp, "wb").write(ci.at[i, "[CameraImageComponent].image"])
        c2w = shift @ img_pose[i] @ v_from_c @ CV2WAYMO
        wv = shift @ vpose.get(int(t), img_pose[i])
        frames.append(dict(t=(t - ts[0]) / 1e6, image=os.path.relpath(jp, a.out), K=K.tolist(),
                           c2w=c2w.tolist(), _wv=wv))
    w2c = [np.linalg.inv(np.array(f["c2w"])) for f in frames]
    fidx = {int(t): i for i, t in enumerate(ts)}

    P = "[LiDARBoxComponent]."
    lb = rd("lidar_box", seg)
    lb = lb[lb["key.frame_timestamp_micros"].isin(fidx)]
    syn = {}
    if not a.no_synced:
        S = "[LiDARCameraSyncedBoxComponent]."
        sb = rd("lidar_camera_synced_box", seg)
        sb = sb[sb[S + "most_visible_camera_name"] == cam]
        sb =sb.set_index(["key.laser_object_id", "key.frame_timestamp_micros"])
        cols = [S + f"camera_synced_box.{k}" for k in
                ("center.x", "center.y", "center.z", "size.x", "size.y", "size.z", "heading")]
        syn = {k: v for k, v in zip(sb.index, sb[cols].to_numpy())}
    ego_pts, obj_pts, objs = [], [], []
    stats = dict(synced=0, total=0)
    for oid, grp in lb.groupby("key.laser_object_id"):
        typ = int(grp[P + "type"].iloc[0])
        if typ not in TYPES:
            continue
        cat, kind = TYPES[typ]
        boxes, seen, npts = [], False, []
        for r in grp.sort_values("key.frame_timestamp_micros").itertuples(index=False):
            d = dict(zip(grp.columns, r))
            t = int(d["key.frame_timestamp_micros"]); fi = fidx[t]
            v = syn.get((oid, t))
            if v is None:
                v = [d[P + k] for k in ("box.center.x", "box.center.y", "box.center.z",
                                         "box.size.x", "box.size.y", "box.size.z", "box.heading")]
            else:
                stats["synced"] += 1
            stats["total"] += 1
            wv = frames[fi]["_wv"]
            c = wv[:3, :3] @ np.array(v[:3]) + wv[:3, 3]
            R = wv[:3, :3] @ rotz(v[6])
            s = np.array(v[3:6])
            boxes.append(dict(frame=fi, center=c.tolist(), size=s.tolist(), R=R.tolist()))
            npts.append(d[P + "num_lidar_points_in_box"])
            if not seen:
                seen = in_view(box_corners(c, s, R), w2c[fi], K, W, H, a.max_dist)
            if typ != 3:
                obj_pts.append(c - R[:, 2] * s[2] / 2)
        if not seen:
            continue
        if kind == "static":
            b = dict(boxes[int(np.argmax(npts))]); b["frame"] = -1
            boxes = [b]
        objs.append(dict(id=oid, category=cat, kind=kind, boxes=boxes))

    for f in frames:
        wv = f["_wv"]
        foot = np.array([[x, y, 0.0] for x in (-1, 0, 1, 2, 3) for y in (-0.8, 0, 0.8)])
        pts = foot @ wv[:3, :3].T + wv[:3, 3]
        ego_pts.append(pts); f["_ground_z"] = float(pts[:, 2].mean())
    ego_pts = np.concatenate(ego_pts); obj_pts = np.array(obj_pts).reshape(-1, 3)
    tiles = ground_tiles(frames, ego_pts, obj_pts, K, W, H, a.cell, a.max_dist + 10, radius=1.5 * a.cell)
    for k, (c, z, R) in enumerate(tiles):
        ctr = np.array([c[0], c[1], z]) - 0.02 * R[:, 2]
        objs.append(dict(id=f"ground_{k:04d}", category="ground", kind="stuff", fitted="gt_boxes",
                         boxes=[dict(frame=-1, center=ctr.tolist(),
                                     size=[a.cell * 1.03, a.cell * 1.03, 0.04], R=R.tolist())]))
    for f in frames:
        f.pop("_wv"); f.pop("_ground_z")

    fps = round(1 / np.median(np.diff([f["t"] for f in frames])), 3)
    scene = dict(dataset="waymo_v2", seq=seg, camera=a.camera, level="L0", width=W, height=H, fps=fps,
                 up="z", camera_axes="opencv", outdoor=True, world_origin_offset=origin.tolist(),
                 distortion_ignored=dist, frames=frames, objects=objs)
    json.dump(scene, open(f"{a.out}/scene.json", "w"))

    subprocess.run([FF, "-y", "-loglevel", "error", "-framerate", str(fps), "-f", "image2pipe", "-c:v", "mjpeg",
                    "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", f"{a.out}/rgb.mp4"],
                   input=b"".join(ci["[CameraImageComponent].image"]), check=True)

    cnt = pd.Series([o["kind"] for o in objs]).value_counts().to_dict()
    cat = pd.Series([o["category"] for o in objs]).value_counts().to_dict()
    gz = np.array([t[1] for t in tiles])
    print(f"{seg}: {len(frames)} frames @ {fps} fps {W}x{H}; kinds {cnt}; cats {cat}")
    print(f"  synced boxes used {stats['synced']}/{stats['total']}; |image pose - vehicle_pose| "
          f"max {max(dpose) if dpose else float('nan'):.3f} m; ego travel "
          f"{np.linalg.norm(img_pose[-1][:3, 3] - img_pose[0][:3, 3]):.1f} m")
    print(f"  ground tiles {len(tiles)}, z range {gz.min():.2f}..{gz.max():.2f}, ego z0 {frames and ego_pts[:,2].mean():.2f}")

if __name__ == "__main__":
    main()

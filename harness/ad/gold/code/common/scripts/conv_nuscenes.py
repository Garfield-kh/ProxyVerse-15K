"""nuScenes (v1.0-mini) scene -> scene.json (L0 blockout ground truth).

Camera: every CAM_FRONT sample_data of the scene (keyframes + sweeps, ~12 Hz);
c2w = ego_pose(t) o calibrated_sensor (nuScenes camera frame is already OpenCV:
x right, y down, z forward). World = nuScenes global map frame (z up, metres).

Objects: sample_annotation boxes (2 Hz) interpolated to each camera timestamp
inside the instance's annotated span (lerp position, slerp rotation, lerp size);
no extrapolation. nuScenes size is [w, l, h] with l along the box x (heading)
axis, so our size (extents along R's columns) is [l, w, h].
  human.pedestrian.*                 -> human  (per-frame boxes)
  movable_object.*, static_object.*  -> static (one box, frame -1)
  everything else (vehicle, cyclist, animal) -> dynamic
Instances never inside the CAM_FRONT frustum within --max-dist are dropped.

Ground: ribbon of thin tiles along the ego trajectory, each tile's plane fitted
(RANSAC) to GT LIDAR_TOP keyframe points near it.

Usage:
  python conv_nuscenes.py --scene-name scene-0103 --out data/_unused/gt_blockout/nuscenes/scene-0103
"""
import sys
import argparse, json, os, subprocess
from collections import defaultdict
import numpy as np
from PIL import Image

FF = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("AD_NUSCENES_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/nuscenes/x"))
VERSION = os.environ.get("AD_NUSCENES_VERSION", "v1.0-mini")
if VERSION not in {"v1.0-mini", "v1.0-trainval"}:
    raise ValueError("unsupported nuScenes version")


def q2R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def slerp(q0, q1, a):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = np.dot(q0, q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


def T(R, t):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t
    return M


def pose(rec):
    return T(q2R(np.array(rec["rotation"])), rec["translation"])


def box_corners(c, s, R):
    sg = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
    return c + (sg * s) @ R.T


def in_view(corners, w2c, K, W, H, maxd):
    pc = corners @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    if z.max() < 0.5 or z.min() > maxd:
        return False
    m = z > 0.5
    if not m.any():
        return False
    uv = (pc[m] @ K.T)
    uv = uv[:, :2] / uv[:, 2:]
    return bool(((uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)).any()) \
        or (uv[:, 0].min() < 0 and uv[:, 0].max() > W and (uv[:, 1] > 0).any() and (uv[:, 1] < H).any())


def ransac_plane(P, iters=300, thr=0.10, rng=None):
    rng = rng or np.random.default_rng(0)
    best, bn = None, -1
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn
        if abs(n[2]) < 0.985:    # road slope/crossfall < ~10 deg
            continue
        d = -n @ s[0]
        k = (np.abs(P @ n + d) < thr).sum()
        if k > bn:
            bn, best = k, (n, d)
    if best is None:
        return None, 0
    n, d = best
    inl = P[np.abs(P @ n + d) < thr]
    # least-squares refine z = a x + b y + c
    A = np.c_[inl[:, 0], inl[:, 1], np.ones(len(inl))]
    a, b, c = np.linalg.lstsq(A, inl[:, 2], rcond=None)[0]
    n = np.array([-a, -b, 1.0]); n /= np.linalg.norm(n)
    return (a, b, c), len(inl)


def ego_height_profile(kf, load, cell=2.0, rng_max=40.0):
    """nuScenes pins ego z = 0, so the global frame is flattened: on a slope, a car
    annotated 60 m ahead sits metres off the ground seen by later sweeps. Recover
    the ego's true height by chaining keyframe lidar sweeps: per sweep, a 2 m grid
    of low-percentile ground heights; consecutive sweeps' common cells give dz.
    kf: lidar keyframe sample_data sorted by time; load(d) -> (world pts, ego xy)."""
    grids, pos = [], []
    for d in kf:
        p, xy = load(d)
        p = p[np.linalg.norm(p[:, :2] - xy, axis=1) < rng_max]
        key = np.floor(p[:, :2] / cell).astype(np.int64)
        order = np.lexsort((p[:, 2], key[:, 1], key[:, 0]))
        key, z = key[order], p[order, 2]
        brk = np.r_[0, np.where(np.any(np.diff(key, axis=0) != 0, 1))[0] + 1, len(z)]
        g = {}
        for a0, a1 in zip(brk[:-1], brk[1:]):
            if a1 - a0 >= 5:
                g[tuple(key[a0])] = z[a0 + int(0.1 * (a1 - a0))]
        grids.append(g); pos.append(xy)
    zs = [0.0]
    for k in range(len(kf) - 1):
        com = [c for c in grids[k].keys() & grids[k + 1].keys()]
        dz = np.array([grids[k][c] - grids[k + 1][c] for c in com])
        zs.append(zs[-1] + (float(np.median(dz)) if len(dz) >= 10 else 0.0))
    zs = np.array(zs)
    return np.array([d["timestamp"] for d in kf]), zs - zs.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--version", choices=["v1.0-mini", "v1.0-trainval"], default=VERSION)
    ap.add_argument("--max-dist", type=float, default=80.0)
    ap.add_argument("--tile", type=float, default=10.0)
    ap.add_argument("--lidar-range", type=float, default=40.0)
    ap.add_argument("--no-zfix", action="store_true", help="keep nuScenes' flattened z (ego z = 0)")
    ap.add_argument("--width", type=float, default=30.0)
    ap.add_argument("--ahead", type=float, default=50.0, help="extend ground ribbon past the last pose")
    a = ap.parse_args()
    root = os.path.realpath(a.root)
    a.out = os.path.realpath(a.out)
    tb = lambda n: json.load(open(f"{root}/{a.version}/{n}.json"))
    os.makedirs(a.out, exist_ok=True)

    scene = next(s for s in tb("scene") if s["name"] == a.scene_name)
    samples = {s["token"]: s for s in tb("sample") if s["scene_token"] == scene["token"]}
    sensor = {s["token"]: s["channel"] for s in tb("sensor")}
    calib = {c["token"]: c for c in tb("calibrated_sensor")}
    ego = {e["token"]: e for e in tb("ego_pose")}
    sd_all = [d for d in tb("sample_data") if d["sample_token"] in samples]
    chan = lambda d: sensor[calib[d["calibrated_sensor_token"]]["sensor_token"]]

    # ---- ego height correction from GT lidar
    lid_kf = sorted((d for d in sd_all if chan(d) == "LIDAR_TOP" and d["is_key_frame"]),
                    key=lambda d: d["timestamp"])

    def load_lidar(d):
        p = np.fromfile(f"{root}/{d['filename']}", dtype=np.float32).reshape(-1, 5)[:, :3]
        p = p[np.linalg.norm(p[:, :2], axis=1) > 3]          # drop ego-vehicle returns
        M = pose(ego[d["ego_pose_token"]]) @ pose(calib[d["calibrated_sensor_token"]])
        return p @ M[:3, :3].T + M[:3, 3], np.array(ego[d["ego_pose_token"]]["translation"][:2])
    if a.no_zfix:
        zfix = lambda t: np.zeros_like(np.asarray(t, float))
    else:
        kt, kz = ego_height_profile(lid_kf, load_lidar)
        zfix = lambda t: np.interp(t, kt, kz)
        print(f"ego height profile: range {kz.min():.2f}..{kz.max():.2f} m over {len(kz)} keyframes")

    # ---- camera frames
    cam_sd = sorted((d for d in sd_all if chan(d) == "CAM_FRONT"), key=lambda d: d["timestamp"])
    t0 = cam_sd[0]["timestamp"]
    frames, w2cs = [], []
    for d in cam_sd:
        cs = calib[d["calibrated_sensor_token"]]
        c2w = pose(ego[d["ego_pose_token"]]) @ pose(cs)
        c2w[2, 3] += zfix(d["timestamp"])
        K = np.array(cs["camera_intrinsic"])
        frames.append(dict(t=(d["timestamp"] - t0) / 1e6,
                           image=os.path.relpath(f"{root}/{d['filename']}", a.out),
                           K=K.tolist(), c2w=c2w.tolist()))
        w2cs.append(np.linalg.inv(c2w))
    W, H = cam_sd[0]["width"], cam_sd[0]["height"]
    Ks = [np.array(f["K"]) for f in frames]
    ts = np.array([d["timestamp"] for d in cam_sd])

    # ---- objects
    cat = {c["token"]: c["name"] for c in tb("category")}
    inst = {i["token"]: i for i in tb("instance")}
    anns = defaultdict(list)
    for s in tb("sample_annotation"):
        if s["sample_token"] in samples:
            anns[s["instance_token"]].append(s)
    objs, nkind, ndrop = [], defaultdict(int), 0
    for it, lst in anns.items():
        lst.sort(key=lambda s: samples[s["sample_token"]]["timestamp"])
        name = cat[inst[it]["category_token"]]
        kind = ("human" if name.startswith("human.pedestrian") else
                "static" if name.startswith(("movable_object", "static_object")) else "dynamic")
        at = np.array([samples[s["sample_token"]]["timestamp"] for s in lst])
        tr = np.array([s["translation"] for s in lst])
        tr[:, 2] += zfix(at)
        sz = np.array([[s["size"][1], s["size"][0], s["size"][2]] for s in lst])  # [w,l,h] -> [l,w,h]
        qs = np.array([s["rotation"] for s in lst])
        if kind == "static":
            k = len(lst) // 2
            c, s_, R = np.median(tr, 0), np.median(sz, 0), q2R(qs[k])
            cor = box_corners(c, s_, R)
            if not any(in_view(cor, w2cs[i], Ks[i], W, H, a.max_dist) for i in range(len(frames))):
                ndrop += 1; continue
            boxes = [dict(frame=-1, center=c.tolist(), size=s_.tolist(), R=R.tolist())]
        else:
            boxes, seen = [], False
            # camera keyframes fire a few tens of ms before the lidar sweep that
            # stamps the sample, so allow holding the end pose for < half a frame
            tol = 50_000
            for i in np.where((ts >= at[0] - tol) & (ts <= at[-1] + tol))[0]:
                j = int(np.clip(np.searchsorted(at, ts[i], side="right") - 1, 0, max(len(at) - 2, 0)))
                if len(at) == 1:
                    c, s_, q = tr[0], sz[0], qs[0]
                else:
                    al = np.clip((ts[i] - at[j]) / (at[j + 1] - at[j]), 0, 1)
                    c = (1 - al) * tr[j] + al * tr[j + 1]
                    s_ = (1 - al) * sz[j] + al * sz[j + 1]
                    q = slerp(qs[j], qs[j + 1], al)
                R = q2R(q)
                seen = seen or in_view(box_corners(c, s_, R), w2cs[i], Ks[i], W, H, a.max_dist)
                boxes.append(dict(frame=int(i), center=np.round(c, 4).tolist(),
                                  size=np.round(s_, 4).tolist(), R=np.round(R, 6).tolist()))
            if not boxes or not seen:
                ndrop += 1; continue
        nkind[kind] += 1
        objs.append(dict(id=it, category=name, kind=kind, boxes=boxes))

    # ---- ground from GT lidar keyframes
    pts = []
    for d in lid_kf:
        p, xy = load_lidar(d)
        p = p[np.linalg.norm(p[:, :2] - xy, axis=1) < a.lidar_range]
        p[:, 2] += zfix(d["timestamp"])
        pts.append(p)
    P = np.concatenate(pts)
    # remove points inside annotated boxes (cars, peds standing on the road)
    for o in objs:
        b = o["boxes"][len(o["boxes"]) // 2]
        R, c, h = np.array(b["R"]), np.array(b["center"]), np.array(b["size"]) / 2 + 0.2
        loc = (P - c) @ R
        P = P[~np.all(np.abs(loc) < h, 1)]

    # ego trajectory (all sample_data ego poses, dense) -> arc-length polyline
    traj = np.array([ego[d["ego_pose_token"]]["translation"][:2] for d in cam_sd])
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    keep = np.r_[True, seg > 0.05]
    traj = traj[keep]
    if len(traj) >= 2:
        hd = traj[-1] - traj[-2]
    else:
        R0 = np.array(frames[-1]["c2w"])[:3, :3]
        hd = R0[:2, 2]
    hd = hd / np.linalg.norm(hd)
    traj = np.vstack([traj, traj[-1] + hd * a.ahead])
    # also extend a little behind the start
    if len(traj) >= 2:
        hb = traj[0] - traj[1]; hb /= np.linalg.norm(hb)
        traj = np.vstack([traj[0] + hb * a.tile, traj])
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(traj, axis=0), axis=1))]
    L = cum[-1]
    nt = max(1, int(np.ceil(L / a.tile)))
    tl = L / nt
    fits = []                     # (centre xy, heading u, plane (a,b,c) or None, #inliers)
    rng = np.random.default_rng(0)
    for k in range(nt):
        s = (k + 0.5) * tl
        j = min(np.searchsorted(cum, s, side="right") - 1, len(traj) - 2)
        al = (s - cum[j]) / max(cum[j + 1] - cum[j], 1e-9)
        cxy = (1 - al) * traj[j] + al * traj[j + 1]
        u = traj[j + 1] - traj[j]; u /= np.linalg.norm(u)
        v = np.array([-u[1], u[0]])
        d = P[:, :2] - cxy
        lu, lv = d @ u, d @ v
        Q = P[(np.abs(lu) < tl / 2 + 4) & (np.abs(lv) < a.width / 2)]
        plane, ninl = None, 0
        if len(Q) > 100:
            Q = Q[Q[:, 2] < np.percentile(Q[:, 2], 5) + 0.6]
            if len(Q) > 50:
                plane, ninl = ransac_plane(Q, rng=rng)
        fits.append([cxy, u, plane if ninl >= 150 else None, ninl])
    # regularise: a tile whose centre height disagrees with its neighbours' planes
    # by > 0.3 m (sparse far-ahead lidar, curbs, walls) takes the nearest good plane
    hz = lambda pl, xy: pl[0] * xy[0] + pl[1] * xy[1] + pl[2]
    good = [k for k, f in enumerate(fits) if f[2] is not None]
    if not good:
        raise SystemExit("no ground fitted")
    for k in good[:]:
        nb = [g for g in good if g != k and abs(g - k) <= 2 and fits[g][2] is not None]  # neighbours rejected earlier in this loop are skipped
        if len(nb) >= 2:
            pred = np.median([hz(fits[g][2], fits[k][0]) for g in nb])
            if abs(hz(fits[k][2], fits[k][0]) - pred) > 0.3:
                fits[k][2] = None
    good = [k for k, f in enumerate(fits) if f[2] is not None]
    tiles = []
    for k, (cxy, u, plane, ninl) in enumerate(fits):
        if plane is None:
            plane = fits[min(good, key=lambda g: abs(g - k))][2]
        pa, pb, pc = plane
        z = hz(plane, cxy)
        n = np.array([-pa, -pb, 1.0]); n /= np.linalg.norm(n)
        ex = np.r_[u, 0.0]; ex -= n * (ex @ n); ex /= np.linalg.norm(ex)
        ey = np.cross(n, ex)
        R = np.c_[ex, ey, n]
        th = 0.10
        c = np.r_[cxy, z] - n * th / 2
        tiles.append(dict(frame=-1, center=np.round(c, 4).tolist(),
                          size=[round(tl + 0.3, 3), a.width, th], R=np.round(R, 6).tolist()))
    for k, b in enumerate(tiles):
        objs.append(dict(id=f"ground_{k:03d}", category="ground", kind="stuff",
                         fitted="gt_lidar", boxes=[b]))

    sc = dict(dataset="nuscenes", seq=a.scene_name, description=scene["description"], level="L0",
              width=W, height=H, fps=round((len(ts) - 1) / ((ts[-1] - ts[0]) / 1e6), 3),  # ~12 Hz; stamps are jittery (0.05/0.1 s)
              up="z", camera_axes="opencv", outdoor=True, frames=frames, objects=objs)
    sc["raw_data_root"] = root
    sc["nuscenes_version"] = a.version
    json.dump(sc, open(f"{a.out}/scene.json", "w"))

    # rgb.mp4: exactly one video frame per scene frame, constant rate
    tmp = f"{a.out}/.frames"
    os.makedirs(tmp, exist_ok=True)
    for i, d in enumerate(cam_sd):
        dst = f"{tmp}/{i:05d}.jpg"
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(f"{root}/{d['filename']}", dst)
    subprocess.run([FF, "-y", "-loglevel", "error", "-framerate", str(sc["fps"]), "-i", f"{tmp}/%05d.jpg",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", f"{a.out}/rgb.mp4"], check=True)
    for f in os.listdir(tmp):
        os.remove(f"{tmp}/{f}")
    os.rmdir(tmp)
    print(f"{a.scene_name}: {len(frames)} frames @ {sc['fps']} fps, {W}x{H}, "
          f"objects {dict(nkind)} (dropped {ndrop} out of view), ground tiles {len(tiles)} "
          f"over {L:.0f} m, {len(P)} lidar pts")


if __name__ == "__main__":
    main()

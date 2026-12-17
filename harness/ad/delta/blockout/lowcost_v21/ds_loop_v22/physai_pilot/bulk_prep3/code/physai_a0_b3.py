"""PhysicalAI-AV -> raw pinhole sequence (CPU).  usage: physai_a0.py KEY CLIP_UUID
Writes $PP/raw/<KEY>/: frames/%05d.jpg (front_wide f-theta undistorted to pinhole, 10 Hz = every 3rd video frame),
cams.json (per frame t [s], K, c2w OpenCV axes in local world z-up m, src_frame, t_us), lidar/%05d.npz (world xyz f32,
intensity u8; points within +-50 ms of the exposure mid time, per-point motion compensated), objects_raw.json, meta0.json.
World = egomotion.offline local frame (origin = rig at t=0, z up).  No defaults invented: crop rows are derived from the
calibration ego mask + valid fisheye field; external windshield distortion is NOT applied (recorded in meta0).
Production aspect-ratio profile: output is 16:9 = 1920 x 1080.  HFOV 94.5 deg = the largest 0.5-deg step at which every
B-type rig (principal point y ~750; 14 pilot clips + 300 random B clips, chk/aspect/hfov_bound.json, min 94.77) still has >= 1080 valid rows
under the same validity rule; the 1080-row window ends at the lowest valid row (ego-mask / fisheye boundary), the rest above it is cut.
A-type rigs (principal point y ~540, hood over the lower third) cannot give 16:9 at a usable FOV and are excluded (assert below)."""
import sys, os, json, time, subprocess
import numpy as np, pandas as pd, pyarrow.parquet as pq, cv2
if os.environ.get("PV_PHYSAI_PYLIB"):
    sys.path.insert(0, os.environ["PV_PHYSAI_PYLIB"])
import DracoPy
from scipy.spatial.transform import Rotation as Rot, Slerp

PP = os.environ["V2B_PROJ"] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot"
BULK_ROOT = os.environ.get("V2B_PHYSAI_RAW", os.environ["V2B_PROJ"] + "/data/physicalai_av")
BULK = BULK_ROOT + "/bulk"
def _bulk(cid):
    import os
    d = f"{BULK_ROOT}/bulk/{cid}"
    return next((x for x in (f"{BULK_ROOT}/{b}/{cid}" for b in ("bulk","bulk2","bulk3","bulk3b","b1000")) if os.path.isdir(x)), d)  # [bulk_prep3] bulk3, bulk3b
CAM = "camera_front_wide_120fov"
FF = "ffmpeg"
HFOV_DEG = 94.5       # V169 (see docstring); was 100.0; target pinhole horizontal FOV (fisheye max_angle ~77 deg; 50 deg half-angle keeps corners inside)
STRIDE = 3            # 30 fps -> 10 Hz (same rate as Waymo)


def pose(q, t):
    T = np.eye(4); T[:3, :3] = Rot.from_quat(q).as_matrix(); T[:3, 3] = t; return T


class Ego:
    def __init__(s, df):
        df = df.sort_values("timestamp"); s.t = df.timestamp.values.astype(np.int64)
        s.sl = Slerp(s.t, Rot.from_quat(df[["qx", "qy", "qz", "qw"]].values)); s.p = df[["x", "y", "z"]].values

    def at(s, ts):
        ts = np.clip(np.asarray(ts, np.int64), s.t[0], s.t[-1]); T = np.tile(np.eye(4), (len(ts), 1, 1))
        T[:, :3, :3] = s.sl(ts).as_matrix(); T[:, :3, 3] = np.stack([np.interp(ts, s.t, s.p[:, i]) for i in range(3)], -1); return T


def main(key, cid):
    t0 = time.time(); d = _bulk(cid); out = f"{PP}/raw/{key}"
    for s in ("frames", "lidar"): os.makedirs(f"{out}/{s}", exist_ok=True)
    intr = pd.read_parquet(f"{d}/calibration/camera_intrinsics.offline.parquet").xs(cid, level=0).loc[CAM]
    p = json.loads(intr.model_parameters)
    extr = pd.read_parquet(f"{d}/calibration/sensor_extrinsics.offline.parquet").xs(cid, level=0)
    T_rig = {s: pose(extr.loc[s, ["qx", "qy", "qz", "qw"]].values, extr.loc[s, ["x", "y", "z"]].values) for s in extr.index}
    ego = Ego(pd.read_parquet(f"{d}/{cid}.egomotion.offline.parquet"))
    ts = pd.read_parquet(f"{d}/{cid}.{CAM}.timestamps.parquet").timestamp.values.astype(np.int64)
    W0, H0 = p["resolution"]; pp = np.array(p["principal_point"]); a2p = np.polynomial.Polynomial(p["angle_to_pixeldist_poly"])
    c, dd, e = p["linear_cde"]; A = np.array([[c, dd], [e, 1.0]]); delay = int(p.get("shutter_delay_us", 0))
    mask = cv2.imdecode(np.frombuffer(intr.ego_mask_image_png, np.uint8), cv2.IMREAD_GRAYSCALE) > 0
    # target pinhole: same optical axis, f from HFOV; vertical extent = rows whose central 80 % band is valid fisheye & not ego mask
    W = W0; f = (W / 2) / np.tan(np.radians(HFOV_DEG / 2))
    rows = np.arange(-1600, 1600); cols = np.linspace(-W / 2 * 0.8, W / 2 * 0.8, 64)
    U, V = np.meshgrid(cols, rows); X = np.stack([U / f, V / f, np.ones_like(U)], -1)
    th = np.arccos(1 / np.linalg.norm(X, axis=-1)); r = a2p(th); dirn = X[..., :2] / np.maximum(np.linalg.norm(X[..., :2], axis=-1), 1e-9)[..., None]
    uv = (r[..., None] * dirn) @ A.T + pp
    inb = (th < p["max_angle"]) & (uv[..., 0] >= 0) & (uv[..., 0] < W0 - 1) & (uv[..., 1] >= 0) & (uv[..., 1] < H0 - 1)
    ui = np.clip(uv[..., 0].astype(int), 0, W0 - 1); vi = np.clip(uv[..., 1].astype(int), 0, H0 - 1)
    ok = inb & ~mask[vi, ui]; good = ok.all(1)
    gr = rows[good]; top, bot = int(gr.min()), int(gr.max())
    # keep only the contiguous run around row 0
    assert good[rows == 0][0], "optical axis row not valid"
    i0 = np.where(rows == 0)[0][0]; a = i0; b = i0
    while a - 1 >= 0 and good[a - 1]: a -= 1
    while b + 1 < len(rows) and good[b + 1]: b += 1
    top, bot = int(rows[a]), int(rows[b])
    assert abs(pp[1] - 540) >= 40, (key, "A-type rig (principal point at image centre): excluded, aspect ratio")
    assert bot - top + 1 >= 1080, (key, "fewer than 1080 valid rows at HFOV", HFOV_DEG, top, bot)
    top = bot - 1079; H = 1080
    K = np.array([[f, 0, W / 2], [0, f, -top], [0, 0, 1.0]])
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    Xr = np.stack([(uu - K[0, 2]) / f, (vv - K[1, 2]) / f, np.ones_like(uu)], -1)
    th = np.arccos(1 / np.linalg.norm(Xr, axis=-1)); r = a2p(th); dirn = Xr[..., :2] / np.maximum(np.linalg.norm(Xr[..., :2], axis=-1), 1e-9)[..., None]
    uvm = ((r[..., None] * dirn) @ A.T + pp).astype(np.float32)
    m1, m2 = uvm[..., 0].copy(), uvm[..., 1].copy()
    # lidar spins
    lt = pq.read_table(f"{d}/{cid}.lidar_top_360fov.parquet").to_pandas(); spins = []
    for _, rr in lt.iterrows():
        pc = DracoPy.decode(rr.draco_encoded_pointcloud); att = {x["name"]: x["data"] for x in pc.attributes if x["name"]}
        spins.append((int(rr.spin_start_timestamp), np.asarray(pc.points, np.float32), att["timestamp"][:, 0].astype(np.int64), att["intensity"][:, 0].astype(np.uint8)))
    sp0 = np.array([s[0] for s in spins]); Tl = T_rig["lidar_top_360fov"]; Tc = T_rig[CAM]

    def lidar_world(tc):
        k = np.searchsorted(sp0, tc) - 1; Ps, Ts, Is = [], [], []
        for j in (k - 1, k, k + 1):
            if 0 <= j < len(spins):
                _, P, tp, it = spins[j]; m = np.abs(tp - tc) <= 50000; Ps.append(P[m]); Ts.append(tp[m]); Is.append(it[m])
        P = np.concatenate(Ps); tp = np.concatenate(Ts); it = np.concatenate(Is)
        bk = tp // 2000; ub, inv = np.unique(bk, return_inverse=True); TT = ego.at(ub * 2000 + 1000) @ Tl
        return np.einsum("nij,nj->ni", TT[inv][:, :3, :3], P) + TT[inv][:, :3, 3], it
    # decode video frames (every STRIDE-th), keep those whose exposure mid time is inside the offline ego range
    dec = cv2.VideoCapture(f"{d}/{cid}.{CAM}.mp4")  # (magick ffmpeg pipe failed on these HEVC streams: NAL size errors; OpenCV decodes all 605)
    cams = []; fi = 0; npts = []
    while True:
        okr, img0 = dec.read()
        if not okr or fi >= len(ts): break
        if fi % STRIDE == 0:
            tm = int(ts[fi] - delay // 2)
            if ego.t[0] <= tm <= ego.t[-1]:
                img = img0
                und = cv2.remap(img, m1, m2, cv2.INTER_LINEAR)
                g = len(cams); cv2.imwrite(f"{out}/frames/{g:05d}.jpg", und, [cv2.IMWRITE_JPEG_QUALITY, 92])
                c2w = ego.at([tm])[0] @ Tc
                P, it = lidar_world(tm); np.savez_compressed(f"{out}/lidar/{g:05d}.npz", xyz=P.astype(np.float32), inten=it)
                npts.append(len(P))
                cams.append(dict(t=round((tm - ego.t[0]) / 1e6, 6), t_us=tm, K=K.tolist(), c2w=c2w.tolist(), src_frame=fi))
        fi += 1
    dec.release()
    json.dump(cams, open(f"{out}/cams.json", "w"))
    # obstacles -> world boxes per timestamp (rig@ref_ts -> world)
    ob = pd.read_parquet(f"{d}/{cid}.obstacle.offline.parquet")
    Tw = ego.at(ob.reference_frame_timestamp_us.values.astype(np.int64))
    Cw = np.einsum("nij,nj->ni", Tw[:, :3, :3], ob[["center_x", "center_y", "center_z"]].values) + Tw[:, :3, 3]
    Rb = Rot.from_quat(ob[["orientation_x", "orientation_y", "orientation_z", "orientation_w"]].values).as_matrix()
    Rw = np.einsum("nij,njk->nik", Tw[:, :3, :3], Rb)
    rec = dict(track=ob.track_id.astype(str).tolist(), cls=ob.label_class.tolist(), t_us=ob.timestamp_us.astype(np.int64).tolist(),
               center=Cw.round(4).tolist(), size=ob[["size_x", "size_y", "size_z"]].values.round(4).tolist(), R=Rw.round(6).tolist(),
               source=ob.source.unique().tolist())
    json.dump(rec, open(f"{out}/objects_raw.json", "w"))
    meta = dict(key=key, clip_uuid=cid, src=d, camera=CAM, stride=STRIDE, fps=30 / STRIDE, W=W, H=H, K=K.tolist(), hfov_deg=HFOV_DEG,
                crop_rows_rel_axis=[top, bot], n_frames=len(cams), lidar_pts_mean=int(np.mean(npts)) if npts else 0,
                undistort="f-theta angle_to_pixeldist_poly + linear_cde -> pinhole (same optical axis); external windshield distortion NOT applied",
                time="exposure mid = frame-end timestamp - shutter_delay/2 (global per frame; per-row rolling shutter ignored)",
                shutter_delay_us=delay, world="egomotion.offline local frame, origin rig@t0, z up, m; no geo-reference",
                external_distortion_present=p.get("external_distortion_parameters") is not None, runtime_s=round(time.time() - t0, 1))
    json.dump(meta, open(f"{out}/meta0.json", "w"), indent=1)
    print("A0_DONE", key, len(cams), "frames", W, "x", H, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

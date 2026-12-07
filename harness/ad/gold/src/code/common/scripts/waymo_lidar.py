
import os, numpy as np, pandas as pd, pyarrow.parquet as pq

RAW = (__import__('os').environ['V2B_PROJ'] + "/data/waymo")
CACHE = f"{RAW}/_lidar_pts"
TOP = 1
LC = "[LiDARComponent]."; SC = "[LiDARSegmentationLabelComponent]."; PC = "[LiDARPoseComponent]."

def rpy_to_R(roll, pitch, yaw):

    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    R = np.empty(roll.shape + (3, 3))
    R[..., 0, 0] = cy * cp; R[..., 0, 1] = cy * sp * sr - sy * cr; R[..., 0, 2] = cy * sp * cr + sy * sr
    R[..., 1, 0] = sy * cp; R[..., 1, 1] = sy * sp * sr + cy * cr; R[..., 1, 2] = sy * sp * cr - cy * sr
    R[..., 2, 0] = -sp;     R[..., 2, 1] = cp * sr;                R[..., 2, 2] = cp * cr
    return R

def arr(row, col):
    return np.asarray(row[col + ".values"]).reshape(row[col + ".shape"])

def decode(seg, force=False, sides=True):

    os.makedirs(CACHE, exist_ok=True)
    cp = f"{CACHE}/{seg}{'' if sides else '_top'}.npz"
    if os.path.exists(cp) and not force:
        d = dict(np.load(cp))
        if "inten" in d:
            return d
        try:
            return decode(seg, force=True, sides=sides)
        except Exception as e:
            print(f"waymo_lidar: re-decode of {seg} for intensity failed ({e}); using cache without intensity")
            return d
    calt = pd.read_parquet(f"{RAW}/lidar_calibration/{seg}.parquet").set_index("key.laser_name")
    CC = "[LiDARCalibrationComponent]."
    vp = pd.read_parquet(f"{RAW}/vehicle_pose/{seg}.parquet").sort_values("key.frame_timestamp_micros")
    ts = vp["key.frame_timestamp_micros"].astype(np.int64).to_numpy()
    vpose = {int(t): np.asarray(v, float).reshape(4, 4) for t, v in
             zip(ts, vp["[VehiclePoseComponent].world_from_vehicle.transform"])}
    fidx = {int(t): i for i, t in enumerate(ts)}
    filt = [("key.laser_name", "=", TOP)]
    lasers = [TOP] + ([2, 3, 4, 5] if sides else [])
    seg_t = pd.read_parquet(f"{RAW}/lidar_segmentation/{seg}.parquet", filters=filt).set_index("key.frame_timestamp_micros")
    pose_t = pd.read_parquet(f"{RAW}/lidar_pose/{seg}.parquet", filters=filt).set_index("key.frame_timestamp_micros")
    pf = pq.ParquetFile(f"{RAW}/lidar/{seg}.parquet")
    out = dict(xyz=[], lab=[], fr=[], ret=[], las=[], toprow=[], inten=[])
    for b in pf.iter_batches(batch_size=16):
        df = b.to_pandas()
        df = df[df["key.laser_name"].isin(lasers)]
        for _, row in df.iterrows():
            t = int(row["key.frame_timestamp_micros"]); las = int(row["key.laser_name"])
            if t not in fidx:
                continue
            H, W = row[LC + "range_image_return1.shape"][:2]
            cal = calt.loc[las]
            ext = np.asarray(cal[CC + "extrinsic.transform"], float).reshape(4, 4)
            bi = cal[CC + "beam_inclination.values"]
            if bi is not None and len(bi) == H:
                incl = np.asarray(bi, float)[::-1]
            else:
                lo_, hi_ = cal[CC + "beam_inclination.min"], cal[CC + "beam_inclination.max"]
                incl = (lo_ + (np.arange(H) + 0.5) / H * (hi_ - lo_))[::-1]
            az_corr = np.arctan2(ext[1, 0], ext[0, 0])
            ratios = (np.arange(W, 0, -1) - 0.5) / W
            az = (ratios * 2 - 1) * np.pi - az_corr
            ca, sa = np.cos(az)[None, :], np.sin(az)[None, :]
            ci, si = np.cos(incl)[:, None], np.sin(incl)[:, None]
            pose = arr(pose_t.loc[t], PC + "range_image_return1") if (las == TOP and t in pose_t.index) else None
            rows = np.broadcast_to(np.arange(H)[:, None], (H, W))
            for ri, rk in ((1, "range_image_return1"), (2, "range_image_return2")):
                img = arr(row, LC + rk)
                rng = img[..., 0]
                ok = rng > 0
                x = rng * ci * ca; y = rng * ci * sa; z = rng * si * np.ones_like(ca)
                p = np.stack([x[ok], y[ok], z[ok]], 1)
                pv = p @ ext[:3, :3].T + ext[:3, 3]
                if pose is not None:
                    pp = pose[ok]
                    good = np.abs(pp[:, 3:]).sum(1) > 0
                    Rp = rpy_to_R(pp[:, 0], pp[:, 1], pp[:, 2])
                    pw = np.einsum("nij,nj->ni", Rp, pv) + pp[:, 3:]
                    Vf = vpose[t]
                    pw[~good] = pv[~good] @ Vf[:3, :3].T + Vf[:3, 3]
                else:
                    Vf = vpose[t]; pw = pv @ Vf[:3, :3].T + Vf[:3, 3]
                if las == TOP and t in seg_t.index:
                    lab = arr(seg_t.loc[t], SC + rk)[..., 1][ok].astype(np.int8)
                else:
                    lab = np.full(ok.sum(), -1, np.int8)
                out["xyz"].append(pw); out["lab"].append(lab); out["inten"].append(img[..., 1][ok].astype(np.float32))
                out["fr"].append(np.full(ok.sum(), fidx[t], np.int16)); out["ret"].append(np.full(ok.sum(), ri, np.int8))
                out["las"].append(np.full(ok.sum(), las, np.int8)); out["toprow"].append(rows[ok] < 2)
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["ts"] = ts
    np.savez(cp, **res)
    return res

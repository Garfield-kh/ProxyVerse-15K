

import io, json, os, sys, time
import numpy as np, cv2, pyarrow.parquet as pq
cv2.setNumThreads(4)
P = (__import__('os').environ['V2B_PROJ']); LB = __import__('os').environ.get('PV_SEQ_LABELS') or P + '/labels/_seqrun_v19'   # sequence label packs (ad/gold/up sequence build)
W = f"{P}/data/waymo"; OUT = (__import__("os").environ.get("MV_ROOT") or f"{P}/labels/_multiview_v24") + "/waymo"
NAMES = {1: "FRONT", 2: "FRONT_LEFT", 3: "FRONT_RIGHT", 4: "SIDE_LEFT", 5: "SIDE_RIGHT"}
Mcv = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.]])
C = "[CameraCalibrationComponent]."; I = "[CameraImageComponent]."

def one(seg):
    t0 = time.time(); od = f"{OUT}/{seg}"; lab_d = f"{LB}/waymo/{seg}"
    if os.path.exists(f"{od}/cameras_mv.json"):
        print("skip", seg); return
    lab = json.load(open(f"{lab_d}/cameras.json")); meta = json.load(open(f"{lab_d}/meta.json"))
    off = np.array(meta["world_origin_offset"], float)
    cal = pq.read_table(f"{W}/camera_calibration/{seg}.parquet").to_pandas()
    ci = pq.read_table(f"{W}/camera_image/{seg}.parquet", columns=["key.frame_timestamp_micros", "key.camera_name", I + "image", I + "pose.transform", I + "pose_timestamp"]).to_pandas()
    rows = {(int(r["key.frame_timestamp_micros"]), int(r["key.camera_name"])): r for _, r in ci.iterrows()}
    res = dict(seq=seg, dataset="waymo", n_frames=len(lab), cams={},
               convention="c2w = camera-to-world, OpenCV axes (x right, y down, z forward); world = label world of labels/waymo/<seg>/cameras.json and the gold scene.json frames (Waymo world minus world_origin_offset, z up, metres)",
               pose_chain="image_pose(world_from_vehicle at image time) @ camera_calibration.extrinsic (cam->vehicle, Waymo cam axes) @ Mcv(waymo cam->OpenCV), translation - world_origin_offset",
               undistort="cv2.initUndistortRectifyMap(K, dist(k1,k2,p1,p2,k3), newK=K) per camera, same as labels frames",
               frame_index="f = label front frame index (labels/waymo/<seg>/frames/{f:05d}.jpg); every camera row comes from the same Waymo frame (key.frame_timestamp_micros = src_ts)",
               src="data/waymo/{camera_image,camera_calibration} v2 parquet", made=time.strftime("%Y-%m-%d %H:%M:%S"))
    chk = []
    for _, c in cal.iterrows():
        cn = int(c["key.camera_name"]); name = NAMES[cn]
        K = np.array([[c[C + "intrinsic.f_u"], 0, c[C + "intrinsic.c_u"]], [0, c[C + "intrinsic.f_v"], c[C + "intrinsic.c_v"]], [0, 0, 1]], float)
        dist = np.array([c[C + "intrinsic." + k] for k in ("k1", "k2", "p1", "p2", "k3")], float)
        Wd, Hd = int(c[C + "width"]), int(c[C + "height"]); ext = np.array(c[C + "extrinsic.transform"]).reshape(4, 4)
        mx, my = cv2.initUndistortRectifyMap(K, dist, None, K, (Wd, Hd), cv2.CV_32FC1)
        cd = f"{od}/cams/{name}"; os.makedirs(f"{od}/cams", exist_ok=True)
        if name == "FRONT":
            if not os.path.lexists(cd):
                os.symlink(os.path.relpath(f"{lab_d}/frames", f"{od}/cams"), cd)
        else:
            os.makedirs(cd, exist_ok=True)
        fr = []
        for f, lc in enumerate(lab):
            ts = int(lc["src_ts"]); r = rows.get((ts, cn))
            if r is None:
                fr.append(dict(f=f, src_ts=ts, missing=True)); continue
            c2w = np.array(r[I + "pose.transform"]).reshape(4, 4) @ ext @ Mcv; c2w[:3, 3] -= off
            pts = float(r[I + "pose_timestamp"])
            fr.append(dict(f=f, src_ts=ts, pose_ts=pts, dt_s=round(pts - ts / 1e6, 6), c2w=c2w.tolist()))
            if name == "FRONT":
                L = np.array(lc["c2w"]); chk.append(float(np.abs(L - c2w).max()))
            else:
                im = cv2.imdecode(np.frombuffer(r[I + "image"], np.uint8), cv2.IMREAD_COLOR)
                assert im.shape[:2] == (Hd, Wd), (im.shape, Wd, Hd)
                cv2.imwrite(f"{cd}/{f:05d}.jpg", cv2.remap(im, mx, my, cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        res["cams"][name] = dict(waymo_id=cn, W=Wd, H=Hd, K=K.tolist(), dist=dist.tolist(), extrinsic_cam_to_vehicle_waymo_axes=ext.tolist(),
                                 n_ok=sum(1 for x in fr if not x.get("missing")), frames=fr)
    res["front_check_max_abs_vs_label"] = max(chk) if chk else None
    json.dump(res, open(f"{od}/cameras_mv.json.tmp", "w")); os.replace(f"{od}/cameras_mv.json.tmp", f"{od}/cameras_mv.json")
    print("done", seg, len(lab), {k: v["n_ok"] for k, v in res["cams"].items()}, "front_chk", res["front_check_max_abs_vs_label"], round(time.time() - t0), "s", flush=True)

if __name__ == "__main__":
    for s in sys.argv[1:]:
        try:
            one(s)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAIL", s, e, flush=True)

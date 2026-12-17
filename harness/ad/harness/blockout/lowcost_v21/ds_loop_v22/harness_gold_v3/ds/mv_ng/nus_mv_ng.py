

import json, os, sys, time
import numpy as np
P = (__import__('os').environ['V2B_PROJ']); LB = __import__('os').environ.get('PV_SEQ_LABELS') or P + '/labels/_seqrun_v19'   # sequence label packs (ad/gold/up sequence build)
OUT = (__import__("os").environ.get("MV_ROOT") or f"{P}/labels/_multiview_v24") + "/nuscenes"; IMG = f"{P}/data/nuscenes/_multicam"
CH = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_BACK"]
S = json.load(open(f"{OUT}/_nus_meta_subset.json"))["scenes"]

def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def Tm(t, q):
    M = np.eye(4); M[:3, :3] = q2R(q); M[:3, 3] = t; return M

def raw_c2w(x, off):
    M = Tm(x["ego_t"], x["ego_q"]) @ Tm(x["cs_t"], x["cs_q"]); M[:3, 3] -= off; return M

def one(sc):
    t0 = time.time(); od = f"{OUT}/{sc}"; lab_d = f"{LB}/nuscenes/{sc}"
    if os.path.exists(f"{od}/cameras_mv.json"):
        print("skip", sc); return
    lab = json.load(open(f"{lab_d}/cameras.json")); meta = json.load(open(f"{lab_d}/meta.json")); off = np.array(meta["world_origin_offset"], float)
    front = {x["ts"]: x for x in S[sc]["CAM_FRONT"]}
    Tf, fts = [], []
    for c in lab:
        x = front[int(c["src_ts"])]; Tf.append(np.array(c["c2w"]) @ np.linalg.inv(raw_c2w(x, off))); fts.append(int(c["src_ts"]))
    res = dict(seq=sc, dataset="nuscenes", n_frames=len(lab), cams={},
               convention="c2w = camera-to-world, OpenCV axes (x right, y down, z forward); world = label world of labels/nuscenes/<scene>/cameras.json and the gold scene.json frames (global minus world_origin_offset, per-frame zfix applied, z up, metres)",
               pose_chain="c2w = T_f @ (ego_pose(t_cam) @ calibrated_sensor - offset), T_f = label_front_c2w(f) @ inv(raw_front_c2w(f)) carries the zfix; FRONT reproduces the label exactly",
               undistort="none (nuScenes images already undistorted)",
               frame_index="f = label front frame index (labels/nuscenes/<scene>/frames/{f:05d}.jpg); other channels: nearest-timestamp sample_data of that channel, dt_s = t_cam - t_front",
               src="data/nuscenes/trainval/v1.0-trainval metadata + data/nuscenes/_multicam (from downloads/*_blobs_camera.tgz)", made=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(f"{od}/cams", exist_ok=True); chk = []; nmiss_img = 0
    for ch in CH:
        xs = S[sc].get(ch, []); ts = np.array([x["ts"] for x in xs], np.int64); cd = f"{od}/cams/{ch}"
        if ch == "CAM_FRONT":
            if not os.path.lexists(cd):
                os.symlink(os.path.relpath(f"{lab_d}/frames", f"{od}/cams"), cd)
        else:
            os.makedirs(cd, exist_ok=True)
        fr = []
        for f, t in enumerate(fts):
            if len(ts) == 0:
                fr.append(dict(f=f, src_ts=t, missing=True)); continue
            i = int(np.argmin(np.abs(ts - t))); x = xs[i]
            c2w = Tf[f] @ raw_c2w(x, off)
            fr.append(dict(f=f, src_ts=t, cam_ts=x["ts"], dt_s=round((x["ts"] - t) / 1e6, 6), key=x["key"], token=x["token"], file=x["file"], c2w=c2w.tolist()))
            if ch == "CAM_FRONT":
                chk.append(float(np.abs(c2w - np.array(lab[f]["c2w"])).max()))
            else:
                src = f"{IMG}/{x['file']}"; dst = f"{cd}/{f:05d}.jpg"
                if not os.path.exists(src):
                    nmiss_img += 1; fr[-1]["img_missing"] = True; continue
                if not os.path.lexists(dst):
                    os.symlink(os.path.relpath(src, cd), dst)
        dts = [abs(r["dt_s"]) for r in fr if "dt_s" in r]
        res["cams"][ch] = dict(W=xs[0]["W"] if xs else None, H=xs[0]["H"] if xs else None, K=xs[0]["K"] if xs else None,
                               cs_t=xs[0]["cs_t"] if xs else None, cs_q_wxyz=xs[0]["cs_q"] if xs else None,
                               n_ok=sum(1 for r in fr if not r.get("missing") and not r.get("img_missing")), max_abs_dt_s=max(dts) if dts else None,
                               n_dup=len(fr) - len({r.get("token") for r in fr}), frames=fr)
    res["front_check_max_abs_vs_label"] = max(chk); res["n_img_missing"] = nmiss_img
    json.dump(res, open(f"{od}/cameras_mv.json.tmp", "w")); os.replace(f"{od}/cameras_mv.json.tmp", f"{od}/cameras_mv.json")
    print("done", sc, len(lab), {k: (v["n_ok"], round(v["max_abs_dt_s"] or -1, 3), v["n_dup"]) for k, v in res["cams"].items()}, "front_chk", res["front_check_max_abs_vs_label"],
          "img_missing", nmiss_img, round(time.time() - t0, 1), "s", flush=True)

if __name__ == "__main__":
    for s in (sys.argv[1:] or sorted(S)):
        try:
            one(s)
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAIL", s, e, flush=True)

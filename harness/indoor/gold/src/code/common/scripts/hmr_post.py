

import os, sys, json, glob, argparse
import numpy as np, torch, smplx, cv2
from scipy.spatial.transform import Rotation as Rot, Slerp

P = (__import__('os').environ['V2B_PROJ'])
JN = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
      "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
      "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
      "left_hand", "right_hand"]
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SMPLX_TO_SMPL24 = list(range(22)) + [28, 43]
POSE_SOURCE = ("Multi-HMR (naver/multi-hmr, checkpoint multiHMR_896_L from HF naver/multiHMR_896_L, "
               "sha256 c1b55933...; SMPL-X neutral FK with zero betas, joints 0-21 + middle1 as hands); "
               "run on perspective-centred virtual-camera crops (3x GT box height >=448 px, plus a 4x/>=224 px pass; better head match kept) around projected GT boxes, matched by 2D head keypoint; body pose + root pitch/roll "
               "from the model, yaw/position/height from GT boxes; quaternion Gaussian smoothing sigma=1 frame, "
               "gaps<=3 frames slerp-filled")

MAX_MATCH = 0.3
MIN_SCORE = 0.15
SIGMA = 1.0
MAXGAP = 3

def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def yaw_of(R):
    f = R[:, 2]
    return np.arctan2(f[1], f[0])

def box_info(b):
    R = np.array(b["R"]); s = np.array(b["size"]); c = np.array(b["center"])
    v = int(np.argmax(np.abs(R[2])))
    h = s[v]
    up = R[:, v] * np.sign(R[2, v])
    bottom = c - up * h / 2
    x = R[:, 0]
    return c, h, bottom, np.arctan2(x[1], x[0])

def gauss_smooth_quats(Q, sigma):

    T = Q.shape[0]
    Q = Q.copy()
    for t in range(1, T):
        d = (Q[t] * Q[t - 1]).sum(-1) < 0
        Q[t, d] *= -1
    if sigma <= 0 or T == 1:
        return Q
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    out = np.zeros_like(Q)
    for t in range(T):
        lo, hi = max(0, t - r), min(T, t + r + 1)
        w = k[lo - t + r:hi - t + r]
        out[t] = (Q[lo:hi] * w[:, None, None]).sum(0) / w.sum()
    return out / np.linalg.norm(out, axis=-1, keepdims=True)

class FK:
    def __init__(self):
        self.m = smplx.create(f"{P}/ckpt", "smplx", gender="neutral", use_pca=False, flat_hand_mean=True, num_betas=10)

    def __call__(self, Rroot, Rbody):

        N = Rroot.shape[0]
        out_j, out_v = [], []
        for i in range(0, N, 256):
            go = torch.tensor(Rot.from_matrix(Rroot[i:i + 256]).as_rotvec(), dtype=torch.float32)
            bp = torch.tensor(Rot.from_matrix(Rbody[i:i + 256].reshape(-1, 3, 3)).as_rotvec().reshape(-1, 63), dtype=torch.float32)
            n = go.shape[0]
            with torch.no_grad():
                o = self.m(global_orient=go, body_pose=bp, betas=torch.zeros(n, 10),
                           left_hand_pose=torch.zeros(n, 45), right_hand_pose=torch.zeros(n, 45),
                           jaw_pose=torch.zeros(n, 3), leye_pose=torch.zeros(n, 3), reye_pose=torch.zeros(n, 3),
                           expression=torch.zeros(n, 10))
            j = o.joints.numpy(); v = o.vertices.numpy()
            pel = j[:, :1]
            out_j.append(j[:, SMPLX_TO_SMPL24] - pel); out_v.append(v - pel)
        return np.concatenate(out_j), np.concatenate(out_v)

def anchor(J, V, b):
    c, h, bottom, _ = box_info(b)
    zmin, zmax = V[:, 2].min(), V[:, 2].max()
    s = h / (zmax - zmin)
    J = J * s
    off = np.array([c[0], c[1], bottom[2] - zmin * s])
    return J + off

def load_raw(raw_dir, name):
    fs = sorted(glob.glob(f"{raw_dir}/{name}_g*.npz")) + sorted(glob.glob(f"{raw_dir}/{name}_small_g*.npz"))
    D = [np.load(f, allow_pickle=True) for f in fs]
    keys = [k for k in D[0].files if k != "stats"]
    out = {k: np.concatenate([d[k] for d in D if len(d["oid"])]) for k in keys}
    return out, json.loads(str(D[0]["stats"]))

def process(scene_dir, raw_dir, fk):
    s = json.load(open(f"{scene_dir}/scene.json"))
    name = os.path.basename(scene_dir.rstrip("/"))
    R, stats = load_raw(raw_dir, name)
    c2w = np.array([f["c2w"] for f in s["frames"]])
    boxes = {o["id"]: {b["frame"]: b for b in o["boxes"] if b["frame"] >= 0} for o in s["objects"] if o.get("kind") == "human"}
    good = (R["match"] <= MAX_MATCH) & (R["score"] >= MIN_SCORE)
    log = dict(crops_run=int(stats["ok"]), boxes_total=int(stats["total"]), detected=int(len(R["oid"])),
               reliable=int(good.sum()), yaw_gt60=0, filled=0)
    dets = {}
    for i in np.where(good)[0]:
        d = dets.setdefault(R["oid"][i], {}); f = int(R["frame"][i])
        if f not in d or R["match"][i] < R["match"][d[f]]:
            d[f] = i
    log["reliable"] = int(sum(len(v) for v in dets.values()))
    log.pop("detected")
    result, base = {}, {}
    yaw_diffs = []
    for oid, fd in dets.items():
        fr = sorted(fd)

        Q = {}
        for f in fr:
            rv = R["rotvec"][fd[f]]
            Rc = Rot.from_rotvec(rv[0]).as_matrix()
            Rw = c2w[f, :3, :3] @ Rc
            gy = box_info(boxes[oid][f])[3]
            d = (gy - yaw_of(Rw) + np.pi) % (2 * np.pi) - np.pi
            yaw_diffs.append(abs(np.degrees(d)))
            Rw = rotz(d) @ Rw
            Q[f] = np.concatenate([Rot.from_matrix(Rw).as_quat()[None], Rot.from_rotvec(rv[1:22]).as_quat()], 0)

        allf = list(fr)
        for a, b in zip(fr[:-1], fr[1:]):
            if 1 < b - a <= MAXGAP + 1 and all(g in boxes[oid] for g in range(a + 1, b)):
                for g in range(a + 1, b):
                    w = (g - a) / (b - a)
                    q = np.stack([Slerp([0, 1], Rot.from_quat([Q[a][j], Q[b][j]]))(w).as_quat() for j in range(22)])
                    Q[g] = q; allf.append(g); log["filled"] += 1
        allf = sorted(allf)

        runs, cur = [], [allf[0]]
        for f in allf[1:]:
            if f == cur[-1] + 1:
                cur.append(f)
            else:
                runs.append(cur); cur = [f]
        runs.append(cur)
        for run in runs:
            Qs = gauss_smooth_quats(np.stack([Q[f] for f in run]), SIGMA)
            M = Rot.from_quat(Qs.reshape(-1, 4)).as_matrix().reshape(len(run), 22, 3, 3)
            J, V = fk(M[:, 0], M[:, 1:])
            for k, f in enumerate(run):
                result.setdefault(oid, {})[str(f)] = np.round(anchor(J[k], V[k], boxes[oid][f]), 4).tolist()
    yd = np.array(yaw_diffs)
    log["yaw_gt60"] = int((yd > 60).sum()); log["yaw_median_deg"] = float(np.median(yd)) if len(yd) else None
    log["pose_frames"] = int(sum(len(v) for v in result.values()))
    log["persons_with_pose"] = len(result); log["persons_total"] = len(boxes)
    return s, result, log

def neutral_baseline(fk, b):
    _, _, _, gy = box_info(b)
    Rw = rotz(gy) @ np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    Rw = rotz(gy - yaw_of(Rw)) @ Rw
    body = np.tile(np.eye(3), (1, 21, 1, 1))
    body[0, 15] = Rot.from_euler("z", -1.2).as_matrix()
    body[0, 16] = Rot.from_euler("z", 1.2).as_matrix()
    J, V = fk(Rw[None], body)
    return anchor(J[0], V[0], b)

WAYMO2SMPL = {5: 16, 6: 18, 7: 20, 8: 1, 9: 4, 10: 7, 13: 17, 14: 19, 15: 21, 16: 2, 17: 5, 18: 8, 20: 15}

def validate_waymo(s, result, scene_dir, fk):
    import pandas as pd
    seg = os.path.basename(scene_dir.rstrip("/"))
    raw = f"{P}/data/waymo"
    hk = pd.read_parquet(f"{raw}/lidar_hkp/{seg}.parquet")
    vp = pd.read_parquet(f"{raw}/vehicle_pose/{seg}.parquet").set_index("key.frame_timestamp_micros")[
        "[VehiclePoseComponent].world_from_vehicle.transform"]
    origin = np.array(s["world_origin_offset"])
    ts2f = {int(os.path.basename(f["image"]).split(".")[0]): i for i, f in enumerate(s["frames"])}
    boxes = {o["id"]: {b["frame"]: b for b in o["boxes"]} for o in s["objects"] if o.get("kind") == "human"}
    K = "[LiDARHumanKeypointsComponent].lidar_keypoints[*]."
    errs, berrs, perj = [], [], {}
    n_hkp = 0
    for _, r in hk.iterrows():
        t = int(r["key.frame_timestamp_micros"]); oid = r["key.laser_object_id"]
        if t not in ts2f:
            continue
        f = ts2f[t]
        n_hkp += 1
        if oid not in result or str(f) not in result[oid]:
            continue
        W = np.array(vp[t]).reshape(4, 4)
        X = np.stack([r[K + "keypoint_3d.location_m.x"], r[K + "keypoint_3d.location_m.y"], r[K + "keypoint_3d.location_m.z"]], 1)
        X = X @ W[:3, :3].T + W[:3, 3] - origin
        J = np.array(result[oid][str(f)]); B = neutral_baseline(fk, boxes[oid][f])
        for ty, x in zip(r[K + "type"], X):
            if int(ty) in WAYMO2SMPL:
                j = WAYMO2SMPL[int(ty)]
                e = np.linalg.norm(J[j] - x); errs.append(e); berrs.append(np.linalg.norm(B[j] - x))
                perj.setdefault(JN[j], []).append(e)
    return dict(hkp_rows_in_scene=n_hkp, matched_joints=len(errs),
                mpjpe_cm=float(np.mean(errs) * 100) if errs else None,
                baseline_neutral_standing_cm=float(np.mean(berrs) * 100) if berrs else None,
                per_joint_cm={k: round(float(np.mean(v) * 100), 1) for k, v in perj.items()})

BONES = [(c, p) for c, p in enumerate(PARENTS) if p >= 0]

def draw_sheet(s, result, scene_dir, out, nrows=6):
    cnt = {}
    for oid, d in result.items():
        for f in d:
            cnt[int(f)] = cnt.get(int(f), 0) + 1
    if not cnt:
        return
    fs = sorted(cnt, key=lambda f: -cnt[f])
    pick = []
    for f in fs:
        if all(abs(f - g) > 15 for g in pick):
            pick.append(f)
        if len(pick) == nrows:
            break
    rows = []
    for f in sorted(pick):
        fr = s["frames"][f]
        img = cv2.imread(os.path.join(scene_dir, fr["image"]))
        w2c = np.linalg.inv(np.array(fr["c2w"])); K = np.array(fr["K"])
        crops = []
        lw = max(2, img.shape[1] // 700)
        items = []
        for oid, d in result.items():
            if str(f) not in d:
                continue
            J = np.array(d[str(f)]); Xc = J @ w2c[:3, :3].T + w2c[:3, 3]
            uv = Xc[:, :2] / Xc[:, 2:3] @ K[:2, :2].T + K[:2, 2]
            items.append(uv)
            for c, p in BONES:
                col = (0, 0, 255) if JN[c].startswith("left") else (255, 128, 0) if JN[c].startswith("right") else (0, 255, 0)
                cv2.line(img, tuple(np.int32(uv[c])), tuple(np.int32(uv[p])), col, lw, cv2.LINE_AA)
        for uv in sorted(items, key=lambda u: -(u[:, 1].max() - u[:, 1].min()))[:12]:
            x0, y0 = uv.min(0); x1, y1 = uv.max(0)
            hgt = max(y1 - y0, 20); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            S = 1.4 * hgt
            a, b_ = int(max(cy - S / 2, 0)), int(min(cy + S / 2, img.shape[0]))
            l, r_ = int(max(cx - S / 2, 0)), int(min(cx + S / 2, img.shape[1]))
            c = img[a:b_, l:r_]
            if c.size:
                crops.append(cv2.resize(c, (240, 240)))
        full = cv2.resize(img, (720, int(720 * img.shape[0] / img.shape[1])))
        Hh = max(full.shape[0], 240)
        full = cv2.copyMakeBorder(full, 0, Hh - full.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(full, f"frame {f}  n={cnt[f]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        Hh = max(Hh, 480)
        full = cv2.copyMakeBorder(full, 0, Hh - full.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        strip = np.zeros((Hh, 240 * 6, 3), np.uint8)
        for k, c in enumerate(crops):
            r, q = divmod(k, 6)
            strip[240 * r:240 * (r + 1), 240 * q:240 * (q + 1)] = c
        rows.append(np.concatenate([full, strip], 1))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True); ap.add_argument("--raw", required=True)
    ap.add_argument("--sheet"); ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    fk = FK()
    s, result, log = process(a.scene, a.raw, fk)
    if "waymo" in a.scene:
        log["hkp_validation"] = validate_waymo(s, result, a.scene, fk)
    print(json.dumps(log, indent=1))
    if a.write:
        json.dump(dict(pose_source=POSE_SOURCE, joint_names=JN, parents=PARENTS, coords="world (scene.json frame, z-up, m)",
                       stats=log, objects=result), open(f"{a.scene}/poses.json", "w"))
    if a.sheet:
        draw_sheet(s, result, a.scene, a.sheet)

if __name__ == "__main__":
    main()

"""Step 3 (CPU): Multi-HMR raw crops -> GT-box-anchored world skeletons (SMPL 24 joints) -> humans_pose.json.
Recipe adapted from code/common/scripts/hmr_post.py: body pose + root pitch/roll from the model,
position/height from the GT 3D box, yaw from the model or from the GT box (calibrated), quaternion smoothing.

python pose_post.py --ds waymo --clips LIST.txt [--shard i --nshard n] --calib labels/_pose_v15/calib/calib.json --write
"""
import os, sys, json, argparse
import numpy as np, torch, smplx, cv2
from scipy.spatial.transform import Rotation as Rot, Slerp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_common import *

JN = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
      "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
      "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
      "left_hand", "right_hand"]
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SMPLX_TO_SMPL24 = list(range(22)) + [28, 43]
MAX_MATCH, MIN_SCORE, MAXGAP = 0.3, 0.15, 3


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def yaw_of(R):
    f = R[:, 2]
    return np.arctan2(f[1], f[0])


def box_info(b):
    R = np.array(b["R"]); s = np.array(b["size"]); c = np.array(b["center"])
    v = int(np.argmax(np.abs(R[2])))
    h = s[v]; up = R[:, v] * np.sign(R[2, v])
    return c, h, c - up * h / 2, np.arctan2(R[1, 0], R[0, 0])


def gauss_smooth_quats(Q, sigma):
    Q = Q.copy()
    for t in range(1, len(Q)):
        Q[t, (Q[t] * Q[t - 1]).sum(-1) < 0] *= -1
    if sigma <= 0 or len(Q) == 1:
        return Q
    r = int(np.ceil(3 * sigma)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    out = np.zeros_like(Q)
    for t in range(len(Q)):
        lo, hi = max(0, t - r), min(len(Q), t + r + 1)
        w = k[lo - t + r:hi - t + r]
        out[t] = (Q[lo:hi] * w[:, None, None]).sum(0) / w.sum()
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


class FK:
    def __init__(self):
        self.m = smplx.create(f"{P}/ckpt", "smplx", gender="neutral", use_pca=False, flat_hand_mean=True, num_betas=10)

    def __call__(self, Rroot, Rbody):
        oj, ov = [], []
        for i in range(0, len(Rroot), 256):
            go = torch.tensor(Rot.from_matrix(Rroot[i:i + 256]).as_rotvec(), dtype=torch.float32)
            bp = torch.tensor(Rot.from_matrix(Rbody[i:i + 256].reshape(-1, 3, 3)).as_rotvec().reshape(-1, 63), dtype=torch.float32)
            n = go.shape[0]
            with torch.no_grad():
                o = self.m(global_orient=go, body_pose=bp, betas=torch.zeros(n, 10), left_hand_pose=torch.zeros(n, 45),
                           right_hand_pose=torch.zeros(n, 45), jaw_pose=torch.zeros(n, 3), leye_pose=torch.zeros(n, 3),
                           reye_pose=torch.zeros(n, 3), expression=torch.zeros(n, 10))
            j = o.joints.numpy(); v = o.vertices.numpy(); pel = j[:, :1]
            oj.append(j[:, SMPLX_TO_SMPL24] - pel); ov.append((v - pel)[:, :, 2])
        return np.concatenate(oj), np.concatenate(ov)


def anchor(J, Vz, b):
    c, h, bottom, _ = box_info(b)
    zmin, zmax = Vz.min(), Vz.max()
    s = h / (zmax - zmin)
    off = np.array([c[0], c[1], bottom[2] - zmin * s])
    return J * s + off, s, off


def neutral_rot(gy):
    Rw = rotz(gy) @ np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    Rw = rotz(gy - yaw_of(Rw)) @ Rw
    body = np.tile(np.eye(3), (21, 1, 1))
    body[15] = Rot.from_euler("z", -1.2).as_matrix(); body[16] = Rot.from_euler("z", 1.2).as_matrix()
    return Rw, body


def neutral_joints(fk, boxes):
    """A-pose standing person facing the GT box heading (what an H0 person would be drawn as)."""
    if not boxes:
        return []
    Rs = [neutral_rot(box_info(b)[3]) for b in boxes]
    J, Vz = fk(np.stack([r[0] for r in Rs]), np.stack([r[1] for r in Rs]))
    return [anchor(J[i], Vz[i], b)[0] for i, b in enumerate(boxes)]


def load_raw(ds, clip):
    p = f'{OUT}/{os.environ.get("POSE_RAW", "raw")}/{ds}/{clip}.npz'
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def process(ds, clip, fk, yaw_src='box', sigma=1.0, keep=None, feats=None):
    """keep(oid, f, featdict, raw_i) -> bool decides which detections are used (filter).
    Returns {oid: {f: dict(J=24x3 world, rv_root_world, body_rv(21x3), scale, transl, filled, det_i)}}, log"""
    d = f'{LB}/{ds}/{clip}'
    R = load_raw(ds, clip)
    if R is None or len(R['oid']) == 0:
        return {}, dict(n_det=0)
    cams = jload(f'{d}/cameras.json')
    c2w = np.array([c['c2w'] for c in cams])
    objs = {o['id']: o for o in human_objects(jload(f'{d}/objects.json'))}
    boxes = {oid: {b['f']: b for b in o['track'] if b['f'] >= 0} for oid, o in objs.items()}
    if feats is None:
        feats = jload(f'{OUT}/feats/{ds}/{clip}.json')['persons']
    good = (R['match'] <= MAX_MATCH) & (R['score'] >= MIN_SCORE)
    dets = {}
    for i in np.where(good)[0]:
        oid, f = int(R['oid'][i]), int(R['frame'][i])
        ft = feats.get(str(oid), {}).get(str(f))
        if keep is not None and not keep(oid, f, ft, i):
            continue
        dets.setdefault(oid, {})[f] = i
    log = dict(n_det=int(len(R['oid'])), n_good=int(good.sum()), n_kept=int(sum(len(v) for v in dets.values())), filled=0)
    result = {}
    for oid, fd in dets.items():
        fr = sorted(fd)
        Q = {}
        for f in fr:
            rv = R['rotvec'][fd[f]].astype(np.float64)
            Rw = c2w[f, :3, :3] @ Rot.from_rotvec(rv[0]).as_matrix()
            if yaw_src == 'box':
                gy = box_info(boxes[oid][f])[3]
                dlt = (gy - yaw_of(Rw) + np.pi) % (2 * np.pi) - np.pi
                Rw = rotz(dlt) @ Rw
            elif yaw_src == 'box_axis':  # box heading is ambiguous by 180 deg for people: snap model yaw to nearer of +-heading
                gy = box_info(boxes[oid][f])[3]
                d1 = (gy - yaw_of(Rw) + np.pi) % (2 * np.pi) - np.pi
                d2 = (gy + np.pi - yaw_of(Rw) + np.pi) % (2 * np.pi) - np.pi
                Rw = rotz(d1 if abs(d1) < abs(d2) else d2) @ Rw
            Q[f] = np.concatenate([Rot.from_matrix(Rw).as_quat()[None], Rot.from_rotvec(rv[1:22]).as_quat()], 0)
        allf = list(fr); filled = set()
        for a, b in zip(fr[:-1], fr[1:]):
            if 1 < b - a <= MAXGAP + 1 and all(g in boxes[oid] for g in range(a + 1, b)):
                for g in range(a + 1, b):
                    w = (g - a) / (b - a)
                    Q[g] = np.stack([Slerp([0, 1], Rot.from_quat([Q[a][j], Q[b][j]]))(w).as_quat() for j in range(22)])
                    allf.append(g); filled.add(g)
        log['filled'] += len(filled)
        allf = sorted(allf)
        runs, cur = [], [allf[0]]
        for f in allf[1:]:
            if f == cur[-1] + 1:
                cur.append(f)
            else:
                runs.append(cur); cur = [f]
        runs.append(cur)
        for run in runs:
            Qs = gauss_smooth_quats(np.stack([Q[f] for f in run]), sigma)
            Mx = Rot.from_quat(Qs.reshape(-1, 4)).as_matrix().reshape(len(run), 22, 3, 3)
            J, Vz = fk(Mx[:, 0], Mx[:, 1:])
            for k, f in enumerate(run):
                Jw, s, off = anchor(J[k], Vz[k], boxes[oid][f])
                result.setdefault(oid, {})[f] = dict(
                    J=Jw, rv_root=Rot.from_matrix(Mx[k, 0]).as_rotvec(), body_rv=Rot.from_matrix(Mx[k, 1:]).as_rotvec(),
                    scale=float(s), transl=off, filled=f in filled, det_i=fd.get(f))
    return result, log


def predict_conf(ft, R, i, cal):
    """Calibrated confidence = predicted PCK@0.05h (2D, Waymo camera_hkp) from a logistic model on features."""
    c = cal['conf_model']
    x = dict(log_h=np.log(max(ft['h_px'], 1)), occ=ft['occ'] if ft.get('occ') is not None else 0.0, trunc=ft['trunc'],
             score=float(R['score'][i]) if i is not None else c['mean_score'], match=float(R['match'][i]) if i is not None else c['mean_match'])
    z = c['b0'] + sum(c['w'][k] * x[k] for k in c['w'])
    return float(1 / (1 + np.exp(-z)))


def passes(ft, cal):
    t = cal['thresholds']
    return (ft is not None and ft['h_px'] >= t['h_px_min'] and ft['trunc'] <= t['trunc_max']
            and (ft['occ'] if ft.get('occ') is not None else 1.0) <= t['occ_max'] and ft['dist'] <= t.get('dist_max', 1e9))


def write_clip(ds, clip, fk, cal):
    d = f'{LB}/{ds}/{clip}'
    feats = jload(f'{OUT}/feats/{ds}/{clip}.json')['persons']
    R = load_raw(ds, clip)
    objs = human_objects(jload(f'{d}/objects.json'))
    cams = jload(f'{d}/cameras.json')
    gt_ids, gt_frames = set(), {}
    if os.path.exists(f'{d}/humans.json'):
        for h in jload(f'{d}/humans.json'):
            if 'skeleton' in h:
                gt_ids.add(h['id']); gt_frames[h['id']] = {fr['f'] for fr in h['skeleton']['frames']}
    res, log = process(ds, clip, fk, yaw_src=cal['yaw_src'], sigma=cal['sigma'],
                       keep=lambda oid, f, ft, i: passes(ft, cal), feats=feats) if R is not None else ({}, dict(n_det=0))
    persons = []; n_h1 = n_pf = 0
    for o in objs:
        oid = o['id']; fr_in = feats.get(str(oid), {})
        r = res.get(oid, {})
        frames = []
        for f in sorted(r):
            x = r[f]; ft = fr_in.get(str(f))
            if ft is None:
                continue
            c2w = np.array(cams[f]['c2w']); K = np.array(cams[f]['K']); w2c = np.linalg.inv(c2w)
            Jc = x['J'] @ w2c[:3, :3].T + w2c[:3, 3]
            conf = predict_conf(ft, R, x['det_i'], cal) * (cal.get('filled_conf_factor', 0.8) if x['filled'] else 1.0)
            frames.append(dict(f=f, kp3d_world=np.round(x['J'], 4).tolist(), kp2d=np.round(proj(Jc, K), 1).tolist(),
                               conf=round(conf, 3), filled=x['filled'], gt_kp_frame=f in gt_frames.get(oid, ()),
                               h_px=ft['h_px'], dist=ft['dist'], occ=ft['occ'], trunc=ft['trunc'],
                               smplx=dict(global_orient_world=np.round(x['rv_root'], 5).tolist(),
                                          body_pose=np.round(x['body_rv'], 5).reshape(-1).tolist(),
                                          betas='zeros(10)', scale=round(x['scale'], 4), transl=np.round(x['transl'], 4).tolist())))
        level = 'H1' if frames else 'H0'
        n_h1 += level == 'H1'; n_pf += len(frames)
        persons.append(dict(id=oid, obj_cls=o['cls'], level=level, provenance='model' if frames else None,
                            src='multihmr_896L_crop+gtbox_anchor' if frames else None,
                            has_gt_keypoints=oid in gt_ids,
                            n_frames_box=len(fr_in), n_frames_pose=len(frames),
                            h0_reason=None if frames else _h0_reason(fr_in, cal), frames=frames))
    doc = dict(version='pose_v15', dataset=ds, clip=clip,
               note=('Model keypoints for near persons (provenance=model). GT keypoints stay in humans.json '
                     '(source=dataset_annotation) and are never overwritten. Persons/frames that fail the filter stay H0 '
                     '(box + root trajectory in objects.json, body_pose=unknown).'),
               method=cal['method'], thresholds=cal['thresholds'], yaw_src=cal['yaw_src'], calibration=cal['ref'],
               joint_names=JN, parents=PARENTS,
               coords='labelpack world (z up, m); kp2d = projection into labelpack frames (px); smplx = SMPL-X neutral params, '
                      'joints = FK(global_orient_world, body_pose, betas=0) * scale + transl',
               conf_def=cal['conf_model']['def'],
               summary=dict(n_persons=len(objs), n_H1=n_h1, n_pose_frames=n_pf, **{k: v for k, v in log.items()}),
               persons=persons)
    jdump(doc, f'{d}/humans_pose.json')
    return doc['summary']


def _h0_reason(fr_in, cal):
    if not fr_in:
        return 'never_in_view'
    t = cal['thresholds']
    if max(x['h_px'] for x in fr_in.values()) < t['h_px_min']:
        return 'too_small'
    if not any(passes(x, cal) for x in fr_in.values()):
        return 'occluded_or_truncated'
    return 'no_reliable_detection'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True); ap.add_argument('--clips', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--calib', default=f'{OUT}/calib/calib.json'); ap.add_argument('--skip_done', action='store_true')
    a = ap.parse_args()
    cal = jload(a.calib); fk = FK()
    clips = [c.strip() for c in open(a.clips) if c.strip()][a.shard::a.nshard]
    tot = {}
    for c in clips:
        if os.path.exists(f'{LB}/{a.ds}/{c}/humans_pose.json') and a.skip_done:
            continue
        s = write_clip(a.ds, c, fk, cal)
        print(c, json.dumps(s), flush=True)
    print('POST DONE', a.shard, flush=True)


if __name__ == '__main__':
    main()

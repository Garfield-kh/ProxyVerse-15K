"""Weak-anchor pose v2, step A2 (GPU): Multi-HMR (multiHMR_896_L, same model/crop/det settings as pose/pose_infer.py) on
SpatialVID / DL3DV / Oxford picks that have NO GT person boxes. Crops are centred on the 2D bbox of each pseudo person
instance mask (inst/ png, id = objects.json id), instead of a projected GT 3D box.

python weak_mh_infer.py --list LIST.txt [--hmin 80]  -> labels/_pose_v2_v16/weak/mh_raw/<ds>/<clip>.npz (resumable)
Jobs: person instance-frames with mask-bbox height >= hmin px (full-res) whose bbox does not touch the image border.
"""
import os, sys, json, argparse, time
import numpy as np, cv2, torch
sys.path.insert(0, ((__import__("os").environ['V2B_PROJ'] + '/code/labelpack/pose')))
import pose_infer as PI
from pose_common import P, LB, jload

OUT = os.environ.get('POSE_V2_OUT', f'{LB}/_pose_v2_v16') + '/weak/mh_raw'   # IMPROVE5 svid: env override (default unchanged)
PERSON = ('person', 'rider', 'pedestrian', 'bicyclist')


def inst_boxes(d, meta, pids):
    """{f: [(oid, bb_full(4), area_px_full, touches_border)]} from inst masks."""
    fs = sorted(os.listdir(f'{d}/inst'))
    out = {}
    for fn in fs:
        f = int(fn[:5]); I = cv2.imread(f'{d}/inst/{fn}', cv2.IMREAD_UNCHANGED)
        h, w = I.shape; sx, sy = meta['W'] / w, meta['H'] / h
        for oid in pids:
            m = I == oid
            if m.sum() < 4:
                continue
            ys, xs = np.where(m)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            tb = bool(x0 <= 1 or y0 <= 1 or x1 >= w - 1 or y1 >= h - 1)
            out.setdefault(f, []).append((oid, np.array([x0 * sx, y0 * sy, x1 * sx, y1 * sy]), float(m.sum() * sx * sy), tb))
    return out


def run_clip(model, dev, ds, clip, a):
    d = f'{LB}/{ds}/{clip}'
    meta = jload(f'{d}/meta.json'); cams = jload(f'{d}/cameras.json')
    pids = [o['id'] for o in jload(f'{d}/objects.json') if o.get('cls') in PERSON]
    ib = inst_boxes(d, meta, pids)
    jobs = {}
    for f, L in ib.items():
        for oid, bb, area, tb in L:
            if bb[3] - bb[1] >= a.hmin and not tb:
                jobs.setdefault(f, []).append((oid, bb))
    keys = ("oid", "frame", "score", "match", "ndet", "rotvec", "shape", "j2d_full", "j3d_cam", "transl_pelvis_cam", "box2d")
    rec = {k: [] for k in keys}
    if jobs:
        dl = torch.utils.data.DataLoader(PI.FrameDS(d, cams, jobs), batch_size=None, num_workers=4, collate_fn=lambda x: x)
        queue = []

        def flush():
            if not queue:
                return
            x = torch.from_numpy(np.stack([q[0] for q in queue])).to(dev)
            Kt = torch.from_numpy(np.stack([q[1] for q in queue])).float().to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                hs = PI.forward_batch(model, x, Kt)
            for (_, Kv, bbc, oid, f, bb, Hm, Rv), humans in zip(queue, hs):
                bw, bh = bbc[2] - bbc[0], bbc[3] - bbc[1]
                exp = np.array([(bbc[0] + bbc[2]) / 2, bbc[1] + 0.1 * bh])
                best, bi = 1e9, None
                for hh in humans:
                    loc = hh["loc"].float().cpu().numpy()
                    dd = np.hypot((loc[0] - exp[0]) / bw, (loc[1] - exp[1]) / bh)
                    if dd < best:
                        best, bi = dd, hh
                if bi is None:
                    continue
                hh = bi
                rv = hh["rotvec"][:22].float().cpu().numpy().astype(np.float64).copy()
                rv[0] = cv2.Rodrigues(Rv.T @ cv2.Rodrigues(rv[0])[0])[0].reshape(3)
                j2 = hh["j2d_smplx"][PI.SMPLX_TO_SMPL24].float().cpu().numpy().astype(np.float64)
                hp = np.concatenate([j2, np.ones((len(j2), 1))], 1) @ np.linalg.inv(Hm).T
                j3 = hh["j3d_smplx"][PI.SMPLX_TO_SMPL24].float().cpu().numpy() @ Rv
                tp = hh["transl_pelvis"].float().cpu().numpy().reshape(-1)[:3] @ Rv
                rec["oid"].append(oid); rec["frame"].append(f); rec["score"].append(float(hh["scores"]))
                rec["match"].append(best); rec["ndet"].append(len(humans)); rec["rotvec"].append(rv.astype(np.float32))
                rec["shape"].append(hh["shape"].float().cpu().numpy()); rec["j2d_full"].append((hp[:, :2] / hp[:, 2:]).astype(np.float32))
                rec["j3d_cam"].append(j3.astype(np.float32)); rec["transl_pelvis_cam"].append(tp.astype(np.float32)); rec["box2d"].append(bb)
            queue.clear()

        for items in dl:
            for it in items:
                queue.append(it)
                if len(queue) >= 24:
                    flush()
        flush()
    allbox = [(f, oid, *bb, area, int(tb)) for f, L in ib.items() for oid, bb, area, tb in L]
    o = f'{OUT}/{ds}/{clip}.npz'; os.makedirs(os.path.dirname(o), exist_ok=True)
    np.savez(o + '.tmp.npz', **{k: np.array(v) for k, v in rec.items()}, inst_boxes=np.array(allbox, float).reshape(-1, 8),
             n_jobs=sum(len(v) for v in jobs.values()), hmin=a.hmin)
    os.replace(o + '.tmp.npz', o)
    return sum(len(v) for v in jobs.values()), len(rec['oid'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--list', required=True); ap.add_argument('--hmin', type=float, default=80)
    a = ap.parse_args()
    dev = torch.device('cuda:0'); model = PI.load_model(dev)
    for l in open(a.list):
        if not l.strip():
            continue
        ds, clip = l.split()
        if os.path.exists(f'{OUT}/{ds}/{clip}.npz'):
            continue
        t = time.time(); j, n = run_clip(model, dev, ds, clip, a)
        print(ds, clip, 'jobs', j, 'det', n, f'{time.time()-t:.0f}s', flush=True)
    print('MH DONE', flush=True)


if __name__ == '__main__':
    main()

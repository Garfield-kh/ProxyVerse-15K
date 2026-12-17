"""Step 2 (GPU): Multi-HMR (multiHMR_896_L) on perspective-centred crops around projected GT human boxes.
Adapted from code/common/scripts/hmr_infer.py, reading labelpack directly.

python pose_infer.py --ds waymo --clips LIST.txt --shard i --nshard n [--hmin 40] [--tmax 0.5]
-> labels/_pose_v15/raw/<ds>/<clip>.npz   (resumable: existing files skipped)
Only person-frames with h_px >= hmin and trunc <= tmax (from feats/) are run.
"""
import os, sys, json, argparse, time, types
import numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_common import *

MH = f"{P}/gitclone/multi-hmr"
sys.path.insert(0, MH)
for _m in ("pyrender", "trimesh"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
import utils.constants as C
C.SMPLX_DIR = f"{P}/ckpt"
C.MEAN_PARAMS = f"{P}/ckpt/smplx/smpl_mean_params.npz"
import utils
utils.MEAN_PARAMS = C.MEAN_PARAMS; utils.SMPLX_DIR = C.SMPLX_DIR
_hub_load = torch.hub.load
torch.hub.load = lambda repo, name, *a, **k: _hub_load(f"{P}/gitclone/dinov2", name, *a, source="local", **k)
import blocks.smpl_layer as SL
SL.SMPLX_DIR = C.SMPLX_DIR
import model as M
M.MEAN_PARAMS = C.MEAN_PARAMS
from utils import normalize_rgb

IMG = 896
CROP, MIN_CROP = 3.0, 224.0
LIMIT = 0
SMPLX_TO_SMPL24 = list(range(22)) + [28, 43]


def crop(img, bb, K):
    u0 = np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, 1.0])
    z = np.linalg.inv(K) @ u0; z /= np.linalg.norm(z)
    x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    Rv = np.stack([x, y, z])
    S = max(CROP * max(bb[3] - bb[1], bb[2] - bb[0]), MIN_CROP)
    fv = K[0, 0] * IMG / S
    Kv = np.array([[fv, 0, IMG / 2], [0, fv, IMG / 2], [0, 0, 1.0]])
    Hm = Kv @ Rv @ np.linalg.inv(K)
    out = cv2.warpPerspective(img, Hm, (IMG, IMG), flags=cv2.INTER_AREA if fv < K[0, 0] else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cs = np.array([[bb[0], bb[1], 1], [bb[2], bb[1], 1], [bb[0], bb[3], 1], [bb[2], bb[3], 1]]) @ Hm.T
    cs = cs[:, :2] / cs[:, 2:]
    bbc = np.array([cs[:, 0].min(), cs[:, 1].min(), cs[:, 0].max(), cs[:, 1].max()])
    return out, Kv, bbc, Hm, Rv


class FrameDS(torch.utils.data.Dataset):
    def __init__(self, d, cams, jobs):
        self.d, self.cams, self.fr = d, cams, sorted(jobs)
        self.jobs = jobs

    def __len__(self):
        return len(self.fr)

    def __getitem__(self, i):
        f = self.fr[i]
        img = np.ascontiguousarray(cv2.imread(f'{self.d}/frames/{f:05d}.jpg')[:, :, ::-1])
        K = np.array(self.cams[f]['K'], float)
        out = []
        for oid, bb in self.jobs[f]:
            c, Kv, bbc, Hm, Rv = crop(img, bb, K)
            out.append((normalize_rgb(np.ascontiguousarray(c)), Kv, bbc, oid, f, bb, Hm, Rv))
        return out


def load_model(dev):
    torch.serialization.add_safe_globals([argparse.Namespace])   # the checkpoint keeps its training args as an argparse.Namespace: allow only that class
    ck = torch.load(f"{P}/ckpt/multihmr/multiHMR_896_L.pt", map_location="cpu", weights_only=True)
    kw = dict(vars(ck["args"])); kw["type"] = ck["args"].train_return_type; kw["img_size"] = ck["args"].img_size[0]
    m = M.Model(**kw)
    m.load_state_dict(ck["model_state_dict"], strict=False)
    return m.to(dev).eval()


def forward_batch(model, x, K, det_thresh=0.15, nms=3):
    out = [[] for _ in range(x.shape[0])]
    if not hasattr(model, "_det_orig"):
        model._det_orig = model.detection
        def det(*a, **k):
            r = model._det_orig(*a, **k); model._last_idx = r[2]; return r
        model.detection = det
    persons = model.forward(x, det_thresh=det_thresh, nms_kernel_size=nms, K=K)
    if len(persons) == 0:
        return out
    for b, p in zip(model._last_idx[0].tolist(), persons):
        out[b].append(p)
    return out


def make_jobs(ds, clip, hmin, tmax):
    d = f'{LB}/{ds}/{clip}'
    fe = jload(f'{OUT}/feats/{ds}/{clip}.json')['persons']
    objs = {str(o['id']): o for o in human_objects(jload(f'{d}/objects.json'))}
    cams = jload(f'{d}/cameras.json'); meta = jload(f'{d}/meta.json')
    jobs = {}
    for oid, fr in fe.items():
        if LIMIT and sum(len(v) for v in jobs.values()) >= LIMIT:
            break
        trk = {str(b['f']): b for b in objs[oid]['track']}
        for f, x in fr.items():
            if x['h_px'] < hmin or x['trunc'] > tmax:
                continue
            ft = person_frame_feats(trk[f], np.array(cams[int(f)]['c2w']), np.array(cams[int(f)]['K']), meta['W'], meta['H'])
            jobs.setdefault(int(f), []).append((int(oid), np.array(ft['bb'])))
    return d, cams, jobs


def run_clip(model, dev, ds, clip, a):
    out = f'{OUT}/{a.outsub}/{ds}/{clip}.npz'
    d, cams, jobs = make_jobs(ds, clip, a.hmin, a.tmax)
    keys = ("oid", "frame", "score", "match", "ndet", "rotvec", "shape", "j2d_full", "j3d_cam", "transl_pelvis_cam", "box2d")
    rec = {k: [] for k in keys}
    if jobs:
        dl = torch.utils.data.DataLoader(FrameDS(d, cams, jobs), batch_size=None, num_workers=a.workers, collate_fn=lambda x: x)
        queue = []

        def flush():
            if not queue:
                return
            x = torch.from_numpy(np.stack([q[0] for q in queue])).to(dev)
            Kt = torch.from_numpy(np.stack([q[1] for q in queue])).float().to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == 'cuda'):
                hs = forward_batch(model, x, Kt)
            for (_, Kv, bbc, oid, f, bb, Hm, Rv), humans in zip(queue, hs):
                bw, bh = bbc[2] - bbc[0], bbc[3] - bbc[1]
                exp = np.array([(bbc[0] + bbc[2]) / 2, bbc[1] + 0.1 * bh])
                best, bi = 1e9, None
                for h in humans:
                    loc = h["loc"].float().cpu().numpy()
                    dd = np.hypot((loc[0] - exp[0]) / bw, (loc[1] - exp[1]) / bh)
                    if dd < best:
                        best, bi = dd, h
                if bi is None:
                    continue
                h = bi
                rv = h["rotvec"][:22].float().cpu().numpy().astype(np.float64).copy()
                rv[0] = cv2.Rodrigues(Rv.T @ cv2.Rodrigues(rv[0])[0])[0].reshape(3)
                j2 = h["j2d_smplx"][SMPLX_TO_SMPL24].float().cpu().numpy().astype(np.float64)
                hp = np.concatenate([j2, np.ones((len(j2), 1))], 1) @ np.linalg.inv(Hm).T
                j3 = h["j3d_smplx"][SMPLX_TO_SMPL24].float().cpu().numpy() @ Rv  # (Rv.T @ x^T)^T
                tp = h["transl_pelvis"].float().cpu().numpy().reshape(-1)[:3] @ Rv
                rec["oid"].append(oid); rec["frame"].append(f); rec["score"].append(float(h["scores"]))
                rec["match"].append(best); rec["ndet"].append(len(humans)); rec["rotvec"].append(rv.astype(np.float32))
                rec["shape"].append(h["shape"].float().cpu().numpy()); rec["j2d_full"].append((hp[:, :2] / hp[:, 2:]).astype(np.float32))
                rec["j3d_cam"].append(j3.astype(np.float32)); rec["transl_pelvis_cam"].append(tp.astype(np.float32)); rec["box2d"].append(bb)
            queue.clear()

        for items in dl:
            for it in items:
                queue.append(it)
                if len(queue) >= a.bs:
                    flush()
        flush()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out + '.tmp.npz', **{k: np.array(v) for k, v in rec.items()},
             n_jobs=sum(len(v) for v in jobs.values()), hmin=a.hmin, tmax=a.tmax)
    os.replace(out + '.tmp.npz', out)
    return sum(len(v) for v in jobs.values()), len(rec['oid'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True); ap.add_argument('--clips', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--hmin', type=float, default=40); ap.add_argument('--tmax', type=float, default=0.5)
    ap.add_argument('--bs', type=int, default=24); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--outsub', default='raw')
    a = ap.parse_args()
    global LIMIT; LIMIT = a.limit
    clips = [c.strip() for c in open(a.clips) if c.strip()][a.shard::a.nshard]
    dev = torch.device(a.device)
    model = load_model(dev)
    t0 = time.time(); nj = nd = 0
    for i, c in enumerate(clips):
        if os.path.exists(f'{OUT}/{a.outsub}/{a.ds}/{c}.npz'):
            continue
        t1 = time.time()
        j, dd = run_clip(model, dev, a.ds, c, a)
        nj += j; nd += dd
        print(f'[{i+1}/{len(clips)}] {c} jobs={j} det={dd} {time.time()-t1:.0f}s total={time.time()-t0:.0f}s crops/s={nj/max(time.time()-t0,1):.1f}', flush=True)
    print('SHARD DONE', a.shard, nj, nd, f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

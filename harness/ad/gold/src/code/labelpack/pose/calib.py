"""Calibration on Waymo GT keypoints (humans.json from waymo_hkp.py, source=dataset_annotation).
python calib.py --clips LIST.txt   -> labels/_pose_v15/calib/{pf_2d.csv, pf_3d.csv, tables.json}
Per person-frame: features (h_px, dist, occ, trunc, score, match) + errors of
  variants: box-yaw / model-yaw / axis-yaw (smoothed), box-yaw unsmoothed, raw network 2D, neutral standing baseline.
"""
import os, sys, json, argparse, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_common import *
from pose_post import FK, process, neutral_joints, load_raw, human_objects

# waymo_hkp15 joint name -> SMPL24 index
W2S = {'left_shoulder': 16, 'left_elbow': 18, 'left_wrist': 20, 'left_hip': 1, 'left_knee': 4, 'left_ankle': 7,
       'right_shoulder': 17, 'right_elbow': 19, 'right_wrist': 21, 'right_hip': 2, 'right_knee': 5, 'right_ankle': 8,
       'head_center': 15}
VARS = ['box', 'model', 'axis', 'box_nosm', 'raw2d', 'neutral']


def procrustes(X, Y):
    """align X to Y (similarity), return aligned X"""
    mx, my = X.mean(0), Y.mean(0)
    X0, Y0 = X - mx, Y - my
    U, S, Vt = np.linalg.svd(X0.T @ Y0)
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Rm = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (X0 ** 2).sum()
    return s * X0 @ Rm + my


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--clips', required=True)
    a = ap.parse_args()
    clips = [c.strip() for c in open(a.clips) if c.strip()]
    fk = FK()
    od = f'{OUT}/' + os.environ.get('POSE_CALIB', 'calib'); os.makedirs(od, exist_ok=True)
    rows2, rows3 = [], []
    for clip in clips:
        d = f'{LB}/waymo/{clip}'
        hum = [h for h in jload(f'{d}/humans.json') if 'skeleton' in h and h.get('gt_obj_matched')]
        if not hum:
            continue
        names = hum[0]['skeleton']['joints']
        cams = jload(f'{d}/cameras.json')
        feats = jload(f'{OUT}/feats/waymo/{clip}.json')['persons']
        objs = {o['id']: o for o in human_objects(jload(f'{d}/objects.json'))}
        R = load_raw('waymo', clip)
        res = {'box': process('waymo', clip, fk, 'box', 1.0)[0], 'model': process('waymo', clip, fk, 'model', 1.0)[0],
               'axis': process('waymo', clip, fk, 'box_axis', 1.0)[0], 'box_nosm': process('waymo', clip, fk, 'box', 0.0)[0]}
        for h in hum:
            oid = h['id']; trk = {b['f']: b for b in objs[oid]['track']} if oid in objs else {}
            for fr in h['skeleton']['frames']:
                f = fr['f']; ft = feats.get(str(oid), {}).get(str(f))
                if ft is None or f not in trk:
                    continue
                c2w = np.array(cams[f]['c2w']); K = np.array(cams[f]['K']); w2c = np.linalg.inv(c2w)
                pred = {v: res[v].get(oid, {}).get(f) for v in res}
                det_i = pred['box']['det_i'] if pred['box'] is not None else None
                if det_i is None and R is not None:   # raw det may exist even if not kept
                    m = np.where((R['oid'] == oid) & (R['frame'] == f))[0]
                    det_i = int(m[0]) if len(m) else None
                Jn = neutral_joints(fk, [trk[f]])[0]
                base = dict(clip=clip, oid=oid, f=f, **{k: ft[k] for k in ('h_px', 'dist', 'occ', 'trunc')},
                            score=float(R['score'][det_i]) if det_i is not None else None,
                            match=float(R['match'][det_i]) if det_i is not None else None,
                            covered=int(pred['box'] is not None), filled=int(bool(pred['box'] and pred['box']['filled'])))
                k2 = fr.get('kp2d')
                if k2:
                    idx = [(names.index(n), j) for n, j in W2S.items() if k2[names.index(n)] is not None]
                    vis = [(i, j) for i, j in idx if not k2[i][2]]
                    if len(vis) >= 4:
                        G = np.array([k2[i][:2] for i, _ in vis]); js = [j for _, j in vis]
                        row = dict(base, n_gt=len(idx), n_vis=len(vis), gt_occ_frac=round(1 - len(vis) / len(idx), 3))
                        hpx = ft['h_px']
                        for v in VARS:
                            if v == 'raw2d':
                                Pj = R['j2d_full'][det_i][js] if det_i is not None else None
                            elif v == 'neutral':
                                Xc = Jn[js] @ w2c[:3, :3].T + w2c[:3, 3]; Pj = proj(Xc, K)
                            else:
                                p = pred[v]
                                if p is None:
                                    Pj = None
                                else:
                                    Xc = p['J'][js] @ w2c[:3, :3].T + w2c[:3, 3]; Pj = proj(Xc, K)
                            if Pj is None:
                                row[f'e2d_{v}'] = row[f'pck10_{v}'] = row[f'pck05_{v}'] = ''
                            else:
                                e = np.linalg.norm(Pj - G, axis=1) / hpx
                                row[f'e2d_{v}'] = round(float(e.mean()), 4)
                                row[f'pck10_{v}'] = round(float((e < 0.1).mean()), 4)
                                row[f'pck05_{v}'] = round(float((e < 0.05).mean()), 4)
                        rows2.append(row)
                k3 = fr.get('kp3d_world')
                if k3:
                    idx = [(names.index(n), j) for n, j in W2S.items() if k3[names.index(n)] is not None]
                    if len(idx) >= 6:
                        G = np.array([k3[i] for i, _ in idx]); js = [j for _, j in idx]
                        row = dict(base, n_gt=len(idx))
                        hips = [k for k, (_, j) in enumerate(idx) if j in (1, 2)]
                        for v in ['box', 'model', 'axis', 'box_nosm', 'neutral']:
                            X = Jn[js] if v == 'neutral' else (pred[v]['J'][js] if pred[v] is not None else None)
                            if X is None:
                                row[f'mpjpe_{v}'] = row[f'ra_{v}'] = row[f'pa_{v}'] = ''
                                continue
                            row[f'mpjpe_{v}'] = round(float(np.linalg.norm(X - G, axis=1).mean() * 100), 2)
                            if len(hips) == 2:
                                Xa = X - X[hips].mean(0) + G[hips].mean(0)
                                row[f'ra_{v}'] = round(float(np.linalg.norm(Xa - G, axis=1).mean() * 100), 2)
                            else:
                                row[f'ra_{v}'] = ''
                            row[f'pa_{v}'] = round(float(np.linalg.norm(procrustes(X, G) - G, axis=1).mean() * 100), 2)
                        rows3.append(row)
        print(clip, len(rows2), len(rows3), flush=True)
    for name, rows in (('pf_2d.csv', rows2), ('pf_3d.csv', rows3)):
        if not rows:
            continue
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(f'{od}/{name}', 'w', newline='') as fh:
            w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    print('CALIB ROWS', len(rows2), len(rows3))


if __name__ == '__main__':
    main()

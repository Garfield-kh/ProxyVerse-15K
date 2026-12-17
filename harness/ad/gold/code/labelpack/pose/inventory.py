

import argparse, os, sys, json
from multiprocessing import Pool
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_common import *

def do_clip(args):
    ds, clip = args
    d = f'{LB}/{ds}/{clip}'
    out = f'{OUT}/feats/{ds}/{clip}.json'
    if os.path.exists(out):
        return clip, jload(out)['_s']
    objs = human_objects(jload(f'{d}/objects.json'))
    meta = jload(f'{d}/meta.json')
    s = dict(n_persons=len(objs), n_pf=0, n_inview=0, gt_kp_persons=0, gt_kp2d_pf=0, gt_kp3d_pf=0)
    res = {}
    if objs:
        cams = jload(f'{d}/cameras.json')
        W, H = meta['W'], meta['H']; Kd = np.array(meta['K_depth']); ds_ = meta.get('depth_scale', 0.004)
        cache = {}
        for o in objs:
            r = {}
            for b in o['track']:
                f = b['f']
                if f < 0 or f >= len(cams):
                    continue
                s['n_pf'] += 1
                if f not in cache:
                    p = f'{d}/depth/{f:05d}.png'
                    cache[f] = cv2.imread(p, -1) if os.path.exists(p) else None
                ft = person_frame_feats(b, np.array(cams[f]['c2w']), np.array(cams[f]['K']), W, H, cache[f], Kd, ds_)
                if ft is None:
                    continue
                ft.pop('bb')
                if ds == 'nuscenes':
                    ft['vis'] = b.get('vis'); ft['key'] = bool(b.get('key'))
                r[f] = ft
            s['n_inview'] += len(r)
            res[o['id']] = r
        hp = f'{d}/humans.json'
        if os.path.exists(hp):
            for h in jload(hp):
                if 'skeleton' not in h:
                    continue
                s['gt_kp_persons'] += 1
                for fr in h['skeleton']['frames']:
                    s['gt_kp2d_pf'] += bool(fr.get('kp2d')); s['gt_kp3d_pf'] += bool(fr.get('kp3d_world'))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    jdump(dict(_s=s, persons=res), out)
    return clip, s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', default='waymo,nuscenes'); ap.add_argument('--nproc', type=int, default=24)
    a = ap.parse_args()
    for ds in a.ds.split(','):
        clips = clip_dirs(ds)
        with Pool(a.nproc) as pool:
            R = dict(pool.imap_unordered(do_clip, [(ds, c) for c in clips], chunksize=4))
        tot = {k: sum(v[k] for v in R.values()) for k in next(iter(R.values()))}
        tot['n_clips'] = len(R); tot['n_clips_with_persons'] = sum(v['n_persons'] > 0 for v in R.values())

        H = []; D = []; T = []; O = []
        for c in R:
            for oid, fr in jload(f'{OUT}/feats/{ds}/{c}.json')['persons'].items():
                for f, x in fr.items():
                    H.append(x['h_px']); D.append(x['dist']); T.append(x['trunc']); O.append(x['occ'] if x['occ'] is not None else -1)
        H, D, T, O = map(np.array, (H, D, T, O))
        tot['h_px_ge'] = {t: int((H >= t).sum()) for t in (40, 80, 120, 160, 200, 300)}
        tot['h_px_ge_and_trunc_lt0.1_occ_lt0.2'] = {t: int(((H >= t) & (T < 0.1) & (O < 0.2) & (O >= 0)).sum()) for t in (40, 80, 120, 160, 200, 300)}
        tot['dist_pct'] = {p: round(float(np.percentile(D, p)), 1) for p in (10, 50, 90)} if len(D) else None
        jdump(tot, f'{OUT}/_inventory_{ds}.json')
        print(ds, json.dumps(tot), flush=True)

if __name__ == '__main__':
    main()

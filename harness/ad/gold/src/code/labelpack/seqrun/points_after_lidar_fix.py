

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys, json, time, shutil, hashlib, fcntl, argparse, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import finalize_seq as F
import points as PT

O = F.OUT; IMP = O / 'IMPROVE5'; BK = IMP / '_backup_v1'; MAN = BK / 'MANIFEST_item45.tsv'

def rebuild_points(ds, seq, workers=1):
    sd = O / ds / seq; t0 = time.time()
    meta = F.load(sd / 'meta.json'); cams = F.load(sd / 'cameras.json')
    il, of = F.final_layers(sd)
    fmap = F.load(sd / 'frame_map.json')
    man = []
    for nm in ('points_static.npz', 'points_static_win1cm.npz', '_work/points_report.json'):
        p = sd / nm; dst = BK / p.relative_to(O)
        if p.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dst)
            man.append((str(p), str(dst), hashlib.sha256(dst.read_bytes()).hexdigest()))

    view = sd / '_work' / 'pts_view'; view.mkdir(parents=True, exist_ok=True)
    for nm, tg in [('meta.json', 'meta.json'), ('cameras.json', 'cameras.json'), ('objects.json', of), ('inst', il),
                   ('depth', 'depth'), ('depth_conf', 'depth_conf'), ('frames', 'frames')]:
        lk = view / nm
        if lk.is_symlink() or lk.exists(): os.unlink(lk)
        os.symlink(sd / tg, lk)
    rows = [dict(f=i, source_clip=('_gap' if r['origin'] != 'reused_clip' else r['clip']), camera_id=cams[i].get('camera_id', 'cam'),
                 holdout=False) for i, r in enumerate(fmap)]
    keep = {'points_static_clipcat.npz': 'points_static.npz', 'points_static_win1cm.npz': 'points_static_win1cm.npz'}
    orig_save, orig_json = PT._save_npz, PT._save_json

    def save_npz(p, keys, arrs):
        nm = Path(p).name
        if nm in keep: orig_save(sd / keep[nm], keys, arrs)
    PT._save_npz = save_npz
    PT._save_json = lambda p, x: orig_json(sd / '_work' / 'points_report.json', x)
    try:
        rep = PT.build_points(ds, seq, view, rows, set(), workers=workers, write=True)
    finally:
        PT._save_npz, PT._save_json = orig_save, orig_json
    for nm in list(os.listdir(view)): os.unlink(view / nm)
    view.rmdir()

    pm = sd / 'meta.json'
    with open(IMP / 'meta.lock', 'a') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            m = json.loads(pm.read_text()); sr = m.setdefault('seqrun', {})
            old = (sr.get('points') or {}).get('n_points')
            if isinstance(sr.get('points'), dict): sr['points']['n_points'] = rep['n_points']
            if isinstance(sr.get('post_lidar_fix'), dict):
                sr['post_lidar_fix']['points_rebuilt'] = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), n_points_before=old, n_points_after=rep['n_points'],
                                                              code='code/labelpack/seqrun/points_after_lidar_fix.py（finalize_seq points 段）')
            tmp = pm.with_name('meta.json.tmp_p45'); tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1)); os.replace(tmp, pm)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    return dict(seq=seq, n_before=old, n_after=rep['n_points'], sec=round(time.time() - t0, 1)), man

def _job(a):
    try: return 'ok', *rebuild_points(*a)
    except Exception: return 'ERROR', dict(seq=a[1], tb=traceback.format_exc()[-1200:]), []

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('ds'); ap.add_argument('--jobs'); ap.add_argument('--procs', type=int, default=32); a = ap.parse_args()
    seqs = [x.strip() for x in open(a.jobs) if x.strip()]
    from multiprocessing import Pool
    res = []
    with Pool(a.procs) as pool:
        for st, r, man in pool.imap_unordered(_job, [(a.ds, s) for s in seqs]):
            if st == 'ERROR': print('ERROR', r, flush=True); continue
            if man:
                with open(MAN, 'a') as fm:
                    fcntl.flock(fm, fcntl.LOCK_EX); fm.write(''.join('\t'.join(x) + '\n' for x in man)); fcntl.flock(fm, fcntl.LOCK_UN)
            res.append(r); print(r, flush=True)
    out = IMP / 'item45' / f'points_rebuild_{a.ds}_{Path(a.jobs).stem}.json'; out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print('done', len(res), 'of', len(seqs))

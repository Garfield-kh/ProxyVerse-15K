#!/usr/bin/env python
# [physai pilot copy of $V2B_PROJ/code/labelpack/seqrun/farbld_sem.py: physai added to waymo/nuscenes branches (0 sites); paths -> physai_pilot]
"""IMPROVE5 item3 (far buildings): new label-side layers; writes only new files and changes no existing layer other than objects*.json / points_static*.npz / inst / meta.

Two new layers (written under O/<ds>/<seq>/):
  objects_farbld_v2.json   adds boxes for building instances with track=[] in the final objects (final_layers: objects_tc_v17.json, else objects.json),
                           box_src='far_facade_fit'.
                           Points = final inst-layer mask x labels/depth, per frame following the original rule of inst_ad.py:270-286: mask 3x3 erosion, depth_conf>=2,
                           z>0, within +-25 % of the in-frame median depth, at most 400 points per frame (rng seed = frame index). All frames (finalize rows are all
                           holdout=False, same convention as points_static).
                           track box = the original inst_ad.fit_box (>=30 points; xy PCA orientation; 2/98, 1/99 percentiles) -- the same estimator as the existing box_src=fit;
                           plus facade = vertical facade: normal = xy minor axis, facing the observing camera; plane position = median normal coordinate;
                           u / z range = the same 2/98, 1/99 percentiles as fit_box; depth_spread_m = 2/98 percentile span along the normal (pseudo-depth uncertainty, not building depth).
                           inst_ad requires >=3 frames to fit (len(rows)>=3); this layer does not apply that threshold but writes n_frames and
                           frames_tier = 'multi'(>=3, as inst_ad) / 'few'(<3); the consumer decides.
  points_static_sem.npz    = bit-exact reproduction of points_static.npz under the clipcat convention (full_v2/points.py:build_points, same parameters, flow and order),
                           with two extra columns: sem (uint8, argmax of depth_conf-weighted seg class votes per voxel, class table = meta.seg_classes; 255 = no vote),
                           sem_frac (float16, winner vote weight / total vote weight). xyz/rgb/weight are compared bit by bit against points_static.npz and written to the report.
                           The original build_points is not changed.

  python farbld_sem.py --ds waymo --seq SEQ [--what farbld,sem] [--workers 8]
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys, json, time, argparse, fcntl, collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2
cv2.setNumThreads(1)
P = Path(os.environ["V2B_PROJ"])
sys.path.insert(0, str(P / 'code/labelpack/full_v2')); sys.path.insert(0, str(P / 'code/labelpack/seqrun')); sys.path.insert(0, str(P / 'code/labelpack'))
import points as PT; [d.setdefault("physai", d["waymo"]) for d in (PT.RULES, PT.STATIC_VOX, PT.STATIC_PICK)]  # physai pilot: waymo recipe  # full_v2/points.py (only its functions and constants are used, unchanged)
O = Path((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/labels/_seqrun'))
LOCK = O / 'IMPROVE5/meta.lock'
VERSION = 'item3 v1 (IMPROVE5)'


def fit_box(pts):
    """= inst_ad.py:110 fit_box unchanged (copied so that importing inst_ad does not pull in torch / SAM)."""
    if len(pts) < 30:
        return None
    xy = pts[:, :2] - np.median(pts[:, :2], 0)
    w, V = np.linalg.eigh(np.cov(xy.T))
    ax = V[:, 1]; yaw = np.arctan2(ax[1], ax[0])
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    loc = pts @ R
    lo = np.percentile(loc, [2, 2, 1], axis=0).diagonal(); hi = np.percentile(loc, [98, 98, 99], axis=0).diagonal()
    size = np.maximum(hi - lo, 0.1); cl = (hi + lo) / 2
    return dict(center=(R @ cl).tolist(), size=size.tolist(), R=R.tolist())


def final_layers(sd):
    tm = sd / 'tc_v17_meta.json'
    if tm.exists():
        return json.load(open(tm)).get('inst_layer', 'inst'), 'objects_tc_v17.json'
    return 'inst', 'objects.json'


def objs_of(sd, of):
    o = json.load(open(sd / of)); return o['objects'] if isinstance(o, dict) else o


def rd(p):
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED)


def depth_K(meta, cam, hw):
    return PT.k_hw(cam['K'], (meta['H'], meta['W']), hw, 'std')


# ------------------------------------------------------------------ objects_farbld_v2
def inst_frame_points(D, Cf, I, K, T, ids, i, conf_min=2, rel=0.25, cap=400, src=None):
    """Points of each id within one frame, = per-frame rule of inst_ad.py:270-286 (3x3 erosion, conf>=2, z>0, median +-25 %, <=400 points).
    src (optional) = another depth map at the same resolution (for calibration: LiDAR); returns the other depth value at the same pixels."""
    out = {}
    for oid in ids:
        mk = (I == oid).astype(np.uint8)
        if not mk.any():
            continue
        me = cv2.erode(mk, np.ones((3, 3), np.uint8)) > 0
        z = D[me]; ok = (Cf[me] >= conf_min) & (z > 0)
        if ok.sum() < 10:
            continue
        yy, xx = np.nonzero(me); yy, xx, z = yy[ok], xx[ok], z[ok]
        if rel is not None:
            md = np.median(z); k2 = np.abs(z - md) <= rel * md; yy, xx, z = yy[k2], xx[k2], z[k2]
        if cap and len(z) > cap:
            s_ = np.random.default_rng(i).choice(len(z), cap, replace=False); yy, xx, z = yy[s_], xx[s_], z[s_]
        Pc = np.stack([(xx - K[0, 2]) / K[0, 0] * z, (yy - K[1, 2]) / K[1, 1] * z, z], 1)
        out[int(oid)] = (Pc @ T[:3, :3].T + T[:3, 3], z, None if src is None else src[yy, xx])
    return out


def facade_of(pts, cam_xy):
    xy = pts[:, :2]; c = np.median(xy, 0)
    w, V = np.linalg.eigh(np.cov((xy - c).T)); u = V[:, 1]; n = V[:, 0]
    if (cam_xy - c) @ n < 0:
        n = -n                                   # normal faces the observing camera (geometric convention, not an orientation prior)
    s = (xy - c) @ n; off = float(np.median(s)); uu = (xy - c) @ u
    u0, u1 = np.percentile(uu, [2, 98]); z0, z1 = np.percentile(pts[:, 2], [1, 99]); s0, s1 = np.percentile(s, [2, 98])
    o = c + off * n
    return dict(origin=[float(o[0]), float(o[1]), float(z0)], u=[float(u[0]), float(u[1]), 0.0], n=[float(n[0]), float(n[1]), 0.0],
                u_range=[float(u0), float(u1)], z_range=[float(z0), float(z1)], width_m=float(u1 - u0), height_m=float(z1 - z0),
                depth_spread_m=float(s1 - s0))


def build_farbld(ds, seq, write=True):
    sd = O / ds / seq; t0 = time.time()
    il, of = final_layers(sd); meta = json.load(open(sd / 'meta.json')); cams = json.load(open(sd / 'cameras.json'))
    sc = float(meta['depth_scale']); L = objs_of(sd, of)
    bld = [o for o in L if o.get('cls') == 'building' and o.get('static', True)]
    nob = {int(o['id']): o for o in bld if not o.get('track')}
    C = np.array([np.array(c['c2w'])[:3, 3] for c in cams])
    acc = collections.defaultdict(list); fr = collections.defaultdict(set); rng_ = collections.defaultdict(list); camxy = collections.defaultdict(list)
    for i, cam in enumerate(cams):
        D0 = rd(sd / 'depth' / f'{i:05d}.png'); Cf = rd(sd / 'depth_conf' / f'{i:05d}.png'); I = rd(sd / il / f'{i:05d}.png')
        if D0 is None or Cf is None or I is None:
            continue
        hw = D0.shape; D = D0.astype(np.float32) * sc
        if I.shape != hw: I = PT.resize(I, hw)
        if Cf.shape != hw: Cf = PT.resize(Cf, hw)
        ids = [k for k in np.unique(I) if int(k) in nob]
        if not ids:
            continue
        K = depth_K(meta, cam, hw); T = np.array(cam['c2w'])
        for oid, (X, z, _) in inst_frame_points(D, Cf, I, K, T, ids, i).items():
            acc[oid].append(X); fr[oid].add(i); rng_[oid].append(z); camxy[oid].append(T[:2, 3])
    out = []; why = collections.Counter()
    for oid, o in sorted(nob.items()):
        rec = dict(id=oid, cls='building', src_obj_file=of, box_src='far_facade_fit', static=True, kind=o.get('kind'),
                   n_frames_inst=o.get('n_frames'), n_frames=len(fr.get(oid, ())), track=[])
        if oid not in acc:
            rec['fit_status'] = 'no_points'; why['no_points'] += 1; out.append(rec); continue
        X = np.concatenate(acc[oid]); z = np.concatenate(rng_[oid]); bx = fit_box(X)
        rec.update(n_fit_pts=int(len(X)), range_med_m=round(float(np.median(z)), 2),
                   dist_traj_xy_m=round(float(np.min(np.linalg.norm(C[:, :2] - np.median(X[:, :2], 0), axis=1))), 2),
                   frames_tier='multi' if rec['n_frames'] >= 3 else 'few')
        if bx is None:
            rec['fit_status'] = 'lt30pts'; why['lt30pts'] += 1; out.append(rec); continue
        rec['track'] = [dict(f=-1, **bx)]; rec['facade'] = facade_of(X, np.mean(camxy[oid], 0)); rec['fit_status'] = 'ok'; why['ok'] += 1
        out.append(rec)
    doc = dict(version=VERSION, code=(str(Path(__file__).resolve()) if os.environ.get("PV_PROVENANCE_HOST") == "1" else Path(__file__).name), ds=ds, seq=seq, objects_file=of, inst_layer=il,
               rule=dict(points='inst_ad.py:270-286 per-frame rule: erode 3x3, depth_conf>=2, z>0, |z-median|<=0.25*median, <=400 pts/frame (seed=frame)',
                         frames='all frames with depth+conf+inst (finalize rows holdout=False, same as points_static)',
                         box='inst_ad.fit_box unchanged (>=30 pts, xy PCA yaw, 2/98 and 1/99 percentiles)',
                         facade='vertical plane: normal = minor xy PCA axis facing the mean observing camera; offset = median; '
                                'u 2/98, z 1/99 percentiles; depth_spread_m = 2/98 spread along normal (pseudo-depth uncertainty, not building depth)',
                         frames_tier="multi = n_frames>=3 (= inst_ad's fit gate len(rows)>=3), few = <3; no gate applied here"),
               n_building=len(bld), n_building_boxed_before=len(bld) - len(nob), n_nobox=len(nob), fit_status=dict(why),
               seconds=round(time.time() - t0, 1), objects=out)
    if write:
        tmp = sd / f'objects_farbld_v2.json.tmp.{os.getpid()}'
        json.dump(doc, open(tmp, 'w'), indent=1); os.replace(tmp, sd / 'objects_farbld_v2.json')
    return doc


# ------------------------------------------------------------------ points_static_sem
def voxel_sem(x, vox, w, rgb, votes):
    """= PT.voxel (same key / grouping / order / weighting) + vote matrix summed per voxel. votes: (n, NC) float64."""
    xx, ww, cc = PT.voxel(x, vox, w, rgb)
    if len(x) == 0:
        return xx, ww, cc, votes[:0]
    key = np.floor(x / vox).astype(np.int64); uk, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.reshape(-1)
    V = np.zeros((len(uk), votes.shape[1])); np.add.at(V, inv, votes)
    return xx, ww, cc, V


def build_points_sem(ds, seq, workers=8, write=True):
    """Reproduction of points_static.npz under the clipcat convention (call pattern of finalize_seq.py:381-399: view = final inst/objects, all rows holdout=False) + seg votes."""
    sd = O / ds / seq; t0 = time.time()
    il, of = final_layers(sd); meta = json.load(open(sd / 'meta.json')); cams = json.load(open(sd / 'cameras.json'))
    fmap = json.load(open(sd / 'frame_map.json')); objects = objs_of(sd, of)
    rows = [dict(f=i, source_clip=('_gap' if r['origin'] != 'reused_clip' else r['clip']), camera_id=cams[i].get('camera_id', 'cam'), holdout=False)
            for i, r in enumerate(fmap)]
    R = dict(PT.RULES[ds]); assert R['mode'] == 'incr' and PT.STATIC_PICK.get(ds) == 'clipcat', (ds, R, PT.STATIC_PICK.get(ds))
    vox, step, scale = R['vox'], R['step'], float(meta['depth_scale']); rgb_hw = (meta['H'], meta['W'])
    NC = len(meta['seg_classes'])
    dyn = sorted({int(o['id']) for o in objects if not PT.static(o)})
    used = list(range(len(rows)))

    def one(i):
        D0 = rd(sd / 'depth' / f'{i:05d}.png'); cf = rd(sd / 'depth_conf' / f'{i:05d}.png'); ins = rd(sd / il / f'{i:05d}.png')
        sg = rd(sd / 'seg' / f'{i:05d}.png')
        if D0 is None or cf is None or ins is None: raise RuntimeError(('missing', ds, seq, i))
        D = D0.astype(np.float32) * scale; hw = D.shape
        if ins.shape != hw: ins = PT.resize(ins, hw)
        if cf.shape != hw: cf = PT.resize(cf, hw)
        if sg is None: sg = np.full(hw, 255, np.uint8)
        elif sg.shape != hw: sg = PT.resize(sg, hw)
        im = PT.resize(cv2.imread(str(sd / 'frames' / f'{i:05d}.jpg')), hw)
        K = PT.k_hw(cams[i]['K'], rgb_hw, hw, R['K']); T = np.array(cams[i]['c2w'])
        isdyn = np.isin(ins, dyn) if dyn else np.zeros(hw, bool)
        mask = (cf >= 2) & ~isdyn
        x, v, u, valid = PT.backproject(D, K, T, mask, step, R['pix'])
        w = cf[v, u].astype(float); s = sg[v, u].astype(np.int64)
        V = np.zeros((len(s), NC)); ok = s < NC; V[np.nonzero(ok)[0], s[ok]] = w[ok]
        n_far_bld = 0
        if 'building' in meta['seg_classes']:
            b = meta['seg_classes'].index('building'); zz = D[::step, ::step]; m2 = mask[::step, ::step] & (sg[::step, ::step] == b)
            n_far_bld = int((m2 & (zz >= 150)).sum())          # building sample points dropped by the original z<150 cut in build_points (count only)
        return x, im[v, u, ::-1], w, V, n_far_bld

    win = PT.windows(ds, rows)
    clips = {}; done = {}; lastf = {}
    for i in used: lastf[PT._clip_of(rows[i])] = i
    gwin = {}; gdone = {}; slast = {}
    for i in used: slast[win[i]] = i
    n_far = 0
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for i, (x, co, w, V, nf) in zip(used, ex.map(one, used)):
            n_far += nf; wk = win[i]; sfin = i == slast[wk]
            if str(wk).startswith('_'):
                g = gwin.setdefault(wk, dict(x=[], rgb=[], w=[], v=[], since=0))
                g['x'].append(x); g['rgb'].append(co); g['w'].append(w); g['v'].append(V); g['since'] += 1
                if g['since'] >= PT.FLUSH_EVERY or sfin:
                    xx, ww, cc, vv = voxel_sem(np.concatenate(g['x']), vox, np.concatenate(g['w']), np.concatenate(g['rgb']), np.concatenate(g['v']))
                    g.update(x=[xx], rgb=[cc], w=[ww], v=[vv], since=0)
                if sfin:
                    gdone[wk] = (g['x'][0], g['rgb'][0], g['w'][0], g['v'][0]); gwin.pop(wk)
            clip = PT._clip_of(rows[i])
            st = clips.setdefault(clip, dict(x=[], rgb=[], w=[], v=[], since=0))
            st['x'].append(x); st['rgb'].append(co); st['w'].append(w); st['v'].append(V); st['since'] += 1
            final = i == lastf[clip]
            if (st['since'] >= PT.FLUSH_EVERY or final) and st['x']:
                xx, ww, cc, vv = voxel_sem(np.concatenate(st['x']), vox, np.concatenate(st['w']), np.concatenate(st['rgb']), np.concatenate(st['v']))
                st.update(x=[xx], rgb=[cc], w=[ww], v=[vv], since=0)
            if final:
                done[clip] = (st['x'][0], st['rgb'][0], st['w'][0], st['v'][0]); clips.pop(clip)
    assert not clips and not gwin
    order = sorted(done, key=lambda c: c + '.npz')
    parts = [done[c] for c in order if not str(c).startswith('_')] + [gdone[k] for k in sorted(gdone)]
    X = np.concatenate([p[0] for p in parts]); Cc = np.concatenate([p[1] for p in parts]); W = np.concatenate([p[2] for p in parts]).astype(np.float32)
    Vt = np.concatenate([p[3] for p in parts]); tot = Vt.sum(1); sem = np.where(tot > 0, Vt.argmax(1), 255).astype(np.uint8)
    frac = np.where(tot > 0, Vt.max(1) / np.maximum(tot, 1e-12), 0).astype(np.float16)
    rep = dict(version=VERSION, code=(str(Path(__file__).resolve()) if os.environ.get("PV_PROVENANCE_HOST") == "1" else Path(__file__).name), ds=ds, seq=seq, inst_layer=il, objects_file=of, n_points=int(len(X)),
               rule='= full_v2/points.py:build_points clipcat path (finalize_seq.py:381-399 call), same vox/step/conf>=2/z (0.1,150)/flush/order; '
                    'sem = argmax of depth_conf-weighted seg votes per voxel (classes = meta.seg_classes), 255 = no vote; sem_frac = winner share',
               n_building_samples_dropped_by_z150=n_far, seg_classes=meta['seg_classes'],
               sem_hist={meta['seg_classes'][k] if k < NC else 'none': int(v) for k, v in zip(*np.unique(sem, return_counts=True))})
    ref = sd / 'points_static.npz'
    if ref.exists():
        z = np.load(ref); same = len(z['xyz']) == len(X)
        rep['vs_points_static'] = dict(n_ref=int(len(z['xyz'])), same_n=same,
                                       xyz_equal=bool(same and np.array_equal(z['xyz'], X)), rgb_equal=bool(same and np.array_equal(z['rgb'], Cc)),
                                       weight_equal=bool(same and np.array_equal(z['weight'], W)))
    rep['seconds'] = round(time.time() - t0, 1)
    if write:
        tmp = sd / f'points_static_sem.npz.tmp.{os.getpid()}'
        with open(tmp, 'wb') as f:
            np.savez_compressed(f, xyz=X, rgb=Cc, weight=W, sem=sem, sem_frac=frac, seg_classes=np.array(meta['seg_classes']))
        os.replace(tmp, sd / 'points_static_sem.npz')
        (sd / '_work').mkdir(exist_ok=True); json.dump(rep, open(sd / '_work' / 'points_sem_report.json', 'w'), indent=1)
    return rep


def register_meta(ds, seq, layers):
    """Adds an improve5_item3 section to meta.json (fcntl lock O/IMPROVE5/meta.lock; re-read -> modify -> write inside the lock)."""
    sd = O / ds / seq
    Path(LOCK).parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, 'a') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            m = json.load(open(sd / 'meta.json'))
            m.setdefault('improve5', {})['item3'] = dict(version=VERSION, layers=layers, time=(time.strftime('%Y-%m-%d %H:%M') if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None))
            tmp = sd / f'meta.json.tmp.{os.getpid()}'; json.dump(m, open(tmp, 'w'), indent=1, ensure_ascii=False); os.replace(tmp, sd / 'meta.json')
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--ds', required=True); ap.add_argument('--seq', required=True)
    ap.add_argument('--what', default='farbld,sem'); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--dry', action='store_true')
    ap.add_argument('--meta', action='store_true')
    a = ap.parse_args(); what = a.what.split(','); res = {}
    if 'farbld' in what:
        d = build_farbld(a.ds, a.seq, write=not a.dry); res['farbld'] = {k: d[k] for k in ('n_building', 'n_building_boxed_before', 'n_nobox', 'fit_status', 'seconds')}
    if 'sem' in what:
        r = build_points_sem(a.ds, a.seq, workers=a.workers, write=not a.dry); res['sem'] = {k: r.get(k) for k in ('n_points', 'vs_points_static', 'n_building_samples_dropped_by_z150', 'seconds')}
    if a.meta and not a.dry:
        register_meta(a.ds, a.seq, {k: v for k, v in (('objects_farbld_v2.json', 'farbld' in what), ('points_static_sem.npz', 'sem' in what)) if v})
    print(json.dumps(res, ensure_ascii=False))

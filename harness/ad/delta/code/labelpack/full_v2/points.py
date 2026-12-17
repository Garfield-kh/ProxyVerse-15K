"""full_v2: rebuild points_static.npz / points_clip_concat.npz from v2's own depth, following the v1 implementation rule by rule.

v1 source (P=$V2B_PROJ/code/labelpack):
  waymo/nuscenes : full_roll/optimize.py:phase_features + full_roll/common.py (voxel/backproject/K_hw)
                   15cm; incremental voxel per clip (flush every 50 training frames or at the clip's last frame, then voxelize the fused points),
                   clip clouds concatenated sorted by file name = clip_concat; whole segment voxelized again at 15cm = static
  scannetpp      : full_scannetpp/optimize.py:phase_features (same as full_roll, vox=1cm)
  ca1m           : full_ca1m/gt_features.py:features (one-shot 1cm voxel per clip, K from cams[i].image_hw,
                   clips concatenated in first-appearance order; then a 1cm voxel pass over the whole segment)
  oxspires       : clip_concat = full_roll2/baseline/optimize.py:phase_features (15cm, same as full_roll)
                   static = full_roll2/fix_snapshot/fusion.py:exact_union (exact xyz dedup, weights summed, rgb from the first;
                   called by full_roll2/ox_final_cpu.py), voxel_m=None
  spatialvid     : full_spatialvid/seq_copy/optimize.py:phase_features + seq_copy/common.py
                   vox=0.01/scale_to_metric_est (relative units), step=4, pixel center +0.5, no 150m cutoff, K scaled proportionally
  dronescapes/dl3dv: not in this module (dronescapes stays v1, see build.py)
common: only non-held-out frames, depth_conf>=2, drop dynamic instance pixels (static(o)=o.static or kind not in {dyn,dynamic,human});
weight=the pixel conf; rgb is the frames color nearest-neighbour rescaled to the depth resolution. Filled frames with no clip get source_clip='_gap' and form their own clip.
v2 differences: inst is the v2 global ID, dynamic check uses v2 objects.json; also excludes caller-supplied exclude frames (filled_lowq / arkit_fallback).

points_static convention (replaces v1's whole-segment second-pass voxel average / exact union): clip concat convention --
  each window is voxelized on its own first (in-window fusion as in the table above: incr=flush every 50 frames / once), then concatenated directly in window-name order, no global second-pass voxel.
  window = real clip (source_clip); filled frames by window: DL3DV uses frame_index.source (the 48-frame window that generated the fill), other datasets
  = consecutive fill runs of the same camera, chunked by the median frame count of this sequence's clips (~clip window length).
  STATIC_VOX: 1cm for metric datasets (each clip is voxelized at 1cm on its own); spatialvid 0.01/scale_to_metric_est (= the 1cm equivalent already used by v1);
  dl3dv uses voxel_size_relative_units from v1 fusion.json (.0025 x median depth of training frames, relative units).
points_clip_concat keeps the v1 convention (bit-exact reproduction of v1 rules, all filled frames in one '_gap' group), as a comparison baseline.
"""
import os, json, time, collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2

cv2.setNumThreads(1)
P = Path((__import__("os").environ['V2B_PROJ']))
CODE = 'code/labelpack/'

RULES = {
    'waymo': dict(mode='incr', vox=.15, step=8, pix='corner', K='std', order='sorted', static='voxel',
                  src=CODE + 'full_roll/optimize.py:phase_features + full_roll/common.py:voxel/backproject/K_hw'),
    'nuscenes': dict(mode='incr', vox=.15, step=8, pix='corner', K='std', order='sorted', static='voxel',
                     src=CODE + 'full_roll/optimize.py:phase_features + full_roll/common.py:voxel/backproject/K_hw'),
    'scannetpp': dict(mode='incr', vox=.01, step=8, pix='corner', K='std', order='sorted', static='voxel',
                      src=CODE + 'full_scannetpp/optimize.py:phase_features + full_scannetpp/common.py'),
    'ca1m': dict(mode='once', vox=.01, step=8, pix='corner', K='image_hw', order='first_seen', static='voxel',
                 src=CODE + 'full_ca1m/gt_features.py:features + full_ca1m/common.py'),
    'oxspires': dict(mode='incr', vox=.15, step=8, pix='corner', K='std', order='sorted', static='exact_union',
                     src=CODE + 'full_roll2/baseline/optimize.py:phase_features (clip_concat) + '
                         'full_roll2/fix_snapshot/fusion.py:exact_union via full_roll2/ox_final_cpu.py (static)'),
    'spatialvid': dict(mode='incr', vox=None, step=4, pix='center', K='scale', order='sorted', static='voxel',
                       src=CODE + 'full_spatialvid/seq_copy/optimize.py:phase_features + seq_copy/common.py'),
}
RULES['dl3dv'] = dict(mode='once', vox=None, step=2, pix='center', K='label', order='sorted', static='voxel', rgb='area',
                      src=CODE + 'full_dl3dv/build.py:286-268 (each source voxelized first, then concatenated = clip_concat; then global voxelization = v1 static) + full_dl3dv/common.py:unproj/label_K/voxel')
STATIC_VOX = {'waymo': .01, 'nuscenes': .01, 'scannetpp': .01, 'ca1m': .01, 'oxspires': .01}   # the rest see build_points
FLUSH_EVERY = 50
# points_static final versions (both the window 1cm concat and the v1 global fusion are produced; whichever gives a held-out AbsRel point-cloud metric no worse than clip is used)
#   'win1cm' = voxelize each window at STATIC_VOX then concatenate directly; 'v1fuse' = clip_concat of v2 depths then whole-segment voxel by v1 rules (RULES vox) / exact union (oxspires)
#   'clipcat' = each clip's clip voxel cloud concatenated as is + fill windows recomputed with the same voxel params (added; preferred under equal conditions)
STATIC_PICK = {'ca1m': 'win1cm', 'waymo': 'clipcat', 'nuscenes': 'clipcat'}   # ca1m=win; waymo/nus=clipcat (C4 eval identical to clip); the rest to be evaluated
STATIC_PICK_DEFAULT = 'win1cm'   # unevaluated datasets keep the original rule (window 1cm concat)


def static(o):
    return o.get('static', o.get('kind') not in ['dyn', 'dynamic', 'human'])


def rd(p):
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED)


def resize(a, hw):
    return cv2.resize(a, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)


def k_hw(K, rgb_hw, hw, how):
    k = np.array(K, float).copy(); sy, sx = hw[0] / rgb_hw[0], hw[1] / rgb_hw[1]
    if how == 'scale':  # seq_copy/common.py
        k[0, :] *= sx; k[1, :] *= sy
    else:  # full_roll/common.py
        k[0, 0] *= sx; k[1, 1] *= sy; k[0, 2] = (k[0, 2] + .5) * sx - .5; k[1, 2] = (k[1, 2] + .5) * sy - .5
    return k


def backproject(D, K, T, mask, step, pix):
    v, u = np.mgrid[0:D.shape[0]:step, 0:D.shape[1]:step]; z = D[::step, ::step]
    if pix == 'center':  # seq_copy/common.py; dl3dv unproj is z>0 (mask already includes D>0)
        ok = (z > 1e-7) & np.isfinite(z); off = .5
    else:
        ok = (z > .1) & np.isfinite(z) & (z < 150); off = 0.
    valid = ok.copy()
    ok &= mask[::step, ::step]
    v, u, z = v[ok], u[ok], z[ok]
    pc = np.stack([(u + off - K[0, 2]) / K[0, 0] * z, (v + off - K[1, 2]) / K[1, 1] * z, z], 1)
    return (pc @ T[:3, :3].T + T[:3, 3]).astype(np.float32), v, u, valid


def voxel(x, vox, weights=None, rgb=None):
    """= full_roll/common.py:voxel (keys are int64, grouping and order identical to the int32/packed version, just no overflow)."""
    if len(x) == 0: return x, np.zeros(0, np.float32), np.empty((0, 3), np.uint8)
    key = np.floor(x / vox).astype(np.int64); uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    w = np.ones(len(x)) if weights is None else weights
    sw = np.bincount(inv, weights=w); out = np.stack([np.bincount(inv, weights=x[:, j] * w) / sw for j in range(3)], 1).astype(np.float32)
    col = np.stack([np.bincount(inv, weights=rgb[:, j] * w) / sw for j in range(3)], 1).clip(0, 255).astype(np.uint8) if rgb is not None else np.zeros((len(out), 3), np.uint8)
    return out, sw.astype(np.float32), col


def exact_union(x, c, w):
    """= full_roll2/fix_snapshot/fusion.py:exact_union."""
    ux, first, inv = np.unique(x, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    ww = np.bincount(inv, weights=w).astype(np.float32)
    assert np.array_equal(ux[inv], x)
    return ux, c[first], ww


def _save_npz(p, keys, arrs):
    """write tmp first, then unlink the old name (may be a hard link to v1), then os.replace; never write the old inode in place."""
    p = Path(p); tmp = p.with_name(p.name + f'.tmp.{os.getpid()}')
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, **{k: arrs[k] for k in keys})
    if p.exists() or p.is_symlink(): os.unlink(p)
    os.replace(tmp, p)


def _save_json(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_name(p.name + f'.tmp.{os.getpid()}')
    with open(tmp, 'w') as f: json.dump(x, f, ensure_ascii=False, indent=1, default=lambda v: v.tolist() if hasattr(v, 'tolist') else float(v))
    if p.exists() or p.is_symlink(): os.unlink(p)
    os.replace(tmp, p)


def _v1_counts(ds, seq):
    d = P / 'labels/_full_v19' / ds / (seq + '_full'); out = dict(v1_dir=str(d))
    try:
        if ds == 'dl3dv':
            f = json.load(open(d / 'fusion.json'))
            out.update(n_points_clip_concat=f.get('n_baseline'), n_points_static=f.get('n_joint')); return out
        f = json.load(open(d / 'joint_report.json')).get('fusion', {})
        out.update(n_points_clip_concat=f.get('n_points_clip_concat'), n_points_static=f.get('n_points_full'))
    except Exception as e:
        out['error'] = repr(e)
    return out


def _clip_of(r):
    return r.get('source_clip') or '_gap'


def windows(ds, rows):
    """points_static window split: reused frames = source clip; filled frames = DL3DV generating window (source), other datasets = consecutive same-camera fill runs chunked by the clip median frame count."""
    out = {}
    clen = collections.Counter(_clip_of(r) for r in rows if not str(_clip_of(r)).startswith('_'))
    L = int(np.median(list(clen.values()))) if clen else 150
    L = max(L, 1)
    runs = collections.defaultdict(list)   # cam -> current fill run
    cur = {}
    for i, r in enumerate(rows):
        c = _clip_of(r)
        if not str(c).startswith('_'):
            out[i] = c; cur.pop(r.get('camera_id', 'cam'), None); continue
        if ds == 'dl3dv':
            out[i] = c; continue
        cam = r.get('camera_id', 'cam')
        st = cur.get(cam)
        if st is None or st[1] >= L:
            st = [f'_gapwin_{cam}_{i:05d}', 0]; cur[cam] = st
        st[1] += 1; out[i] = st[0]
    return out


def build_points(ds, seq, od: Path, rows: list, exclude: set, workers: int = 8, write: bool = True) -> dict:
    od = Path(od); t0 = time.time()
    if ds not in RULES: raise NotImplementedError(f'points.py does not handle {ds} (dronescapes stays v1)')
    assert '_full_v19' not in [q.name for q in od.resolve().parents] and od.resolve().parent.parent.name != '_full_v19', od
    R = dict(RULES[ds]); meta = json.load(open(od / 'meta.json')); cams = json.load(open(od / 'cameras.json'))
    objects = json.load(open(od / 'objects.json'))
    assert len(cams) == len(rows), (len(cams), len(rows))
    if ds == 'dl3dv':
        R['vox'] = float(json.load(open(P / 'labels/_full_v19' / ds / (seq + '_full') / 'fusion.json'))['voxel_size_relative_units'])
    if R['vox'] is None: R['vox'] = .01 / max(float(meta.get('scale_to_metric_est') or 1), 1e-6)
    svox = STATIC_VOX.get(ds, R['vox'])
    vox, step, scale = R['vox'], R['step'], float(meta['depth_scale'])
    rgb_hw = (meta['H'], meta['W'])
    dyn = sorted({int(o['id']) for o in objects if not static(o)})
    exclude = {int(x) for x in (exclude or ())}
    excluded = collections.Counter(); used = []
    for i, r in enumerate(rows):
        assert int(r.get('f', i)) == i
        if r.get('holdout'): excluded['holdout'] += 1; continue  # held-out frames are excluded before any depth is read
        if i in exclude:
            why = 'filled_lowq' if r.get('frame_src') == 'filled_lowq' else (r.get('model_exclude') or 'exclude_other')
            excluded[why] += 1; continue
        used.append(i)

    def one(i):
        D0 = rd(od / 'depth' / f'{i:05d}.png')
        if D0 is None: raise RuntimeError(('missing_depth', ds, seq, i))
        cf = rd(od / 'depth_conf' / f'{i:05d}.png'); ins = rd(od / 'inst' / f'{i:05d}.png')
        if cf is None or ins is None: raise RuntimeError(('missing_conf_or_inst', ds, seq, i))
        D = D0.astype(np.float32) * scale; hw = D.shape
        if ins.shape != hw: ins = resize(ins, hw)
        if cf.shape != hw: cf = resize(cf, hw)
        im = resize(cv2.imread(str(od / 'frames' / f'{i:05d}.jpg')), hw)
        if R.get('rgb') == 'area': im = cv2.resize(cv2.imread(str(od / 'frames' / f'{i:05d}.jpg')), (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
        src_hw = cams[i].get('image_hw', list(rgb_hw)) if R['K'] == 'image_hw' else rgb_hw
        if R['K'] == 'label':
            K = np.array(cams[i]['K'], float); K[:2] *= float(meta['label_res_scale'])
        else:
            K = k_hw(cams[i]['K'], src_hw, hw, R['K'])
        T = np.array(cams[i]['c2w'])
        isdyn = np.isin(ins, dyn) if dyn else np.zeros(hw, bool)
        mask = (cf >= 2) & ~isdyn
        if ds == 'dl3dv': mask &= D > 0
        x, v, u, valid = backproject(D, K, T, mask, step, R['pix'])
        ndyn = int((valid & (cf[::step, ::step] >= 2) & isdyn[::step, ::step]).sum())
        w = cf[v, u].astype(np.float32 if R['mode'] == 'once' else float)
        return x, im[v, u, ::-1], w, ndyn

    win = windows(ds, rows)
    clips = {}; done = {}; first_seen = []
    lastf = {}
    for i in used: lastf[_clip_of(rows[i])] = i
    swin = {}; sdone = {}; slast = {}
    for i in used: slast[win[i]] = i
    n_dyn = 0; per_clip_frames = collections.Counter(); gwin = {}; gdone = {}
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for i, (x, co, w, ndyn) in zip(used, ex.map(one, used)):
            # points_static: in-window voxel (svox), finished at the window's last frame, then concatenated directly
            wk = win[i]; sst = swin.setdefault(wk, dict(x=[], rgb=[], w=[], since=0))
            sst['x'].append(x); sst['rgb'].append(co); sst['w'].append(w); sst['since'] += 1
            sfin = i == slast[wk]
            if R['mode'] == 'incr' and (sst['since'] >= FLUSH_EVERY or sfin):
                xx, ww, cc = voxel(np.concatenate(sst['x']), svox, np.concatenate(sst['w']), np.concatenate(sst['rgb']))
                sst.update(x=[xx], rgb=[cc], w=[ww], since=0)
            if sfin:
                if R['mode'] == 'once':
                    xx, ww, cc = voxel(np.concatenate(sst['x']), svox, np.concatenate(sst['w']), np.concatenate(sst['rgb']))
                else:
                    xx, ww, cc = sst['x'][0], sst['w'][0], sst['rgb'][0]
                sdone[wk] = (xx, cc, ww); swin.pop(wk)
            if str(wk).startswith('_'):
                # clipcat fill windows: recomputed with the same voxel params as clips (vox, incr/once flow)
                gst = gwin.setdefault(wk, dict(x=[], rgb=[], w=[], since=0))
                gst['x'].append(x); gst['rgb'].append(co); gst['w'].append(w); gst['since'] += 1
                if R['mode'] == 'incr' and (gst['since'] >= FLUSH_EVERY or sfin):
                    xx, ww, cc = voxel(np.concatenate(gst['x']), vox, np.concatenate(gst['w']), np.concatenate(gst['rgb']))
                    gst.update(x=[xx], rgb=[cc], w=[ww], since=0)
                if sfin:
                    if R['mode'] == 'once':
                        xx, ww, cc = voxel(np.concatenate(gst['x']), vox, np.concatenate(gst['w']), np.concatenate(gst['rgb']))
                    else:
                        xx, ww, cc = gst['x'][0], gst['w'][0], gst['rgb'][0]
                    gdone[wk] = (xx, cc, ww); gwin.pop(wk)
            clip = _clip_of(rows[i]); n_dyn += ndyn; per_clip_frames[clip] += 1
            if clip not in clips and clip not in done: first_seen.append(clip)
            st = clips.setdefault(clip, dict(x=[], rgb=[], w=[], since=0))
            st['x'].append(x); st['rgb'].append(co); st['w'].append(w); st['since'] += 1
            final = i == lastf[clip]
            if R['mode'] == 'incr' and (st['since'] >= FLUSH_EVERY or final) and st['x']:
                xx, ww, cc = voxel(np.concatenate(st['x']), vox, np.concatenate(st['w']), np.concatenate(st['rgb']))
                st.update(x=[xx], rgb=[cc], w=[ww], since=0)
            if final:
                if R['mode'] == 'once':
                    xx, ww, cc = voxel(np.concatenate(st['x']), vox, np.concatenate(st['w']), np.concatenate(st['rgb']))
                else:
                    xx, ww, cc = st['x'][0], st['w'][0], st['rgb'][0]
                done[clip] = (xx, cc, ww); clips.pop(clip)
    assert not clips, list(clips)
    order = first_seen if R['order'] == 'first_seen' else sorted(done, key=lambda c: c + '.npz')
    if order:
        X = np.concatenate([done[c][0] for c in order]); C = np.concatenate([done[c][1] for c in order]); W = np.concatenate([done[c][2] for c in order])
    else:
        X = np.empty((0, 3), np.float32); C = np.empty((0, 3), np.uint8); W = np.empty(0, np.float32)
    concat = dict(xyz=X, rgb=C, weight=W)
    assert not swin, list(swin)
    sorder = sorted(sdone)
    if sorder:
        sx = np.concatenate([sdone[c][0] for c in sorder]); sc = np.concatenate([sdone[c][1] for c in sorder]); sw = np.concatenate([sdone[c][2] for c in sorder])
    else:
        sx = np.empty((0, 3), np.float32); sc = np.empty((0, 3), np.uint8); sw = np.empty(0, np.float32)
    win = dict(xyz=sx, rgb=sc, weight=sw.astype(np.float32))
    # v1 global fusion: clip_concat of v2's own depths -> v1 static rules (whole-segment vox voxel; oxspires exact xyz union)
    if R['static'] == 'exact_union':
        fx, fc, fw = exact_union(X, C, W.astype(np.float64)) if len(X) else (X, C, W)
    else:
        fx, fw, fc = voxel(X, vox, W.astype(np.float64), C.astype(np.float64)) if len(X) else (X, W, C)
    v1f = dict(xyz=fx.astype(np.float32), rgb=fc.astype(np.uint8), weight=np.asarray(fw, np.float32))
    # clipcat: reused part = each real clip's clip voxel cloud (v2 reused-frame depth = clip depth, bit-identical to the per-clip components of v1 clip_concat) concatenated as is,
    #   no further voxel/average; fill windows recomputed with the same voxel params as clips and appended (the whole '_gap' group is unused)
    assert not gwin, list(gwin)
    cparts = [done[c] for c in order if not str(c).startswith('_')] + [gdone[k] for k in sorted(gdone)]
    if cparts:
        ccat = dict(xyz=np.concatenate([p[0] for p in cparts]), rgb=np.concatenate([p[1] for p in cparts]), weight=np.concatenate([p[2] for p in cparts]).astype(np.float32))
    else:
        ccat = dict(xyz=np.empty((0, 3), np.float32), rgb=np.empty((0, 3), np.uint8), weight=np.empty(0, np.float32))
    pick = STATIC_PICK.get(ds, STATIC_PICK_DEFAULT)
    full = {'v1fuse': v1f, 'win1cm': win, 'clipcat': ccat}[pick]
    keys = ['xyz', 'weight', 'rgb'] if ds == 'ca1m' else ['xyz', 'rgb', 'weight']  # same field order as the v1 npz
    t_fuse = time.time() - t0
    if write:
        _save_npz(od / 'points_clip_concat.npz', keys, concat)
        _save_npz(od / 'points_static.npz', keys, full)
        _save_npz(od / 'points_static_win1cm.npz', keys, win)
        _save_npz(od / 'points_static_v1fuse.npz', keys, v1f)
        _save_npz(od / 'points_static_clipcat.npz', keys, ccat)
    report = dict(
        ds=ds, seq=seq, code=(str(Path(__file__).resolve()) if os.environ.get("PV_PROVENANCE_HOST") == "1" else Path(__file__).name), v1_code=R['src'],
        rule=dict(voxel=vox, voxel_unit='relative(SfM)' if ds == 'spatialvid' else 'm', conf_min=2, step=step,
                  pixel=('u+0.5' if R['pix'] == 'center' else 'u'), z_range=('>1e-7' if R['pix'] == 'center' else '(0.1,150)'),
                  clip_fusion=('once per clip' if R['mode'] == 'once' else f'incremental per clip, flush every {FLUSH_EVERY} frames + clip end'),
                  clip_order=R['order'], static_v1_rule_not_used=('exact xyz union' if R['static'] == 'exact_union' else f'voxel {vox}'),
                  points_static=f'final={pick}; see points_static_win1cm / points_static_v1fuse / points_static_clipcat',
                  points_static_win1cm=f'clip concatenation convention: each window voxelized separately at {svox} (in-window flow same as clip_concat), concatenated sorted by window name, no global second voxelization',
                  points_static_v1fuse=('exact xyz union of v2 depth clip_concat (v1 oxspires rule)' if R['static'] == 'exact_union' else f'v2 depth clip_concat then whole-segment voxel {vox} (v1 static rule)'),
                  points_static_clipcat=f'clip voxel cloud of each real clip ({vox}) concatenated as is + gap-fill windows voxelized at the same clip voxel size and merged, no global second voxelization',
                  points_static_pick=pick,
                  static_voxel=svox, clip_concat='v1 convention (bit-for-bit reproduction)',
                  depth_scale=scale, weight='depth_conf', dynamic='objects.json: not static(o) -> inst id masked', gap_clip='_gap'),
        n_rows=len(rows), n_frames_used=len(used), n_excluded=dict(excluded), frames_used_by_clip=dict(per_clip_frames),
        n_dynamic_ids=len(dyn), n_dynamic_samples_removed=n_dyn,
        n_points=dict(clip_concat=int(len(X)), static=int(len(full['xyz'])), static_win1cm=int(len(sx)), static_v1fuse=int(len(fx)), static_clipcat=int(len(ccat['xyz'])), clipcat_fill_windows=len(gdone)), clip_points={c: int(len(done[c][0])) for c in order},
        static_windows={k: int(len(sdone[k][0])) for k in sorder}, n_static_windows=len(sorder),
        v1=_v1_counts(ds, seq), seconds=round(time.time() - t0, 1), seconds_fuse=round(t_fuse, 1), written=write, time=time.time())
    if write: _save_json(od / '_work' / 'points_report.json', report)
    return report


def compare_v1(ds, seq, od=None):
    """compare the new npz with the v1 npz: point count, per-point coordinate diff when order matches, nearest-neighbour distance."""
    from scipy.spatial import cKDTree
    od = Path(od or P / 'labels/_full_v19_v2' / ds / (seq + '_full')); v1 = P / 'labels/_full_v19' / ds / (seq + '_full'); out = {}
    for name in ['points_clip_concat.npz', 'points_static.npz']:
        a = np.load(od / name); b = np.load(v1 / name); xa, xb = a['xyz'], b['xyz']
        r = dict(n_v2=len(xa), n_v1=len(xb), same_inode=os.path.samefile(od / name, v1 / name), keys_v2=a.files, keys_v1=b.files,
                 dtypes_equal=all(a[k].dtype == b[k].dtype for k in b.files))
        if len(xa) == len(xb):
            r.update(xyz_max_abs=float(np.abs(xa - xb).max()) if len(xa) else 0., rgb_equal=bool(np.array_equal(a['rgb'], b['rgb'])),
                     weight_max_abs=float(np.abs(a['weight'] - b['weight']).max()) if len(xa) else 0.)
        if len(xa) and len(xb):
            dab = cKDTree(xb).query(xa, workers=4)[0]; dba = cKDTree(xa).query(xb, workers=4)[0]
            r.update(nn_v2_to_v1_med=float(np.median(dab)), nn_v2_to_v1_p99=float(np.percentile(dab, 99)),
                     nn_v1_to_v2_med=float(np.median(dba)), nn_v1_to_v2_p99=float(np.percentile(dba, 99)))
        out[name] = r
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('ds'); ap.add_argument('seq'); ap.add_argument('--dry', action='store_true')
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--compare', action='store_true')
    a = ap.parse_args(); od = P / 'labels/_full_v19_v2' / a.ds / (a.seq + '_full')
    rows = json.load(open(od / 'frame_index.json'))
    excl = {i for i, r in enumerate(rows) if r.get('frame_src') == 'filled_lowq' or r.get('model_exclude')}
    rep = build_points(a.ds, a.seq, od, rows, excl, workers=a.workers, write=not a.dry)
    print(json.dumps({k: rep[k] for k in ['n_frames_used', 'n_excluded', 'n_points', 'v1', 'seconds']}, ensure_ascii=False))
    if a.compare and not a.dry: print(json.dumps(compare_v1(a.ds, a.seq, od), ensure_ascii=False, default=str))

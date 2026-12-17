

import argparse, glob, json, os, sys, time, traceback
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot

P = (__import__("os").environ["V2B_PROJ"])
L = f'{P}/labels/nuscenes'
OUT = f'{L}/_zfix_clips_v16'
BK = '_prezfix_v16'
VER = 'zfix-v16b-clip'
FILES = ['cameras.json', 'objects.json', 'objects_gt.json', 'humans_pose.json', 'meta.json', 'humans_pose_v2.json', 'objects_boxcheck_v16.json']
DEPTH_SCALE = 0.004

def jload(p):
    with open(p) as f:
        return json.load(f)

def jdump(o, p):
    tmp = p + '.tmp_zfixrev16b'
    with open(tmp, 'w') as f:
        json.dump(o, f, ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    os.replace(tmp, p)

def rot_from_g(gx, gy):
    g = float(np.hypot(gx, gy))
    if g < 1e-12:
        return np.eye(3)
    return Rot.from_rotvec(np.array([gy, -gx, 0.0]) / g * np.arctan(g)).as_matrix()

def make_T(row, e):
    A, gx, gy = row
    R = rot_from_g(gx, gy)
    dz = A + gx * e[0] + gy * e[1]
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = e + np.array([0, 0, dz]) - R @ e
    return T

def tp(T, p):
    return T[:3, :3] @ np.asarray(p, float) + T[:3, 3]

def r4(a, k=4):
    return np.round(np.asarray(a, float), k).tolist()

def fit_box(pts):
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

def box_corners(c, s, R):
    c, s, R = np.asarray(c, float), np.asarray(s, float), np.asarray(R, float)
    sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return c + (sg * s / 2) @ R.T

def proj_bbox_full(b, K, w2c, W, H):
    Pp = box_corners(b['center'], b['size'], b['R']) @ w2c[:3, :3].T + w2c[:3, 3]
    if (Pp[:, 2] < 0.3).any():
        return None
    uv = (K @ Pp.T).T; uv = uv[:, :2] / uv[:, 2:]
    x0, y0 = np.clip(uv.min(0), 0, [W, H]); x1, y1 = np.clip(uv.max(0), 0, [W, H])
    return [x0, y0, x1, y1] if x1 > x0 and y1 > y0 else None

def bbox_iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-6)

def refit_static(d, meta, objs, cams_old, cams_new):

    fit = {o['id']: o for o in objs if o.get('box_src') == 'fit' and o.get('kind') == 'static_inst'}
    if not fit:
        return {}, []
    st = jload(f'{d}/inst_stats.json')['static']
    dh, dw = meta['depth_hw']; sd = meta['depth_res_scale']
    byf = {}
    for tid in fit:
        for r in st.get(str(tid), []):
            byf.setdefault(int(r[0]), []).append(tid)
    pc = {tid: [] for tid in fit}; bxs = {tid: [] for tid in fit}
    for i in sorted(byf):
        S = cv2.imread(f'{d}/inst/{i:05d}.png', cv2.IMREAD_UNCHANGED)
        Dw = cv2.imread(f'{d}/depth/{i:05d}.png', cv2.IMREAD_UNCHANGED).astype(np.float32) * DEPTH_SCALE
        Cw = cv2.imread(f'{d}/depth_conf/{i:05d}.png', cv2.IMREAD_UNCHANGED)
        K = np.array(cams_old[i]['K'], float); Kd = K.copy(); Kd[:2] *= sd
        for tid in byf[i]:
            mk = S == tid; ar = int(mk.sum())
            if ar < 32:
                continue
            ys, xs = np.nonzero(mk)
            mw = cv2.resize(mk.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST)
            me = cv2.erode(mw, np.ones((3, 3), np.uint8)) > 0
            z = Dw[me]; ok = (Cw[me] >= 2) & (z > 0)
            if ok.sum() >= 10:
                yy, xx = np.nonzero(me); yy, xx, z = yy[ok], xx[ok], z[ok]
                md = np.median(z); k2 = np.abs(z - md) <= 0.25 * md
                yy, xx, z = yy[k2], xx[k2], z[k2]
                if len(z) > 400:
                    s_ = np.random.default_rng(i).choice(len(z), 400, replace=False); yy, xx, z = yy[s_], xx[s_], z[s_]
                Pc = np.stack([(xx - Kd[0, 2]) / Kd[0, 0] * z, (yy - Kd[1, 2]) / Kd[1, 1] * z, z], 1)
                pc[tid].append((i, Pc))
                bxs[tid].append((i, [xs.min() * 2 * sd, ys.min() * 2 * sd, (xs.max() + 1) * 2 * sd, (ys.max() + 1) * 2 * sd]))
    Kd0 = np.array(cams_old[0]['K'], float); Kd0[:2] *= sd
    out, repro = {}, []
    for tid, o in fit.items():
        if not pc[tid]:
            continue
        res = {}
        for tag, cams in (('old', cams_old), ('new', cams_new)):
            W_ = [Pc @ np.array(cams[i]['c2w'])[:3, :3].T + np.array(cams[i]['c2w'])[:3, 3] for i, Pc in pc[tid]]
            bx = fit_box(np.concatenate(W_))
            if bx is None:
                continue
            q = []
            for f, mb in bxs[tid][::max(1, len(bxs[tid]) // 20)]:
                pb = proj_bbox_full(bx, Kd0, np.linalg.inv(np.array(cams[f]['c2w'], float)), dw, dh)
                q.append(bbox_iou(pb, mb) if pb else 0.0)
            res[tag] = (bx, round(float(np.median(q)), 3), int(sum(len(p) for _, p in pc[tid])))
        if 'old' in res:
            ob = o['track'][0]
            repro.append(dict(id=tid, dc=float(np.abs(np.subtract(res['old'][0]['center'], ob['center'])).max()),
                              ds=float(np.abs(np.subtract(res['old'][0]['size'], ob['size'])).max()),
                              dq=abs(res['old'][1] - o.get('fit_q', 0)), dn=res['old'][2] - o.get('n_fit_pts', 0)))
        if 'new' in res:
            out[tid] = res['new']
    return out, repro

def backup(d, apply):
    b = f'{d}/{BK}'
    if not apply:
        return b if os.path.isdir(b) else d
    os.makedirs(f'{b}/points', exist_ok=True)
    for fn in FILES:
        if os.path.exists(f'{d}/{fn}') and not os.path.exists(f'{b}/{fn}'):
            os.link(f'{d}/{fn}', f'{b}/{fn}')
    for p in sorted(glob.glob(f'{d}/points/*.npz')):
        q = f'{b}/points/{os.path.basename(p)}'
        if not os.path.exists(q):
            os.link(p, q)
    return b

def static_spans(objs):

    out = []
    for o in objs:
        if o.get('box_src') != 'gt' or o.get('moving', True):
            continue
        tr = [t for t in o['track'] if t['f'] >= 0]
        if len(tr) < 2:
            continue
        C = np.array([t['center'] for t in tr]); Ck = np.array([t['center'] for t in tr if t.get('key')] or [[np.nan] * 3])
        out.append(dict(id=o['id'], cls=o['cls'], n=len(tr), z_span=float(np.ptp(C[:, 2])), z_std=float(C[:, 2].std()),
                        xy_span=float(np.ptp(C[:, :2], 0).max()), z_span_key=float(np.ptp(Ck[:, 2])) if len(Ck) > 1 else None))
    return out

def tr_track(objs, Ts, Rs):
    nfm1 = 0
    for o in objs:
        if o.get('box_src') != 'gt':
            continue
        for t in o['track']:
            f = t['f']
            if f < 0:
                nfm1 += 1; continue
            t['center'] = r4(tp(Ts[f], t['center']))
            t['R'] = r4(Rs[f] @ np.array(t['R'], float), 6)
    return nfm1

def do_clip(clip, apply):
    t0 = time.time()
    d = f'{L}/{clip}'
    if apply and os.path.exists(f'{d}/ZFIX_CLIP_V16_DONE'):
        return dict(clip=clip, status='already_done')
    src = backup(d, apply)
    meta = jload(f'{src}/meta.json'); st = meta.get('structure') or {}
    zc = st.get('z_correction') or {}
    rows = zc.get('dz_per_frame')
    if not rows:
        return dict(clip=clip, status='no_z_correction')
    cams = jload(f'{src}/cameras.json')
    n = len(cams)
    assert len(rows) == n, (len(rows), n)
    Ts = [make_T(rows[f], np.array(cams[f]['c2w'], float)[:3, 3]) for f in range(n)]
    Rs = [T[:3, :3] for T in Ts]
    rep = dict(clip=clip, n_frames=n)

    cams_new = [dict(c, c2w=(Ts[f] @ np.array(c['c2w'], float)).tolist()) for f, c in enumerate(cams)]

    og_old = jload(f'{src}/objects_gt.json'); ob_old = jload(f'{src}/objects.json')
    og = json.loads(json.dumps(og_old)); ob = json.loads(json.dumps(ob_old))
    rep['gt_f_minus1_rows'] = tr_track(og, Ts, Rs) + tr_track(ob, Ts, Rs)
    refit, repro = refit_static(d, meta, ob_old, cams, cams_new)
    nfit = 0
    for o in ob:
        if o['id'] in refit:
            bx, q, npts = refit[o['id']]
            o['track'] = [dict(f=-1, center=bx['center'], size=bx['size'], R=bx['R'])]
            o['fit_q_prezfix_v16'] = o.get('fit_q'); o['fit_q'] = q; o['n_fit_pts'] = npts; nfit += 1
    nfit_all = sum(1 for o in ob_old if o.get('box_src') == 'fit' and o.get('kind') == 'static_inst')
    rep['fit'] = dict(n=nfit_all, refit=nfit,
                      repro_center_max=round(max([r['dc'] for r in repro], default=0), 4),
                      repro_center_p50=round(float(np.median([r['dc'] for r in repro])) if repro else 0, 4),
                      repro_size_max=round(max([r['ds'] for r in repro], default=0), 4),
                      repro_fitq_max=round(max([r['dq'] for r in repro], default=0), 3),
                      repro_npts_absmax=int(max([abs(r['dn']) for r in repro], default=0)))
    if nfit:
        oldc = {o['id']: o['track'][0] for o in ob_old if o['id'] in refit}
        dzs = [refit[i][0]['center'][2] - oldc[i]['center'][2] for i in refit]
        rep['fit']['dz_center_p10_p50_p90'] = r4(np.percentile(dzs, [10, 50, 90]), 3)

    hp = None
    if os.path.exists(f'{src}/humans_pose.json'):
        hp = jload(f'{src}/humans_pose.json')
        known = {'conf', 'dist', 'f', 'filled', 'gt_kp_frame', 'h_px', 'kp2d', 'kp3d_world', 'occ', 'smplx', 'trunc'}
        nh = 0
        for p in hp['persons']:
            for fr in p['frames']:
                unk = set(fr) - known
                assert not unk, unk
                f = fr['f']; T = Ts[f]
                fr['kp3d_world'] = r4(np.asarray(fr['kp3d_world'], float) @ T[:3, :3].T + T[:3, 3])
                sx = fr.get('smplx') or {}
                if 'transl' in sx:
                    sx['transl'] = r4(tp(T, sx['transl']))
                if 'global_orient_world' in sx:
                    sx['global_orient_world'] = r4(Rot.from_matrix(Rs[f] @ Rot.from_rotvec(sx['global_orient_world']).as_matrix()).as_rotvec(), 5)
                nh += 1
        hp['coords'] = hp.get('coords', '') + ' [rev16b: clip world z-corrected (zfix-v16b-clip), per-frame rigid T_f applied]'
        rep['human_frames'] = nh

    sb, sa = static_spans(og_old), static_spans(og)
    rep['static'] = [dict(id=a['id'], cls=a['cls'], n=a['n'], z_span_before=round(b['z_span'], 4), z_span_after=round(a['z_span'], 4),
                          z_std_before=round(b['z_std'], 4), z_std_after=round(a['z_std'], 4),
                          xy_span_before=round(b['xy_span'], 4), xy_span_after=round(a['xy_span'], 4)) for b, a in zip(sb, sa)]

    K0 = np.array(cams[0]['K'], float)
    Wim, Him = meta['W'], meta['H']
    def prj(Pw, c2w, inimg=False):
        w2c = np.linalg.inv(c2w); Pc = Pw @ w2c[:3, :3].T + w2c[:3, 3]; m = Pc[:, 2] > 1.0
        if inimg:
            uv = (K0 @ Pc.T).T; uv = uv[:, :2] / np.maximum(uv[:, 2:], 1e-6)
            m &= (uv[:, 0] >= 0) & (uv[:, 0] < Wim) & (uv[:, 1] >= 0) & (uv[:, 1] < Him)
        uv = (K0 @ Pc[m].T).T; return uv[:, :2] / uv[:, 2:], m
    tro = {o['id']: {t['f']: t for t in o['track']} for o in og_old}; trn = {o['id']: {t['f']: t for t in o['track']} for o in og}
    epx_box, epx_pts, edep = [], [], []
    pfs = sorted(glob.glob(f'{src}/points/*.npz'))
    assert len(pfs) == n, (len(pfs), n)
    for f in np.linspace(0, n - 1, min(6, n)).astype(int):
        co, cn = np.array(cams[f]['c2w']), np.array(cams_new[f]['c2w'])
        for oid in tro:
            if f in tro[oid]:
                a, b = tro[oid][f], trn[oid][f]
                ua, ma = prj(box_corners(a['center'], a['size'], a['R']), co); ub, mb = prj(box_corners(b['center'], b['size'], b['R']), cn)
                if ma.all() and mb.all():
                    epx_box.append(float(np.abs(ua - ub).max()))
    rep['_cams_new'] = cams_new

    samp = set(np.linspace(0, n - 1, min(6, n)).astype(int).tolist())
    newpts = []
    for f, pf in enumerate(pfs):
        z = np.load(pf); Xo = z['xyz_cm'].astype(np.float64) / 100 + z['origin']
        T = Ts[f]; org = tp(T, z['origin'])
        dd = (Xo - z['origin']) @ T[:3, :3].T
        q = np.round(dd * 100)
        assert np.abs(q).max() < 32767
        extra = {k: z[k] for k in z.files if k not in ('xyz_cm', 'origin')}
        newpts.append((pf, q.astype(np.int16), org, extra))
        if f in samp:
            Xn = q / 100 + org
            sel = np.random.default_rng(f).choice(len(Xo), min(3000, len(Xo)), replace=False)
            ua, ma = prj(Xo[sel], np.array(cams[f]['c2w']), True); ub, mb = prj(Xn[sel], np.array(cams_new[f]['c2w']), True)
            m2 = ma & mb
            ua, _ = prj(Xo[sel][m2], np.array(cams[f]['c2w'])); ub, _ = prj(Xn[sel][m2], np.array(cams_new[f]['c2w']))
            if len(ua):
                e = np.linalg.norm(ua - ub, axis=1); epx_pts += [float(np.median(e)), float(np.percentile(e, 99))]
                wa = np.linalg.inv(np.array(cams[f]['c2w'])); wb = np.linalg.inv(np.array(cams_new[f]['c2w']))
                za = (Xo[sel][m2] @ wa[:3, :3].T + wa[:3, 3])[:, 2]; zb = (Xn[sel][m2] @ wb[:3, :3].T + wb[:3, 3])[:, 2]
                edep.append(float(np.abs(za - zb).max()))
    rep['reproj'] = dict(box_corner_px_max=round(max(epx_box, default=0), 5), n_box=len(epx_box),
                         pts_px_med=round(float(np.median(epx_pts[0::2])) if epx_pts else 0, 4),
                         pts_px_p99_max=round(max(epx_pts[1::2], default=0), 4),
                         pts_camdepth_absmax_m=round(max(edep, default=0), 4))

    zo = np.array([np.array(c['c2w'])[2, 3] for c in cams]); zn = np.array([np.array(c['c2w'])[2, 3] for c in cams_new])
    dxy = np.array([np.linalg.norm(np.array(cams_new[f]['c2w'])[:2, 3] - np.array(cams[f]['c2w'])[:2, 3]) for f in range(n)])
    Rd = [np.degrees(np.arccos(np.clip((np.trace(Rs[f]) - 1) / 2, -1, 1))) for f in range(n)]
    orth = max(float(np.abs(np.array(c['c2w'])[:3, :3] @ np.array(c['c2w'])[:3, :3].T - np.eye(3)).max()) for c in cams_new)
    rep['camera'] = dict(dz_cam_min=round(float((zn - zo).min()), 3), dz_cam_max=round(float((zn - zo).max()), 3),
                         dxy_cam_max_m=round(float(dxy.max()), 5), rot_deg_max=round(float(max(Rd)), 3),
                         z_step_absmax_before=round(float(np.abs(np.diff(zo)).max()) if n > 1 else 0, 4),
                         z_step_absmax_after=round(float(np.abs(np.diff(zn)).max()) if n > 1 else 0, 4), R_orth_err=orth)
    rep.pop('_cams_new')
    if apply:
        for pf, q, org, extra in newpts:
            pf = f'{d}/points/{os.path.basename(pf)}'
            tmp = pf[:-4] + '.tmp_zfixrev16b.npz'
            np.savez_compressed(tmp, xyz_cm=q, origin=org, **extra)
            os.replace(tmp, pf)
        jdump(cams_new, f'{d}/cameras.json')
        jdump(og, f'{d}/objects_gt.json')
        jdump(ob, f'{d}/objects.json')
        if hp is not None:
            jdump(hp, f'{d}/humans_pose.json')
        jdump(dict(version=VER, clip=clip, pivot='camera centre e_f of frame f (pre-correction clip frame)',
                   rule='X_new = T_f @ X_old for any world quantity observed at clip frame f; T_f = [R_f | e_f + (0,0,dz_f(e_f)) - R_f e_f], '
                        'R_f = minimal rotation +z -> (-gx,-gy,1)/|.| ; dz row [A,gx,gy] = meta.structure.z_correction.dz_per_frame_applied[f]',
                   T_per_frame=[np.round(T, 8).tolist() for T in Ts]), f'{d}/zfix_clip_v16.json')
        m = json.loads(json.dumps(meta)); s2 = m['structure']; z2 = s2['z_correction']
        z2['dz_per_frame_applied'] = z2.pop('dz_per_frame')
        z2['applied_to_clip'] = True
        z2['applied'] = {'version': VER, 'transform_file': 'zfix_clip_v16.json',
                         'backup_dir': BK + '/', 'how': 'per-frame rigid T_f (rotation from tilt about the camera centre + vertical shift)'}
        z2['rule'] = ('ALREADY APPLIED (rev16b): cameras/points/boxes/humans of this clip are in the corrected frame. '
                      'X_structure = T_clip_to_structure @ X_clip directly — do NOT add dz again. '
                      'dz_per_frame_applied kept for provenance; the pre-correction labelpack is in ' + BK + '/.')
        s2['z_corrected'] = True
        m['world'] = (meta.get('world') or '') + ' — rev16b 起已做逐帧高度校正（zfix-v16b-clip，与 structure 同系），见 zfix_clip_v16.json'
        jdump(m, f'{d}/meta.json')
        open(f'{d}/ZFIX_CLIP_V16_DONE', 'w').write(VER + '\n')
    rep['status'] = 'applied' if apply else 'dry'
    rep['runtime_s'] = round(time.time() - t0, 1)
    os.makedirs(f'{OUT}/per_clip', exist_ok=True)
    jdump(rep, f'{OUT}/per_clip/{clip}{"" if apply else "_dry"}.json')
    return rep

def run1(args):
    clip, apply = args
    try:
        r = do_clip(clip, apply)
        return clip, r.get('status'), r.get('runtime_s')
    except Exception:
        os.makedirs(f'{OUT}/_failed', exist_ok=True)
        open(f'{OUT}/_failed/{clip}.txt', 'w').write(traceback.format_exc())
        return clip, 'FAILED', traceback.format_exc()[-300:]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('clips', nargs='*'); ap.add_argument('--apply', action='store_true')
    ap.add_argument('--jobs', type=int, default=1); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    a = ap.parse_args()
    clips = a.clips or sorted(c for c in os.listdir(L) if c.startswith('scene-'))
    clips = clips[a.shard::a.nshards]
    print(len(clips), 'clips', 'apply' if a.apply else 'dry', flush=True)
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for r in pool.imap_unordered(run1, [(c, a.apply) for c in clips]):
                print(*r, flush=True)
    else:
        for c in clips:
            print(*run1((c, a.apply)), flush=True)

"""Step B (CPU): cross-check Multi-HMR (pose_v15, humans_pose.json) with Human3R (h3r_raw) per GT person-frame.

python pose_v2.py --list LIST.txt --stage inter   -> labels/_pose_v2_v16/inter/<ds>/<clip>.pkl  (+ calib rows for Waymo GT kp)
python pose_v2.py --list LIST.txt --stage write --calib labels/_pose_v2_v16/calib/calib_v2.json -> <clip>/humans_pose_v2.json

Human3R -> labelpack world: per-frame metric scale s_t = median(LiDAR depth / Human3R self depth) (9-frame median
filter); each detection's pelvis is projected with Human3R's own intrinsics, back-projected along the GT-K ray at
depth s_t*z, body (SMPL-X with Human3R betas, pelvis-relative, metric) rotated by the GT camera rotation.
'h3r_anchored' = Human3R body pose + root pitch/roll, put through exactly the Multi-HMR anchoring recipe
(box yaw, betas 0, scaled to GT box height, soles on box bottom, sigma 1 smoothing) -> pose-only comparison.
"""
import os, sys, json, argparse, pickle, csv, shutil
import numpy as np, torch, smplx
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import median_filter
import cv2
sys.path.insert(0, ((__import__("os").environ['V2B_PROJ'] + '/code/labelpack/pose')))
from pose_common import *
from pose_post import FK, anchor, box_info, rotz, yaw_of, gauss_smooth_quats, JN, PARENTS
from calib import W2S, procrustes

O2 = os.environ.get('POSE_V2_OUT', f'{LB}/_pose_v2_v16')   # IMPROVE5: env override (default unchanged)
BODY = list(range(22))           # SMPL24 minus hands for agreement
GROUND_CLS = ('road', 'sidewalk', 'crosswalk', 'parking', 'ground', 'terrain', 'driveway', 'walkable', 'floor')


# ---------------------------------------------------------------- ground (structure layer, LiDAR fallback)
class Ground:
    def __init__(self, d, meta):
        self.parts = []
        st = meta.get('structure')
        if st:
            T = np.array(st['T_clip_to_structure'], float)
            self.Tinv = np.linalg.inv(T)
            S = jload(os.path.normpath(f'{d}/{st["path"]}'))
            for e in S['entities']:
                if e.get('cls') not in GROUND_CLS:
                    continue
                g = e['geometry']
                parts = g['parts'] if g.get('type') == 'slab_chain' else [g]
                for p in parts:
                    if 'plane' not in p or 'outer_uv' not in p:
                        continue
                    fr = p['frame']
                    self.parts.append(dict(n=np.array(p['plane']['n']), d=p['plane']['d'], o=np.array(fr['origin']),
                                           u=np.array(fr['u']), v=np.array(fr['v']), poly=np.array(p['outer_uv'], np.float32),
                                           holes=[np.array(h, np.float32) for h in p.get('holes_uv', [])], cls=e['cls']))
        # zfix-rev16 (nuScenes): structure is in the ego-height-corrected frame; clip frame f is off by
        # dz_f(x,y) = A + gx*x + gy*y  ->  query structure at z+dz, slab height in clip frame = z_struct - dz. No-op if absent.
        # zfix-rev16b: clips whose labelpack is already z-corrected (meta.structure.z_corrected / z_correction.applied_to_clip)
        # live in the structure frame -> no dz (dz_per_frame was renamed dz_per_frame_applied there).
        zc = st.get('z_correction') if st else None
        done = bool(st and (st.get('z_corrected') or (isinstance(zc, dict) and zc.get('applied_to_clip'))))
        self.dz = np.array(zc['dz_per_frame'], float) if (not done and isinstance(zc, dict) and zc.get('dz_per_frame')) else None
        self.zfix_state = 'clip_z_corrected (zfix-rev16b, no dz)' if done else ('dz-subtract (zfix-rev16)' if self.dz is not None else 'none')
        self.lidar = None
        self.d = d

    def _lidar_grid(self):
        if self.lidar is None:
            pts = []
            pd = f'{self.d}/points'
            fs = sorted(os.listdir(pd)) if os.path.isdir(pd) else []
            for fn in fs[::5]:
                z = np.load(f'{pd}/{fn}')
                pts.append(z['xyz_cm'].astype(np.float32) / 100 + z['origin'])
            if not pts and os.path.exists(f'{self.d}/points_static.npz'):
                z = np.load(f'{self.d}/points_static.npz'); k = [x for x in z.files if 'xyz' in x][0]
                pts.append(z[k].astype(np.float32) if 'cm' not in k else z[k].astype(np.float32) / 100 + z['origin'])
            self.lidar = np.concatenate(pts) if pts else np.zeros((0, 3), np.float32)
            self.cell = {}
            if len(self.lidar):
                key = np.floor(self.lidar[:, :2] / 0.5).astype(np.int64)
                o = np.lexsort((key[:, 1], key[:, 0])); key, zz = key[o], self.lidar[o, 2]
                b = np.r_[0, np.where((np.diff(key, axis=0) != 0).any(1))[0] + 1, len(key)]
                for i in range(len(b) - 1):
                    seg = zz[b[i]:b[i + 1]]
                    if len(seg) >= 5:
                        self.cell[(int(key[b[i], 0]), int(key[b[i], 1]))] = float(np.percentile(seg, 5))
        return self.cell

    def z_at(self, x, y, zref, f=None):
        """ground height under (x,y) (labelpack world, clip frame f), source. Picks the containing slab closest to zref."""
        best = None
        dz = 0.0
        if self.dz is not None and f is not None:
            A, gx, gy = self.dz[f]; dz = float(A + gx * x + gy * y)
        if self.parts:
            p = self.Tinv @ np.array([x, y, zref + dz, 1.0]); p = p[:3]
            for q in self.parts:
                uv = ((p - q['o']) @ q['u'], (p - q['o']) @ q['v'])
                if cv2.pointPolygonTest(q['poly'], (float(uv[0]), float(uv[1])), False) < 0:
                    continue
                if any(cv2.pointPolygonTest(h, (float(uv[0]), float(uv[1])), False) >= 0 for h in q['holes']):
                    continue
                n = q['n']
                if abs(n[2]) < 0.7:
                    continue
                zs = -(q['d'] + n[0] * p[0] + n[1] * p[1]) / n[2]
                zw = (np.linalg.inv(self.Tinv) @ np.array([p[0], p[1], zs, 1]))[2] - dz
                if best is None or abs(zw - zref) < abs(best[0] - zref):
                    best = (float(zw), 'structure:' + q['cls'])
        if best is not None:
            return best
        cell = self._lidar_grid()
        if not cell:
            return None, None
        k = (int(np.floor(x / 0.5)), int(np.floor(y / 0.5)))
        vals = [cell[(k[0] + i, k[1] + j)] for i in (-1, 0, 1) for j in (-1, 0, 1) if (k[0] + i, k[1] + j) in cell]
        if not vals:
            return None, None
        return float(np.min(vals)), 'lidar_p5'


# ---------------------------------------------------------------- Human3R -> world
class Body:
    def __init__(self):
        self.m = smplx.create(f"{P}/ckpt", "smplx", gender="neutral", use_pca=False, flat_hand_mean=True, num_betas=10)

    def rel(self, rotvec, betas):
        """pelvis-relative SMPL24 joints and min/all vertices in the frame of the given global orient (rotvec[:,0])."""
        out_j, out_v = [], []
        for i in range(0, len(rotvec), 256):
            rv = torch.tensor(rotvec[i:i + 256], dtype=torch.float32); n = rv.shape[0]
            with torch.no_grad():
                o = self.m(global_orient=rv[:, 0], body_pose=rv[:, 1:22].reshape(n, -1),
                           betas=torch.tensor(betas[i:i + 256], dtype=torch.float32),
                           left_hand_pose=torch.zeros(n, 45), right_hand_pose=torch.zeros(n, 45), jaw_pose=torch.zeros(n, 3),
                           leye_pose=torch.zeros(n, 3), reye_pose=torch.zeros(n, 3), expression=torch.zeros(n, 10))
            j = o.joints.numpy(); v = o.vertices.numpy(); pel = j[:, :1]
            out_j.append(j[:, list(range(22)) + [28, 43]] - pel); out_v.append(v[:, ::7] - pel)
        return np.concatenate(out_j), np.concatenate(out_v)


def frame_scale(z, d, meta, geo):
    """per-frame metric scale of Human3R's pointmap vs LiDAR (or labelpack pseudo) depth."""
    B = len(z['c2w']); dh = z['depth_half'].astype(np.float32); cf = z['conf_half'].astype(np.float32)
    hh, ww = dh.shape[1:]
    jj, ii = np.meshgrid(np.arange(ww), np.arange(hh))
    u512 = (jj + 0.5) * 2 + geo['x0']; v512 = (ii + 0.5) * 2 + geo['y0']
    rs = meta['depth_res_scale']
    ud = np.clip(np.round(u512 / geo['s'] * rs).astype(int), 0, meta['depth_hw'][1] - 1)
    vd = np.clip(np.round(v512 / geo['s'] * rs).astype(int), 0, meta['depth_hw'][0] - 1)
    src = 'depth_lidar' if os.path.isdir(f'{d}/depth_lidar') else 'depth'
    sc = np.full(B, np.nan); nv = np.zeros(B, int)
    for f in range(B):
        p = f'{d}/{src}/{f:05d}.png'
        if not os.path.exists(p):
            continue
        D = cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32) * meta['depth_scale']
        g = D[vd, ud]; h = dh[f]
        m = (g > 1) & (g < 80) & (h > 0) & (cf[f] > np.percentile(cf[f], 30))
        nv[f] = m.sum()
        if m.sum() > 50:
            sc[f] = np.median(g[m] / h[m])
    ok = np.isfinite(sc)
    if ok.sum() == 0:
        return np.ones(B), src, nv
    sc[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], sc[ok])
    return median_filter(sc, size=9, mode='nearest'), src, nv


def h3r_world(z, cams, s_t, geo, body):
    n = len(z['f'])
    if n == 0:
        return None
    f = z['f']; J = z['j24_cam']
    pel = J[:, 0]
    u = pel[:, 0] / pel[:, 2] * z['focal'][f] + z['pp'][f][:, 0]; v = pel[:, 1] / pel[:, 2] * z['focal'][f] + z['pp'][f][:, 1]
    uo = (u + geo['x0']) / geo['s']; vo = (v + geo['y0']) / geo['s']
    zm = pel[:, 2] * s_t[f]
    rel_j, rel_v = body.rel(z['rotvec'], z['shape'])   # in Human3R camera axes
    Jw = np.zeros((n, 24, 3)); Vmin = np.zeros(n); root = np.zeros((n, 3)); Rw = np.zeros((n, 3, 3))
    uv2d = np.zeros((n, 24, 2))
    for i in range(n):
        c = cams[int(f[i])]; K = np.array(c['K']); c2w = np.array(c['c2w'])
        Xc = np.linalg.inv(K) @ np.array([uo[i], vo[i], 1.0]) * zm[i]
        jc = Xc + rel_j[i]; vc = Xc + rel_v[i]
        Jw[i] = jc @ c2w[:3, :3].T + c2w[:3, 3]
        Vmin[i] = (vc @ c2w[:3, :3].T + c2w[:3, 3])[:, 2].min()
        root[i] = Jw[i, 0]
        Rw[i] = c2w[:3, :3] @ Rot.from_rotvec(z['rotvec'][i, 0]).as_matrix()
        # 2D of Human3R's own joints (its intrinsics), mapped to full-res pixels (for association)
        jj = J[i]; uu = jj[:, :2] / jj[:, 2:3] * z['focal'][f[i]] + z['pp'][f[i]]
        uv2d[i] = (uu + [geo['x0'], geo['y0']]) / geo['s']
    return dict(Jw=Jw, Vmin=Vmin, root=root, Rw=Rw, uv=uv2d, depth_m=zm)


# ---------------------------------------------------------------- per-clip intermediate
def anchored_h3r(fk, frames_by_oid, boxes, Hw, z, sigma=1.0):
    """frames_by_oid: {oid: {f: det_i}} -> {oid: {f: J24 world anchored}} (Multi-HMR recipe, box yaw)."""
    out = {}
    for oid, fd in frames_by_oid.items():
        fr = sorted(fd)
        Q = {}
        for f in fr:
            Rw = Hw['Rw'][fd[f]]
            gy = box_info(boxes[oid][f])[3]
            dlt = (gy - yaw_of(Rw) + np.pi) % (2 * np.pi) - np.pi
            Rw = rotz(dlt) @ Rw
            Q[f] = np.concatenate([Rot.from_matrix(Rw).as_quat()[None], Rot.from_rotvec(z['rotvec'][fd[f], 1:22]).as_quat()], 0)
        runs, cur = [], [fr[0]]
        for f in fr[1:]:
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
                out.setdefault(oid, {})[f] = dict(J=Jw, rv_root=Rot.from_matrix(Mx[k, 0]).as_rotvec(),
                                                  body_rv=Rot.from_matrix(Mx[k, 1:]).as_rotvec(), scale=s, transl=off)
    return out


def pa_err(X, Y):
    return float(np.linalg.norm(procrustes(X, Y) - Y, axis=1).mean())


def inter_clip(ds, clip, fk, body):
    d = f'{LB}/{ds}/{clip}'
    meta = jload(f'{d}/meta.json'); cams = jload(f'{d}/cameras.json')
    zp = f'{O2}/h3r_raw/{ds}/{clip}.npz'
    z = dict(np.load(zp, allow_pickle=True)); geo = json.loads(str(z['geo']))
    s_t, ssrc, nv = frame_scale(z, d, meta, geo)
    Hw = h3r_world(z, cams, s_t, geo, body)
    objs = {o['id']: o for o in human_objects(jload(f'{d}/objects.json'))}
    boxes = {oid: {b['f']: b for b in o['track'] if b['f'] >= 0} for oid, o in objs.items()}
    hp = jload(f'{d}/humans_pose.json') if os.path.exists(f'{d}/humans_pose.json') else None
    mh = {p['id']: {fr['f']: fr for fr in p['frames']} for p in hp['persons']} if hp else {}
    # association per frame (GT person boxes that project in view)
    assoc = {}   # (oid,f) -> det_i
    amet = {}
    nF = len(cams)
    for f in range(nF):
        c2w = np.array(cams[f]['c2w']); K = np.array(cams[f]['K'])
        gts = []
        for oid, bx in boxes.items():
            if f not in bx:
                continue
            ft = person_frame_feats(bx[f], c2w, K, meta['W'], meta['H'])
            if ft is not None:
                gts.append((oid, ft))
        dets = np.where(z['f'] == f)[0] if Hw is not None else np.array([], int)
        if not gts or not len(dets):
            continue
        C = np.full((len(gts), len(dets)), 9.0); INS = np.zeros_like(C); DXY = np.zeros_like(C)
        for a, (oid, ft) in enumerate(gts):
            bb = np.array(ft['bb']); w, h = bb[2] - bb[0], bb[3] - bb[1]
            e = np.array([bb[0] - .15 * w, bb[1] - .1 * h, bb[2] + .15 * w, bb[3] + .1 * h])
            c = np.array(bx_c := boxes[oid][f]['center'])
            for b, i in enumerate(dets):
                uv = Hw['uv'][i][BODY]
                ins = ((uv[:, 0] >= e[0]) & (uv[:, 0] <= e[2]) & (uv[:, 1] >= e[1]) & (uv[:, 1] <= e[3])).mean()
                dxy = np.linalg.norm(Hw['root'][i, :2] - c[:2])
                INS[a, b] = ins; DXY[a, b] = dxy
                if ins >= 0.6 and dxy <= 1.5 + 0.25 * ft['dist']:
                    C[a, b] = (1 - ins) + 0.5 * dxy / (1.5 + 0.25 * ft['dist'])
        ra, cb = linear_sum_assignment(C)
        for a, b in zip(ra, cb):
            if C[a, b] < 9:
                assoc[(gts[a][0], f)] = int(dets[b]); amet[(gts[a][0], f)] = (float(INS[a, b]), float(DXY[a, b]))
    by_oid = {}
    for (oid, f), i in assoc.items():
        by_oid.setdefault(oid, {})[f] = i
    anc = anchored_h3r(fk, by_oid, boxes, Hw, z) if by_oid else {}
    # per person-frame records
    G = Ground(d, meta)
    recs = {}
    keys = set(assoc) | {(oid, f) for oid, fr in mh.items() for f in fr}
    for oid, f in sorted(keys):
        m = mh.get(oid, {}).get(f); i = assoc.get((oid, f))
        r = dict(oid=oid, f=f, has_mh=m is not None, has_h3r=i is not None)
        b = boxes[oid][f]
        c, hbox, bottom, _ = box_info(b)
        r['box_bottom_z'] = float(bottom[2]); r['box_h'] = float(hbox)
        if m is not None:
            Jm = np.array(m['kp3d_world']); r['J_mh'] = Jm; r['mh_conf'] = m['conf']; r['mh_filled'] = m['filled']
            r['h_px'] = m['h_px']; r['dist'] = m['dist']; r['occ'] = m['occ']; r['trunc'] = m['trunc']
        if i is not None:
            r['det_i'] = i; r['h3r_track'] = int(z['pid'][i]); r['J_h3r_raw'] = Hw['Jw'][i]; r['h3r_vmin_z'] = float(Hw['Vmin'][i])
            r['h3r_depth_m'] = float(Hw['depth_m'][i]); r['scale_t'] = float(s_t[f]); r['assoc_inside'], r['assoc_dxy'] = amet[(oid, f)]
            a = anc[oid][f]; r['J_h3r_anc'] = a['J']
            r['h3r_smplx'] = dict(global_orient_world=Rot.from_matrix(Hw['Rw'][i]).as_rotvec(), body_pose=z['rotvec'][i, 1:22].reshape(-1),
                                  betas=z['shape'][i], anchored_global_orient_world=a['rv_root'], anchored_scale=a['scale'], anchored_transl=a['transl'])
            if 'h_px' not in r:
                ft = person_frame_feats(b, np.array(cams[f]['c2w']), np.array(cams[f]['K']), meta['W'], meta['H'])
                r['h_px'] = ft['h_px']; r['dist'] = ft['dist']; r['trunc'] = ft['trunc']; r['occ'] = None
        if m is not None and i is not None:
            Jm, Jh = r['J_mh'][BODY], r['J_h3r_raw'][BODY]
            r['ag_pa'] = pa_err(Jh, Jm) * 100
            r['ag_rr'] = float(np.linalg.norm((Jh - Jh[0]) - (Jm - Jm[0]), axis=1).mean() * 100)
            r['ag_anc'] = float(np.linalg.norm(r['J_h3r_anc'][BODY] - Jm, axis=1).mean() * 100)
            r['ag_root_xy'] = float(np.linalg.norm(Jh[0, :2] - Jm[0, :2]) * 100)
            r['ag_root_3d'] = float(np.linalg.norm(Jh[0] - Jm[0]) * 100)
        # physical check vs GT ground
        gz, gsrc = G.z_at(float(c[0]), float(c[1]), float(bottom[2]), f)
        r['ground_z'] = gz; r['ground_src'] = gsrc
        recs[(oid, f)] = r
    # GT keypoints (Waymo)
    gt = {}
    if os.path.exists(f'{d}/humans.json'):
        for h in jload(f'{d}/humans.json'):
            if 'skeleton' in h and h.get('gt_obj_matched'):
                names = h['skeleton']['joints']
                for fr in h['skeleton']['frames']:
                    gt[(h['id'], fr['f'])] = (names, fr)
    return dict(ds=ds, clip=clip, recs=recs, gt=gt, scale=dict(src=ssrc, s_t=s_t.tolist(), n_valid=nv.tolist()),
                n_h3r_dets=int(len(z['f'])), n_frames=nF, n_persons=len(objs), objs_cls={k: o['cls'] for k, o in objs.items()})


def gt_rows(I, cams_cache):
    """errors vs Waymo GT keypoints for every variant on person-frames that have GT kp."""
    ds, clip = I['ds'], I['clip']
    d = f'{LB}/{ds}/{clip}'
    cams = cams_cache
    rows2, rows3 = [], []
    for (oid, f), (names, fr) in I['gt'].items():
        r = I['recs'].get((oid, f))
        if r is None:
            continue
        var = {}
        if r['has_mh']:
            var['mh'] = r['J_mh']
        if r['has_h3r']:
            var['h3r_raw'] = r['J_h3r_raw']; var['h3r_anc'] = r['J_h3r_anc']
        if r['has_mh'] and r['has_h3r']:
            var['fused'] = 0.5 * (r['J_mh'] + r['J_h3r_anc'])
        if not var:
            continue
        base = dict(clip=clip, oid=oid, f=f, h_px=r.get('h_px'), dist=r.get('dist'), occ=r.get('occ'), trunc=r.get('trunc'),
                    has_mh=int(r['has_mh']), has_h3r=int(r['has_h3r']),
                    **{k: r.get(k, '') for k in ('ag_pa', 'ag_rr', 'ag_anc', 'ag_root_xy', 'ag_root_3d', 'mh_conf')})
        c2w = np.array(cams[f]['c2w']); K = np.array(cams[f]['K']); w2c = np.linalg.inv(c2w)
        k2 = fr.get('kp2d')
        if k2:
            idx = [(names.index(n), j) for n, j in W2S.items() if k2[names.index(n)] is not None]
            vis = [(i, j) for i, j in idx if not k2[i][2]]
            if len(vis) >= 4:
                Gp = np.array([k2[i][:2] for i, _ in vis]); js = [j for _, j in vis]
                row = dict(base, n_vis=len(vis))
                for v, X in var.items():
                    Xc = X[js] @ w2c[:3, :3].T + w2c[:3, 3]
                    if (Xc[:, 2] <= 0.1).any():
                        continue
                    e = np.linalg.norm(proj(Xc, K) - Gp, axis=1) / r['h_px']
                    row[f'e2d_{v}'] = float(e.mean()); row[f'pck05_{v}'] = float((e < .05).mean()); row[f'pck10_{v}'] = float((e < .1).mean())
                rows2.append(row)
        k3 = fr.get('kp3d_world')
        if k3:
            idx = [(names.index(n), j) for n, j in W2S.items() if k3[names.index(n)] is not None]
            if len(idx) >= 6:
                Gw = np.array([k3[i] for i, _ in idx]); js = [j for _, j in idx]
                hips = [k for k, (_, j) in enumerate(idx) if j in (1, 2)]
                row = dict(base, n_gt=len(idx))
                for v, X in var.items():
                    Xs = X[js]
                    row[f'mpjpe_{v}'] = float(np.linalg.norm(Xs - Gw, axis=1).mean() * 100)
                    row[f'pa_{v}'] = pa_err(Xs, Gw) * 100
                    if len(hips) == 2:
                        Xa = Xs - Xs[hips].mean(0) + Gw[hips].mean(0)
                        row[f'ra_{v}'] = float(np.linalg.norm(Xa - Gw, axis=1).mean() * 100)
                rows3.append(row)
    return rows2, rows3


# ---------------------------------------------------------------- tiers + write
def tier_of(r, cal):
    t = cal['tiers']
    if r['has_mh'] and r['has_h3r']:
        dz = 1.0 + t['root_per_m'] * (r.get('dist') or 10)
        pose_ok = r['ag_pa'] <= t['pa_A'] and r['ag_anc'] <= t['anc_A']
        if pose_ok and r['ag_root_xy'] <= t['root_A_cm'] * dz:
            return 'A'
        if r['ag_pa'] <= t['pa_B'] and r['ag_anc'] <= t['anc_B']:
            return 'B'
        return 'C'
    if r['has_mh']:
        return 'S_mh'
    return 'S_h3r'


def phys_flags(sole_z, gz, cal):
    if gz is None:
        return dict(sole_minus_ground_cm=None, flag='no_ground')
    dd = (sole_z - gz) * 100
    t = cal['phys']
    return dict(sole_minus_ground_cm=round(dd, 1), flag='floating' if dd > t['float_cm'] else ('penetrating' if dd < -t['pen_cm'] else 'ok'))


def rnd(a, k=4):
    return np.round(np.asarray(a, float), k).tolist()


def write_clip(I, cal):
    ds, clip = I['ds'], I['clip']
    d = f'{LB}/{ds}/{clip}'
    cams = jload(f'{d}/cameras.json')
    hp = jload(f'{d}/humans_pose.json') if os.path.exists(f'{d}/humans_pose.json') else None
    mhp = {p['id']: p for p in hp['persons']} if hp else {}
    mhf = {p['id']: {fr['f']: fr for fr in p['frames']} for p in hp['persons']} if hp else {}
    pcache = {}
    objs_w = {o['id']: {b['f']: b for b in o['track']} for o in human_objects(jload(f'{d}/objects.json'))}

    def lidar_frame_ground(oid, f):
        if f not in pcache:
            pp = f'{d}/points/{f:05d}.npz'
            if os.path.exists(pp):
                zz = np.load(pp); pcache[f] = zz['xyz_cm'].astype(np.float32) / 100 + zz['origin']
            else:
                pcache[f] = None
        X = pcache[f]
        if X is None:
            return None
        c = np.asarray(objs_w[oid][f]['center'])
        dxy = np.linalg.norm(X[:, :2] - c[:2], axis=1)
        m = (dxy < 2.0) & (dxy > 0.5) & (np.abs(X[:, 2] - c[2]) < 2.5)
        return float(np.percentile(X[m, 2], 10)) if m.sum() >= 10 else None

    per = {}
    for (oid, f), r in I['recs'].items():
        per.setdefault(oid, []).append(r)
    persons = []; S = dict(tiers={}, person_tiers={}, phys_chosen={}, phys_h3r={})
    for oid in sorted(I['objs_cls']):
        rs = sorted(per.get(oid, []), key=lambda r: r['f'])
        frames = []
        for r in rs:
            tr = tier_of(r, cal)
            if tr == 'S_h3r' and not cal['policy'].get('emit_h3r_only', True):
                continue
            ch_src = cal['policy']['chosen'].get(tr)
            fr = dict(f=r['f'], tier=tr, h_px=r.get('h_px'), dist=r.get('dist'))
            if r['has_mh']:
                m = mhf[oid][r['f']]
                fr['mhmr'] = dict(kp3d_world=m['kp3d_world'], conf_v1=m['conf'], filled=m['filled'], smplx=m['smplx'])
            if r['has_h3r']:
                hs = r['h3r_smplx']
                fr['human3r'] = dict(track_id=r['h3r_track'], kp3d_world_raw=rnd(r['J_h3r_raw']), kp3d_world_anchored=rnd(r['J_h3r_anc']),
                                     metric_scale=round(r['scale_t'], 4), depth_m=round(r['h3r_depth_m'], 2),
                                     assoc=dict(inside=round(r['assoc_inside'], 3), root_xy_to_box_m=round(r['assoc_dxy'], 2)),
                                     smplx=dict(global_orient_world=rnd(hs['global_orient_world'], 5), body_pose=rnd(hs['body_pose'], 5),
                                                betas=rnd(hs['betas'], 4), anchored_global_orient_world=rnd(hs['anchored_global_orient_world'], 5),
                                                anchored_scale=round(float(hs['anchored_scale']), 4), anchored_transl=rnd(hs['anchored_transl'])))
            if r['has_mh'] and r['has_h3r']:
                fr['agreement'] = {k[3:] + ('_cm' if not k.endswith('cm') else ''): round(r[k], 1) for k in ('ag_pa', 'ag_rr', 'ag_anc', 'ag_root_xy', 'ag_root_3d')}
            # chosen estimate
            if ch_src == 'mhmr':
                J = np.array(r['J_mh'])
            elif ch_src == 'fused':
                J = 0.5 * (np.array(r['J_mh']) + r['J_h3r_anc'])
            elif ch_src == 'h3r_anchored':
                J = r['J_h3r_anc']
            else:
                J = None
            if J is not None:
                c2w = np.array(cams[r['f']]['c2w']); K = np.array(cams[r['f']]['K']); w2c = np.linalg.inv(c2w)
                Jc = J @ w2c[:3, :3].T + w2c[:3, 3]
                fr['chosen'] = dict(source=ch_src, kp3d_world=rnd(J), kp2d=np.round(proj(Jc, K), 1).tolist(),
                                    conf=round(cal['tier_conf'][tr], 3))
            else:
                fr['chosen'] = None
            # physical
            gl = lidar_frame_ground(oid, r['f'])
            ph = dict(ground_z=None if r['ground_z'] is None else round(r['ground_z'], 3), ground_src=r['ground_src'],
                      ground_z_lidar_frame=None if gl is None else round(gl, 3))
            if J is not None:
                ph['chosen'] = phys_flags(r['box_bottom_z'], r['ground_z'], cal)   # anchored soles = GT box bottom
                ph['chosen_vs_lidar_frame'] = phys_flags(r['box_bottom_z'], gl, cal)
                S['phys_chosen'][ph['chosen']['flag']] = S['phys_chosen'].get(ph['chosen']['flag'], 0) + 1
                k = ph['chosen_vs_lidar_frame']['flag']; S.setdefault('phys_chosen_vs_lidar_frame', {})[k] = S.setdefault('phys_chosen_vs_lidar_frame', {}).get(k, 0) + 1
            if r['has_h3r']:
                ph['human3r_raw'] = phys_flags(r['h3r_vmin_z'], r['ground_z'] if r['ground_z'] is not None else gl, cal)
                S['phys_h3r'][ph['human3r_raw']['flag']] = S['phys_h3r'].get(ph['human3r_raw']['flag'], 0) + 1
            fr['physical'] = ph
            S['tiers'][tr] = S['tiers'].get(tr, 0) + 1
            frames.append(fr)
        tiers = [f['tier'] for f in frames if f['chosen'] is not None]
        if tiers:
            ptier = min(set(tiers), key=lambda t: (-tiers.count(t), t))
        else:
            ptier = 'none'
        S['person_tiers'][ptier] = S['person_tiers'].get(ptier, 0) + 1
        persons.append(dict(id=oid, obj_cls=I['objs_cls'][oid], v1_level=mhp[oid]['level'] if oid in mhp else None,
                            person_tier=ptier, n_frames_chosen=len(tiers),
                            n_frames_both=sum(1 for f in frames if 'agreement' in f),
                            n_frames_mh=sum(1 for f in frames if 'mhmr' in f), n_frames_h3r=sum(1 for f in frames if 'human3r' in f),
                            tier_counts={t: tiers.count(t) for t in set(tiers)}, frames=frames))
    doc = dict(version='pose_v2_v16', dataset=ds, clip=clip,
               note=('Cross-checked near-person pose. Layer sits next to humans_pose.json (v1, untouched) and humans.json (GT kp). '
                     'Per person-frame: both model estimates, agreement, tier, chosen estimate, physical check vs GT ground.'),
               sources=dict(mhmr='humans_pose.json v1 (Multi-HMR multiHMR_896_L crops, GT-box anchored)',
                            human3r='Human3R human3r_896L + TTT3R on the clip video (512 CUT3R / 896 MHMR branch from full-res), '
                                    'metric scale from LiDAR depth, placed with GT camera poses',
                            ground=f"structure layer ({jload(f'{d}/meta.json').get('structure', {}).get('path')}), LiDAR p5 grid fallback; "
                                   "second reference ground_z_lidar_frame = p10 height of that frame's LiDAR points 0.5-2 m around the box centre"),
               tier_def=cal['tier_def'], thresholds=cal['tiers'], phys_thresholds=cal['phys'], policy=cal['policy'],
               calibration=cal['ref'], joint_names=JN, parents=PARENTS,
               coords='labelpack world (z up, m); kp2d px in labelpack frames',
               scale_check=dict(src=I['scale']['src'], median=round(float(np.median(I['scale']['s_t'])), 4),
                                p10=round(float(np.percentile(I['scale']['s_t'], 10)), 4), p90=round(float(np.percentile(I['scale']['s_t'], 90)), 4)),
               summary=dict(n_persons=I['n_persons'], n_h3r_dets=I['n_h3r_dets'], **S), persons=persons)
    if os.environ.get('POSE_V2_NO_OVERWRITE') == '1' and os.path.exists(f'{d}/humans_pose_v2.json'):   # IMPROVE5: keep existing
        print('SKIP existing', ds, clip, flush=True); return doc['summary'], persons
    jdump(doc, f'{d}/humans_pose_v2.json')
    return doc['summary'], persons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', required=True); ap.add_argument('--stage', required=True)
    ap.add_argument('--calib', default=f'{O2}/calib/calib_v2.json'); ap.add_argument('--rows_out', default='')
    a = ap.parse_args()
    items = [l.split() for l in open(a.list) if l.strip()]
    if a.stage == 'inter':
        fk, body = FK(), Body()
        R2, R3 = [], []
        for ds, clip in items:
            I = inter_clip(ds, clip, fk, body)
            os.makedirs(f'{O2}/inter/{ds}', exist_ok=True)
            pickle.dump(I, open(f'{O2}/inter/{ds}/{clip}.pkl', 'wb'))
            r2, r3 = gt_rows(I, jload(f'{LB}/{ds}/{clip}/cameras.json')) if I['gt'] else ([], [])
            R2 += r2; R3 += r3
            nb = sum(1 for r in I['recs'].values() if r['has_mh'] and r['has_h3r'])
            nm = sum(1 for r in I['recs'].values() if r['has_mh'])
            print(ds, clip, 'pf', len(I['recs']), 'mh', nm, 'both', nb, 'scale_med', round(float(np.median(I['scale']['s_t'])), 3), 'gt2d', len(r2), 'gt3d', len(r3), flush=True)
        if a.rows_out:
            os.makedirs(a.rows_out, exist_ok=True)
            for name, rows in (('gt_2d.csv', R2), ('gt_3d.csv', R3)):
                if rows:
                    keys = list(dict.fromkeys(k for r in rows for k in r))
                    with open(f'{a.rows_out}/{name}', 'w', newline='') as fh:
                        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    elif a.stage == 'reground':
        # zfix-rev16: recompute only rec['ground_z'/'ground_src'] in existing inter pkls (old pkl kept as <clip>_prezfix.pkl)
        for ds, clip in items:
            d = f'{LB}/{ds}/{clip}'; pk = f'{O2}/inter/{ds}/{clip}.pkl'
            if not os.path.exists(pk.replace('.pkl', '_prezfix.pkl')):
                shutil.copy2(pk, pk.replace('.pkl', '_prezfix.pkl'))
            I = pickle.load(open(pk, 'rb'))
            G = Ground(d, jload(f'{d}/meta.json'))
            objs = human_objects(jload(f'{d}/objects.json'))
            boxes = {o['id']: {b['f']: b for b in o['track'] if b['f'] >= 0} for o in objs}
            nch = 0
            for (oid, f), r in I['recs'].items():
                c, _, bottom, _ = box_info(boxes[oid][f])
                gz, gsrc = G.z_at(float(c[0]), float(c[1]), float(bottom[2]), f)
                nch += (gz is None) != (r['ground_z'] is None) or (gz is not None and abs(gz - r['ground_z']) > 1e-3)
                r['ground_z'] = gz; r['ground_src'] = gsrc
            I['zfix'] = G.zfix_state
            pickle.dump(I, open(pk, 'wb'))
            print(ds, clip, 'reground', len(I['recs']), 'changed', nch, I['zfix'], flush=True)
    else:
        cal = jload(a.calib)
        for ds, clip in items:
            I = pickle.load(open(f'{O2}/inter/{ds}/{clip}.pkl', 'rb'))
            s, _ = write_clip(I, cal)
            print(ds, clip, json.dumps(s), flush=True)


if __name__ == '__main__':
    main()

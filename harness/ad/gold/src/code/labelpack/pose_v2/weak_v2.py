"""Weak-anchor pose v2 (CPU): Multi-HMR x Human3R cross-check on clips WITHOUT GT person boxes
(SpatialVID / DL3DV / Oxford Spires picks). Same agreement metrics / tiers / thresholds as pose_v2.py (calib_v2.json,
calibrated on Waymo GT), but every GT-box ingredient is replaced by the clip's pseudo person instances:

  identity   objects.json person instance (SAM3 track) id; both models are matched to the instance mask bbox
             (Multi-HMR: crop centred on the mask bbox, kept if >=60% of its 2D joints fall in the bbox +-15%/10%;
              Human3R: per-frame Hungarian on the same joint-inside fraction + depth gate vs the instance depth)
  position   pelvis 2D = mean of the models' 2D pelvis, depth = median fused depth inside the instance mask
             (+0.10 m surface->pelvis), placed with the clip cameras. Low confidence (pseudo depth; SpatialVID/DL3DV
             depth is SfM-scale, metres = units x meta.scale_to_metric_est).
  anchored   betas 0, metric neutral body, both models placed at the same instance pelvis with the same yaw
             (Multi-HMR's, Human3R's if only it saw the frame). In AD the yaw / height / sole height came from the GT box.
  ground     Oxford: structure layer (TLS-map p5 grid fallback). SpatialVID/DL3DV: fused depth of ground-class instances
             within 1.5 m (xy) of the person, frames f-3..f+3; fallback world ground plane z=0 (the clip world is defined
             on the fitted ground plane).
python weak_v2.py --list LIST.txt -> labels/<ds>/<clip>/humans_pose_v2.json + labels/_pose_v2_v16/weak/inter/<ds>/<clip>.pkl
"""
import os, sys, json, argparse, pickle
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pose_v2 import Ground, Body, pa_err, rnd, phys_flags, BODY, O2
from pose_common import LB, jload, jdump, proj
from pose_post import FK, rotz, yaw_of, gauss_smooth_quats, JN, PARENTS, MAX_MATCH, MIN_SCORE

W = f'{O2}/weak'
PERSON = ('person', 'rider', 'pedestrian', 'bicyclist')
GROUND_KEYS = ('road', 'pavement', 'sidewalk', 'floor', 'ground', 'grass', 'dirt', 'sand', 'terrain', 'gravel',
               'playingfield', 'crosswalk', 'parking', 'path', 'platform', 'rug')
SURF = 0.10   # m, visible body surface -> pelvis


def runs_of(fr):
    fr = sorted(fr)
    if not fr:
        return []
    out, cur = [], [fr[0]]
    for f in fr[1:]:
        if f == cur[-1] + 1:
            cur.append(f)
        else:
            out.append(cur); cur = [f]
    out.append(cur)
    return out


class Clip:
    def __init__(self, ds, clip):
        self.ds, self.clip = ds, clip
        self.d = d = f'{LB}/{ds}/{clip}'
        self.meta = jload(f'{d}/meta.json'); self.cams = jload(f'{d}/cameras.json')
        self.objs = jload(f'{d}/objects.json')
        self.pids = [o['id'] for o in self.objs if o.get('cls') in PERSON]
        self.gids = [o['id'] for o in self.objs if any(k in o.get('cls', '') for k in GROUND_KEYS)]
        self.metric = ds == 'oxspires' or self.meta.get('metric') is True
        self.ms = 1.0 if self.metric else float(self.meta['scale_to_metric_est'])
        self.dsc = self.meta.get('depth_scale') or 0.001
        # IMPROVE5 svid F1: meta.seqrun.depth_layer (e.g. depth_scalefix) -> read that layer with depth_layer_scale (else depth/ unchanged)
        _sr = self.meta.get('seqrun') if isinstance(self.meta.get('seqrun'), dict) else {}
        self.dlayer = _sr.get('depth_layer') or 'depth'
        if _sr.get('depth_layer'):
            self.dsc = float(_sr['depth_layer_scale'])
        self._D, self._I = {}, {}

    def depth(self, f):
        if f not in self._D:
            D = cv2.imread(f'{self.d}/{self.dlayer}/{f:05d}.png', cv2.IMREAD_UNCHANGED)
            C = cv2.imread(f'{self.d}/depth_conf/{f:05d}.png', cv2.IMREAD_UNCHANGED) if os.path.exists(f'{self.d}/depth_conf/{f:05d}.png') else None
            self._D[f] = (None if D is None else D.astype(np.float32) * self.dsc, C)
        return self._D[f]

    def inst(self, f):
        """inst ids resampled to depth resolution."""
        if f not in self._I:
            I = cv2.imread(f'{self.d}/inst/{f:05d}.png', cv2.IMREAD_UNCHANGED)
            D, _ = self.depth(f)
            if D is not None and I.shape != D.shape:
                I = cv2.resize(I, (D.shape[1], D.shape[0]), interpolation=cv2.INTER_NEAREST)
            self._I[f] = I
        return self._I[f]

    def inst_depth(self, f, oid):
        D, C = self.depth(f); I = self.inst(f)
        if D is None:
            return None
        m = cv2.erode((I == oid).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if m.sum() < 6:
            m = I == oid
        v = m & (D > 0)
        good = v & (C >= 2) if C is not None else v
        use = good if good.sum() >= 10 else v
        if use.sum() < 4:
            return None
        z = D[use]
        return dict(z=float(np.median(z)), iqr_rel=float((np.percentile(z, 75) - np.percentile(z, 25)) / max(np.median(z), 1e-6)),
                    n=int(use.sum()), conf_mean=float(C[use].mean()) if C is not None else None)

    def backproject(self, f, mask):
        D, _ = self.depth(f)
        ii, jj = np.where(mask & (D > 0))
        if len(ii) > 4000:
            s = np.random.default_rng(f).choice(len(ii), 4000, replace=False); ii, jj = ii[s], jj[s]
        sx, sy = self.meta['W'] / D.shape[1], self.meta['H'] / D.shape[0]
        K = np.array(self.cams[f]['K']); c2w = np.array(self.cams[f]['c2w'])
        uv = np.stack([(jj + .5) * sx, (ii + .5) * sy, np.ones(len(ii))], 1)
        Xc = (uv @ np.linalg.inv(K).T) * D[ii, jj][:, None]
        return Xc @ c2w[:3, :3].T + c2w[:3, 3]

    def depth_ground(self, f, xy):
        """median z of ground-class fused-depth points within 1.5 m (xy) of xy, frames f-3..f+3."""
        if not self.gids:
            return None, 0
        pts = []
        for g in range(max(0, f - 3), min(len(self.cams), f + 4)):
            D, _ = self.depth(g)
            if D is None:
                continue
            m = np.isin(self.inst(g), self.gids)
            if m.sum():
                pts.append(self.backproject(g, m))
        if not pts:
            return None, 0
        X = np.concatenate(pts)
        sel = np.linalg.norm(X[:, :2] - xy, axis=1) * self.ms < 1.5
        if sel.sum() < 20:
            return None, int(sel.sum())
        return float(np.median(X[sel, 2])), int(sel.sum())


def frame_scale(C, z, geo):
    """per-frame Human3R scale (clip world units per Human3R unit) vs fused depth (conf>=2)."""
    B = len(z['c2w']); dh = z['depth_half'].astype(np.float32); cf = z['conf_half'].astype(np.float32)
    hh, ww = dh.shape[1:]
    jj, ii = np.meshgrid(np.arange(ww), np.arange(hh))
    u = ((jj + 0.5) * 2 + geo['x0']) / geo['s']; v = ((ii + 0.5) * 2 + geo['y0']) / geo['s']
    sc = np.full(B, np.nan); nv = np.zeros(B, int)
    for f in range(B):
        D, Cf = C.depth(f)
        if D is None:
            continue
        ud = np.clip((u * D.shape[1] / C.meta['W']).astype(int), 0, D.shape[1] - 1)
        vd = np.clip((v * D.shape[0] / C.meta['H']).astype(int), 0, D.shape[0] - 1)
        g = D[vd, ud]; h = dh[f]
        m = (g > 0) & (h > 0) & (cf[f] > np.percentile(cf[f], 30))
        if Cf is not None:
            m &= Cf[vd, ud] >= 2
        nv[f] = m.sum()
        if m.sum() > 50:
            sc[f] = np.median(g[m] / h[m])
    ok = np.isfinite(sc)
    if ok.sum() == 0:
        return np.ones(B), nv
    sc[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], sc[ok])
    return median_filter(sc, size=9, mode='nearest'), nv


def ins_frac(uv, bb):
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    e = np.array([bb[0] - .15 * w, bb[1] - .1 * h, bb[2] + .15 * w, bb[3] + .1 * h])
    return float(((uv[:, 0] >= e[0]) & (uv[:, 0] <= e[2]) & (uv[:, 1] >= e[1]) & (uv[:, 1] <= e[3])).mean())


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / max(u, 1e-6)


def inter_clip(ds, clip, fk, body):
    C = Clip(ds, clip); ms = C.ms; cams = C.cams; nF = len(cams)
    R = dict(np.load(f'{W}/mh_raw/{ds}/{clip}.npz', allow_pickle=True))
    IB = {}
    for row in R['inst_boxes']:
        IB.setdefault(int(row[0]), {})[int(row[1])] = dict(bb=row[2:6], area=float(row[6]), border=bool(row[7]))
    # ---- Multi-HMR detections (crop per instance)
    mh = {}
    for i in range(len(R['oid'])):
        oid, f = int(R['oid'][i]), int(R['frame'][i])
        bb = IB[f][oid]['bb']
        ins = ins_frac(R['j2d_full'][i][BODY], bb)
        if R['match'][i] <= MAX_MATCH and R['score'][i] >= MIN_SCORE and ins >= 0.6:
            mh[(oid, f)] = (i, ins)
    # ---- Human3R
    z = dict(np.load(f'{O2}/h3r_raw/{ds}/{clip}.npz', allow_pickle=True)); geo = json.loads(str(z['geo']))
    s_t, nv = frame_scale(C, z, geo)
    n = len(z['f'])
    H = None
    if n:
        f_ = z['f']; J = z['j24_cam']; pel = J[:, 0]
        u = pel[:, 0] / pel[:, 2] * z['focal'][f_] + z['pp'][f_][:, 0]; v = pel[:, 1] / pel[:, 2] * z['focal'][f_] + z['pp'][f_][:, 1]
        uo = (u + geo['x0']) / geo['s']; vo = (v + geo['y0']) / geo['s']; zw = pel[:, 2] * s_t[f_]
        rel_j, rel_v = body.rel(z['rotvec'], z['shape'])
        H = dict(root=np.zeros((n, 3)), Jw=np.zeros((n, 24, 3)), Vmin=np.zeros(n), Rw=np.zeros((n, 3, 3)), uv=np.zeros((n, 24, 2)),
                 rel_world_m=np.zeros((n, 24, 3)), depth=zw)
        for i in range(n):
            K = np.array(cams[int(f_[i])]['K']); c2w = np.array(cams[int(f_[i])]['c2w'])
            Xc = np.linalg.inv(K) @ np.array([uo[i], vo[i], 1.0]) * zw[i]
            H['rel_world_m'][i] = rel_j[i] @ c2w[:3, :3].T
            H['Jw'][i] = (Xc + rel_j[i] / ms) @ c2w[:3, :3].T + c2w[:3, 3]
            H['Vmin'][i] = ((Xc + rel_v[i] / ms) @ c2w[:3, :3].T + c2w[:3, 3])[:, 2].min()
            H['root'][i] = H['Jw'][i, 0]
            H['Rw'][i] = c2w[:3, :3] @ Rot.from_rotvec(z['rotvec'][i, 0]).as_matrix()
            jj = J[i]; uu = jj[:, :2] / jj[:, 2:3] * z['focal'][f_[i]] + z['pp'][f_[i]]
            H['uv'][i] = (uu + [geo['x0'], geo['y0']]) / geo['s']
    # ---- instance depth (all person instance-frames)
    idep = {}
    for f, L in IB.items():
        for oid in L:
            idep[(oid, f)] = C.inst_depth(f, oid)
    # ---- Human3R association to person instances
    h3 = {}
    if H is not None:
        for f in range(nF):
            gts = [(oid, b) for oid, b in IB.get(f, {}).items() if idep.get((oid, f))]
            dets = np.where(z['f'] == f)[0]
            if not gts or not len(dets):
                continue
            Cm = np.full((len(gts), len(dets)), 9.0); M = {}
            for a, (oid, b) in enumerate(gts):
                dm = idep[(oid, f)]['z'] * ms
                gate = 1.5 + 0.25 * dm
                for k, i in enumerate(dets):
                    ins = ins_frac(H['uv'][i][BODY], b['bb'])
                    dz = abs(H['depth'][i] * ms - dm)
                    uv = H['uv'][i][BODY]; jb = [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]
                    M[(a, k)] = (ins, dz, box_iou(jb, b['bb']))
                    if ins >= 0.6 and dz <= gate:
                        Cm[a, k] = (1 - ins) + 0.5 * dz / gate
            ra, cb = linear_sum_assignment(Cm)
            for a, k in zip(ra, cb):
                if Cm[a, k] < 9:
                    h3[(gts[a][0], f)] = (int(dets[k]), *M[(a, k)])
    # ---- anchor position + anchored bodies
    keys = sorted(set(mh) | set(h3))
    recs = {}
    for oid, f in keys:
        dd = idep.get((oid, f))
        if dd is None:
            continue
        r = dict(oid=oid, f=f, has_mh=(oid, f) in mh, has_h3r=(oid, f) in h3)
        b = IB[f][oid]; K = np.array(cams[f]['K']); c2w = np.array(cams[f]['c2w'])
        r['h_px'] = round(float(b['bb'][3] - b['bb'][1]), 1); r['dist'] = round(dd['z'] * ms, 2); r['mask_bb'] = b['bb']
        r['inst_depth'] = dd
        p2 = []
        if r['has_mh']:
            i, ins = mh[(oid, f)]; r['mh_i'] = i; r['mh_inside'] = ins
            p2.append(R['j2d_full'][i][0])
            Rc = c2w[:3, :3]
            jc = R['j3d_cam'][i].astype(np.float64); r['mh_rel_world_m'] = (jc - jc[0]) @ Rc.T
            tp = R['transl_pelvis_cam'][i].astype(np.float64)
            r['mh_root_raw'] = (tp / ms) @ Rc.T + c2w[:3, 3]; r['mh_depth_raw_m'] = float(tp[2])
            r['mh_Rw'] = Rc @ Rot.from_rotvec(R['rotvec'][i][0]).as_matrix()
        if r['has_h3r']:
            i, ins, dz, iou = h3[(oid, f)]; r['h3r_i'] = i; r['assoc_inside'] = ins; r['assoc_dz_m'] = dz; r['assoc_iou'] = iou
            p2.append(H['uv'][i][0]); r['h3r_track'] = int(z['pid'][i]); r['scale_t'] = float(s_t[f])
            r['J_h3r_raw'] = H['Jw'][i]; r['h3r_vmin_z'] = float(H['Vmin'][i]); r['h3r_depth_m'] = float(H['depth'][i] * ms)
            r['h3r_rel_world_m'] = H['rel_world_m'][i]
        u2 = np.mean(p2, 0)
        r['pelvis2d_src'] = '+'.join(s for s, h in (('mhmr', r['has_mh']), ('human3r', r['has_h3r'])) if h)
        zp = dd['z'] + SURF / ms
        r['root_anchor'] = (np.linalg.inv(K) @ np.array([u2[0], u2[1], 1.0]) * zp) @ c2w[:3, :3].T + c2w[:3, 3]
        recs[(oid, f)] = r
    # anchored (per person, per model, consecutive runs, sigma 1 smoothing, betas 0, same anchor + common yaw)
    for src in ('mh', 'h3r'):
        by = {}
        for (oid, f), r in recs.items():
            if r[f'has_{src}']:
                by.setdefault(oid, []).append(f)
        for oid, fr in by.items():
            for run in runs_of(fr):
                Q = []
                for f in run:
                    r = recs[(oid, f)]
                    if src == 'mh':
                        Rw = r['mh_Rw']; body_rv = R['rotvec'][r['mh_i']][1:22]
                    else:
                        Rw = H['Rw'][r['h3r_i']]; body_rv = z['rotvec'][r['h3r_i'], 1:22]
                        if r['has_mh']:
                            Rw = rotz((yaw_of(r['mh_Rw']) - yaw_of(Rw) + np.pi) % (2 * np.pi) - np.pi) @ Rw
                    Q.append(np.concatenate([Rot.from_matrix(Rw).as_quat()[None], Rot.from_rotvec(body_rv).as_quat()], 0))
                Qs = gauss_smooth_quats(np.stack(Q), 1.0)
                Mx = Rot.from_quat(Qs.reshape(-1, 4)).as_matrix().reshape(len(run), 22, 3, 3)
                Jr, Vz = fk(Mx[:, 0], Mx[:, 1:])
                for k, f in enumerate(run):
                    r = recs[(oid, f)]
                    r[f'J_{src}_anc_rel_m'] = Jr[k]
                    r[f'J_{src}_anc'] = Jr[k] / ms + r['root_anchor']
                    r[f'{src}_anc_vmin_z'] = float(Vz[k].min() / ms + r['root_anchor'][2])
                    r[f'{src}_anc_smplx'] = dict(global_orient_world=Rot.from_matrix(Mx[k, 0]).as_rotvec(), body_pose=Rot.from_matrix(Mx[k, 1:]).as_rotvec().reshape(-1))
    # agreement + ground
    G = Ground(C.d, C.meta) if C.meta.get('structure') or os.path.exists(f'{C.d}/points_static.npz') else None
    for (oid, f), r in recs.items():
        if r['has_mh'] and r['has_h3r']:
            Jm, Jh = r['mh_rel_world_m'][BODY], r['h3r_rel_world_m'][BODY]
            r['ag_pa'] = pa_err(Jh, Jm) * 100
            r['ag_rr'] = float(np.linalg.norm(Jh - Jm, axis=1).mean() * 100)
            r['ag_anc'] = float(np.linalg.norm(r['J_h3r_anc_rel_m'][BODY] - r['J_mh_anc_rel_m'][BODY], axis=1).mean() * 100)
        if r['has_h3r']:
            dv = (r['J_h3r_raw'][0] - r['root_anchor']) * ms
            r['ag_root_xy'] = float(np.linalg.norm(dv[:2]) * 100); r['ag_root_3d'] = float(np.linalg.norm(dv) * 100)
        if r['has_mh']:
            dv = (r['mh_root_raw'] - r['root_anchor']) * ms
            r['mh_root_xy_vs_anchor_cm'] = float(np.linalg.norm(dv[:2]) * 100)
        sole = r.get('mh_anc_vmin_z', r.get('h3r_anc_vmin_z'))
        x, y = r['root_anchor'][:2]
        gz, gsrc = (G.z_at(float(x), float(y), float(sole), f) if G is not None else (None, None))
        dg, ndg = C.depth_ground(f, r['root_anchor'][:2])
        r['ground_depth'] = dg; r['ground_depth_n'] = ndg
        if gz is None and dg is not None:
            gz, gsrc = dg, 'fused_depth_ground_instances'
        if gz is None and not C.metric:
            gz, gsrc = 0.0, 'world_ground_plane_z0'
        r['ground_z'] = gz; r['ground_src'] = gsrc
    return dict(ds=ds, clip=clip, recs=recs, ms=ms, metric=C.metric, scale=dict(s_t=s_t.tolist(), n_valid=nv.tolist()),
                n_h3r_dets=int(n), n_mh_dets=int(len(R['oid'])), n_mh_kept=len(mh), n_frames=nF,
                persons={o['id']: o['cls'] for o in C.objs if o['id'] in C.pids})


def tier_of(r, t):
    if r['has_mh'] and r['has_h3r']:
        dz = 1.0 + t['root_per_m'] * (r.get('dist') or 10)
        if r['ag_pa'] <= t['pa_A'] and r['ag_anc'] <= t['anc_A'] and r['ag_root_xy'] <= t['root_A_cm'] * dz:
            return 'A'
        if r['ag_pa'] <= t['pa_B'] and r['ag_anc'] <= t['anc_B']:
            return 'B'
        return 'C'
    return 'S_mh' if r['has_mh'] else 'S_h3r'


def phys(sole, gz, ms, cal):
    if gz is None:
        return dict(sole_minus_ground_cm=None, flag='no_ground')
    return phys_flags(gz + (sole - gz) * ms, gz, cal)   # metric difference


def write_clip(I, cal, hmin_cal):
    ds, clip, ms = I['ds'], I['clip'], I['ms']
    d = f'{LB}/{ds}/{clip}'; cams = jload(f'{d}/cameras.json')
    R = dict(np.load(f'{W}/mh_raw/{ds}/{clip}.npz', allow_pickle=True))
    t = cal['tiers']
    per = {}
    for k, r in I['recs'].items():
        per.setdefault(k[0], []).append(r)
    S = dict(tiers={}, person_tiers={}, phys_chosen={}, phys_h3r={}, phys_chosen_vs_depth_ground={}, n_frames_below_calib_hpx=0)
    persons = []
    for oid in sorted(I['persons']):
        rs = sorted(per.get(oid, []), key=lambda r: r['f'])
        frames = []
        for r in rs:
            tr = tier_of(r, t); ch = cal['policy']['chosen'].get(tr)
            fr = dict(f=r['f'], tier=tr, h_px=r['h_px'], h_px_def='instance-mask bbox height (full-res px)', dist=r['dist'],
                      in_calib_hpx_range=bool(r['h_px'] >= hmin_cal))
            S['n_frames_below_calib_hpx'] += not fr['in_calib_hpx_range']
            id_ = r['inst_depth']
            fr['position'] = dict(source='pseudo instance mask (objects.json id) + fused depth median in mask (+0.10 m) + pelvis 2D from ' + r['pelvis2d_src'],
                                  gt_box_anchor=False, conf_level='low',
                                  root_world=rnd(r['root_anchor']), inst_depth_m=round(id_['z'] * ms, 2), inst_depth_iqr_rel=round(id_['iqr_rel'], 3),
                                  inst_depth_n_px=id_['n'], inst_depth_conf_mean=None if id_['conf_mean'] is None else round(id_['conf_mean'], 2),
                                  mask_bbox=np.round(r['mask_bb'], 1).tolist())
            if r['has_mh']:
                i = r['mh_i']; sm = r['mh_anc_smplx']
                fr['mhmr'] = dict(kp3d_world_anchored=rnd(r['J_mh_anc']), kp3d_world_raw=rnd(r['mh_rel_world_m'] / ms + r['mh_root_raw']),
                                  depth_raw_m=round(r['mh_depth_raw_m'], 2), score=round(float(R['score'][i]), 3), match=round(float(R['match'][i]), 3),
                                  inside=round(r['mh_inside'], 3), root_xy_vs_anchor_cm=round(r['mh_root_xy_vs_anchor_cm'], 1),
                                  smplx=dict(global_orient_world=rnd(Rot.from_matrix(r['mh_Rw']).as_rotvec(), 5), body_pose=rnd(R['rotvec'][i][1:22].reshape(-1), 5),
                                             betas=rnd(R['shape'][i], 4), anchored_global_orient_world=rnd(sm['global_orient_world'], 5)))
            if r['has_h3r']:
                i = r['h3r_i']; sm = r['h3r_anc_smplx']
                fr['human3r'] = dict(track_id=r['h3r_track'], kp3d_world_raw=rnd(r['J_h3r_raw']), kp3d_world_anchored=rnd(r['J_h3r_anc']),
                                     scale_to_world=round(r['scale_t'], 5), depth_m=round(r['h3r_depth_m'], 2),
                                     assoc=dict(inside=round(r['assoc_inside'], 3), depth_diff_to_inst_m=round(r['assoc_dz_m'], 2), box_iou=round(r['assoc_iou'], 3)),
                                     smplx=dict(anchored_global_orient_world=rnd(sm['global_orient_world'], 5), body_pose=rnd(sm['body_pose'], 5)))
            if r['has_mh'] and r['has_h3r']:
                fr['agreement'] = {k[3:] + '_cm': round(r[k], 1) for k in ('ag_pa', 'ag_rr', 'ag_anc', 'ag_root_xy', 'ag_root_3d')}
            if ch == 'fused':
                J = 0.5 * (r['J_mh_anc'] + r['J_h3r_anc']); sole = 0.5 * (r['mh_anc_vmin_z'] + r['h3r_anc_vmin_z'])
            elif ch == 'mhmr':
                J = r['J_mh_anc']; sole = r['mh_anc_vmin_z']
            else:
                J = None; sole = None
            if J is not None:
                c2w = np.array(cams[r['f']]['c2w']); K = np.array(cams[r['f']]['K']); w2c = np.linalg.inv(c2w)
                Jc = J @ w2c[:3, :3].T + w2c[:3, 3]
                fr['chosen'] = dict(source=ch, kp3d_world=rnd(J), kp2d=np.round(proj(Jc, K), 1).tolist(), conf=round(cal['tier_conf'][tr], 3),
                                    conf_def='pose only: Waymo-calibrated tier PCK@0.05h (not validated on this dataset); position conf is position.conf_level')
            else:
                fr['chosen'] = None
            ph = dict(ground_z=None if r['ground_z'] is None else round(r['ground_z'], 4), ground_src=r['ground_src'],
                      ground_z_depth=None if r['ground_depth'] is None else round(r['ground_depth'], 4), ground_depth_n_pts=r['ground_depth_n'])
            if J is not None:
                ph['chosen'] = phys(sole, r['ground_z'], ms, cal)
                S['phys_chosen'][ph['chosen']['flag']] = S['phys_chosen'].get(ph['chosen']['flag'], 0) + 1
                ph['chosen_vs_depth_ground'] = phys(sole, r['ground_depth'], ms, cal)
                k = ph['chosen_vs_depth_ground']['flag']; S['phys_chosen_vs_depth_ground'][k] = S['phys_chosen_vs_depth_ground'].get(k, 0) + 1
            if r['has_h3r']:
                ph['human3r_raw'] = phys(r['h3r_vmin_z'], r['ground_z'], ms, cal)
                S['phys_h3r'][ph['human3r_raw']['flag']] = S['phys_h3r'].get(ph['human3r_raw']['flag'], 0) + 1
            fr['physical'] = ph
            S['tiers'][tr] = S['tiers'].get(tr, 0) + 1
            frames.append(fr)
        tiers = [f['tier'] for f in frames if f['chosen'] is not None]
        ptier = min(set(tiers), key=lambda x: (-tiers.count(x), x)) if tiers else ('S_h3r_only' if frames else 'none')
        S['person_tiers'][ptier] = S['person_tiers'].get(ptier, 0) + 1
        persons.append(dict(id=oid, obj_cls=I['persons'][oid], person_tier=ptier, n_frames_chosen=len(tiers),
                            n_frames_both=sum(1 for f in frames if 'agreement' in f), n_frames_mh=sum(1 for f in frames if 'mhmr' in f),
                            n_frames_h3r=sum(1 for f in frames if 'human3r' in f), tier_counts={x: tiers.count(x) for x in set(tiers)}, frames=frames))
    st = np.array(I['scale']['s_t'])
    units = 'm' if I['metric'] else f'clip world units (SfM scale, non-metric); metres = units x {ms:.4f} (meta.scale_to_metric_est)'
    doc = dict(version='pose_v2_v16_weak', dataset=ds.split('/')[-1], clip=clip, anchor='no_gt_box', gt_box_anchor=False,
               note=('Cross-checked near-person pose WITHOUT GT person boxes. Identity = objects.json pseudo person instance id; '
                     'position = pseudo instance mask + fused depth (low confidence, lower than the AD layer which is GT-box anchored). '
                     'Same agreement metrics / tiers / thresholds as the AD v2 layer (calibrated on Waymo GT; not re-validated here).'),
               sources=dict(mhmr='Multi-HMR multiHMR_896_L, pose_infer.py settings, crop centred on the instance-mask bbox (weak/mh_raw)',
                            human3r='Human3R human3r_896L + TTT3R (h3r_raw), per-frame scale to the clip fused depth (conf>=2), placed with clip cameras',
                            position='instance mask (inst/) + fused depth (depth/) median in the mask',
                            ground=('structure layer, TLS-map p5 grid fallback; second reference ground_z_depth = fused depth of ground-class instances within 1.5 m'
                                    if I['metric'] else 'fused depth of ground-class instances within 1.5 m (frames f+-3); fallback world ground plane z=0')),
               metric=I['metric'], metric_scale_used=ms, units=units,
               coords=f'labelpack world (z up, {units}); kp2d px in labelpack frames; agreement and physical numbers in metric cm',
               tier_def=cal['tier_def'], thresholds=cal['tiers'], phys_thresholds=cal['phys'], policy=cal['policy'], calibration=cal['ref'],
               weak_anchor_diffs={'root_xy': 'Human3R raw pelvis vs instance-depth pelvis (AD: vs GT-box pelvis)',
                                  'anc': 'both models anchored at the same instance pelvis, betas 0, metric neutral height, common yaw = Multi-HMR yaw (AD: GT box yaw / height / sole on box bottom)',
                                  'chosen_soles': 'lowest vertex of the anchored body at the instance pelvis (AD: GT box bottom by construction), so physical.chosen tests instance depth + pose',
                                  'h_px': f'instance-mask bbox height; Multi-HMR run for mask h >= 80 px not touching the border; in_calib_hpx_range = h_px >= {hmin_cal} (AD calib used projected GT-box h >= 130)'},
               joint_names=JN, parents=PARENTS,
               scale_check=dict(h3r_to_world_median=round(float(np.median(st)), 5), p10=round(float(np.percentile(st, 10)), 5), p90=round(float(np.percentile(st, 90)), 5)),
               summary=dict(n_persons=len(I['persons']), n_h3r_dets=I['n_h3r_dets'], n_mh_dets=I['n_mh_dets'], n_mh_kept=I['n_mh_kept'], **S), persons=persons)
    jdump(doc, f'{d}/humans_pose_v2.json')
    return doc['summary']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--list', required=True); ap.add_argument('--stage', default='all')
    ap.add_argument('--hmin_cal', type=float, default=110)
    a = ap.parse_args()
    cal = jload(f'{O2}/calib/calib_v2.json')
    fk, body = FK(), Body()
    for l in open(a.list):
        if not l.strip():
            continue
        ds, clip = l.split()
        pk = f'{W}/inter/{ds}/{clip}.pkl'
        if a.stage in ('all', 'inter'):
            I = inter_clip(ds, clip, fk, body)
            os.makedirs(os.path.dirname(pk), exist_ok=True); pickle.dump(I, open(pk, 'wb'))
        I = pickle.load(open(pk, 'rb'))
        if a.stage in ('all', 'write'):
            s = write_clip(I, cal, a.hmin_cal)
            print(ds, clip, json.dumps(s), flush=True)


if __name__ == '__main__':
    main()

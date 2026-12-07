

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys, json, time, argparse, collections, hashlib, shutil, fcntl, traceback
from pathlib import Path
import numpy as np, cv2
cv2.setNumThreads(1)
P = Path((__import__("os").environ["V2B_PROJ"]))
sys.path.insert(0, str(P / 'code/labelpack'))
from inst_ad import proj_box, unproj, in_box, fit_box, proj_bbox_full, bbox_iou, MIN_PX
from lpad import box_corners

VERSION = 'post_lidar_fix rev20b'
O = P / 'labels' / '_seqrun_v19'
IMP = O / 'IMPROVE5'; ITEM = IMP / 'item45'; BK = IMP / '_backup_v1'
MANIFEST = BK / 'MANIFEST_item45.tsv'; META_LOCK = IMP / 'meta.lock'
NV_MIN, IOU_LIDAR = 15, 0.5
GATE_MIN, GATE_REL, CAP = 10, 0.25, 400
EVAL_MIN, EVAL_MARGIN, EVAL_THR = 20, 0.3, 0.60
CAND_R = (0, 1, 2, 3, 4, 6, 8, 12, 1e9)

DS_PARAMS = {'nuscenes': dict(crop=True, dil_r=8, n_lidar=30), 'waymo': dict(crop=False, dil_r=None, n_lidar=30)}

def occ_margin(dist): return max(0.5, 0.03 * dist)

def rd16(p):
    x = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if x is None: raise IOError(p)
    return x[..., 0] if x.ndim == 3 else x

def load_seq(ds, seq):
    sd = O / ds / seq
    meta = json.loads((sd / 'meta.json').read_text()); cams = json.loads((sd / 'cameras.json').read_text())
    tm = json.loads((sd / 'tc_v17_meta.json').read_text()) if (sd / 'tc_v17_meta.json').exists() else {}
    il = tm.get('inst_layer', 'inst'); of = 'objects_tc_v17.json' if (sd / 'objects_tc_v17.json').exists() else 'objects.json'
    objs = json.loads((sd / of).read_text())
    gt = json.loads((sd / 'objects_gt.json').read_text())
    return sd, meta, cams, il, of, objs, gt

def gt_box(o, f, tr_of):
    if o.get('static') and o['track'] and o['track'][0].get('f') == -1: return o['track'][0]
    return tr_of.get(f)

def cams_mats(c, sd_scale):
    K = np.array(c['K'], float); c2w = np.array(c['c2w'], float); w2c = np.linalg.inv(c2w)
    K2 = K.copy(); K2[:2] *= 0.5; Kd = K.copy(); Kd[:2] *= sd_scale
    return K2, Kd, c2w, w2c

def lidar_al_map(gt, tr_ofs, f, K2, w2c, c2w, L2, W2, H2):

    cand = []
    for k, o in enumerate(gt):
        b = gt_box(o, f, tr_ofs[k])
        if b is None: continue
        bx, cu, dist = proj_box(b, K2, w2c, W2, H2)
        if bx is None or dist > 80: continue
        cand.append((int(o['id']), b, bx, dist, float(np.prod(b['size']))))
    V = L2 > 0; PwL = unproj(L2, K2, c2w)
    AL = np.zeros((H2, W2), np.int32)
    for oid, b, bx, dist, vol in sorted(cand, key=lambda x: x[4]):
        x0, y0, x1, y1 = int(bx[0]), int(bx[1]), int(np.ceil(bx[2])) + 1, int(np.ceil(bx[3])) + 1
        sl = (slice(y0, y1), slice(x0, x1))
        il = in_box(PwL[sl], b, max(0.1, 0.01 * dist)) & V[sl] & (AL[sl] == 0)
        AL[sl][il] = oid
    return AL, V, {c[0]: c for c in cand}

def near_face(b, w2c):
    Pc = box_corners(b['center'], b['size'], b['R']) @ w2c[:3, :3].T + w2c[:3, 3]
    cc = w2c[:3, :3] @ np.asarray(b['center']) + w2c[:3, 3]
    return float(Pc[:, 2].min()), float(np.linalg.norm(cc))

def crop_mask(mask, L2, thr, dil_r, segobj=None):

    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = mask[y0:y1, x0:x1]; L = L2[y0:y1, x0:x1]
    lid = m & (L > 0)
    st = dict(n_lid=int(lid.sum()), area=int(m.sum()))
    if not lid.any(): return None, st
    occ = lid & (L < thr); st['n_occ'] = int(occ.sum())
    dt, lab = cv2.distanceTransformWithLabels((~lid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    st['dt_hist'] = np.bincount(np.minimum(dt[m].astype(np.int64), 60), minlength=61)
    if not occ.any(): return None, st
    flag = np.zeros(int(lab.max()) + 1, bool); flag[lab[occ]] = True
    if dil_r is None:
        st['rm_by_r'] = [int((m & flag[lab] & (dt <= r)).sum()) for r in CAND_R]
        if segobj is not None:
            so = segobj[y0:y1, x0:x1]
            st['rm_obj_by_r'] = [int((m & flag[lab] & (dt <= r) & so).sum()) for r in CAND_R]
            st['area_obj'] = int((m & so).sum())
        return None, st
    rm = m & flag[lab] & (dt <= dil_r)
    full = np.zeros_like(mask); full[y0:y1, x0:x1] = rm
    st['n_rm'] = int(rm.sum())
    return full, st

SEG_OBJ = {'vehicle': (13, 14, 15, 16, 17, 18), 'human': (11, 12), 'pedestrian': (11, 12), 'cyclist': (11, 12, 17, 18)}

def seg_group(cls):
    c = str(cls or '')
    for k in ('vehicle', 'human', 'pedestrian', 'cyclist'):
        if c == k or c.startswith(k + '.'): return k
    return None

def crop_gt_frame(I, f, targets, gt, tr_ofs, objs_by_id, cam, sd_scale, Lw, dil_r, seg=None):

    H2, W2 = I.shape
    K2, Kd, c2w, w2c = cams_mats(cam, sd_scale)
    L2 = cv2.resize(Lw, (W2, H2), interpolation=cv2.INTER_NEAREST)
    res = {}; changed = False
    for gid in targets:
        mask = I == gid
        if not mask.any(): continue
        o = objs_by_id[gid]; k = next(j for j, g in enumerate(gt) if int(g['id']) == gid)
        b = gt_box(gt[k], f, tr_ofs[k])
        if b is None: continue
        nz, dist = near_face(b, w2c); thr = nz - occ_margin(dist)
        g = seg_group(o.get('cls')); so = np.isin(seg, SEG_OBJ[g]) if (seg is not None and g) else None
        rm, st = crop_mask(mask, L2, thr, dil_r, so)
        st.update(near=round(nz, 3), dist=round(dist, 3), thr=round(thr, 3))
        if rm is not None and rm.any():
            left = mask & ~rm
            if left.sum() >= MIN_PX:
                I[rm] = 0; st['action'] = 'crop'
            else:
                I[mask] = 0; st['action'] = 'empty'
            changed = True
        else:
            st['action'] = 'none'
        res[gid] = st
    if changed and dil_r is not None:
        AL, V, cand = lidar_al_map(gt, tr_ofs, f, K2, w2c, c2w, L2, W2, H2)
        for gid, st in res.items():
            if st['action'] == 'none': continue
            m = I == gid; ar = int(m.sum()); st['area_after'] = ar
            if ar == 0: continue
            al = AL == gid; nv = int(((al | m) & V).sum())
            if nv >= NV_MIN:
                iou = float((al & m).sum() / nv); cf = 3 if iou >= 0.7 else 2 if iou >= IOU_LIDAR else 1
            else:
                iou, cf = -1.0, 1
            st.update(nv_after=nv, iou_after=round(iou, 3), conf_after=cf)
    return changed, res

def eroded_labels(Id):

    pad = np.pad(Id, 1, mode='edge'); H, W = Id.shape; ok = np.ones_like(Id, bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1: continue
            ok &= pad[dy:dy + H, dx:dx + W] == Id
    return np.where(ok, Id, 0)

def gate_pts(z, yy, xx, Kd, c2w, seed):
    if len(z) < GATE_MIN: return None
    md = np.median(z); k = np.abs(z - md) <= GATE_REL * md
    yy, xx, z = yy[k], xx[k], z[k]
    if len(z) > CAP:
        s_ = np.random.default_rng(seed).choice(len(z), CAP, replace=False); yy, xx, z = yy[s_], xx[s_], z[s_]
    Pc = np.stack([(xx - Kd[0, 2]) / Kd[0, 0] * z, (yy - Kd[1, 2]) / Kd[1, 1] * z, z], 1)
    return Pc @ c2w[:3, :3].T + c2w[:3, 3]

def collect_static_frame(I, f, sids, cam, sd_scale, Lw, Dw, Cw, want_eval):

    dh, dw = Lw.shape
    _, Kd, c2w, _ = cams_mats(cam, sd_scale)
    Id = cv2.resize(I, (dw, dh), interpolation=cv2.INTER_NEAREST)
    Ie = eroded_labels(Id)
    out = {}
    present = [int(v) for v in np.unique(Id) if int(v) in sids]
    for oid in present:
        r = {}
        mk = Id == oid; ys, xs = np.nonzero(mk)
        r['bb'] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        me = Ie == oid
        if me.any():
            yy, xx = np.nonzero(me)
            zl = Lw[yy, xx]; ok = zl > 0
            r['L'] = gate_pts(zl[ok], yy[ok], xx[ok], Kd, c2w, f)
            zd = Dw[yy, xx]; okf = (Cw[yy, xx] >= 2) & (zd > 0)
            r['F'] = gate_pts(zd[okf], yy[okf], xx[okf], Kd, c2w, f)
            both = ok & (zd > 0)
            if both.sum() >= GATE_MIN:
                s_ = float(np.median(zl[both] / zd[both])); r['s'] = s_
                r['A'] = gate_pts(zd[okf] * s_, yy[okf], xx[okf], Kd, c2w, f)
            else:
                r['A'] = r['F']
        if want_eval:
            yy, xx = np.nonzero(mk & (Lw > 0))
            if len(yy) >= EVAL_MIN:
                z = Lw[yy, xx]; Pc = np.stack([(xx - Kd[0, 2]) / Kd[0, 0] * z, (yy - Kd[1, 2]) / Kd[1, 1] * z, z], 1)
                r['E'] = (Pc @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)
            yy, xx = np.nonzero(mk & (Dw > 0))
            if len(yy) >= EVAL_MIN:
                if len(yy) > 1500:
                    k_ = np.random.default_rng(f).choice(len(yy), 1500, replace=False); yy, xx = yy[k_], xx[k_]
                z = Dw[yy, xx]; Pc = np.stack([(xx - Kd[0, 2]) / Kd[0, 0] * z, (yy - Kd[1, 2]) / Kd[1, 1] * z, z], 1)
                r['EF'] = (Pc @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)
        out[oid] = r
    return out

def inbox_frac(pts, b):
    C = np.array(b['center']); R = np.array(b['R']); H = np.array(b['size']) / 2
    e = (np.abs((pts - C) @ R) - H).max(1)
    return float((e <= EVAL_MARGIN).mean())

def fit_q_of(box, bbs, cams, sd_scale, dw, dh):

    q = []
    for f, mb in bbs[::max(1, len(bbs) // 20)]:
        Kd0 = np.array(cams[0]['K'], float); Kd0[:2] *= sd_scale
        pb = proj_bbox_full(box, Kd0, np.linalg.inv(np.array(cams[f]['c2w'], float)), dw, dh)
        q.append(bbox_iou(pb, mb) if pb else 0.0)
    return round(float(np.median(q)), 3) if q else None

def process(ds, seq, mode, dil_r=None, n_lidar=None):
    t0 = time.time()
    sd, meta, cams, il, of, objs, gt = load_seq(ds, seq)
    if mode == 'write' and 'post_lidar_fix' in meta.get('seqrun', {}):
        raise RuntimeError('ALREADY_DONE：该序列已跑过 post_lidar_fix（不可重复裁剪），先回退再重跑')
    sds = meta['depth_res_scale']; dh, dw = meta['depth_hw']; dsc = meta['depth_scale']
    tr_ofs = [{t['f']: t for t in o['track']} for o in gt]
    byid = {int(o['id']): o for o in objs}

    tgt = collections.defaultdict(list)
    do_crop = mode == 'calib' or DS_PARAMS[ds]['crop']
    for o in (objs if do_crop else []):
        if o.get('src_id') is None: continue
        for r in o.get('inst_conf') or []:
            if r[2] is not None and 0 <= r[2] < IOU_LIDAR: tgt[int(r[0])].append(int(o['id']))
    sids = {int(o['id']) for o in objs if o.get('kind') == 'static_inst'}
    calib = mode == 'calib'
    crop_res = {}; dt_hist = np.zeros(61, np.int64); new_png = {}
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    bbs = collections.defaultdict(list)
    for f in range(len(cams)):
        I = rd16(sd / il / f'{f:05d}.png')
        Lw = rd16(sd / 'depth_lidar' / f'{f:05d}.png').astype(np.float32) * dsc
        if f in tgt:
            I0 = I.copy()
            seg = rd16(sd / 'seg' / f'{f:05d}.png') if calib else None
            ch, res = crop_gt_frame(I, f, tgt[f], gt, tr_ofs, byid, cams[f], sds, Lw, None if calib else dil_r, seg)
            for gid, st in res.items():
                if 'dt_hist' in st: dt_hist += st.pop('dt_hist')
                crop_res[(f, gid)] = st
            if ch and not calib: new_png[f] = I
            if calib: I = I0
        Dw = rd16(sd / 'depth' / f'{f:05d}.png').astype(np.float32) * dsc
        Cw = rd16(sd / 'depth_conf' / f'{f:05d}.png')
        fr = collect_static_frame(I, f, sids, cams[f], sds, Lw, Dw, Cw, want_eval=calib and f % 2 == 1)
        for oid, r in fr.items():
            for key in ('L', 'F', 'A', 'E', 'EF'):
                if r.get(key) is not None: acc[oid][key + ('e' if f % 2 == 0 else 'o')].append((f, r[key]))
            if 's' in r: acc[oid]['s'].append(r['s'])
            bbs[oid].append((f, r['bb']))
    out = dict(version=VERSION, ds=ds, seq=seq, mode=mode, n_frames=len(cams), n_tgt_rows=sum(len(v) for v in tgt.values()),
               dt_hist=dt_hist.tolist())

    acts = collections.Counter(st['action'] for st in crop_res.values()) if not calib else collections.Counter()
    out['crop'] = dict(actions=dict(acts), n_rows=len(crop_res),
                       n_with_occ=sum(1 for st in crop_res.values() if st.get('n_occ', 0) > 0))

    st_rows = []
    for oid in sorted(sids):
        a = acc.get(oid, {})
        o = byid[oid]
        nle = sum(len(p) for _, p in a.get('Le', [])); nlo = sum(len(p) for _, p in a.get('Lo', []))
        rec = dict(id=oid, cls=o.get('cls'), n_frames=o.get('n_frames'), box_src=o.get('box_src'), n_l_even=nle, n_l_all=nle + nlo,
                   n_f_even=sum(len(p) for _, p in a.get('Fe', [])))
        if calib:
            ev = a.get('Eo', [])
            if ev and (o.get('n_frames') or 0) >= 3:
                boxes = {}
                cat = lambda ks: [p for k in ks for _, p in a.get(k, [])]
                for nm, ks in (('lidar_even', ['Le']), ('fused_even', ['Fe']), ('anch_even', ['Ae']), ('union_even', ['Le', 'Ae'])):
                    pl = cat(ks)
                    if pl: boxes[nm] = fit_box(np.concatenate(pl).astype(np.float64))
                if o.get('track'): boxes['orig'] = o['track'][0]
                evf = a.get('EFo', []); bodd = [x for x in sorted(bbs.get(oid, [])) if x[0] % 2 == 1]
                for nm, b in boxes.items():
                    if b is None: continue
                    rec['ho_' + nm] = [round(inbox_frac(p, b), 4) for _, p in ev]
                    rec['hf_' + nm] = [round(inbox_frac(p, b), 4) for _, p in evf]
                    rec['fq_' + nm] = fit_q_of(b, bodd, cams, sds, dw, dh)
                rec['n_eval_frames'] = len(ev); rec['s_med'] = round(float(np.median(a['s'])), 3) if a.get('s') else None
        st_rows.append(rec)
    out['static'] = st_rows
    if calib:
        out['crop_rows'] = [dict(f=f, id=g, **st) for (f, g), st in crop_res.items()]
        out['seconds'] = round(time.time() - t0, 1)
        return out

    man = []; dry = mode == 'dry'
    def backup(p):
        rel = p.relative_to(O); dst = BK / rel
        if dst.exists(): return
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dst)
        man.append((str(p), str(dst), hashlib.sha256(dst.read_bytes()).hexdigest()))

    occl = collections.defaultdict(list); crop_f = collections.defaultdict(list)
    for (f, gid), st in crop_res.items():
        if st['action'] == 'empty': occl[gid].append(f)
        elif st['action'] == 'crop': crop_f[gid].append(f)
    for gid in set(occl) | set(crop_f):
        o = byid[gid]; rows = []
        for r in o['inst_conf']:
            f = int(r[0]); st = crop_res.get((f, gid))
            if st is None or st['action'] == 'none': rows.append(r); continue
            if st['action'] == 'empty': continue
            rows.append([f, st['conf_after'], st['iou_after']])
        o['inst_conf'] = rows
        o['inst_conf_mean'] = round(float(np.mean([r[1] for r in rows])), 3) if rows else None
        if occl[gid]: o['occluded_by_lidar'] = sorted(occl[gid])
        o['lidar_crop'] = dict(version=VERSION, frames_cropped=sorted(crop_f[gid]), frames_emptied=sorted(occl[gid]),
                               px_removed=int(sum(crop_res[(f, gid)].get('n_rm', 0) for f in crop_f[gid] + occl[gid])))
    n_refit = collections.Counter()
    for rec in st_rows:
        o = byid[rec['id']]; a = acc.get(rec['id'], {})
        Lall = [p for k in ('Le', 'Lo') for _, p in a.get(k, [])]
        Aall = [p for k in ('Ae', 'Ao') for _, p in a.get(k, [])]
        if rec['n_l_all'] >= n_lidar and (o.get('n_frames') or 0) >= 3 and Lall:
            bx = fit_box(np.concatenate(Lall + Aall).astype(np.float64))
            if bx is not None:
                prev = dict(box_src=o.get('box_src'), fit_q=o.get('fit_q'), n_fit_pts=o.get('n_fit_pts'),
                            track=o.get('track'))
                bx['f'] = -1
                fq = fit_q_of(bx, sorted(bbs.get(rec['id'], [])), cams, sds, dw, dh)
                na = int(sum(len(p) for p in Aall))
                o.update(track=[bx], box_src='fit', fit_q=fq, n_fit_pts=int(rec['n_l_all']) + na, box_pts_src='lidar+anchored_fused',
                         lidar_refit=dict(version=VERSION, n_lidar_pts=int(rec['n_l_all']), n_anchored_fused_pts=na,
                                          anchor_scale_med=round(float(np.median(a['s'])), 3) if a.get('s') else None, prev=prev))
                n_refit['lidar_new' if prev['box_src'] != 'fit' else 'lidar'] += 1
                rec['refit'] = 'lidar'; continue
        o['box_pts_src'] = 'fused'; n_refit['fused_kept'] += 1; rec['refit'] = 'fused'
    out['refit'] = dict(n_refit)
    out['refit_rows'] = [dict(id=r['id'], cls=r['cls'], refit=r.get('refit'), n_l_all=r['n_l_all'],
                              prev=(byid[r['id']].get('lidar_refit') or {}).get('prev', {}).get('track'), new=byid[r['id']].get('track'))
                         for r in st_rows if r.get('refit') == 'lidar'] if dry else None
    if dry:
        out['crop_rows'] = [dict(f=f, id=g, **st) for (f, g), st in crop_res.items() if st['action'] != 'none']
        out['seconds'] = round(time.time() - t0, 1)
        return out, []
    for f, I in new_png.items():
        p = sd / il / f'{f:05d}.png'; backup(p)
        tmp = p.with_name(f'.{f:05d}.tmp.png'); cv2.imwrite(str(tmp), I); os.replace(tmp, p)
    pobj = sd / of; backup(pobj)
    tmp = pobj.with_name(pobj.name + '.tmp_i45'); tmp.write_text(json.dumps(objs, ensure_ascii=False)); os.replace(tmp, pobj)

    pm = sd / 'meta.json'
    with open(META_LOCK, 'a') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            dst = BK / '_item45_meta' / pm.relative_to(O)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(pm, dst)
                man.append((str(pm), str(dst), hashlib.sha256(dst.read_bytes()).hexdigest()))
            m = json.loads(pm.read_text())
            m.setdefault('seqrun', {})['post_lidar_fix'] = dict(
                version=VERSION, code='code/labelpack/seqrun/post_lidar_fix.py', time=time.strftime('%Y-%m-%d %H:%M:%S'),
                layers_modified=([il] if new_png else []) + [of], crop_enabled=DS_PARAMS[ds]['crop'], params=dict(nv_min=NV_MIN, iou_lidar=IOU_LIDAR, min_px=int(MIN_PX), occ_margin='max(0.5, 0.03*dist)',
                                                      dil_r_px_half_res=dil_r, n_lidar=n_lidar, gate=f'>={GATE_MIN} pts/frame, median±{GATE_REL}, cap {CAP}'),
                crop=dict(acts), refit=dict(n_refit), n_png_modified=len(new_png),
                note='IMPROVE5 第 4+5 条；GT inst LiDAR 遮挡裁剪 + 静态物体 LiDAR 优先重拟合；回退 IMPROVE5/rollback_item45.py')
            tmpm = pm.with_name('meta.json.tmp_i45'); tmpm.write_text(json.dumps(m, ensure_ascii=False, indent=1)); os.replace(tmpm, pm)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    out['n_png_modified'] = len(new_png); out['crop_rows'] = [dict(f=f, id=g, **st) for (f, g), st in crop_res.items() if st['action'] != 'none']
    out['seconds'] = round(time.time() - t0, 1)
    return out, man

def _job(a):
    ds, seq, mode, dil_r, n_lidar = a
    try:
        if mode == 'calib':
            r = process(ds, seq, 'calib'); man = []
        else:
            r, man = process(ds, seq, mode, dil_r, n_lidar)
        d = ITEM / mode / ds; d.mkdir(parents=True, exist_ok=True)
        (d / f'{seq}.json').write_text(json.dumps(r, ensure_ascii=False, default=lambda v: v.tolist() if hasattr(v, 'tolist') else float(v)))
        return seq, 'ok', man, r['seconds']
    except Exception:
        return seq, 'ERROR', traceback.format_exc()[-1500:], 0

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', nargs='+'); ap.add_argument('--write', nargs='+'); ap.add_argument('--dry', nargs='+')
    ap.add_argument('--jobs'); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--dil_r', type=float); ap.add_argument('--n_lidar', type=int)
    a = ap.parse_args()
    mode = 'calib' if a.calib else 'dry' if a.dry else 'write'; L = a.calib or a.dry or a.write
    ds = L[0]; seqs = L[1:]
    if a.jobs: seqs += [x.strip() for x in open(a.jobs) if x.strip()]
    if mode != 'calib':
        pp = DS_PARAMS[ds]
        assert a.dil_r in (None, pp['dil_r']) and a.n_lidar in (None, pp['n_lidar']), ('参数须与 DS_PARAMS 一致', pp)
        a.dil_r, a.n_lidar = pp['dil_r'], pp['n_lidar']
    from multiprocessing import Pool
    t0 = time.time(); n = collections.Counter()
    with Pool(a.procs) as pool:
        for k, (seq, st, man, sec) in enumerate(pool.imap_unordered(_job, [(ds, s, mode, a.dil_r, a.n_lidar) for s in seqs])):
            n[st] += 1
            if st == 'ERROR': print('ERROR', seq, man, flush=True); continue
            if man:
                with open(MANIFEST, 'a') as fm:
                    fcntl.flock(fm, fcntl.LOCK_EX); fm.write(''.join('\t'.join(x) + '\n' for x in man)); fcntl.flock(fm, fcntl.LOCK_UN)
            if k % 20 == 0: print(k, seq, sec, round(time.time() - t0), dict(n), flush=True)
    print('done', round(time.time() - t0), dict(n), flush=True)

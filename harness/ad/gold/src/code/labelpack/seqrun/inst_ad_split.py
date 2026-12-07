

import os, sys, time, json
import numpy as np, cv2, torch
from PIL import Image
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/code/labelpack'))
from inst_ad import *
import inst_ad as _IA
from lpad import LB, CS, jload, jdump, read_depth, box_corners

def gpu_clip(model, proc, d, cdir, wait_fn=None):
    t0 = time.time()
    meta = jload(f'{d}/meta.json'); cams = jload(f'{d}/cameras.json'); gt = jload(f'{d}/objects_gt.json')
    W, H = meta['W'], meta['H']; W2, H2 = W // 2, H // 2; dh, dw = meta['depth_hw']; sd = meta['depth_res_scale']
    os.makedirs(cdir, exist_ok=True)
    tr_of = [{t['f']: t for t in o['track']} for o in gt]
    gstats, sstats = {}, {}
    tracks = {}; next_id = 10001; prev = []
    for i, c in enumerate(cams):
        K = np.array(c['K'], float); c2w = np.array(c['c2w'], float); w2c = np.linalg.inv(c2w)
        K2 = K.copy(); K2[:2] *= 0.5; Kd = K.copy(); Kd[:2] *= sd
        rgb = cv2.resize(cv2.imread(f'{d}/frames/{i:05d}.jpg'), (W2, H2), interpolation=cv2.INTER_AREA)

        cand = []
        for k, o in enumerate(gt):
            b = o['track'][0] if o['static'] and o['track'][0]['f'] == -1 else tr_of[k].get(i)
            if b is None:
                continue
            bx, cu, dist = proj_box(b, K2, w2c, W2, H2)
            if bx is None or dist > 80:
                continue
            cand.append((o['id'], b, bx, cu, dist, float(np.prod(b['size']))))
        st = None
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = proc.set_image(Image.fromarray(rgb[:, :, ::-1]))
            masksB = {}
            for s in range(0, len(cand), 64):
                sub = cand[s:s + 64]; nb = len(sub)
                m, sc, _ = model.predict_inst(st, box=np.stack([x[2] for x in sub]), point_coords=np.stack([x[3] for x in sub])[:, None],
                                              point_labels=np.ones((nb, 1), np.int32), multimask_output=False)
                m = np.asarray(m).reshape(nb, -1, H2, W2)[:, 0] > 0
                for j in range(nb):
                    masksB[sub[j][0]] = m[j]

            dets = []
            for p, allowed in PROMPTS:
                st['backbone_out'].update(TEXT[p]); st['geometric_prompt'] = model._get_dummy_prompt()
                proc._forward_grounding(st)
                ms = st['masks'][:, 0].cpu().numpy(); scs = st['scores'].float().cpu().numpy()
                for m, sc in zip(ms, scs):
                    dets.append((p, allowed, m, float(sc)))
        cid = np.array([x[0] for x in cand], np.int64)
        mBs = np.packbits(np.stack([masksB[x[0]] for x in cand]).reshape(len(cand), -1), axis=-1) if len(cand) else np.zeros((0, 1), np.uint8)
        dp = np.array([[q for q, (p_, _) in enumerate(PROMPTS) if p_ == x[0]][0] for x in dets], np.int64)
        dsc = np.array([x[3] for x in dets], np.float64)
        if len(dets):
            dm = np.stack([x[2] for x in dets])
        else:
            dm = np.zeros((0, H2, W2), bool)
        packed = dm.dtype == bool
        if packed: dm = np.packbits(dm.reshape(len(dm), -1), axis=-1) if len(dm) else np.zeros((0, (H2 * W2 + 7) // 8), np.uint8)
        tmp = f'{cdir}/{i:05d}.tmp.npz'
        np.savez(tmp, cand_ids=cid, mB=mBs, dp=dp, dsc=dsc, dm=dm, dm_packed=np.array(packed))
        os.replace(tmp, f'{cdir}/{i:05d}.npz')
        if wait_fn is not None: wait_fn()
    open(f'{cdir}/CACHE_DONE', 'w').write(str(len(cams)))
    return round(time.time() - t0, 1)

def cpu_clip(d, cdir):
    t0 = time.time()
    meta = jload(f'{d}/meta.json'); cams = jload(f'{d}/cameras.json'); gt = jload(f'{d}/objects_gt.json')
    W, H = meta['W'], meta['H']; W2, H2 = W // 2, H // 2; dh, dw = meta['depth_hw']; sd = meta['depth_res_scale']
    os.makedirs(f'{d}/inst', exist_ok=True)
    tr_of = [{t['f']: t for t in o['track']} for o in gt]
    gstats, sstats = {}, {}
    tracks = {}; next_id = 10001; prev = []
    for i, c in enumerate(cams):
        K = np.array(c['K'], float); c2w = np.array(c['c2w'], float); w2c = np.linalg.inv(c2w)
        K2 = K.copy(); K2[:2] *= 0.5; Kd = K.copy(); Kd[:2] *= sd
        rgb = cv2.resize(cv2.imread(f'{d}/frames/{i:05d}.jpg'), (W2, H2), interpolation=cv2.INTER_AREA)
        seg = cv2.imread(f'{d}/seg/{i:05d}.png', cv2.IMREAD_UNCHANGED)
        Dw = read_depth(f'{d}/depth/{i:05d}.png'); Cw = cv2.imread(f'{d}/depth_conf/{i:05d}.png', cv2.IMREAD_UNCHANGED)
        Lw = read_depth(f'{d}/depth_lidar/{i:05d}.png')
        D2 = cv2.resize(Dw, (W2, H2), interpolation=cv2.INTER_NEAREST); L2 = cv2.resize(Lw, (W2, H2), interpolation=cv2.INTER_NEAREST)
        V = L2 > 0
        PwD = unproj(D2, K2, c2w); PwL = unproj(L2, K2, c2w)

        cand = []
        for k, o in enumerate(gt):
            b = o['track'][0] if o['static'] and o['track'][0]['f'] == -1 else tr_of[k].get(i)
            if b is None:
                continue
            bx, cu, dist = proj_box(b, K2, w2c, W2, H2)
            if bx is None or dist > 80:
                continue
            cand.append((o['id'], b, bx, cu, dist, float(np.prod(b['size']))))
        A = np.zeros((H2, W2), np.int32); AL = np.zeros((H2, W2), np.int32)
        for oid, b, bx, cu, dist, vol in sorted(cand, key=lambda x: x[5]):
            x0, y0, x1, y1 = int(bx[0]), int(bx[1]), int(np.ceil(bx[2])) + 1, int(np.ceil(bx[3])) + 1
            sl = (slice(y0, y1), slice(x0, x1))
            ia = in_box(PwD[sl], b, max(0.15, 0.03 * dist)) & (D2[sl] > 0) & (A[sl] == 0)
            A[sl][ia] = oid
            il = in_box(PwL[sl], b, max(0.1, 0.01 * dist)) & V[sl] & (AL[sl] == 0)
            AL[sl][il] = oid
        z = np.load(f'{cdir}/{i:05d}.npz')
        assert [int(x) for x in z['cand_ids']] == [x[0] for x in cand], ('cand mismatch', d, i)
        mB = np.unpackbits(z['mB'], axis=-1, count=H2 * W2).reshape(-1, H2, W2).astype(bool) if len(cand) else np.zeros((0, H2, W2), bool)
        masksB = {x[0]: mB[j] for j, x in enumerate(cand)}
        if z['dm_packed']:
            dm = np.unpackbits(z['dm'], axis=-1, count=H2 * W2).reshape(-1, H2, W2).astype(bool)
        else:
            dm = z['dm']
        dets = [(PROMPTS[int(pi)][0], PROMPTS[int(pi)][1], m, float(sc)) for pi, m, sc in zip(z['dp'], dm, z['dsc'])]
        final = []
        for oid, b, bx, cu, dist, vol in cand:
            a = A == oid; al = AL == oid
            x0, y0, x1, y1 = bx; ex, ey = 0.15 * (x1 - x0) + 2, 0.15 * (y1 - y0) + 2
            bb = np.zeros((H2, W2), bool); bb[int(max(0, y0 - ey)):int(y1 + ey) + 1, int(max(0, x0 - ex)):int(x1 + ex) + 1] = True
            bm = masksB[oid] & bb
            nv = int(((al | bm) & V).sum())
            iou_raw = float((a & bm).sum() / max((a | bm).sum(), 1))
            if nv >= 15:
                iou = float((al & bm).sum() / nv)
                if iou >= 0.5:
                    final.append((oid, bm, 3 if iou >= 0.7 else 2, iou, iou_raw, nv))
                else:
                    final.append((oid, a if a.sum() >= MIN_PX else bm, 1, iou, iou_raw, nv))
            else:
                if iou_raw >= 0.6:
                    final.append((oid, bm, 2, -1.0, iou_raw, nv))
                else:
                    final.append((oid, a if a.sum() >= MIN_PX else bm, 1, -1.0, iou_raw, nv))
        out = np.zeros((H2, W2), np.uint16)
        for oid, m, *_ in sorted(final, key=lambda x: -x[1].sum()):
            out[m] = oid
        for oid, m, cf, iou, ir, nv in final:
            mk = out == oid; ar = int(mk.sum())
            if ar == 0:
                continue
            ys, xs = np.nonzero(mk)
            gstats.setdefault(oid, []).append([i, cf, round(iou, 3), round(ir, 3), ar, int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, nv])
        gtm = out > 0

        cl = []
        for p, allowed, m, sc in dets:
            ar = int(m.sum())
            if ar < MIN_STATIC:
                continue
            if (m & gtm).sum() > 0.5 * ar:
                continue
            m = m & ~gtm
            sem = seg[m]
            agree = float(np.isin(sem, list(allowed)).mean()) if len(sem) else 0
            if agree < 0.4 or (D2[m] > 0).mean() < 0.3:
                continue
            vals, cnts = np.unique(sem[np.isin(sem, list(allowed))], return_counts=True)
            sc_cls = int(vals[np.argmax(cnts)])
            cf = 3 if (agree >= 0.85 and sc >= 0.6) else 2 if (agree >= 0.6 and sc >= 0.45) else 1
            cl.append(dict(p=p, m=m, sc=sc, sem=agree, cls=sc_cls, cf=cf, ar=int(m.sum())))
        cl.sort(key=lambda x: -x['sc'] * x['sem']); kept = []; uni = np.zeros((H2, W2), bool)
        for x in cl:
            if (x['m'] & uni).sum() > 0.6 * x['ar']:
                continue
            kept.append(x); uni |= x['m']

        for x in kept:
            x['mw'] = cv2.resize(x['m'].astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
        assigned = {}
        for (Sp, Dp, c2wp) in prev:
            Wp = warp_ids(Sp, Dp, Kd, c2wp, w2c)
            wid, wcnt = np.unique(Wp[Wp > 0], return_counts=True); wsz = dict(zip(wid.tolist(), wcnt.tolist()))
            pairs = []
            for j, x in enumerate(kept):
                if j in assigned:
                    continue
                ids, cnt = np.unique(Wp[x['mw']], return_counts=True)
                for tid, n in zip(ids, cnt):
                    if tid == 0 or tid in assigned.values():
                        continue
                    if GROUP.get(tracks[int(tid)]['cls']) != GROUP.get(x['cls']):
                        continue
                    if n >= 0.3 * min(x['mw'].sum(), wsz[tid]):
                        pairs.append((int(n), j, int(tid)))
            for n, j, tid in sorted(pairs, reverse=True):
                if j in assigned or tid in assigned.values():
                    continue
                assigned[j] = tid
        for j, x in enumerate(kept):
            if j not in assigned:
                assigned[j] = next_id; tracks[next_id] = dict(cls=x['cls'], prompt=x['p'], pts=[], boxes=[], n=0, cls_votes={}); next_id += 1
            x['id'] = assigned[j]
        for x in sorted(kept, key=lambda x: -x['ar']):
            out[x['m'] & (out == 0)] = x['id']
        Sw = np.zeros((dh, dw), np.uint16)
        for x in kept:
            mk = out == x['id']; ar = int(mk.sum())
            if ar < MIN_STATIC // 2:
                continue
            tk = tracks[x['id']]; tk['n'] += 1; tk['cls_votes'][x['cls']] = tk['cls_votes'].get(x['cls'], 0) + ar
            ys, xs = np.nonzero(mk)
            sstats.setdefault(x['id'], []).append([i, x['cf'], round(x['sem'], 3), round(x['sc'], 3), ar, int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
            mw = cv2.resize(mk.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST)
            Sw[mw > 0] = x['id']
            me = cv2.erode(mw, np.ones((3, 3), np.uint8)) > 0
            z = Dw[me]; ok = (Cw[me] >= 2) & (z > 0)
            if ok.sum() >= 10:
                yy, xx = np.nonzero(me); yy, xx, z = yy[ok], xx[ok], z[ok]
                md = np.median(z); k2 = np.abs(z - md) <= 0.25 * md
                yy, xx, z = yy[k2], xx[k2], z[k2]
                if len(z) > 400:
                    s_ = np.random.default_rng(i).choice(len(z), 400, replace=False); yy, xx, z = yy[s_], xx[s_], z[s_]
                Pc = np.stack([(xx - Kd[0, 2]) / Kd[0, 0] * z, (yy - Kd[1, 2]) / Kd[1, 1] * z, z], 1)
                tk['pts'].append(Pc @ c2w[:3, :3].T + c2w[:3, 3])
                tk['boxes'].append((i, [xs.min() * 2 * sd, ys.min() * 2 * sd, (xs.max() + 1) * 2 * sd, (ys.max() + 1) * 2 * sd]))

        for sc_, sid in STUFF:
            mk = (seg == sc_) & (out == 0)
            if mk.sum() >= MIN_STATIC:
                out[mk] = sid
                ys, xs = np.nonzero(mk)
                sstats.setdefault(sid, []).append([i, 2, 1.0, -1.0, int(mk.sum()), int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
        cv2.imwrite(f'{d}/inst/{i:05d}.png', out)
        prev = ([(Sw, Dw, c2w)] + prev)[:2]

    for o in gt:
        rows = gstats.get(o['id'], [])
        o['inst_conf'] = [[r[0], r[1], r[2]] for r in rows]
        o['inst_conf_mean'] = round(float(np.mean([r[1] for r in rows])), 3) if rows else None
    stat_objs = []
    Kd0 = np.array(cams[0]['K'], float); Kd0[:2] *= sd
    for tid, tk in tracks.items():
        rows = sstats.get(tid, [])
        if not rows:
            continue
        if len(rows) < 3:
            for r in rows:
                r[1] = min(r[1], 1)
        cls = CS[max(tk['cls_votes'], key=tk['cls_votes'].get)]
        ob = dict(id=tid, cls=cls, cls_src='seg', cls_conf=round(float(np.mean([r[2] for r in rows])), 3), sam_prompt=tk['prompt'],
                  kind='static_inst', static=True, n_frames=len(rows), frames=[rows[0][0], rows[-1][0]],
                  inst_conf=[[r[0], r[1], r[2]] for r in rows], inst_conf_mean=round(float(np.mean([r[1] for r in rows])), 3), track=[])
        if len(rows) >= 3 and tk['pts']:
            bx = fit_box(np.concatenate(tk['pts']))
            if bx is not None:
                q = []
                for f, mb in tk['boxes'][::max(1, len(tk['boxes']) // 20)]:
                    pb = proj_bbox_full(bx, Kd0, np.linalg.inv(np.array(cams[f]['c2w'], float)), dw, dh)
                    q.append(bbox_iou(pb, mb) if pb else 0.0)
                ob.update(box_src='fit', fit_q=round(float(np.median(q)), 3), n_fit_pts=int(sum(len(p) for p in tk['pts'])),
                          track=[dict(f=-1, **bx)])
        if 'box_src' not in ob:
            ob['box_src'] = 'none'
        stat_objs.append(ob)
    for sc_, sid in STUFF:
        rows = sstats.get(sid, [])
        if rows:
            stat_objs.append(dict(id=sid, cls=CS[sc_], cls_src='seg', cls_conf=1.0, kind='stuff', static=True, box_src='none',
                                  n_frames=len(rows), inst_conf_mean=2.0, track=[]))
    jdump(gt + stat_objs, f'{d}/objects.json')
    json.dump(dict(gt=gstats, static={str(k): v for k, v in sstats.items()},
                   cols_gt=['f', 'conf', 'iou_lidar', 'iou_dense', 'area', 'x0', 'y0', 'x1', 'y1', 'n_lidar_px'],
                   cols_static=['f', 'conf', 'sem_agree', 'sam_score', 'area', 'x0', 'y0', 'x1', 'y1'], res='half', runtime_s=round(time.time() - t0, 1)),
              open(f'{d}/inst_stats.json', 'w'))
    open(f'{d}/STAGE_B_DONE', 'w').write('1')


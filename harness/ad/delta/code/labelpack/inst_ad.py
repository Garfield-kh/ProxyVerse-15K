"""AD instance layer (stage B, GPU): GT box objects + static-class instances + ground-class regions, cross-frame IDs consistent.

(a) GT box objects (Waymo all classes / nuScenes all classes, interpolated boxes too):
    B = SAM3 interactive segmentation (SAM1 head), prompt = projected bbox of 3D box corners (near-plane clipped) + box center projection point; B is limited to within 15% expansion of the bbox.
    A_L = pixels in the LiDAR projection whose 3D point falls inside the box (margin max(0.1, 0.01*distance) m) (independent geometric source).
    A = pixels where the merged depth (LiDAR U pseudo-label) back-projection falls inside the box (margin max(0.15, 0.03*distance)) (dense, fallback), smallest box first.
    IoU is computed only on LiDAR pixels: iou = |A_L∩B| / |(A_L∪B)∩V|, V = pixels with LiDAR (same as CA-1M: A abstains where there is no LiDAR).
    |(A_L∪B)∩V| >= 15: iou>=0.7 use B conf3; 0.5-0.7 use B conf2; otherwise use A (if A too small then B) conf1.
    LiDAR support <15 px (far/small objects): switch to dense IoU(A,B), >=0.6 use B conf2, otherwise conf1.
(b) Static-class instances: SAM3 text prompts (building / tree / pole / traffic sign / traffic light / fence / wall), each mask must agree with semantic segmentation
    (fraction of mask belonging to allowed semantic classes sem>=0.4, else dropped); cls = majority semantic class in the mask (cls_src='seg'), sam_prompt recorded separately.
    Per-frame conf: sem>=0.85 and score>=0.6 -> 3; sem>=0.6 and score>=0.45 -> 2; otherwise 1; trajectories <3 frames capped at 1.
    Tracking: static instance maps of the previous 1, 2 frames are warped to the current frame with merged depth + pose (static scene), greedy one-to-one matching by overlap (same-class group), unmatched get new IDs.
    Fitted box (box_src='fit'): depth points with conf>=2 inside each frame's mask (erode 1 px, depth within +-25% of mask median) -> world points; z up, xy PCA gives orientation,
    2-98 percentiles give the extent; fit_q = median over frames of IoU between projected box bbox and mask bbox.
(c) Ground/background regions: road/sidewalk/terrain/remaining vegetation/building/wall/fence, one region ID per class (6000x), conf 2, no box.
Drawing priority: GT objects > static instances > regions. inst is half resolution (K*0.5).
Output: inst/%05d.png, inst_stats.json, objects.json (GT + static instances + regions), STAGE_B_DONE
Usage: python inst_ad.py TAG DS [--clips a,b]   (without --clips, claim by STAGE_A_DONE)
"""
import argparse, glob, json, os, sys, time, traceback
import numpy as np
import cv2
import torch
from PIL import Image

sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/labelpack'))
from lpad import LB, CS, jload, jdump, read_depth, box_corners

EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
PROMPTS = [('building', {2, 3}), ('tree', {8}), ('pole', {5, 6, 7}), ('traffic sign', {7, 5}), ('traffic light', {6, 5}),
           ('fence', {4, 3}), ('wall', {3, 2, 4})]
GROUP = {2: 'bw', 3: 'bw', 4: 'fw', 5: 'p', 6: 'p', 7: 'p', 8: 'v'}
STUFF = [(0, 60001), (1, 60002), (9, 60003), (8, 60004), (2, 60005), (3, 60006), (4, 60007)]
MIN_PX, MIN_STATIC = 20, 64
TEXT = {}


def load_sam():
    sys.path.insert(0, (os.environ["PV_EXT"] + '/ext_models/third_party/sam3'))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model(checkpoint_path=(os.environ["PV_CKPT"] + '/sam3/sam3.pt'), load_from_HF=False,
                                   enable_inst_interactivity=True)
    proc = Sam3Processor(model, confidence_threshold=0.4)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for p, _ in PROMPTS:
            TEXT[p] = model.backbone.forward_text([p], device='cuda')
    return model, proc


def proj_box(b, K, w2c, W, H, near=0.1):
    P = box_corners(b['center'], b['size'], b['R']) @ w2c[:3, :3].T + w2c[:3, 3]
    if (P[:, 2] < near).all():
        return None, None, None
    pts = [p for p in P if p[2] >= near]
    for a, c in EDGES:
        pa, pb = P[a], P[c]
        if (pa[2] < near) != (pb[2] < near):
            pts.append(pa + (pb - pa) * (near - pa[2]) / (pb[2] - pa[2]))
    Q = np.array(pts); uv = (K @ Q.T).T; uv = uv[:, :2] / uv[:, 2:]
    x0, y0 = np.clip(uv.min(0), 0, [W - 1, H - 1]); x1, y1 = np.clip(uv.max(0), 0, [W - 1, H - 1])
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None, None, None
    cc = w2c[:3, :3] @ np.asarray(b['center']) + w2c[:3, 3]
    cu = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    if cc[2] > near:
        q = K @ cc; q = q[:2] / q[2]
        if x0 <= q[0] <= x1 and y0 <= q[1] <= y1:
            cu = q
    return np.array([x0, y0, x1, y1], np.float32), cu.astype(np.float32), float(np.linalg.norm(cc))


def unproj(D, K, c2w):
    H, W = D.shape
    v, u = np.mgrid[0:H, 0:W]
    Pc = np.stack([(u - K[0, 2]) / K[0, 0] * D, (v - K[1, 2]) / K[1, 1] * D, D], -1)
    return Pc @ c2w[:3, :3].T + c2w[:3, 3]


def in_box(Pw, b, margin):
    loc = (Pw - np.asarray(b['center'])) @ np.asarray(b['R'])
    return np.all(np.abs(loc) <= np.asarray(b['size']) / 2 + margin, axis=-1)


def warp_ids(S, D, Kd, c2w_src, w2c_dst, step=1):
    m = (S > 0) & (D > 0)
    ys, xs = np.nonzero(m)
    if step > 1:
        ys, xs = ys[::step], xs[::step]
    z = D[ys, xs]
    Pc = np.stack([(xs - Kd[0, 2]) / Kd[0, 0] * z, (ys - Kd[1, 2]) / Kd[1, 1] * z, z], 1)
    Pw = Pc @ c2w_src[:3, :3].T + c2w_src[:3, 3]
    Q = Pw @ w2c_dst[:3, :3].T + w2c_dst[:3, 3]
    ok = Q[:, 2] > 0.3
    u = np.round(Kd[0, 0] * Q[ok, 0] / Q[ok, 2] + Kd[0, 2]).astype(int); v = np.round(Kd[1, 1] * Q[ok, 1] / Q[ok, 2] + Kd[1, 2]).astype(int)
    ids = S[ys, xs][ok]
    k = (u >= 0) & (v >= 0) & (u < S.shape[1]) & (v < S.shape[0])
    out = np.zeros_like(S)
    out[v[k], u[k]] = ids[k]
    return cv2.dilate(out.astype(np.float32), np.ones((3, 3), np.uint8)).astype(S.dtype) if False else out


def bbox_iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-6)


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


def proj_bbox_full(b, K, w2c, W, H):
    P = box_corners(b['center'], b['size'], b['R']) @ w2c[:3, :3].T + w2c[:3, 3]
    if (P[:, 2] < 0.3).any():
        return None
    uv = (K @ P.T).T; uv = uv[:, :2] / uv[:, 2:]
    x0, y0 = np.clip(uv.min(0), 0, [W, H]); x1, y1 = np.clip(uv.max(0), 0, [W, H])
    return [x0, y0, x1, y1] if x1 > x0 and y1 > y0 else None


def do_clip(model, proc, d):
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
        # ---------- (a) GT boxes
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
            # ---------- (b) text prompts (backbone reused for the same image)
            dets = []
            for p, allowed in PROMPTS:
                st['backbone_out'].update(TEXT[p]); st['geometric_prompt'] = model._get_dummy_prompt()
                proc._forward_grounding(st)
                ms = st['masks'][:, 0].cpu().numpy(); scs = st['scores'].float().cpu().numpy()
                for m, sc in zip(ms, scs):
                    dets.append((p, allowed, m, float(sc)))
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
        # ---------- static dets: semantic consistency, remove GT, dedup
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
        # ---------- tracking via depth warp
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
        # ---------- stuff regions
        for sc_, sid in STUFF:
            mk = (seg == sc_) & (out == 0)
            if mk.sum() >= MIN_STATIC:
                out[mk] = sid
                ys, xs = np.nonzero(mk)
                sstats.setdefault(sid, []).append([i, 2, 1.0, -1.0, int(mk.sum()), int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
        cv2.imwrite(f'{d}/inst/{i:05d}.png', out)
        prev = ([(Sw, Dw, c2w)] + prev)[:2]
    # ---------- post: objects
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tag'); ap.add_argument('ds')
    ap.add_argument('--clips', default='')
    a = ap.parse_args()
    model, proc = load_sam()
    R = f'{LB}/{a.ds}'
    if a.clips:
        for c in a.clips.split(','):
            t0 = time.time(); do_clip(model, proc, f'{R}/{c}'); print(c, round(time.time() - t0, 1), 's', flush=True)
        return
    while True:
        got = None
        for p in sorted(glob.glob(f'{R}/*/STAGE_A_DONE')):
            d = os.path.dirname(p)
            if os.path.exists(f'{d}/STAGE_B_DONE') or os.path.exists(f'{d}/B_LOCK'):
                continue
            try:
                fd = os.open(f'{d}/B_LOCK', os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f'{os.uname().nodename} {a.tag} {os.getpid()}'.encode()); os.close(fd)
            except FileExistsError:
                continue
            got = d; break
        if got is None:
            if os.path.exists(f'{R}/ALL_A_DONE'):
                print(a.tag, 'exit', flush=True); return
            time.sleep(30); continue
        t0 = time.time()
        try:
            do_clip(model, proc, got)
            print(a.tag, os.path.basename(got), 'ok', round(time.time() - t0, 1), 's', flush=True)
        except Exception:
            print(a.tag, os.path.basename(got), 'FAILED', traceback.format_exc()[-1500:], flush=True)
            open(f'{got}/B_FAILED', 'w').write(traceback.format_exc())


if __name__ == '__main__':
    main()

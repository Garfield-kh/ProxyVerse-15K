"""Stage I (GPU, sam3 env): instances + categories + 3D boxes + dynamic trajectories -> labelpack inst/ objects.json inst_stats.json.
1. Prompts: object classes in this segment's COCO panoptic (Mask2Former), thing classes first (>=2 frames, mean area on appearing frames >=0.05%, take top 4), remaining slots go to
   blocky stuff classes such as building/tree/fence/house (>=3 frames, >=0.5%), <=6 in total. Prompts come from panoptic segmentation, but SAM3 masks are independent of panoptic masks.
2. SAM3 video tracking: one session per prompt (text prompt added on frame 0, propagated to later frames; detector runs per frame, objects appearing later create new tracks).
   tracks of different prompts, if mean IoU>0.5 on co-occurring frames, are treated as the same object, keep the one with the higher mean score.
3. Cross-validation (per frame): thing class -> max IoU with panoptic thing segments: >=0.7 conf3, 0.5-0.7 conf2, else conf1; cls_agree set when cls matches that segment's category.
   stuff class (building/tree..., panoptic merges the whole class, IoU is meaningless) -> same as AD/Oxford: fraction sem of allowed classes inside the mask and the SAM score:
   sem>=0.85 and score>=0.6 -> 3; sem>=0.6 and score>=0.45 -> 2; else 1. Tracks shorter than 3 frames cap conf at 1.
4. Regions: remaining pixels get a region ID by panoptic stuff class (ground/wall/ceiling/water...), ID = 60000+category id, conf2, no box; sky is not drawn.
5. 3D box (z-up world frame, see cameras.json): depth points with conf>=2 inside a 1 px mask erosion and depth within mask median +-25% -> world points;
   xy orientation from PCA (no default orientation), extent from 2-98 percentile; fit_q = median over frames of the IoU between box-projected bounding box and mask bounding box.
6. Dynamic decision (pure geometry, not by category): project this object's mask pixels of frame f to g using label depth + dataset pose (take the farthest within 4-12 frames),
   fraction warp_in landing inside the same object's mask (dilated 2 px) in frame g, take the median; warp_in<0.5 -> dynamic: fit a box per frame (center smoothed with 3-frame median),
   otherwise static: fit one box from all frames' points combined (f=-1). Also record ego_resid (projected center residual displacement/sqrt area), motion, mv_fail as evidence.
   fewer than 2 comparable frame pairs counts as static.
   when a dynamic track breaks, chain by 3D center: same prompt, B starts 1-4 frames after A ends, distance between A's end center and B's start center <=0.5 x size x (1+0.25(gap-1)).
7. Third-party comparison: DynamicVerse's own instances (for each DV instance find our track with the max mean IoU, >=0.5 counts as consistent); SpatialVID's MegaSaM dynamic mask
   pixel overlap rate with our dynamic tracks. Only the agreement rate is reported; it is not used as GT.
usage: CUDA_VISIBLE_DEVICES=g python inst_weak.py TAG [ds,..] (persistent, claims D_DONE without I_DONE/I_LOCK)
"""
import os
import sys as _v2b_s, os as _v2b_o; _v2b_s.path.insert(0, _v2b_o.environ.get('V2B_RELEASE_LIB') or _v2b_o.path.join(_v2b_o.path.dirname(_v2b_o.path.realpath(__file__)), '../../../../lib')); import v2b_caplog as _V2BC  # release: cap-hit logging
import glob, json, os, sys, time, traceback
os.environ.setdefault('TQDM_DISABLE', '1')
import numpy as np
import cv2
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wcommon import *

MAXP = int(os.environ.get('MAXP', 6))
MAXT = int(os.environ.get('MAXT', 4))
MAXOBJ = int(os.environ.get('MAXOBJ', 12))
LBL = {int(k): v for k, v in jload(f'{P}/ckpt/m2f_coco_panoptic/config.json')['id2label'].items()}
NAME2ID = {v: k for k, v in LBL.items()}
THING = set(range(80))
STUFF_OBJ = {'building-other-merged': ('building', {'building-other-merged', 'house', 'roof', 'wall-brick', 'wall-stone', 'wall-other-merged'}),
             'house': ('house', {'house', 'building-other-merged', 'roof'}),
             'tree-merged': ('tree', {'tree-merged'}), 'fence-merged': ('fence', {'fence-merged'}), 'bridge': ('bridge', {'bridge'}),
             'tent': ('tent', {'tent'}), 'cabinet-merged': ('cabinet', {'cabinet-merged', 'shelf'}), 'table-merged': ('table', {'table-merged', 'dining table', 'counter'}),
             'counter': ('counter', {'counter', 'table-merged'}), 'shelf': ('shelf', {'shelf', 'cabinet-merged'}), 'door-stuff': ('door', {'door-stuff'}),
             'window-other': ('window', {'window-other', 'window-blind'}), 'rock-merged': ('rock', {'rock-merged', 'mountain-merged'}),
             'stairs': ('stairs', {'stairs'}), 'light': ('lamp', {'light'}), 'pillow': ('pillow', {'pillow'}), 'curtain': ('curtain', {'curtain'})}
PROMPT_NAME = {'tv': 'television', 'dining table': 'table', 'cell phone': 'cell phone', 'potted plant': 'potted plant', 'sports ball': 'ball'}
SKY_IDS = {NAME2ID['sky-other-merged']}
REGION_BASE = 60000


def load_sam():
    sys.path.insert(0, (os.environ["PV_EXT"] + '/ext_models/third_party/sam3'))
    from sam3.model.sam3_video_predictor import Sam3VideoPredictor
    pred = Sam3VideoPredictor(checkpoint_path=(os.environ["PV_CKPT"] + '/sam3/sam3.pt'))
    pred.model.max_num_objects = MAXOBJ   # at most MAXOBJ tracked per prompt (when exceeded, SAM3 keeps only the higher-scoring new detections), to control runtime
    return pred


def choose_prompts(pan, segs, N):
    """Object classes first: thing classes (>=2 frames, mean area on appearing frames >=0.05%) sorted by frame count x area, take the top MAXT;
    remaining slots (total <=MAXP) go to blocky stuff classes (>=3 frames, mean area >=0.5%)."""
    stat = {}
    for i in range(N):
        tot = pan[i].size
        ids, cnt = np.unique(pan[i], return_counts=True); area = dict(zip(ids.tolist(), cnt.tolist()))
        seen = set()
        for s in segs[i]:
            lb = s['label']; nm = LBL[lb]
            if lb not in THING and nm not in STUFF_OBJ:
                continue
            st = stat.setdefault(lb, [0, 0.0])
            st[1] += area.get(s['id'], 0) / tot
            if lb not in seen:
                st[0] += 1; seen.add(lb)
    th = sorted([(lb, n, a / n) for lb, (n, a) in stat.items() if lb in THING and n >= min(2, N) and a / n >= 0.0005], key=lambda x: -x[1] * x[2])
    if len(th) > MAXT: print('V2B_PROMPT_SLICE MAXT=%d dropped %d thing prompts' % (MAXT, len(th) - MAXT), file=sys.stderr, flush=True)
    th = th[:MAXT]
    sf = sorted([(lb, n, a / n) for lb, (n, a) in stat.items() if lb not in THING and n >= min(3, N) and a / n >= 0.005], key=lambda x: -x[1] * x[2])
    out = []
    if len(sf) > max(0, MAXP - len(th)): print('V2B_PROMPT_SLICE MAXP=%d dropped %d stuff prompts' % (MAXP, len(sf) - max(0, MAXP - len(th))), file=sys.stderr, flush=True)
    for lb, n, a in th + sf[:max(0, MAXP - len(th))]:
        nm = LBL[lb]
        if lb in THING:
            out.append(dict(label=lb, text=PROMPT_NAME.get(nm, nm), kind='thing', allowed={lb}, n_frames=n, area=round(a, 4)))
        else:
            t, al = STUFF_OBJ[nm]
            out.append(dict(label=lb, text=t, kind='stuff_obj', allowed={NAME2ID[x] for x in al if x in NAME2ID}, n_frames=n, area=round(a, 4)))
    return out


def run_sam(pred, frames_dir, prompts, N, hw):
    r = pred.handle_request(dict(type='start_session', resource_path=frames_dir))
    sid = r['session_id']; tracks = {}
    try:
        for pi, pm in enumerate(prompts):
            pred.handle_request(dict(type='reset_session', session_id=sid))
            r = pred.handle_request(dict(type='add_prompt', session_id=sid, frame_index=0, text=pm['text']))
            outs = {0: r['outputs']}
            for fr in pred.handle_stream_request(dict(type='propagate_in_video', session_id=sid, propagation_direction='forward')):
                outs[fr['frame_index']] = fr['outputs']
            for f, o in outs.items():
                _V2BC.hit(len(o['out_obj_ids']), MAXOBJ, __file__, pm['text'])
                for k, oid in enumerate(o['out_obj_ids'].tolist()):
                    m = o['out_binary_masks'][k]
                    m = cv2.resize(m.astype(np.uint8), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST) > 0
                    if m.sum() < 30:
                        continue
                    tracks.setdefault((pi, oid), {})[f] = (m, float(o['out_probs'][k]))
    finally:
        pred.handle_request(dict(type='close_session', session_id=sid))
    return tracks


def dedup(tracks):
    keys = sorted(tracks, key=lambda k: -np.mean([v[1] for v in tracks[k].values()]))
    keep = []
    for k in keys:
        dup = False
        for j in keep:
            if j[0] == k[0]:
                continue
            co = set(tracks[k]) & set(tracks[j])
            if len(co) < max(1, 0.3 * min(len(tracks[k]), len(tracks[j]))):
                continue
            iou = np.mean([(tracks[k][f][0] & tracks[j][f][0]).sum() / max((tracks[k][f][0] | tracks[j][f][0]).sum(), 1) for f in co])
            if iou > 0.5:
                dup = True; break
        if not dup:
            keep.append(k)
    return {k: tracks[k] for k in keep}


def fit_box(pts):
    if len(pts) < 30:
        return None
    xy = pts[:, :2] - np.median(pts[:, :2], 0)
    w, V = np.linalg.eigh(np.cov(xy.T))
    ax = V[:, 1]; yaw = np.arctan2(ax[1], ax[0])
    Rm = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    loc = pts @ Rm
    lo = np.percentile(loc, 2, axis=0); hi = np.percentile(loc, 98, axis=0)
    size = np.maximum(hi - lo, 1e-3); cl = (hi + lo) / 2
    return dict(center=(Rm @ cl).tolist(), size=size.tolist(), R=Rm.tolist())


def proj_bbox(b, K, w2c, W, H):
    Pc = box_corners(b['center'], b['size'], b['R']) @ w2c[:3, :3].T + w2c[:3, 3]
    if (Pc[:, 2] <= 1e-6).any():
        return None
    uv = (K @ Pc.T).T; uv = uv[:, :2] / uv[:, 2:]
    x0, y0 = np.clip(uv.min(0), 0, [W, H]); x1, y1 = np.clip(uv.max(0), 0, [W, H])
    return [x0, y0, x1, y1] if x1 > x0 and y1 > y0 else None


def bbox_iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-9)


def mask_bbox(m):
    ys, xs = np.nonzero(m)
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]


def do(pred, ds, wd):
    t0 = time.time()
    clip = os.path.basename(wd); od = f'{RD}/{ds}/{clip}'
    meta = jload(f'{od}/meta.json'); cams = jload(f'{od}/cameras.json')
    N = meta['n_frames']; H, W = meta['label_hw']; dsc = meta['depth_scale']; sl = meta['label_res_scale']
    pan = np.load(f'{wd}/pan.npz')['pan']; segs = jload(f'{wd}/pan_segments.json')
    D = np.stack([read_depth(f'{od}/depth/{i:05d}.png', dsc) for i in range(N)])
    C = np.stack([cv2.imread(f'{od}/depth_conf/{i:05d}.png', cv2.IMREAD_UNCHANGED) for i in range(N)])
    ps = np.load(f'{wd}/pseudo.npz'); agree, mv = ps['agree'], ps['mv']
    K = []
    for c in cams:
        k_ = np.array(c['K'], float); k_[:2] *= sl; K.append(k_)
    c2w = [np.array(c['c2w'], float) for c in cams]; w2c = [np.linalg.inv(x) for x in c2w]
    lab_of = []
    for i in range(N):
        mp = {s['id']: s['label'] for s in segs[i]}
        lut = np.full(int(pan[i].max()) + 1, 255, np.int32)
        for sid_, lb in mp.items():
            if sid_ < len(lut):
                lut[sid_] = lb
        lab_of.append(lut[pan[i]])
    prompts = choose_prompts(pan, segs, N)
    t1 = time.time()
    cache = f'{wd}/sam_tracks.npz'
    if os.path.exists(cache) and jload(f'{wd}/sam_tracks.json')['prompts'] == [p['text'] for p in prompts]:
        z = np.load(cache); meta_c = jload(f'{wd}/sam_tracks.json'); tracks = {}
        for j, (pi, oid, f, pb) in enumerate(meta_c['items']):
            tracks.setdefault((pi, oid), {})[f] = (np.unpackbits(z['m'][j])[:H * W].reshape(H, W).astype(bool), pb)
        t_sam = meta_c['sam_s']
    else:
        tracks = run_sam(pred, f'{od}/frames', prompts, N, (H, W)) if prompts else {}
        t_sam = time.time() - t1
        items = [(k[0], k[1], f, v[1]) for k in tracks for f, v in sorted(tracks[k].items())]
        ms = [np.packbits(tracks[(a, b)][f][0].reshape(-1)) for a, b, f, _ in items]
        np.savez_compressed(cache, m=np.array(ms) if ms else np.zeros((0, 1), np.uint8))
        jdump(dict(prompts=[p['text'] for p in prompts], items=items, sam_s=round(t_sam, 1)), f'{wd}/sam_tracks.json')
    tracks = dedup(tracks)
    # ---------- per-frame cross-check
    rows = {}
    for key, tr in tracks.items():
        pm = prompts[key[0]]
        for f, (m, pb) in sorted(tr.items()):
            if pm['kind'] == 'thing':
                best, bl = 0.0, -1
                for s in segs[f]:
                    if s['label'] not in THING:
                        continue
                    sm = pan[f] == s['id']
                    inter = (sm & m).sum()
                    if inter == 0:
                        continue
                    iou = inter / (sm | m).sum()
                    if iou > best:
                        best, bl = float(iou), s['label']
                cf = 3 if best >= 0.7 else 2 if best >= 0.5 else 1
                rows.setdefault(key, []).append(dict(f=f, conf=cf, x=round(best, 3), score=round(pb, 3), cls_agree=bool(bl in pm['allowed'])))
            else:
                sem = float(np.isin(lab_of[f][m], list(pm['allowed'])).mean())
                cf = 3 if (sem >= 0.85 and pb >= 0.6) else 2 if (sem >= 0.6 and pb >= 0.45) else 1
                rows.setdefault(key, []).append(dict(f=f, conf=cf, x=round(sem, 3), score=round(pb, 3), cls_agree=sem >= 0.5))
    for key, rr in rows.items():
        if len(rr) < 3:
            for r in rr:
                r['conf'] = min(r['conf'], 1)
    # ---------- ids, inst maps
    keys = sorted(tracks, key=lambda k: (min(tracks[k]), k))
    tid = {k: j + 1 for j, k in enumerate(keys)}
    inst = np.zeros((N, H, W), np.uint16)
    for f in range(N):
        items = [(k, tracks[k][f][0]) for k in keys if f in tracks[k]]
        for k, m in sorted(items, key=lambda x: -x[1].sum()):
            inst[f][m] = tid[k]
    # ---------- 3D: points, motion, boxes
    er = np.ones((3, 3), np.uint8)
    objs = []
    for k in keys:
        pm = prompts[k[0]]; oid = tid[k]
        per = {}
        mvf_n, mvf_d = 0, 0
        for f in sorted(tracks[k]):
            mk = inst[f] == oid
            if mk.sum() < 20:
                continue
            me = cv2.erode(mk.astype(np.uint8), er) > 0
            ok = me & (C[f] >= 2) & (D[f] > 0)
            ag = mk & (agree[f] >= 2); mvf_d += int(ag.sum()); mvf_n += int((ag & (mv[f] < 2)).sum())
            if ok.sum() < 15:
                continue
            v, u = np.nonzero(ok); z = D[f][v, u]
            md = np.median(z); kk = np.abs(z - md) <= 0.25 * md; v, u, z = v[kk], u[kk], z[kk]
            if len(z) > 600:
                s_ = np.random.default_rng(f).choice(len(z), 600, replace=False); v, u, z = v[s_], u[s_], z[s_]
            Pc = np.stack([(u + .5 - K[f][0, 2]) / K[f][0, 0] * z, (v + .5 - K[f][1, 2]) / K[f][1, 1] * z, z], 1)
            per[f] = Pc @ c2w[f][:3, :3].T + c2w[f][:3, 3]
        rr = rows.get(k, [])
        ob = dict(id=oid, cls=LBL[pm['label']] if pm['kind'] == 'thing' else pm['text'], cls_src='seg', sam_prompt=pm['text'], kind=pm['kind'],
                  cls_conf=round(float(np.mean([r['cls_agree'] for r in rr])), 3) if rr else 0.0,
                  n_frames=len(tracks[k]), frames=[min(tracks[k]), max(tracks[k])],
                  inst_conf=[[r['f'], r['conf'], r['x']] for r in rr], inst_conf_mean=round(float(np.mean([r['conf'] for r in rr])), 3) if rr else 0,
                  sam_score_mean=round(float(np.mean([v[1] for v in tracks[k].values()])), 3), track=[], box_src='none')
        mv_fail = mvf_n / mvf_d if mvf_d > 200 else None
        # residual displacement after ego-motion compensation: frame f mask pixels projected to g via label depth + dataset pose (g-f taken as the largest within 4-12 frames),
        # distance between the projected center and the actual mask center in frame g / sqrt(mask area in frame g). For static objects only depth/pose error remains, should be near 0.
        win = []; win_in = []
        Fk = sorted(tracks[k])
        for f in Fk:
            gs = [g for g in Fk if 4 <= g - f <= 12]
            if not gs:
                continue
            g = max(gs)
            mk = (inst[f] == oid) & (D[f] > 0); mg = inst[g] == oid
            if mk.sum() < 30 or mg.sum() < 30:
                continue
            v, u = np.nonzero(mk); z = D[f][v, u]
            Pc = np.stack([(u + .5 - K[f][0, 2]) / K[f][0, 0] * z, (v + .5 - K[f][1, 2]) / K[f][1, 1] * z, z], 1)
            Q = (Pc @ c2w[f][:3, :3].T + c2w[f][:3, 3]) @ w2c[g][:3, :3].T + w2c[g][:3, 3]
            ok = Q[:, 2] > 1e-6
            if ok.sum() < 30:
                continue
            x = K[g][0, 0] * Q[ok, 0] / Q[ok, 2] + K[g][0, 2] - .5; y = K[g][1, 1] * Q[ok, 1] / Q[ok, 2] + K[g][1, 2] - .5
            yy, xx = np.nonzero(mg)
            win.append(float(np.hypot(np.median(x) - np.median(xx), np.median(y) - np.median(yy)) / np.sqrt(mg.sum())))
            xi, yi = np.round(x).astype(int), np.round(y).astype(int); ib = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            if ib.sum() >= 30:
                tg = cv2.dilate(mg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                win_in.append(float(tg[yi[ib], xi[ib]].mean()))
        resid = float(np.median(win)) if len(win) >= 2 else None
        warp_in = float(np.median(win_in)) if len(win_in) >= 2 else None
        cen = {f: np.median(p, 0) for f, p in per.items() if len(p) >= 30}
        ext = [np.linalg.norm(np.percentile(p, 98, 0) - np.percentile(p, 2, 0)) for f, p in per.items() if len(p) >= 30]
        motion = None
        if len(cen) >= 3 and ext:
            cc = np.array([cen[f] for f in sorted(cen)])
            cs = np.array([np.median(cc[max(0, j - 1):j + 2], 0) for j in range(len(cc))])
            motion = float(np.linalg.norm(cs - np.median(cs, 0), axis=1).max() * 2 / max(np.median(ext), 1e-9))
        dyn = None   # threshold is set from this segment's baseline after all tracks are computed
        ob['_per'] = per
        ob.update(static=True, dyn_evidence=dict(ego_resid=None if resid is None else round(resid, 3), warp_in=None if warp_in is None else round(warp_in, 3), motion=None if motion is None else round(motion, 3),
                                                    mv_fail=None if mv_fail is None else round(mv_fail, 3)))
        if len(per) >= 3:
            bx = fit_box(np.concatenate(list(per.values())))
            if bx:
                q = []
                for f in sorted(per)[::max(1, len(per) // 20)]:
                    pb = proj_bbox(bx, K[f], w2c[f], W, H)
                    q.append(bbox_iou(pb, mask_bbox(inst[f] == oid)) if pb else 0.0)
                ob.update(box_src='fit', fit_q=round(float(np.median(q)), 3), track=[dict(f=-1, **bx)], n_fit_pts=int(sum(len(p) for p in per.values())))
        elif False:
            tr = []
            fs = sorted(f for f in per if len(per[f]) >= 30)
            for f in fs:
                bx = fit_box(per[f])
                if bx:
                    tr.append(dict(f=int(f), **bx))
            if tr:
                C3 = np.array([t['center'] for t in tr])
                for j, t in enumerate(tr):
                    t['center'] = np.median(C3[max(0, j - 1):j + 2], 0).tolist()
                q = []
                for t in tr:
                    pb = proj_bbox(t, K[t['f']], w2c[t['f']], W, H)
                    q.append(bbox_iou(pb, mask_bbox(inst[t['f']] == oid)) if pb else 0.0)
                ob.update(box_src='fit_per_frame', fit_q=round(float(np.median(q)), 3), track=tr)
        objs.append(ob)
    # ---------- dynamic threshold: max(0.25, 3 x median residual displacement over all tracks of this segment) (most objects are static, median ~ depth/pose error baseline)
    rs_ = [o['dyn_evidence']['ego_resid'] for o in objs if o['dyn_evidence']['ego_resid'] is not None]
    thr_dyn = max(0.25, 3 * float(np.median(rs_))) if len(rs_) >= 5 else 0.3   # with too few tracks the median does not represent the static baseline, use a fixed 0.3
    for o in objs:
        r_ = o['dyn_evidence']['ego_resid']; o['dyn_evidence']['thr'] = round(thr_dyn, 3)
        wi_ = o['dyn_evidence'].get('warp_in')
        if wi_ is not None and wi_ < 0.5:   # the pilot compared three rules; this one gives 11% false positives on DL3DV (static) and 53% recall on DV dynamic objects, see STATUS
            o['static'] = False
            if o['box_src'] == 'fit':
                o['_refit_dyn'] = True
    for o in objs:
        if o.pop('_refit_dyn', False):
            tr = []
            for f in sorted(o.get('_per', {})):
                bx = fit_box(o['_per'][f]) if len(o['_per'][f]) >= 30 else None
                if bx:
                    tr.append(dict(f=int(f), **bx))
            if tr:
                C3 = np.array([t['center'] for t in tr])
                for j, t in enumerate(tr):
                    t['center'] = np.median(C3[max(0, j - 1):j + 2], 0).tolist()
                q = []
                for t in tr:
                    pb = proj_bbox(t, K[t['f']], w2c[t['f']], W, H)
                    q.append(bbox_iou(pb, mask_bbox(inst[t['f']] == o['id'])) if pb else 0.0)
                o.update(box_src='fit_per_frame', fit_q=round(float(np.median(q)), 3), track=tr)
            else:
                o.update(box_src='none', track=[]); o.pop('fit_q', None)
    for o in objs:
        o.pop('_per', None)
    # ---------- dynamic chaining (3D centre)
    n_merge = 0
    dyn_objs = sorted([o for o in objs if not o['static'] and o['track']], key=lambda o: o['track'][0]['f'])
    used = set(); remap = {}
    for a in dyn_objs:
        if a['id'] in remap:
            continue
        la = a['track'][-1]; best = None
        for b in dyn_objs:
            if b is a or b['id'] in used or b['id'] in remap or b['sam_prompt'] != a['sam_prompt']:
                continue
            g = b['track'][0]['f'] - la['f']
            if not 1 <= g <= 4:
                continue
            d = np.linalg.norm(np.array(b['track'][0]['center']) - np.array(la['center']))
            thr = 0.5 * np.linalg.norm(la['size']) * (1 + 0.25 * (g - 1))
            if d <= thr and (best is None or d < best[0]):
                best = (d, b)
        if best:
            b = best[1]; used.add(b['id']); remap[b['id']] = a['id']; n_merge += 1
            a['track'] += b['track']; a['n_frames'] += b['n_frames']; a['frames'] = [a['frames'][0], max(a['frames'][1], b['frames'][1])]
            a['inst_conf'] += b['inst_conf']; a.setdefault('merged_from', []).append(b['id'])
    objs = [o for o in objs if o['id'] not in remap]
    if remap:
        lut = np.arange(65536, dtype=np.uint16)
        for s_, d_ in remap.items():
            lut[s_] = d_
        inst = lut[inst]
    for o in objs:
        if o['inst_conf']:
            o['inst_conf_mean'] = round(float(np.mean([r[1] for r in o['inst_conf']])), 3)
    # ---------- regions
    reg_ids = set()
    for f in range(N):
        free = inst[f] == 0
        for s in segs[f]:
            if s['label'] in THING or s['label'] in SKY_IDS or LBL[s['label']] in STUFF_OBJ:
                continue
            m = (pan[f] == s['id']) & free
            if m.sum() >= 64:
                inst[f][m] = REGION_BASE + s['label']; reg_ids.add(s['label'])
    for lb in sorted(reg_ids):
        objs.append(dict(id=REGION_BASE + lb, cls=LBL[lb], cls_src='seg', cls_conf=1.0, kind='region', static=True, box_src='none',
                         inst_conf_mean=2.0, track=[]))
    os.makedirs(f'{od}/inst', exist_ok=True)
    for f in range(N):
        cv2.imwrite(f'{od}/inst/{f:05d}.png', inst[f])
    jdump(objs, f'{od}/objects.json')
    # ---------- pixel-level conf stats & M2F recall
    pix = {1: 0, 2: 0, 3: 0}
    cf_of = {(tid[k], r['f']): r['conf'] for k, rr in rows.items() for r in rr}
    for k2, d2 in remap.items():
        for (o_, f_), c_ in list(cf_of.items()):
            if o_ == k2:
                cf_of[(d2, f_)] = c_
    for f in range(N):
        ids, cnt = np.unique(inst[f], return_counts=True)
        for i_, c_ in zip(ids.tolist(), cnt.tolist()):
            if 0 < i_ < REGION_BASE:
                pix[cf_of.get((i_, f), 1)] = pix.get(cf_of.get((i_, f), 1), 0) + c_
    thing_px = sum(int(np.isin(pan[f], [s['id'] for s in segs[f] if s['label'] in THING]).sum()) for f in range(N))
    thing_cov = sum(int((np.isin(pan[f], [s['id'] for s in segs[f] if s['label'] in THING]) & (inst[f] > 0) & (inst[f] < REGION_BASE)).sum()) for f in range(N))
    st = dict(prompts=[{k: (sorted(v) if isinstance(v, set) else v) for k, v in p.items()} for p in prompts], n_tracks_raw=len(keys), n_dyn_merged=n_merge,
              inst_px_conf={str(k): v for k, v in pix.items()}, m2f_thing_px_covered_by_sam=thing_cov / max(thing_px, 1),
              n_obj=len([o for o in objs if o['kind'] != 'region']), n_dyn=len([o for o in objs if o['kind'] != 'region' and not o['static']]),
              n_box=len([o for o in objs if o['box_src'] != 'none']), fit_q_med=float(np.median([o['fit_q'] for o in objs if 'fit_q' in o])) if any('fit_q' in o for o in objs) else None,
              sam_s=round(t_sam, 1), total_s=round(time.time() - t0, 1))
    # ---------- third-party
    nat = np.load(f'{wd}/native.npz')
    if 'inst' in nat.files:
        DI = nat['inst']; cmp_ = []
        cats = (meta.get('dv_category') or {}).get('dynamic', [])
        for did in sorted({int(x) for x in np.unique(DI) if x > 0}):
            fr = [f for f in range(N) if (DI[f] == did).sum() >= 20]
            if not fr:
                continue
            cand = {}
            for f in fr:
                dm = DI[f] == did
                ids, cnt = np.unique(inst[f][dm], return_counts=True)
                for i_ in ids.tolist():
                    if 0 < i_ < REGION_BASE:
                        cand[i_] = 1
            best, bi = 0.0, None
            for i_ in cand:
                ious = [((DI[f] == did) & (inst[f] == i_)).sum() / max(((DI[f] == did) | (inst[f] == i_)).sum(), 1) for f in fr]
                if np.mean(ious) > best:
                    best, bi = float(np.mean(ious)), i_
            ob = next((o for o in objs if o['id'] == bi), None)
            name = cats[did - 1] if 0 < did <= len(cats) else None
            cmp_.append(dict(dv_id=did, dv_name=name, n_frames=len(fr), our_id=bi, our_cls=ob['cls'] if ob else None, mean_iou=round(best, 3),
                             match=best >= 0.5, our_dynamic=(not ob['static']) if ob else None))
        st['dv_compare'] = dict(n=len(cmp_), match_rate=float(np.mean([c['match'] for c in cmp_])) if cmp_ else None,
                                mean_iou=float(np.mean([c['mean_iou'] for c in cmp_])) if cmp_ else None,
                                matched_flagged_dynamic=float(np.mean([c['our_dynamic'] for c in cmp_ if c['match']])) if any(c['match'] for c in cmp_) else None,
                                items=cmp_)
    if 'dyn' in nat.files:
        DM = nat['dyn']; dyn_ids = [o['id'] for o in objs if o['kind'] != 'region' and not o['static']]
        ours = np.isin(inst, dyn_ids)
        st['svid_dyn_compare'] = dict(svid_dyn_px_frac=float(DM.mean()), ours_dyn_px_frac=float(ours.mean()),
                                      svid_covered_by_ours=float((DM & ours).sum() / max(DM.sum(), 1)),
                                      ours_covered_by_svid=float((DM & ours).sum() / max(ours.sum(), 1)),
                                      iou=float((DM & ours).sum() / max((DM | ours).sum(), 1)))
    jdump(dict(stats=st, rows={str(tid[k]): rows.get(k, []) for k in keys}, cols='f,conf,x(iou or sem),score,cls_agree', res='label (long side 512)'), f'{od}/inst_stats.json')
    meta.setdefault('timing', {})['I_s'] = st['total_s']; meta['timing']['I_sam_s'] = st['sam_s']
    jdump(meta, f'{od}/meta.json')
    return st


def main():
    tag = sys.argv[1]; dss = sys.argv[2].split(',') if len(sys.argv) > 2 else ['dynamicverse', 'dl3dv', 'spatialvid']
    pred = load_sam(); idle = 0
    while True:
        got = None
        for ds in dss:
            for p in sorted(glob.glob(f'{WK}/{ds}/*/D_DONE')):
                wd = os.path.dirname(p)
                if os.path.exists(f'{wd}/I_DONE') or os.path.exists(f'{wd}/I_LOCK') or os.path.exists(f'{wd}/I_FAILED2'):
                    continue
                if not os.path.exists(f'{RD}/{ds}/{os.path.basename(wd)}/cameras.json'):
                    continue
                try:
                    fd = os.open(f'{wd}/I_LOCK', os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f'{tag} {os.getpid()}'.encode()); os.close(fd)
                except FileExistsError:
                    continue
                got = (ds, wd); break
            if got:
                break
        if got is None:
            idle += 1
            if idle > int(os.environ.get('IDLE_MAX', 40)):
                print(tag, 'exit', flush=True); return
            time.sleep(30); continue
        idle = 0
        try:
            st = do(pred, *got)
            print(tag, got[1].split('/_work/')[1], {k: st[k] for k in ('n_obj', 'n_dyn', 'n_box', 'fit_q_med', 'sam_s', 'total_s')},
                  st.get('dv_compare', {}).get('match_rate'), flush=True)
            open(f'{got[1]}/I_DONE', 'w').write('1')
        except Exception:
            print(tag, got[1], 'FAILED', traceback.format_exc()[-2000:], flush=True)
            fn_ = f'{got[1]}/I_FAILED2' if os.path.exists(f'{got[1]}/I_FAILED') else f'{got[1]}/I_FAILED'
            open(fn_, 'w').write(traceback.format_exc())
            os.remove(f'{got[1]}/I_LOCK')
            time.sleep(30)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()

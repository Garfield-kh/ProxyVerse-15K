

import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[k] = '1'
import sys, json, time, collections, traceback, csv
from pathlib import Path
import numpy as np, cv2

cv2.setNumThreads(1)
P = Path((__import__("os").environ["V2B_PROJ"]))
LB = P / 'labels'; CODE = P / 'code/labelpack'
from cliproot import clip_dir
OUT = Path(os.environ.get('SEQRUN_OUT', str(LB / '_seqrun_v19')))
sys.path.insert(0, str(CODE / 'full_roll'))
from common import K_hw, backproject, arrstats, resize, rd, frame, rgbpath
from evaluate import judge, err, projected_bbox
from optimize import getbox

VERSION = 'qc_seq rev20a'
HW = (192, 256)
NONMETRIC = {'dl3dv', 'spatialvid'}
INDOOR = {'ca1m', 'scannetpp'}
OFFS = [-3, -2, -1, 0, 1, 2, 3]

def load(p): return json.loads(Path(p).read_text())

def dump(o, p):
    p = Path(p); tmp = p.with_name(p.name + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(o, ensure_ascii=False, default=lambda v: v.tolist() if hasattr(v, 'tolist') else float(v)))
    os.replace(tmp, p)

def layers_of(d):
    tm = d / 'tc_v17_meta.json'
    il = load(tm).get('inst_layer', 'inst') if tm.exists() else 'inst'
    of = 'objects_tc_v17.json' if (d / 'objects_tc_v17.json').exists() else 'objects.json'
    if (d / 'objects_fix_v20.json').exists(): of = 'objects_fix_v20.json'
    return il, of

def depth_layer(meta):

    sr = meta.get('seqrun') or {}
    if sr.get('depth_layer'): return sr['depth_layer'], float(sr['depth_layer_scale'])
    return 'depth', meta['depth_scale']

def is_metric(ds, meta): return ds not in NONMETRIC and meta.get('metric', True) is not False

def edge_frame(d, i, nbr, meta):

    dl, dsc = depth_layer(meta)
    D = resize(rd(frame(d, dl, i)), HW).astype(np.float32) * dsc
    log = np.log(np.maximum(D, .01)); g = cv2.magnitude(cv2.Sobel(log, cv2.CV_32F, 1, 0), cv2.Sobel(log, cv2.CV_32F, 0, 1))
    edge = (g > .4) & (D > .2); edge &= cv2.erode((D > .2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if edge.sum() < 20: return None
    out = {}
    for off, j in nbr.items():
        im = cv2.imread(str(rgbpath(d, j))); im = cv2.resize(im, (HW[1], HW[0])); grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        e = cv2.Canny(grey, 60, 140); dist = cv2.distanceTransform((e == 0).astype(np.uint8), cv2.DIST_L2, 3)
        out[str(off)] = float((dist[edge] <= 2).mean())
    return out

def boxmeas(ins, D, K, T, boxes, ins0, D0, K0, metric):

    ms = []
    for lid in np.unique(ins):
        if not lid or int(lid) not in boxes: continue
        b = boxes[int(lid)]; m = ins == lid
        if m.sum() < 20: continue
        bb = projected_bbox(b, K, T, ins.shape)
        if bb is None: continue
        y, x = np.nonzero(m); mb = np.array([x.min(), y.min(), x.max() + 1, y.max() + 1])
        inter = np.maximum(np.minimum(bb[2:], mb[2:]) - np.maximum(bb[:2], mb[:2]), 0).prod()
        a1 = np.maximum(bb[2:] - bb[:2], 0).prod(); a2 = np.maximum(mb[2:] - mb[:2], 0).prod()
        iou = float(inter / max(a1 + a2 - inter, 1))
        C = np.array(b['center']); R = np.array(b['R']); H = np.array(b['size']) / 2
        xx, _, _ = backproject(D, K, T, mask=m, step=3)
        old = float((np.abs((xx - C) @ R) <= H + .05).all(1).mean()) if len(xx) else None
        xn, vn, un = backproject(D0, K0, T, mask=ins0 == lid, step=1)
        if len(xn) >= 20:
            if metric: marg = .3
            else: marg = .03 * float(np.median(D0[vn, un]))
            e = (np.abs((xn - C) @ R) - H).max(1); new = float((e <= marg).mean())
        else:
            new, marg = None, None
        ms.append(dict(id=int(lid), iou=iou, old=old, n_old=int(len(xx)), new=new, n_new=int(len(xn)), margin=marg))
    return ms

class Src:

    def __init__(self, d):
        self.d = Path(d); self.il, self.of = layers_of(self.d)
        self.ob = {int(o['id']): o for o in load(self.d / self.of)}
        self.cams = load(self.d / 'cameras.json')

    def frame_boxes(self, f):
        I = rd(self.d / self.il / f'{f:05d}.png')
        if I.ndim == 3: I = I[..., 0]
        bx = {}
        for k in np.unique(I):
            k = int(k)
            if k and k in self.ob:
                b = getbox(self.ob[k], f)
                if b: bx[k] = b
        return I, bx

def run_versions(srcs_frames, D, D0, meta, metric):
    out = {}
    for name, (src, f) in srcs_frames.items():
        I, bx = src.frame_boxes(f)
        cam = src.cams[f]; T = np.array(cam['c2w'])
        K = K_hw(cam['K'], (meta['H'], meta['W']), HW); K0 = K_hw(cam['K'], (meta['H'], meta['W']), D0.shape)
        out[name] = boxmeas(resize(I, HW), D, K, T, bx, resize(I, D0.shape), D0, K0, metric)
    return out

def qc(ds, seq):
    sd = OUT / ds / seq; t0 = time.time()
    meta = load(sd / 'meta.json'); fmap = load(sd / 'frame_map.json'); cams = load(sd / 'cameras.json')
    n = len(fmap); metric = is_metric(ds, meta)
    joint = Src(sd)

    excl = {i for i, c in enumerate(cams) if c.get('model_exclude')}
    allowed = [i for i in range(n) if i not in excl]
    sel = set(allowed[k] for k in np.linspace(0, len(allowed) - 1, min(32, len(allowed))).round().astype(int).tolist()) if allowed else set()
    groups = collections.defaultdict(list)
    for r in fmap: groups[r['clip']].append(r['f'])
    for c, fs in groups.items():
        fs2 = [f for f in fs if f not in excl]
        if fs2: sel.update([fs2[0], fs2[-1]])
    if excl:
        ex = sorted(excl); sel.update(ex[k] for k in np.linspace(0, len(ex) - 1, min(8, len(ex))).round().astype(int).tolist())
    sel = sorted(sel)
    bycam = collections.defaultdict(list)
    for i, c in enumerate(cams): bycam[c.get('camera_id', 'cam')].append(i)
    pos = {f: (cm, j) for cm, fs in bycam.items() for j, f in enumerate(fs)}
    clips = {}
    rows = []
    for i in sel:
        r = fmap[i]; reused = r['origin'] == 'reused_clip'
        dl, dsc = depth_layer(meta)
        D0 = rd(frame(sd, dl, i)).astype(np.float32) * dsc
        D = resize(D0, HW)
        cm, j = pos[i]; fs = bycam[cm]
        nbr = {o: fs[j + o] for o in OFFS if 0 <= j + o < len(fs)}
        e1 = edge_frame(sd, i, nbr, meta)
        truth, source = judge(sd, ds, i, meta, cams[i], HW)
        e3 = None
        if truth is not None:
            m = (truth > .2) & (truth < (4 if ds in INDOOR else 100)); e3 = dict(judge=source, **err(D, truth, m))
        vs = {'joint': (joint, i)}
        if reused:
            c = r['clip']
            if c not in clips: clips[c] = Src(clip_dir(ds) / c)
            vs['baseline'] = (clips[c], int(r['local']))
        bm = run_versions(vs, D, D0, meta, metric)
        rows.append(dict(f=i, reused=reused, clip=r['clip'], local=r['local'], edge=e1, depth=e3, box=bm, model_exclude=cams[i].get('model_exclude')))

    def agg(sub, ver):
        sub = [x for x in sub if ver in x['box']]
        prof = collections.defaultdict(list)
        for x in sub:
            for k, v in (x['edge'] or {}).items(): prof[k].append(v)
        prof = {k: float(np.mean(v)) for k, v in prof.items()}
        c1 = dict(offset_profile=prof, score_at_0=prof.get('0'), best_offset=int(max(prof, key=prof.get)) if prof else None,
                  n_frames_edge=sum(1 for x in sub if x['edge']),
                  pass_=bool(prof and prof.get('0', 0) >= .3 and prof['0'] >= max(prof.values()) - .03))
        ms = [m for x in sub for m in x['box'][ver]]
        c2 = arrstats([m['iou'] for m in ms])
        c4o = arrstats([m['old'] for m in ms if m['old'] is not None])
        c4n = arrstats([m['new'] for m in ms if m['new'] is not None]); c4n['n_unknown_meas'] = sum(1 for m in ms if m['new'] is None)
        dep = [x['depth'] for x in sub if x['depth'] and x['depth']['n']]
        nd = sum(z['n'] for z in dep); ab = sum(z['absrel'] * z['n'] for z in dep) / nd if nd else None
        c3 = dict(absrel=ab, n_pixels=nd, n_frames=len(dep), judges=dict(collections.Counter(z['judge'] for z in dep)))
        g4 = None if not c4n['n'] else bool(c4n['p50'] >= .6)
        g4o = None if not c4o['n'] else bool(c4o['p50'] >= .6)
        gates = dict(check1=c1['pass_'], check2=bool(c2['n'] and c2['p50'] >= .3), check3=bool(ab is not None and ab < .10), check4=g4)
        if ds in NONMETRIC and ab is None:
            fq = LB / '_full_v19' / ds / f'{seq}_full' / 'qc.json'
            g3 = None; c3['rule'] = 'weak：沿用 _full_v19 qc.json 第三项（深度 vs 三角化稀疏点，中位相对误差<10%；非独立 GT）；_full_v19 无该项则 N/A'
            if fq.exists():
                fqq = load(fq); g3 = (fqq.get('gates') or {}).get('check3')
                c3.update(source=str(fq), full_detail=fqq.get('check3_sparse_depth_consistency') or (fqq.get('checks') or {}).get('check3_depth_vs_sparse'),
                          full_holdout=fqq.get('holdout_summary'))
            hf = sd / 'holdout_fix_v20.json'
            if hf.exists():
                hh = load(hf); c3['full_holdout_v19_buggy'] = c3.get('full_holdout')
                c3['full_holdout'] = {k: v for k, v in hh.items() if k != 'per_frame'}; c3['holdout_src'] = str(hf)
            gates['check3'] = None if g3 is None else bool(g3)
        na = []
        if ds == 'spatialvid' and g4 is None and not c2['n']:
            gates['check2'] = None; na = ['check2', 'check4']
        acc = all(v is True or k in na for k, v in gates.items())
        return dict(gates_na=na, n_frames=len(sub), check1=c1, check2=c2, check3=c3, check4_new=c4n, check4_old=c4o, gates=gates,
                    check4_status=('N/A' if na else 'unknown') if g4 is None else ('pass' if g4 else 'fail'), check4_old_pass=g4o, accepted=acc)

    rows_mx = [x for x in rows if x.get('model_exclude')]
    rows_main = [x for x in rows if not x.get('model_exclude')]
    rr = [x for x in rows_main if x['reused']]
    res = dict(joint_all=agg(rows_main, 'joint'), joint_reused=agg(rr, 'joint'), baseline_reused=agg(rr, 'baseline'))
    if excl:
        res['joint_model_exclude'] = agg(rows_mx, 'joint')
        res['model_exclude'] = dict(n_frames=len(excl), n_sampled=len(rows_mx), kinds=dict(collections.Counter(cams[i]['model_exclude'] for i in excl)),
                                    note='model_exclude 帧不进 joint_all/accepted，单列 joint_model_exclude 供参考')

    cq = {}
    for c in groups:
        p = clip_dir(ds) / c / 'qc.json'
        if p.exists():
            q = load(p); cq[c] = dict(reject=q.get('reject'), reasons=q.get('reject_reasons'))
    clip_qc = dict(n_clips=len(cq), n_pass=sum(1 for v in cq.values() if v['reject'] is False or v['reject'] == []), per_clip=cq)
    clip_qc['all_pass'] = clip_qc['n_pass'] == clip_qc['n_clips'] and clip_qc['n_clips'] > 0
    o = dict(version=VERSION, dataset=ds, sequence=seq, n_frames=n, metric=metric,
             check4_rule=dict(new='原分辨率深度、实例全部有效像素、≥20 点、容差 ' + ('+0.3 m' if metric else '3%×该实例点深度中位') + '、实例×帧入框比例中位 ≥0.60；无可评=unknown',
                              old='256×192、step3、+5cm（evaluate.boxmetrics）'),
             final_layers=dict(inst=joint.il, objects=joint.of), sampled_frames=sel, n_sampled=len(rows_main), n_sampled_reused=len(rr),
             **res, accepted=res['joint_all']['accepted'], clip_original_qc=clip_qc,
             notes='①③深度/RGB 两版同一文件；baseline 只在复用帧（补帧无 clip 版）；getbox 带帧号，取不到即无框',
             per_frame=rows, seconds=round(time.time() - t0, 1))
    dump(o, sd / 'qc_seqrun.json'); (sd / 'QC_DONE').write_text(json.dumps(dict(accepted=o['accepted'], time=time.time())))
    return dict(accepted=o['accepted'], gates=res['joint_all']['gates'], base=res['baseline_reused']['gates'], sec=o['seconds'])

def _g(v, k=None, part=None): return ('N/A' if part and k in (part.get('gates_na') or []) else 'unknown') if v is None else int(bool(v))

def summarize(ds):
    from scipy.stats import binomtest
    qd = OUT / 'QC'; qd.mkdir(parents=True, exist_ok=True)
    recs = []
    for sd in sorted((OUT / ds).iterdir()):
        p = sd / 'qc_seqrun.json'
        if not p.exists(): continue
        q = load(p); recs.append(q)
    hdr = ['sequence', 'n_frames', 'n_sampled', 'n_sampled_reused', 'accepted', 'check1', 'check2', 'check3', 'check4', 'check4_new_p50', 'check4_new_n',
           'check4_unknown_meas', 'check4_old_p50', 'check4_old_pass', 'check2_p50', 'check1_score0', 'check3_absrel',
           'reused_accepted', 'reused_check2_p50', 'reused_check4_new_p50',
           'base_accepted', 'base_check1', 'base_check2', 'base_check3', 'base_check4', 'base_check2_p50', 'base_check4_new_p50', 'base_check4_old_p50',
           'clip_orig_qc_pass', 'clip_orig_qc_n']
    C5 = ds == 'spatialvid'
    if C5: hdr = hdr + ['check5_sparse', 'check5_sparse_inbox_p50', 'check5_sparse_n']
    c5cnt = collections.Counter()
    lines = []; failed = []
    for q in recs:
        a, r, b = q['joint_all'], q['joint_reused'], q['baseline_reused']
        lines.append([q['sequence'], q['n_frames'], q['n_sampled'], q['n_sampled_reused'], int(a['accepted'])] + [_g(a['gates'][k], k, a) for k in ('check1', 'check2', 'check3', 'check4')] +
                     [a['check4_new']['p50'], a['check4_new']['n'], a['check4_new']['n_unknown_meas'], a['check4_old']['p50'], _g(a['check4_old_pass']),
                      a['check2']['p50'], a['check1']['score_at_0'], a['check3']['absrel'],
                      int(r['accepted']), r['check2']['p50'], r['check4_new']['p50'],
                      int(b['accepted'])] + [_g(b['gates'][k], k, b) for k in ('check1', 'check2', 'check3', 'check4')] +
                     [b['check2']['p50'], b['check4_new']['p50'], b['check4_old']['p50'],
                      f"{q['clip_original_qc']['n_pass']}/{q['clip_original_qc']['n_clips']}", q['clip_original_qc']['n_clips']])
        if C5:
            _p5 = OUT / ds / q['sequence'] / 'qc_sparse.json'
            _q5 = load(_p5) if _p5.exists() else {}
            _st = _q5.get('check5_sparse', 'missing'); c5cnt[_st] += 1
            lines[-1] += [_st, (_q5.get('static_fit') or {}).get('p50'), (_q5.get('static_fit') or {}).get('n')]
        if not a['accepted']:
            why = []
            for k, v in a['gates'].items():
                if v is None: why.append(f'{k}=' + ('N/A' if k in (a.get('gates_na') or []) else 'unknown'))
                elif not v: why.append(k)
            det = dict(check1=a['check1']['score_at_0'], check2=a['check2']['p50'], check3=a['check3']['absrel'], check4=a['check4_new']['p50'])
            failed.append([q['sequence'], ';'.join(why), json.dumps({k: (None if v is None else round(v, 4)) for k, v in det.items()}),
                           int(b['accepted']), f"{q['clip_original_qc']['n_pass']}/{q['clip_original_qc']['n_clips']}"])
    with open(qd / f'{ds}_summary.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(lines)
    with open(qd / f'{ds}_failed.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['sequence', 'failed_gates', 'values', 'baseline_reused_accepted', 'clip_orig_qc_pass']); w.writerows(failed)

    def cnt(key, part):
        c = collections.Counter()
        for q in recs:
            g = q[part]['gates']
            for k, v in g.items(): c[k + (('_na' if k in (q[part].get('gates_na') or []) else '_unknown') if v is None else ('_pass' if v else '_fail'))] += 1
            c['accepted'] += int(q[part]['accepted'])
        return dict(c)

    def sign(metric_path):
        better = worse = tie = 0
        for q in recs:
            x = q['joint_reused']; y = q['baseline_reused']
            a = x[metric_path[0]][metric_path[1]]; b = y[metric_path[0]][metric_path[1]]
            if a is None or b is None: continue
            if abs(a - b) < 1e-9: tie += 1
            elif a > b: better += 1
            else: worse += 1
        p = binomtest(better, better + worse).pvalue if better + worse else None
        return dict(seqrun_better=better, clip_better=worse, tie=tie, sign_test_p=p)
    S = load(qd / 'SUMMARY.json') if (qd / 'SUMMARY.json').exists() else {}
    nfail = collections.Counter()
    for q in recs:
        for k, v in q['joint_all']['gates'].items():
            if v is not True: nfail[k + (('_na' if k in (q['joint_all'].get('gates_na') or []) else '_unknown') if v is None else '')] += 1
    S[ds] = dict(n_seq=len(recs), n_accepted=sum(int(q['accepted']) for q in recs), n_not_passed_by_gate=dict(nfail),
                 joint_all=cnt('all', 'joint_all'), joint_reused=cnt('reused', 'joint_reused'), baseline_reused=cnt('base', 'baseline_reused'),
                 check4_old_pass=sum(1 for q in recs if q['joint_all']['check4_old_pass']),
                 baseline_check4_old_pass=sum(1 for q in recs if q['baseline_reused']['check4_old_pass']),
                 clip_original_qc=dict(seq_all_clips_pass=sum(1 for q in recs if q['clip_original_qc']['all_pass']),
                                       clips_pass=sum(q['clip_original_qc']['n_pass'] for q in recs), clips=sum(q['clip_original_qc']['n_clips'] for q in recs)),
                 paired_reused=dict(check2_p50=sign(('check2', 'p50')), check4_new_p50=sign(('check4_new', 'p50')), check4_old_p50=sign(('check4_old', 'p50'))),
                 medians=dict(joint_check2_p50=float(np.median([q['joint_all']['check2']['p50'] for q in recs if q['joint_all']['check2']['p50'] is not None])) if recs else None,
                              joint_check4_new_p50=float(np.median([q['joint_all']['check4_new']['p50'] for q in recs if q['joint_all']['check4_new']['p50'] is not None])) if recs else None,
                              base_check2_p50=float(np.median([q['baseline_reused']['check2']['p50'] for q in recs if q['baseline_reused']['check2']['p50'] is not None])) if recs else None,
                              base_check4_new_p50=float(np.median([q['baseline_reused']['check4_new']['p50'] for q in recs if q['baseline_reused']['check4_new']['p50'] is not None])) if recs else None),
                 time=time.strftime('%Y-%m-%d %H:%M:%S'))
    if C5: S[ds]['check5_sparse'] = dict(c5cnt, note='IMPROVE5 svid F5：稀疏点裁判，静态 fit 框入框率中位 >=0.60 pass，<10 个实例×帧 N/A；不进 accepted')
    mxr = [q for q in recs if 'joint_model_exclude' in q]
    if mxr:
        S[ds]['model_exclude'] = dict(n_seq=len(mxr), n_frames=sum(q['model_exclude']['n_frames'] for q in mxr), n_sampled=sum(q['model_exclude']['n_sampled'] for q in mxr),
                                      gates=dict(collections.Counter(k + ('_unknown' if v is None else ('_pass' if v else '_fail')) for q in mxr for k, v in q['joint_model_exclude']['gates'].items())), n_accepted=sum(int(q['joint_model_exclude']['accepted']) for q in mxr),
                                      check2_p50_median=float(np.median([q['joint_model_exclude']['check2']['p50'] for q in mxr if q['joint_model_exclude']['check2']['p50'] is not None] or [np.nan])),
                                      check4_new_p50_median=float(np.median([q['joint_model_exclude']['check4_new']['p50'] for q in mxr if q['joint_model_exclude']['check4_new']['p50'] is not None] or [np.nan])),
                                      check3_absrel_median=float(np.median([q['joint_model_exclude']['check3']['absrel'] for q in mxr if q['joint_model_exclude']['check3']['absrel'] is not None] or [np.nan])),
                                      note='arkit_fallback 等 model_exclude 帧单列，不进主口径')
    dump(S, qd / 'SUMMARY.json')
    return S[ds]

if __name__ == '__main__':
    if sys.argv[1] == '--summarize':
        for ds in sys.argv[2:]: print(ds, json.dumps(summarize(ds), ensure_ascii=False, indent=1))
        sys.exit(0)
    ds = sys.argv[1]
    for s in sys.argv[2:]:
        try: print(ds, s, json.dumps(qc(ds, s)), flush=True)
        except Exception: print(ds, s, 'FAILED', traceback.format_exc()[-1500:], flush=True)

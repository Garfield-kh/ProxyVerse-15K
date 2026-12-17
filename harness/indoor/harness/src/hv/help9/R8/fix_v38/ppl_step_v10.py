"""ppl_step.py WIN IN.json OUT.json LOG.json [--steps gap,wear,big,sit] [--scan] : R8 fix_v38 people step (zero token), after sd_step.
  gap  (class 1, appear/vanish): a person track missing 2..45 frames (<= 3 s) between two of its own frames, or track A ending and track B
       starting <= 45 frames later within reach (<= 0.25 m + 1.2 m/s, <= 1.5 m), is filled by linear joint/box interpolation (B merged into A).
       Filled only when the gap is short (<= 8 frames) or the photo shows a person there: SAM person box matches the interpolated projected box
       (IoU >= .3, or either box >= 60 % inside the other; person dets that coincide with a SAM arm/hand det are not counted)
       in >= 50 % of the in-view gap frames, and the track itself is photo-supported (>= 50 % of its own in-view frames match a SAM person det;
       exam v1: filling a poorly supported track only made a phantom continuous, Loc33 m0dz749 255 s). Gaps whose interpolated pelvis never enters the
       image are left alone (nothing visible changes).
Writes OUT (always; unchanged copy if nothing applied) and LOG (json list of changes). --scan: LOG only, OUT not written."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, json, os, copy, numpy as np
sys.path.insert(0, (V2B_HV + '/help9/R8')); import pd43 as P; D = P.D
PP10 = (V2B_HV + '/help9/pp10')
args = [a for a in sys.argv[1:] if not a.startswith('--')]; w, inp, out, lg = args[:4]
steps = 'gap'; scan = '--scan' in sys.argv
for i, a in enumerate(sys.argv):
    if a == '--steps': steps = sys.argv[i + 1]
if '--steps' in sys.argv: args = [a for a in args if a != steps]
s = json.load(open(inp)); W, H = s.get('width', 640), s.get('height', 480); P.set_size(W, H); fr = s['frames']; n = len(fr); t0 = fr[0]['t']
FI = {f['frame']: i for i, f in enumerate(fr)}
try: sam, M = P.load_sam(f'{PP10}/{w}/sam')
except Exception: sam, M = {}, None
ARMS = {}   # SAM 'human arm' / 'hand' / 'gloved hand' dets (score >= .4): a 'person' det that is really the wearer's arm coincides with one
try:
    import glob as _g
    for d in json.load(open(_g.glob(f'{PP10}/{w}/sam/*.json')[0]))['dets']:
        if d.get('prompt') in ('human arm', 'gloved hand', 'hand') and d['score'] >= .4: ARMS.setdefault(d['frame'], []).append(d)
except Exception: pass
def armlike(d, f): return any(D.iou(A['box'], d['box']) >= .5 for A in ARMS.get(f, []))
T = lambda f: round(t0 + f / 15, 2)
def jl(J): return [[round(float(v), 4) for v in r] for r in J]
LOG = []
def people(): return [o for o in s['objects'] if o.get('kind') == 'human' and not o.get('wearer') and o.get('poses')]
def bxmap(o): return {b['frame']: b for b in o.get('boxes', [])}
HB0 = {}   # projected wearer hand/forearm/phone centres per frame
for _h in [x for x in s['objects'] if x.get('wearer') and x.get('category') in ('human_hand', 'human_forearm', 'phone')]:
    for _b in _h.get('boxes', []):
        if _b['frame'] in FI:
            _u, _v, _ok = P.proj(np.asarray(_b['center'], float)[None], fr[FI[_b['frame']]])
            if _ok[0]: HB0.setdefault(_b['frame'], []).append((float(_u[0]), float(_v[0])))
def wearerdet(d, f):
    # v8 (gap3 exam Loc28 mdem66v 74.7 s: the SAM 'person' det on the wearer arm holding the phone supported a fill): a det holding a projected wearer hand is the wearer
    return os.environ.get('V8H', '1') == '1' and any(d['box'][0] - 10 <= u <= d['box'][2] + 10 and d['box'][1] - 10 <= v <= d['box'][3] + 10 for u, v in HB0.get(f, []))
def match(bx, f):
    for d in sam.get(f, []):
        if armlike(d, f) or wearerdet(d, f): continue
        # v8 (gap3 exam): a small det inside a huge near-camera projected box is not support (Loc28 mdem66v, Loc11 mff1ki2); areas must agree
        ad = (d['box'][2] - d['box'][0]) * (d['box'][3] - d['box'][1]); ab = (bx[2] - bx[0]) * (bx[3] - bx[1])
        if os.environ.get('V8A', '1') == '1' and ad < float(os.environ.get('V8R', '.08')) * ab: continue   # a far person's small det inside the box (Loc28 74.7 s: 1 %)
        if os.environ.get("V8I", "0") == '1':
            if D.iou(d['box'], bx) >= float(os.environ.get('V8T', '.3')): return True
            continue
        if D.iou(d['box'], bx) >= .3 or P.ioa(d['box'], bx) >= .6 or P.ioa(bx, d['box']) >= .6: return True
    return False
def plan_fill(Ja, Jb, ba, bb, a, b):
    """frames a<g<b: interpolated joints; returns (dict g->(J,box), in_view, support) or None"""
    fill = {}; iv = 0; sp = 0
    for g in range(a + 1, b):
        if g not in FI: continue
        t = (g - a) / (b - a); J = (1 - t) * Ja + t * Jb
        c = (1 - t) * np.asarray(ba['center'], float) + t * np.asarray(bb['center'], float)
        z = (1 - t) * np.asarray(ba['size'], float) + t * np.asarray(bb['size'], float)
        box = {k: v for k, v in ba.items() if k not in ('frame', 'center', 'size')}; box.update(frame=g, center=[round(float(x), 4) for x in c], size=[round(float(x), 4) for x in z])
        fill[g] = (J, box)
        bx = D.proj_box(J, fr[FI[g]])
        if bx is not None:
            cb = [max(bx[0], 0), max(bx[1], 0), min(bx[2], W), min(bx[3], H)]
            if cb[2] - cb[0] > 4 and cb[3] - cb[1] > 4:
                iv += 1; sp += match(cb, g)
    # v8: never fill through the wearer zone (interpolated pelvis < .8 m horizontally from the camera); the photo there is the wearer body
    for g, (J, box) in fill.items():
        v = J[0] - np.asarray(fr[FI[g]]['c2w'], float)[:3, 3]
        if os.environ.get('V8N', '1') == '1' and np.hypot(v[0], v[1]) < float(os.environ.get('V8D', '.8')): return fill, 0, 0
    return fill, iv, sp
def apply_fill(o, fill):
    bm = bxmap(o)
    for g, (J, box) in fill.items():
        o['poses'][str(g)] = jl(J)
        if g not in bm: o.setdefault('boxes', []).append(box)
    o['boxes'].sort(key=lambda b: b['frame'])
def ok_fill(L, iv, sp): return iv > 0 and (L <= 8 or sp >= .5 * iv)
_TS = {}
def track_sup(o):
    """fraction of the track's own in-view frames (every 2nd) whose projected box matches a non-arm SAM person det"""
    if o['id'] in _TS: return _TS[o['id']]
    iv = sp = 0
    for k in sorted(int(x) for x in o['poses'])[::2]:
        if k not in FI: continue
        bx = D.proj_box(np.asarray(o['poses'][str(k)], float), fr[FI[k]])
        if bx is None: continue
        cb = [max(bx[0], 0), max(bx[1], 0), min(bx[2], W), min(bx[3], H)]
        if cb[2] - cb[0] > 4 and cb[3] - cb[1] > 4: iv += 1; sp += match(cb, k)
    _TS[o['id']] = r = (sp / iv) if iv else 0.; return r
if 'gap' in steps:
    for o in people():
        ks = sorted(int(k) for k in o['poses']); bm = bxmap(o)
        for a, b in zip(ks, ks[1:]):
            L = b - a - 1
            if L < 2 or L > 45 or a not in bm or b not in bm: continue
            Ja = np.asarray(o['poses'][str(a)], float); Jb = np.asarray(o['poses'][str(b)], float)
            if np.linalg.norm(Jb[0, :2] - Ja[0, :2]) > min(1.5, .25 + 1.2 * L / 15): continue
            fill, iv, sp = plan_fill(Ja, Jb, bm[a], bm[b], a, b)
            ts = track_sup(o)
            # v8 (gap4 exam Loc13 mpy6756 115 s, gap3 Loc11 mff1ki2 205.7 s): another track already standing there during the gap means the person
            # did not vanish, it was handed to a duplicate; filling makes two bodies
            nb = sum(1 for g in fill if any(C is not o and str(g) in C['poses'] and np.linalg.norm(np.asarray(C['poses'][str(g)], float)[0, :2] - fill[g][0][0, :2]) < .7 for C in people()))
            busy = nb >= .2 * max(len(fill), 1)
            e = dict(step='gap', kind='intra', pid=o['id'], f=[a, b], t=[T(a), T(b)], len=L, in_view=iv, sam=sp, track_sup=round(ts, 2), busy=bool(busy), ok=bool(ok_fill(L, iv, sp) and ts >= .5 and not busy))
            LOG.append(e)
            if e['ok'] and not scan: apply_fill(o, fill)
    # inter-track hand-off: A ends, B starts later, close -> merge B into A
    Ps = people(); used = set()
    span = {o['id']: (min(int(k) for k in o['poses']), max(int(k) for k in o['poses'])) for o in Ps}
    cands = []
    for A in Ps:
        for B in Ps:
            if A is B: continue
            a1 = span[A['id']][1]; b0 = span[B['id']][0]; L = b0 - a1 - 1
            if L < 2 or L > 45 or span[B['id']][0] <= span[A['id']][0]: continue
            Ja = np.asarray(A['poses'][str(a1)], float); Jb = np.asarray(B['poses'][str(b0)], float); d = float(np.linalg.norm(Jb[0, :2] - Ja[0, :2]))
            if d > min(1.5, .25 + 1.2 * L / 15): continue
            cands.append((d, L, A, B, a1, b0, Ja, Jb))
    for d, L, A, B, a1, b0, Ja, Jb in sorted(cands, key=lambda x: (x[0], x[1])):
        if A['id'] in used or B['id'] in used: continue
        # another person standing exactly there during the gap means it is not the same person vanishing
        bmA, bmB = bxmap(A), bxmap(B)
        if a1 not in bmA or b0 not in bmB: continue
        fill, iv, sp = plan_fill(Ja, Jb, bmA[a1], bmB[b0], a1, b0)
        busy = any(abs(g - g) == 0 and any(str(g) in C['poses'] and np.linalg.norm(np.asarray(C['poses'][str(g)], float)[0, :2] - fill[g][0][0, :2]) < .5 for C in Ps if C is not A and C is not B) for g in fill)
        ts = min(track_sup(A), track_sup(B))
        e = dict(step='gap', kind='handoff', pid=A['id'], pid_b=B['id'], f=[a1, b0], t=[T(a1), T(b0)], len=L, dist=round(d, 2), in_view=iv, sam=sp, track_sup=round(ts, 2), ok=bool(ok_fill(L, iv, sp) and not busy and ts >= .5), busy=bool(busy))
        LOG.append(e)
        if not e['ok']: continue
        used.update([A['id'], B['id']])
        if not scan:
            apply_fill(A, fill)
            for k, v in B['poses'].items(): A['poses'][k] = v
            A['boxes'] = sorted(A['boxes'] + [b for b in B.get('boxes', []) if b['frame'] not in bmA], key=lambda b: b['frame'])
            if B.get('low_conf'): A['low_conf'] = (A.get('low_conf') or []) + B['low_conf']
            A.setdefault('merged_v38', []).append(B['id']); s['objects'].remove(B)

SEATW = ('chair', 'sofa', 'couch', 'stool', 'bench', 'bed', 'seat', 'toilet', 'ottoman', 'armchair', 'pouf')
def runs_gap(fl, mn, gap=3):
    """runs of True allowing holes <= gap; keep runs with >= mn True frames"""
    out = []; a = None; last = None; cnt = 0
    for i, v in enumerate(fl):
        if v:
            if a is None or i - last > gap + 1:
                if a is not None and cnt >= mn: out.append((a, last))
                a = i; cnt = 0
            last = i; cnt += 1
    if a is not None and cnt >= mn: out.append((a, last))
    return out
def drop(o, fs):
    fs = set(fs); o['poses'] = {k: v for k, v in o['poses'].items() if int(k) not in fs}; o['boxes'] = [b for b in o.get('boxes', []) if b['frame'] not in fs]
if 'wear' in steps:
    hands = [x for x in s['objects'] if x.get('wearer') and x.get('category') in ('human_hand', 'human_forearm', 'phone')]
    HB = {}
    for h in hands:
        for b in h.get('boxes', []): HB.setdefault(b['frame'], []).append(np.asarray(b['center'], float))
    for o in people():
        ks = sorted(int(k) for k in o['poses']); fl = np.zeros(n, bool); jd = np.zeros(n, bool); why = {}
        for f in ks:
            if f not in FI: continue
            J = np.asarray(o['poses'][str(f)], float); Fr = fr[FI[f]]; c = np.asarray(Fr['c2w'], float)[:3, 3]
            # v8 (wear2 exam: Loc34 mfzytyg 251.5 s real woman bending in front of the camera removed): head-distance part dropped,
            # only pelvis under the camera counts, and not when the projected head sits inside a non-arm SAM person det
            if np.linalg.norm(J[0, :2] - c[:2]) < .25 and J[0, 2] < c[2]:
                hu, hv, hok = P.proj(J[15:16], Fr)
                # v8b (wear3 exam Loc04 m42epvf 156.8 s: real woman sitting beside the camera, her body drawn under it): a cam frame counts only when the
                # photo has no non-arm SAM person det at all; otherwise the person is real but misplaced, which is not this step's job
                if not any(not armlike(d, f) for d in sam.get(f, [])):
                    fl[f] = True; jd[f] = True; why[f] = 'cam'; continue
            if np.linalg.norm(J[0] - c) > 3.0: continue
            bx = D.proj_box(J, Fr)
            if bx is None or not sam.get(f): continue
            cb = [max(bx[0], 0), max(bx[1], 0), min(bx[2], W), min(bx[3], H)]
            if cb[2] - cb[0] < 4 or cb[3] - cb[1] < 4: continue
            jd[f] = True
            m = max(sam[f], key=lambda d: D.iou(d['box'], cb))
            if D.iou(m['box'], cb) < .1 and P.ioa(m['box'], cb) < .5: continue
            hin = False
            for A in ARMS.get(f, []):
                if D.iou(A['box'], m['box']) < .5: continue
                for hc in HB.get(f, []):
                    hu, hv, hok = P.proj(hc[None], Fr)
                    if hok[0] and A['box'][0] - 10 <= hu[0] <= A['box'][2] + 10 and A['box'][1] - 10 <= hv[0] <= A['box'][3] + 10: hin = True; break
                if hin: break
            if hin:   # the projected head sits inside a non-arm SAM person det: a real person standing behind the hands (exam v1: Loc38 m2xpcxm 46.6 s)
                hu, hv, hok = P.proj(J[15:16], Fr)
                if hok[0] and any(not armlike(d, f) and d['box'][0] - 5 <= hu[0] <= d['box'][2] + 5 and d['box'][1] - 5 <= hv[0] <= d['box'][3] + 5 for d in sam.get(f, [])): hin = False
            # v10 (wear3 exam Loc48 m4r9wru 54 s: a real woman reaching next to the wearer hands, track photo support .86): arm frames only on poorly supported tracks
            if hin and track_sup(o) < .6: fl[f] = True; why[f] = 'arm'
        nj = int(jd.sum()); nfl = int(fl.sum())
        if nj >= 15 and nfl >= .9 * nj:   # whole track only when nearly all of it is the arm (exam v1: Loc38 pq23 turned into the real woman for its last 2 s)
            LOG.append(dict(step='wear', pid=o['id'], f=[ks[0], ks[-1]], t=[T(ks[0]), T(ks[-1])], flagged=nfl, judged=nj, why=sorted(set(why.values())), track=len(ks), whole=True, ok=True))
            if not scan: s['objects'].remove(o)
            continue
        RR = []
        for a, b in runs_gap(fl, 8):   # merge runs < 20 frames apart: dropping many short pieces would itself make the person flicker
            if RR and a - RR[-1][1] < 20: RR[-1] = (RR[-1][0], b)
            else: RR.append((a, b))
        for a, b in RR:
            if ks[-1] - b <= 20: b = ks[-1]   # do not leave a < 1.5 s stub of the phantom
            if a - ks[0] <= 20: a = ks[0]
            # v10 (wear3 exam Loc20 m6luckz 140.9 s): a < 20-frame cut in the middle of a track just makes the person blink out; leave it
            if a > ks[0] and b < ks[-1] and b - a + 1 < 20: LOG.append(dict(step='wear', pid=o['id'], f=[a, b], t=[T(a), T(b)], why='short interior', ok=False)); continue
            nf = int(fl[a:b + 1].sum()); kinds = sorted(set(why[f] for f in range(a, b + 1) if f in why))
            rest = [k for k in ks if not (a - 2 <= k <= b + 2)]
            e = dict(step='wear', pid=o['id'], f=[a, b], t=[T(a), T(b)], flagged=nf, judged=nj, why=kinds, track=len(ks), left=len(rest), ok=True)
            LOG.append(e)
            if not scan:
                drop(o, range(a - 2, b + 3))
        if not scan and o.get('poses') is not None and len(o['poses']) < 15 and any(e['step'] == 'wear' and e['pid'] == o['id'] for e in LOG):
            s['objects'].remove(o); LOG.append(dict(step='wear', pid=o['id'], removed=True, ok=True))

if 'big' in steps:
    Fb = D.furn(s); Fw = P.furn_parts(s, walls=True); WALLS = [x for x in Fw if x[1] in P.OCCW]
    def bigr(J, f):
        """(width ratio projected/SAM, height ratio or None) for a matched non-arm SAM person det, else None"""
        Fr = fr[FI[f]]; bx = D.proj_box(J, Fr)
        if bx is None or not sam.get(f): return None
        cb = [max(bx[0], 0), max(bx[1], 0), min(bx[2], W), min(bx[3], H)]
        if cb[2] - cb[0] < 8 or cb[3] - cb[1] < 8 or bx[0] < 3 or bx[2] > W - 3: return None
        ds = [d for d in sam[f] if not armlike(d, f)]
        if not ds: return None
        m = max(ds, key=lambda d: D.iou(d['box'], cb)); mb = m['box']
        if not (D.iou(mb, cb) >= .3 or P.ioa(mb, cb) >= .6): return None
        if mb[0] < 3 or mb[2] > W - 3 or mb[2] - mb[0] < 8: return None
        rw = (cb[2] - cb[0]) / (mb[2] - mb[0])
        rh = (cb[3] - cb[1]) / max(mb[3] - mb[1], 1) if (bx[1] > 3 and bx[3] < H - 3 and mb[1] > 3 and mb[3] < H - 3) else None
        return rw, rh
    for o in people():
        ks = sorted(int(k) for k in o['poses'] if int(k) in FI); fl = np.zeros(n, bool); jd = np.zeros(n, bool); R = {}
        for f in ks:
            J = np.asarray(o['poses'][str(f)], float); c = np.asarray(fr[FI[f]]['c2w'], float)[:3, 3]
            if np.linalg.norm(J[0, :2] - c[:2]) > 3.0: continue
            r = bigr(J, f)
            if r is None: continue
            jd[f] = True; R[f] = r
            if r[0] > 1.6 and (r[1] is None or r[1] > 1.2): fl[f] = True
        for a, b in runs_gap(fl, 10):
            nf = int(fl[a:b + 1].sum()); nj = int(jd[a:b + 1].sum())
            if nf < .6 * nj: continue
            rws = [R[f][0] for f in range(a, b + 1) if fl[f]]; rmed = float(np.median(rws))
            e = dict(step='big', pid=o['id'], f=[a, b], t=[T(a), T(b)], flagged=nf, judged=nj, r_w=round(rmed, 2), ok=False)
            LOG.append(e)
            fs = [f for f in range(max(0, a - 8), b + 9) if str(f) in o['poses'] and f in FI]
            rays = {}
            for f in fs:
                v = np.asarray(o['poses'][str(f)], float)[0] - np.asarray(fr[FI[f]]['c2w'], float)[:3, 3]; v[2] = 0; rays[f] = v / (np.linalg.norm(v) + 1e-9)
            chk = [f for f in range(a, b + 1) if fl[f]][::2]; best = None
            for d in np.arange(.1, 2.0 + 1e-6, .1):
                rr = []; bad = False
                for f in chk:
                    J = np.asarray(o['poses'][str(f)], float) + d * rays[f]
                    B, sok = D.body_pts(J, True)
                    if D.inside(B, Fb, sok)[0].mean() >= D.PEN_F: bad = True; break
                    c = np.asarray(fr[FI[f]]['c2w'], float)[:3, 3]
                    J0 = np.asarray(o['poses'][str(f)], float)
                    if any(P.seg_hit(c[None], J[0][None], C, Rm, hs)[0] and not P.seg_hit(c[None], J0[0][None], C, Rm, hs)[0] for _, _, _, C, Rm, hs in WALLS): bad = True; break
                    r = bigr(J, f)
                    if r is not None: rr.append(r[0])
                if bad: break
                if rr and np.median(rr) <= 1.25: best = round(float(d), 2); break
            if best is None: e['why'] = 'no clear push'; continue
            e['ok'] = True; e['push_m'] = best
            if not scan:
                for f in fs:
                    wt = min(1., (f - (a - 8) + 1) / 9, ((b + 8) - f + 1) / 9); dd = wt * best * rays[f]
                    o['poses'][str(f)] = jl(np.asarray(o['poses'][str(f)], float) + dd)
                    for bb in o.get('boxes', []):
                        if bb['frame'] == f: bb['center'] = [round(float(x), 4) for x in np.asarray(bb['center'], float) + dd]

def pstate(J, fz):
    """'lie' (spine within 35 deg of horizontal), 'sit' (thighs near horizontal and pelvis < .8 m above floor), else 'stand'"""
    sp = J[12] - J[0]; L = np.linalg.norm(sp) + 1e-9
    if abs(sp[2]) / L < .57: return 'lie'
    th = [J[k] - J[h] for h, k in ((1, 4), (2, 5))]
    if all(abs(v[2]) < .6 * (np.linalg.norm(v) + 1e-9) for v in th) and J[0, 2] - fz < .8: return 'sit'
    return 'stand'
if 'pose' in steps:
    fzp = P.floor_z(s)
    if fzp is None:
        az = [np.asarray(J, float)[[7, 8], 2].min() for o in people() for J in o['poses'].values()]; fzp = float(np.percentile(az, 5)) if az else -1.
    for o in people():
        ks = sorted(int(k) for k in o['poses'] if int(k) in FI); fl = np.zeros(n, bool); jd = np.zeros(n, bool); st = {}
        for f in ks:
            J = np.asarray(o['poses'][str(f)], float); st[f] = pstate(J, fzp)
            if st[f] == 'stand' or not sam.get(f): continue
            Fr = fr[FI[f]]; bx = D.proj_box(J, Fr)
            if bx is None: continue
            cb = [max(bx[0], 0), max(bx[1], 0), min(bx[2], W), min(bx[3], H)]
            if cb[2] - cb[0] < 8 or cb[3] - cb[1] < 8: continue
            ds = [d for d in sam[f] if not armlike(d, f) and (D.iou(d['box'], cb) >= .2 or P.ioa(cb, d['box']) >= .7)]
            if not ds: continue
            m = max(ds, key=lambda d: D.iou(d['box'], cb)); mb = m['box']
            jd[f] = True
            mh, mw = min(mb[3], H) - max(mb[1], 0), min(mb[2], W) - max(mb[0], 0)
            if mh / max(mw, 1) >= 1.6 and mh >= 1.25 * (cb[3] - cb[1]): fl[f] = True   # photo person clearly taller than the drawn sitting/lying body
        stand = [f for f in ks if st[f] == 'stand']
        for a, b in runs_gap(fl, 8):
            nf = int(fl[a:b + 1].sum()); nj = int(jd[a:b + 1].sum())
            if nf < .6 * nj: continue
            e = dict(step='pose', pid=o['id'], f=[a, b], t=[T(a), T(b)], flagged=nf, judged=nj, was=max(set(st[f] for f in range(a, b + 1) if f in st and fl[f]), key=lambda x: x), ok=False)
            LOG.append(e)
            src_ = [f for f in stand if f < a or f > b]
            if src_: Js = np.asarray(o['poses'][str(min(src_, key=lambda q: min(abs(q - a), abs(q - b))))], float); e['template'] = 'own standing frame'
            else:
                pool = [np.asarray(J, float) for q in people() for J in q['poses'].values() if pstate(np.asarray(J, float), fzp) == 'stand']
                if not pool: e['why'] = 'no standing template'; continue
                Js = pool[len(pool) // 2]; e['template'] = 'standing pose from another person in the window'
            hs = Js[2] - Js[1]; ys = np.arctan2(hs[1], hs[0])
            e['ok'] = True
            if scan: continue
            for f in range(a, b + 1):
                if str(f) not in o['poses']: continue
                J = np.asarray(o['poses'][str(f)], float); h = J[2] - J[1]; yaw = np.arctan2(h[1], h[0]) - ys
                Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
                N = (Js - Js[0]) @ Rz.T; N[:, :2] += J[0, :2]; N[:, 2] += fzp - N[:, 2].min() + .02 if False else 0
                N[:, 2] += (fzp + .08) - min(N[7, 2], N[8, 2]) + 0 * N[0, 2]
                o['poses'][str(f)] = jl(N)
                for bb in o.get('boxes', []):
                    if bb['frame'] == f:
                        hgt = float(N[:, 2].max() - N[:, 2].min() + .15); bb['center'] = [round(float(N[0, 0]), 4), round(float(N[0, 1]), 4), round(float(fzp + hgt / 2), 4)]
                        bb['size'] = [bb['size'][0], bb['size'][1], round(hgt, 4)]
if 'sit' in steps:
    F = D.furn(s); Fo = P.furn_parts(s); fz = P.floor_z(s)
    if fz is None:
        az = [np.asarray(J, float)[[7, 8], 2].min() for o in people() for J in o['poses'].values()]; fz = float(np.percentile(az, 5)) if az else -1.
    def pen(o, fs):
        r = []
        for f in fs:
            if str(f) in o['poses']:
                B, sok = D.body_pts(np.asarray(o['poses'][str(f)], float), True); r.append(D.inside(B, F, sok)[0].mean())
        return r or [0.]
    def shift(o, f, d):
        if str(f) in o['poses']: o['poses'][str(f)] = jl(np.asarray(o['poses'][str(f)], float) + d)
        for b in o.get('boxes', []):
            if b['frame'] == f: b['center'] = [round(float(v), 4) for v in np.asarray(b['center'], float) + d]
    for o in people():
        ks = sorted(int(k) for k in o['poses'] if int(k) in FI); sitf = np.zeros(n, bool); st = {}
        for f in ks:
            si = P.sit_info(np.asarray(o['poses'][str(f)], float), fz, Fo)
            if si: sitf[f] = True; st[f] = si
        for a, b in D.runs(sitf, 15):
            fs = [f for f in range(a, b + 1) if str(f) in o['poses']]
            pel = np.array([np.asarray(o['poses'][str(f)], float)[0] for f in fs]); med = np.median(pel, 0)
            rng = float(np.max(np.linalg.norm(pel[:, :2] - med[:2], axis=1))); zs = float(np.std(pel[:, 2]))
            ids = [st[f][0] for f in fs if f in st]; seat = max(set(ids), key=ids.count) if ids else ''
            tops = [st[f][1] for f in fs if f in st and st[f][1] is not None]
            if not (rng > .15 or zs > .04): continue
            e = dict(step='sit', pid=o['id'], f=[a, b], t=[T(a), T(b)], range_m=round(rng, 3), zstd_m=round(zs, 3), seat=seat, ok=False)
            LOG.append(e)
            if rng > 1.0: e['why'] = 'range>1.0'; continue
            if not any(k in str(seat).lower() for k in SEATW): e['why'] = 'not a seat'; continue
            tz = float(np.median(tops)) + .12 if len(tops) >= .5 * len(fs) else med[2]
            tgt = np.array([med[0], med[1], tz]); before = pen(o, fs); old = {f: o['poses'][str(f)] for f in fs}; oldb = copy.deepcopy(o.get('boxes', []))
            for i, f in enumerate(fs):
                wt = min(1., (f - a + 1) / 6, (b - f + 1) / 6); shift(o, f, wt * (tgt - pel[i]))
            after = pen(o, fs)
            if np.mean(after) > np.mean(before) + .02 or max(after) >= max(D.PEN_F, max(before) + .02):
                for f in fs: o['poses'][str(f)] = old[f]
                o['boxes'] = oldb; e['why'] = f'pen {np.mean(before):.2f}->{np.mean(after):.2f}'; continue
            e['ok'] = True
            if scan:
                for f in fs: o['poses'][str(f)] = old[f]
                o['boxes'] = oldb
done = [e for e in LOG if e.get('ok')]
if done and not scan:
    if isinstance(s.get('post'), dict): s['post']['ppl_v38'] = dict(code='R8/fix_v38/ppl_step.py', steps=steps, n=len(done))
if not scan: json.dump(s, open(out, 'w'))
json.dump(dict(win=w, steps=steps, log=LOG), open(lg, 'w'), ensure_ascii=False)
print('PPL', w, steps, 'cand', len(LOG), 'ok', len(done))

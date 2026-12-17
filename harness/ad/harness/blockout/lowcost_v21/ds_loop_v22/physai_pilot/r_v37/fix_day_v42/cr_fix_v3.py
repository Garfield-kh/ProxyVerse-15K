#!/usr/bin/env python3
"""cr_fix.py SCENE_IN SCENE_OUT KEY [--log LOG.json] (fix_day_v42 class 2: nearby tree crowns too large, pressing on buildings / reaching into sky) v3
v3: handle trunks together after crown shrink, do not leave bare thick trunks -
  Delete whole tree: crown width shrunk to <= original CR_DELW(0.55) and, before and after shrink, vegetation in photo pixels covered by this tree (crown+trunk) is < CR_DELVEG(0.2) (no nearby tree there in photo);
  Otherwise: trunk top not above new crown center (cone crown uses cone surface); if trunk falls outside new crown edge (normalized radius >0.8), move it toward crown center to 0.8; trunk diameter <= max(0.15, new crown width/4).
  v2 file cr_fix.py is left unchanged as backup.
Difference from 13_tc (tc_fix v4): tc only handles trees whose crown box contains many building/wall LiDAR points; here judgment uses photos, no LiDAR required; sky/building/road all count. Shrink only, never enlarge, no tree deletion, no trunk move.
Detection (photo camera z-buffer, every 5 frames, 512x288; crown projected by true ellipsoid/cone silhouette, not bounding box): pixels where each tree crown is the nearest surface, compared with photo segmentation:
  nonveg = sky/building/wall/road/sidewalk (clearly not tree), veg = vegetation.
  Candidate: max visible in one frame >= CR_MAXPX(3% of image), cumulative nonveg >= CR_NVPX(3000 px), and nonveg fraction >= CR_NV(0.2).
Fix (v2: global shrink + one-side cut, at most two rounds; each round pick the option with largest gain per tree):
  Global: shrink crown horizontally around trunk axis by s (0.8/0.65/0.5), vertically by max(s,0.8) (crown bottom fixed);
  One-side: cut 35% from +x/-x/+y/-y side (opposite side fixed, cut plane does not pass trunk+0.5 m); cut 30% from top.
  gain = nonveg pixel reduction - 2x veg pixel reduction (recomputed on frames where candidate is visible). Require nonveg drop >=25% (second round >=15%) and gain >0, otherwise this tree is unchanged this round.
  Ratio guard: crown width >= 40% of original; crown height/width >= min(0.45, original ratio) (must not flatten into a disk); trunk top not above new crown top-0.3.
Re-check: after each round recompute globally with selected options (mutual occlusion between trees changes); revert failures to previous round; record crown size before/after and nonveg/veg pixels per tree.
gold, night: copy bytes unchanged. Write .new then mv; on reject, output = input. Add cr_fix_v42 to provenance."""
import json, os, sys, shutil, copy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fixlib import *
W, H = 512, 288
MAXPX = float(os.environ.get('CR_MAXPX', 0.03)) * W * H; NVPX = int(os.environ.get('CR_NVPX', 3000)); NVT = float(os.environ.get('CR_NV', 0.2))
OPTS = [('u', 0.8), ('u', 0.65), ('u', 0.5), ('x+', 0.35), ('x-', 0.35), ('y+', 0.35), ('y-', 0.35), ('top', 0.3)]
ROUNDS = int(os.environ.get('CR_ROUNDS', 2))
DELW = float(os.environ.get('CR_DELW', 0.55)); DELVEG = float(os.environ.get('CR_DELVEG', 0.2))
def fix_trunk(o):
    """Trunk cleanup after crown shrink (o is already a deep-copied new object, modified in place); returns change notes"""
    cb = crown_box(o); note = []
    if cb is None: return note
    lo, hi = cb; c = (lo + hi) / 2; e = np.maximum((hi - lo) / 2, 1e-3); cone = all(p.get('shape') == 'cone' for p in crown_parts(o))
    for p in trunks(o):
        ct = np.asarray(p['center'], float); sz = np.asarray(p['size'], float); R = np.asarray(p.get('R') or np.eye(3), float)
        if abs(R[2, 2]) < 0.99: continue
        d = (ct[:2] - c[:2]) / e[:2]; r = float(np.linalg.norm(d))
        if r > 0.8: ct[:2] = c[:2] + d / r * 0.8 * e[:2]; note.append('trunk_shift %.2f' % float(np.linalg.norm((d - d / r * 0.8) * e[:2]))); r = 0.8
        b = ct[2] - sz[2] / 2; t0 = ct[2] + sz[2] / 2
        cap = lo[2] + (1 - r) * (hi[2] - lo[2]) * 0.8 if cone else c[2]
        t = max(min(t0, cap), b + 0.3)
        if t < t0 - 0.05: note.append('trunk_top %.2f>%.2f' % (t0, t))
        dmax = max(0.15, float(max((hi - lo)[:2])) / 4)
        if max(sz[0], sz[1]) > dmax + 1e-6: k = dmax / max(sz[0], sz[1]); note.append('trunk_dia %.2f>%.2f' % (max(sz[0], sz[1]), dmax)); sz[0] *= k; sz[1] *= k
        ct[2] = (b + t) / 2; sz[2] = t - b; p['center'] = ct.tolist(); p['size'] = sz.tolist()
    return note
def upright(p): return abs(np.asarray(p.get('R') or np.eye(3), float)[2, 2]) > 0.99
def trunks(o): return [p for p in o['parts'] if is_trunk(p) and p.get('center') is not None]
def anchor(o, lo, hi):
    tk = trunks(o); a = np.asarray(tk[0]['center'], float)[:2] if tk else ((lo + hi) / 2)[:2]
    if not (lo[0] <= a[0] <= hi[0] and lo[1] <= a[1] <= hi[1]): a = ((lo + hi) / 2)[:2]   # trunk not under crown: use crown center
    return a
def new_box(o, opt):
    lo, hi = crown_box(o); a = anchor(o, lo, hi); nl, nh = lo.copy(), hi.copy(); kind, v = opt
    if kind == 'u':
        nl[:2] = a + (lo[:2] - a) * v; nh[:2] = a + (hi[:2] - a) * v; nh[2] = lo[2] + (hi[2] - lo[2]) * max(v, 0.8)
    elif kind == 'top': nh[2] = hi[2] - v * (hi[2] - lo[2])
    else:
        ax = 0 if kind[0] == 'x' else 1; cut = v * (hi[ax] - lo[ax])
        if kind[1] == '+': nh[ax] = max(hi[ax] - cut, a[ax] + 0.5)
        else: nl[ax] = min(lo[ax] + cut, a[ax] - 0.5)
    if (nh - nl < 0.8).any() or np.allclose(nl, lo) and np.allclose(nh, hi): return None
    return lo, hi, nl, nh
def apply_box(o, lo, hi, nl, nh):
    o = copy.deepcopy(o); s = (nh - nl) / (hi - lo)
    for p in crown_parts(o):
        c = np.asarray(p['center'], float); R = np.asarray(p.get('R') or np.eye(3), float)
        p['center'] = (nl + (c - lo) * s).tolist(); p['size'] = (np.asarray(p['size'], float) * np.sqrt((R ** 2 * (s ** 2)[:, None]).sum(0))).tolist()
    for p in trunks(o):
        c = np.asarray(p['center'], float); sz = np.asarray(p['size'], float); b = c[2] - sz[2] / 2; t = min(c[2] + sz[2] / 2, nh[2] - 0.3)
        if t - b > 0.3 and t < c[2] + sz[2] / 2: c[2] = (b + t) / 2; sz[2] = t - b; p['center'] = c.tolist(); p['size'] = sz.tolist()
    return o
def shrink(o, opt, orig_dims):
    """Shrink crown by option, return new object; return None if not applicable/breaks ratios. orig_dims = (original crown width, original height/width ratio)"""
    cps = crown_parts(o)
    if not cps or not all(upright(p) for p in cps): return None
    nb = new_box(o, opt)
    if nb is None: return None
    lo, hi, nl, nh = nb; w = float(max((nh - nl)[:2])); h = float((nh - nl)[2])
    if w < 0.4 * orig_dims[0] or h / w < min(0.45, orig_dims[1]) - 1e-6: return None
    return apply_box(o, lo, hi, nl, nh)
def stats(S, key, allo, idx_set, frames):
    """{i: [nonveg, veg, tot, frame count (>=150px), max per frame]}, best frame per tree, visible frames"""
    out = {i: np.zeros(5, np.int64) for i in idx_set}; bestf = {i: (0, None) for i in idx_set}; vis = set()
    tset = np.zeros(len(allo) + 1, bool); tset[list(idx_set)] = True; P = prims(allo)
    for f in frames:
        sg = load_seg(key, f, W, H)
        if sg is None: continue
        ID, DZ = zbuf2(S, f, P, W, H); idx = np.where(ID >= 0, ID, len(allo)); mt = tset[idx] & (DZ < 80)
        if not mt.any(): continue
        for i in np.unique(idx[mt]):
            m = mt & (idx == i); n = int(m.sum()); s = sg[m]; a = out[i]
            a[0] += int(np.isin(s, SEG_NONVEG).sum()); a[1] += int(np.isin(s, SEG_VEG).sum()); a[2] += n; a[3] += int(n >= 150); a[4] = max(a[4], n)
            nb = int(np.isin(s, SEG_NONVEG).sum())
            if nb > bestf[i][0]: bestf[i] = (nb, f)
            if n >= 50: vis.add(f)
    return out, bestf, sorted(vis)
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    log = dict(key=key, tool='cr_fix_v3', params=dict(maxpx=MAXPX, nvpx=NVPX, nv=NVT, rounds=ROUNDS))
    def wl():
        if logp: wjson(log, logp, indent=1)
    def same(why):
        log['skip'] = why; shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, why)
    sk = skip_reason(key, photo=True)
    if sk: return same(sk)
    S = json.load(open(sin)); allo = solid_objs(S)
    ti = [i for i, o in enumerate(allo) if str(o.get('category')).lower() in TREE and crown_box(o) is not None]
    if not ti: return same('no_tree')
    A, bestf, _ = stats(S, key, allo, set(ti), range(0, len(S['frames']), 5)); rows = {}; cand = []; od = {}
    for i in ti:
        b, v, tot, nfr, mx = A[i]
        if mx < MAXPX: continue
        lo, hi = crown_box(allo[i]); r = dict(id=allo[i]['id'], px=int(tot), maxpx=int(mx), nonveg=round(b / tot, 2), veg=round(v / tot, 2), old=np.round(hi - lo, 2).tolist(), frame=bestf[i][1])
        rows[i] = r
        if b < NVPX or b / tot < NVT: r['act'] = 'ok'; continue
        if not all(upright(p) for p in crown_parts(allo[i])): r['act'] = 'tilted_skip'; continue
        cand.append(i); r['act'] = 'cand'; od[i] = (float(max((hi - lo)[:2])), float((hi - lo)[2] / max((hi - lo)[:2])))
    log['n_tree'] = len(ti); log['n_big'] = len(rows); log['n_cand'] = len(cand)
    if not cand: log['trees'] = list(rows.values()); return same('none')
    cur = list(allo); cs = set(cand)
    _, _, vis = stats(S, key, cur, cs, range(0, len(S['frames']), 5))
    B0, _, _ = stats(S, key, cur, cs, vis); Bstart = {i: B0[i].copy() for i in cand}
    for rd in range(ROUNDS):
        need = 0.75 if rd == 0 else 0.85; best = {}
        for opt in OPTS:
            al = list(cur); ok = []
            for i in cs:
                o2 = shrink(cur[i], opt, od[i])
                if o2 is not None: al[i] = o2; ok.append(i)
            if not ok: continue
            T, _, _ = stats(S, key, al, set(ok), vis)
            for i in ok:
                b0, v0 = B0[i][0], B0[i][1]; b, v = T[i][0], T[i][1]; gain = (b0 - b) - 2 * (v0 - v)
                if b0 > 0 and b <= need * b0 and gain > 0 and (i not in best or gain > best[i][1]): best[i] = (opt, gain, al[i])
        if not best: break
        al = list(cur)
        for i, (opt, g, o2) in best.items(): al[i] = o2
        B1, _, _ = stats(S, key, al, cs, vis); nk = 0
        for i, (opt, g, o2) in best.items():
            b0, v0 = B0[i][0], B0[i][1]; b, v = B1[i][0], B1[i][1]
            if b <= need * b0 and (b0 - b) - 2 * (v0 - v) > 0: cur[i] = o2; rows[i].setdefault('steps', []).append([opt[0], opt[1], int(b0), int(b), int(v0), int(v)]); nk += 1
        if not nk: break
        B0, _, _ = stats(S, key, cur, cs, vis)
        cs = {i for i in cs if B0[i][0] >= NVPX // 2 and B0[i][0] / max(B0[i][2], 1) >= NVT}   # only trees still clearly covering non-tree go to next round
        if not cs: break
    Bend, _, _ = stats(S, key, cur, set(cand), vis); keep = {}; dele = set()
    for i in cand:
        r = rows[i]
        if 'steps' not in r: r['act'] = 'no_gain'; continue
        b0, v0 = Bstart[i][0], Bstart[i][1]; b, v, tot = Bend[i][:3]; lo, hi = crown_box(cur[i])
        r.update(nonveg_px=[int(b0), int(b)], veg_px=[int(v0), int(v)], new=np.round(hi - lo, 2).tolist(), nonveg_after=round(b / max(tot, 1), 2))
        if (b0 - b) - 2 * (v0 - v) > 0:
            wr = float(max((hi - lo)[:2])) / od[i][0]; vg0 = v0 / max(Bstart[i][2], 1); vg1 = v / max(tot, 1); r.update(w_ratio=round(wr, 2), veg_before=round(float(vg0), 2), veg_after=round(float(vg1), 2))
            if wr <= DELW and vg0 < DELVEG and vg1 < DELVEG: r['act'] = 'delete'; dele.add(allo[i]['id'])
            else: r['act'] = 'shrink'; o2 = copy.deepcopy(cur[i]); r['trunk'] = fix_trunk(o2); keep[allo[i]['id']] = o2
        else: r['act'] = 'revert'
    log['trees'] = list(rows.values()); log['shrunk'] = sorted(keep); log['deleted'] = sorted(dele); log['show_frames'] = [r['frame'] for r in rows.values() if r['act'] in ('shrink', 'delete') and r['frame'] is not None]
    if not keep and not dele: return same('none_after_check')
    for o in keep.values(): add_prov(o, 'cr_fix_v42', 'crown over photo non-vegetation trimmed (shrink only)')
    S['objects'] = [keep.get(o.get('id'), o) for o in S['objects'] if o.get('id') not in dele]
    S.setdefault('fix_day_v42', {})['cr'] = dict(shrunk=len(keep), deleted=len(dele), cand=len(cand))
    wjson(S, sout); wl(); print(key, 'cr shrink', len(keep), 'delete', len(dele), 'of cand', len(cand))
if __name__ == '__main__':
    a, lg, _ = parse_args(sys.argv[1:]); main(a[0], a[1], a[2], lg)

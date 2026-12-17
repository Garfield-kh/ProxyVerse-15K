#!/usr/bin/env python3
"""extra_fix.py SCENE_IN KEY DET.json VLM.jsonl SCENE_OUT [--log LOG.json] (extra_v40; rules + sensors + Qwen, no checker model)
Two classes of "things that should not be there"; when in doubt, no change:
E1 extra buildings (building/house units: multi-box objects per part, single-part / poly objects as a whole)
  pre-filter (extra_det evidence): photo + fused depth SUP+THRU>=150, THRU>=3*SUP, photo segmentation building fraction (building+wall)/(building+wall+vegetation+terrain+sky+road+sidewalk) <0.25;
  per 1 m layer v=SUP-THRU; the bottom-up prefix-sum maximum is the "evidence top" ztop* (maximum best);
  - Qwen answers no_building in both views: best<50 or ztop*-zb<3 m -> delete the unit; otherwise lower to ztop* (there is a building below; only the excess on top is cut)
  - Qwen answers building in both views -> unchanged
  - otherwise (disagreement / single view / no view) -> unchanged (r5: gold check 0364/0410 showed wrong lowering without a view; this branch removed)
  r2/r3: building units that fail the photo building fraction < 0.25 but have SUP+THRU>=150 and THRU>=3*SUP -> lowered only, never deleted;
     from r3 this path counts only "sky" votes: per layer v=SUP-sky, the prefix-sum maximum is the new top; lowered only if sky votes above the new top are >=100 and >=3x SUP
     (see-through of "photo building surface behind the box" is mostly a position offset, not a missing building; a tall building in 0259 was wrongly lowered -> fixed in r3)
     r4: adds Qwen -- only the part to be cut (new top to original top) is projected; lowered only if both views answer no_building (offset tall building in 0228 wrongly lowered -> r4)
E2 white boxes (src=street_box_v1, STREET_BOX v1 boxes for "unexplained LiDAR structure on the sidewalk"; <=45 m from the trajectory) changed only when Qwen agrees in both views:
  car/bus_truck: box footprint covered >=0.3 by a GT vehicle box (any frame) or a vehicle object within 2 m -> delete (vehicle already present); otherwise unchanged (no vehicles made up)
  palm/tree: a tree/palm object within 3 m -> delete; otherwise unchanged
  pole_sign: one more question board/pole (both views agree): board -> sign board 0.25 m thick, width <=2.5 m (original height);
             pole -> delete if a pole/lamp/sign object is within 2 m, else replace with a 0.15 m thick pole (original height); disagreement -> unchanged
  nothing -> delete; person -> unchanged (r5)
  shelter/cabinet/barrier/building/other/unclear/disagreement -> unchanged
Writes .new then mv; rejects output == input; top-level extra_v40{stat, changes}."""
import os
import sys as _s; _s.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/extra_v40')); _s.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/extra_v40/lib'))
import json, sys, os, copy, re, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/lib')
import fp_lib as F
import vlm_extra_r5view as VX   # chain_v40
VEHC = re.compile(r'car|truck|bus|trailer|van|vehicle', re.I)
TREEC = re.compile(r'tree|palm', re.I)
POLEC = re.compile(r'pole|lamp|light|sign', re.I)

def bld_candidate(r):
    s = r['seg']; B = s.get('building', 0) + s.get('wall', 0); NB = sum(s.get(k, 0) for k in ('veg', 'terrain', 'sky', 'road', 'sidewalk'))
    return str(r['cat']).lower() in ('building', 'house') and r['sup'] + r['thru'] >= 150 and r['thru'] >= 3 * r['sup'] and B + NB >= 200 and B / (B + NB) < 0.25

def evid_top(r):
    v = np.array(r['Lsup'], float) - np.array(r['Lthru'], float)
    if not len(v): return 0.0, 0.0
    cs = np.cumsum(v); i = int(np.argmax(cs)); best = float(cs[i])
    return (best, float(i + 1)) if best > 0 else (best, 0.0)

def centers(S, rx, kind='parts'):
    out = []
    for o in S['objects']:
        if not rx.search(str(o.get('category', ''))): continue
        for p in (o.get('parts') or [])[:4]:
            if p.get('center') is not None: out.append(np.asarray(p['center'], float)[:2])
        for b in (o.get('boxes') or [])[:: max(1, len(o.get('boxes') or []) // 20)] if isinstance(o.get('boxes'), list) else []:
            if isinstance(b, dict) and b.get('center') is not None: out.append(np.asarray(b['center'], float)[:2])
    return np.array(out) if out else np.zeros((0, 2))

def near(C, xy, r): return bool(len(C)) and float(np.linalg.norm(C - xy, axis=1).min()) < r

def near3(S, rx, p, r):
    """An existing same-class entity within r m horizontally of the box with overlapping vertical range (not just the 2-D centre)."""
    xy = np.asarray(p['center'], float)[:2]; zb, zt = F.zbot(p), F.ztop(p)
    for o in S['objects']:
        if not rx.search(str(o.get('category', ''))) or o.get('src') == 'street_box_v1': continue
        for q in (o.get('parts') or []):
            if q.get('center') is None or q.get('size') is None: continue
            if np.linalg.norm(np.asarray(q['center'], float)[:2] - xy) < r and F.ztop(q) > zb + 0.3 and F.zbot(q) < zt - 0.3: return True
    return False

def del_ok(r):
    """Before a full delete: the lower half (layers below h/2) needs counter-evidence (SUP+THRU>=30 and THRU>=2*SUP), and real LiDAR hits must not dominate (no delete if LH>=50 and LH>=LT)."""
    Ls = np.asarray(r['Lsup'], float); Lt = np.asarray(r['Lthru'], float); m = max(1, int(np.ceil(len(Ls) / 2)))
    lo_s, lo_t = Ls[:m].sum(), Lt[:m].sum()
    if lo_s + lo_t < 30 or lo_t < 2 * lo_s: return False
    if r.get('LH', 0) >= 50 and r['LH'] >= r.get('LT', 0): return False
    return True

def set_top(p, zt):
    zb = F.zbot(p); p['size'] = [float(p['size'][0]), float(p['size'][1]), float(zt - zb)]; c = list(map(float, p['center'])); c[2] = float((zb + zt) / 2); p['center'] = c

def main():
    a = argparse.ArgumentParser(); a.add_argument('sin'); a.add_argument('key'); a.add_argument('det'); a.add_argument('vlm'); a.add_argument('sout'); a.add_argument('--log', default=''); A = a.parse_args()
    if os.path.realpath(A.sout) == os.path.realpath(A.sin): raise SystemExit('refuse: output == input')
    for pth in (A.det, A.vlm, A.log):
        if pth and os.path.realpath(pth) == os.path.realpath(A.sin): raise SystemExit('refuse: det/vlm/log == input')
    if A.log and os.path.realpath(A.log) == os.path.realpath(A.sout): raise SystemExit('refuse: log == output')
    import hashlib
    raw = open(A.sin, 'rb').read(); SHA = hashlib.sha256(raw).hexdigest(); had_nan = (b'NaN' in raw) or (b'Infinity' in raw)
    S = json.loads(raw); DD = json.load(open(A.det)); R = DD['rows']
    if DD.get('scene_sha') != SHA or DD.get('key') != A.key: raise SystemExit('det is for another scene/key')
    V = {}
    if os.path.exists(A.vlm):
        for l in open(A.vlm):
            if l.strip():
                r = json.loads(l)
                if r.get('scene_sha') != SHA: raise SystemExit('vlm result is for another scene (sha)')
                if r['uid'] in V: raise SystemExit('duplicate uid in vlm')
                V[r['uid']] = r
    import collections as _C
    _cnt = _C.Counter(o.get('id') for o in S['objects']); DUP = {i for i, n in _cnt.items() if n > 1}   # 79/178 segments in v6 contain duplicate ids (mostly ground polys): objects with duplicate ids are never changed
    O = {o['id']: o for o in S['objects'] if o.get('id') not in DUP}
    CV = centers(S, VEHC); CT = centers(S, TREEC); CP = centers(S, POLEC)
    stat = dict(bld_del=0, bld_cut=0, bld_keep=0, sbox_del=0, sbox_slab=0, sbox_pole=0, sbox_keep=0); ch = []
    delparts = {}; delobj = set()
    for r in R:
        o = O.get(r['id'])
        if o is None: continue
        q = V.get(r['uid'], {}); ans = q.get('ans', 'none')
        if o.get('src') == 'street_box_v1':
            if r['uid'] not in V or len(o.get('parts') or []) != 1 or r.get('pidx') is not None: continue   # only single-part boxes are supported
            p = o['parts'][0]; xy = np.asarray(p['center'], float)[:2]; act = None
            if ans in ('car', 'bus_truck'):
                if r['vcov'] >= 0.3 or near(CV, xy, 2.0): act = 'del'
            elif ans in ('palm', 'tree'):
                if near3(S, TREEC, p, 3.0): act = 'del'
            elif ans == 'pole_sign':
                pk = q.get('pole_kind')
                if pk == 'board': act = 'slab'
                elif pk == 'pole': act = 'del' if near3(S, POLEC, p, 2.0) else 'pole'
            elif ans == 'nothing': act = 'del'   # r5: person is not deleted (gold 4292: one box was a pedestrian walking past a wall; answer person but the box is the wall)
            if act == 'del': delobj.add(o['id']); stat['sbox_del'] += 1
            elif act == 'slab':
                s = list(map(float, p['size'])); j = 0 if s[0] >= s[1] else 1
                s[j] = min(s[j], 2.5); s[1 - j] = 0.25; p['size'] = s; o['category'] = 'sign'
                o['boxes'] = [dict(frame=-1, center=p['center'], size=s, R=p.get('R'))]; stat['sbox_slab'] += 1
            elif act == 'pole':
                zb_, zt_ = F.zbot(p), F.ztop(p); c = [float(p['center'][0]), float(p['center'][1]), float((zb_ + zt_) / 2)]
                o['parts'] = [dict(shape='cyl', role='pole', center=c, size=[0.15, 0.15, float(zt_ - zb_)], R=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], axis=2, rgb=[0.3, 0.3, 0.32])]
                o['category'] = 'pole'; o['boxes'] = [dict(frame=-1, center=c, size=[0.15, 0.15, float(zt_ - zb_)], R=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])]; stat['sbox_pole'] += 1
            else: stat['sbox_keep'] += 1
            ch.append(dict(uid=r['uid'], cls='sbox', ans=ans, pole_kind=q.get('pole_kind'), act=act or 'keep', vcov=r['vcov'], msem=r.get('msem')))
            continue
        cand = bld_candidate(r)
        cut_only = (not cand) and str(r['cat']).lower() in ('building', 'house') and r['sup'] + r['thru'] >= 150 and r['thru'] >= 3 * r['sup']
        if not cand and not cut_only: continue
        best, ztop_rel = evid_top(r); zb = r['zb']; h = r['h']; act = 'keep'; nz = None
        if cut_only:   # r4: sky votes set the new top (vlm_extra.skycut), and lowered only if Qwen answers no_building in both views for the part to be cut
            zc = VX.skycut(r)
            if zc is not None and ans == 'no_building' and q.get('mode') == 'cut' and abs((q.get('cut_top') or -1e9) - (zb + zc)) < 0.02: act = 'cut'; nz = zb + zc; ztop_rel = zc
        elif ans == 'no_building' and q.get('mode') == 'bld':
            if best < 50 or ztop_rel < 3:
                act = 'del'   # chain_v40 r5gate: relaxed r5 gate; lower-half counter-evidence / LiDAR non-dominance not required
            elif ztop_rel < h - 0.5: act = 'cut'; nz = zb + ztop_rel
        if act == 'del':
            if r.get('pidx') is not None: delparts.setdefault(o['id'], set()).add(int(r['pidx']))
            else: delobj.add(o['id'])
            stat['bld_del'] += 1
        elif act == 'cut':
            if r.get('pidx') is not None: set_top(o['parts'][int(r['pidx'])], nz)
            elif o.get('poly'):   # prism top = max(z)+height; no change if the new height < 0.5 m
                hz = float(nz - np.asarray(o['poly'], float)[:, 2].max())
                if hz >= 0.5: o['height'] = hz; o.pop('boxes', None) if not isinstance(o.get('boxes'), list) else o.__setitem__('boxes', [b for b in o['boxes'] if not (isinstance(b, dict) and b.get('frame') == -1)])
                else: act = 'keep'
            elif o.get('parts') and len(o['parts']) == 1: set_top(o['parts'][0], nz)
            elif o.get('parts'): set_top(o['parts'][0], nz)
            else: act = 'keep'
            if act == 'cut': stat['bld_cut'] += 1; o['_touched'] = 1
        if act == 'keep': stat['bld_keep'] += 1
        ch.append(dict(uid=r['uid'], cls='bld' if cand else 'bld_cutonly', ans=ans, act=act, best=round(best, 1), h=h, new_h=round(ztop_rel, 1) if act == 'cut' else None, sup=r['sup'], thru=r['thru'], dtraj=r['dtraj']))
    out = []
    for o in S['objects']:
        if o.get('id') in DUP: out.append(o); continue
        if o['id'] in delobj: continue
        if o['id'] in delparts:
            ps = [p for j, p in enumerate(o['parts']) if j not in delparts[o['id']]]
            if not ps: continue
            o['parts'] = ps; o['_touched'] = 1
        if o.pop('_touched', 0) and o.get('parts') and isinstance(o.get('boxes'), list):
            o['boxes'] = [F.obj_bbox(o['parts'])]
        out.append(o)
    S['objects'] = out
    S['extra_v40'] = dict(stat=stat, deleted_objects=sorted(delobj), deleted_parts={k: sorted(v) for k, v in delparts.items()})
    os.makedirs(os.path.dirname(os.path.abspath(A.sout)), exist_ok=True)
    try: txt = json.dumps(S, allow_nan=False)
    except ValueError:   # the input itself has NaN (waymo_1024360...): allowed only when the input already had NaN, otherwise rejected
        if not had_nan: raise SystemExit('refuse: NaN introduced')
        txt = json.dumps(S)
    open(A.sout + '.new', 'w').write(txt); os.replace(A.sout + '.new', A.sout)
    if A.log: json.dump(dict(stat=stat, changes=ch), open(A.log + '.new', 'w'), indent=0, ensure_ascii=False); os.replace(A.log + '.new', A.log)
    print(A.key, stat)

if __name__ == '__main__': main()

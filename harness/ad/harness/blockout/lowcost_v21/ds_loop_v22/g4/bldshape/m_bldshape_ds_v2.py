#!/usr/bin/env python
"""m_bldshape_ds_v2 (FREEZE6-3) = m_bldshape_ds + TRIM: a matching single-box block is first cut back to its LiDAR-supported
  section (largest run of supported 2 m bins along the long axis, 1-bin gaps bridged, +1 m each end); kept if that section is >= 6 m long,
  else the block is rejected as before (multi-part blocks: rejected). 1085: the 112 m slab keeps its supported 14 m end (real building, photo f158).
Base rule (m_bldshape_ds, FINAL_c BLD shape guard; added after the ~112 m slab in 1085).
General rule, no scene ids, gold never read (DS input boundary active). Applies to NEW or RESTORED building blocks only:
  ids 'bldrb_*' (m_bldrebuild_ds fp/run/far/keep) + ids restored/new in the BLDKEEP kp_log (--kplog).
Reject a block (and its '<id>_roof*' planes) when ALL hold:
  dpath <= 15 m (footprint to camera path)  AND  L >= 60 m  AND  (L/W >= 8 OR W < 8 m)  AND  LiDAR facade support cov < 0.2
  (cov = share of 2 m bins along the long axis with >= 3 camera-agreed structure returns, bldshape_lib.metrics).
Calibrated on gold v3.1b (32 keys, 427 buildings, g4/bldshape/calib_gold.tsv): 0 gold buildings match; the nearest gold thin-long
low-support building is at 16.2 m (0469 canopy_roof_2), so D_NEAR=15 is below every gold case (not stricter than gold).
CLI: m_bldshape_ds.py --in scene.json --out DIR --key K [--kplog kp_log.json]  -> DIR/scene.json + DIR/shape_log.json"""
import os
if __name__ == '__main__':
    import sys as _s
    _s.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _b
    _b.activate()
import argparse, json, os, sys
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, f'{D}/g4/bldrb/frozen_R5'); sys.path.insert(0, f'{D}/g4/bldshape')
import m_bldrebuild_ds as RB, bldshape_lib_v2 as BS
import math, copy, numpy as np
TRIM_MIN = 6.0

def trim(o, SP):
    """cut a single-box block back to its supported section; returns new object or None"""
    P = o.get('parts') or []; Bx = o.get('boxes') or []
    if len(P) != 1 or len(Bx) > 1 or P[0].get('shape') != 'box': return None
    fp, zb, top = BS.footprint(o); L, W, u = BS.obb(fp)
    Y = SP.b(fp.buffer(2.0), min(zb, top - 3.0) + 1.0, top + 2.0)
    if not len(Y): return None
    c0 = np.asarray(fp.centroid.coords[0]); pu = Y[:, :2] @ u - c0 @ u
    nb = max(1, int(math.ceil(L / BS.BIN))); h, ed = np.histogram(pu, bins=nb, range=(-L / 2 - 1, L / 2 + 1)); sup = h >= BS.NB
    best = None; i = 0
    while i < nb:
        if not sup[i]: i += 1; continue
        j = i
        while j + 1 < nb and (sup[j + 1] or (j + 2 < nb and sup[j + 2])): j += 1 if sup[j + 1] else 2
        if best is None or ed[j + 1] - ed[i] > best[1] - best[0]: best = (ed[i], ed[j + 1])
        i = j + 1
    if best is None: return None
    a = max(-L / 2, best[0] - 1.0); b = min(L / 2, best[1] + 1.0)
    if b - a < TRIM_MIN: return None
    o2 = copy.deepcopy(o); sh = u * ((a + b) / 2.0)
    for q in o2['parts'] + o2.get('boxes', []):
        R = np.asarray(q.get('R', np.eye(3)), float); ax = int(np.argmax([abs(R[:2, 0] @ u), abs(R[:2, 1] @ u)]))
        q['size'] = list(map(float, q['size'])); q['size'][ax] = float(b - a)
        q['center'] = [float(q['center'][0] + sh[0]), float(q['center'][1] + sh[1])] + [float(x) for x in q['center'][2:]]
    pv = o2.get('provenance')
    if isinstance(pv, dict): pv['shape_trim'] = dict(L0=round(L, 1), L=round(b - a, 1), guard='m_bldshape_ds_v2')
    return o2
D_NEAR = float(os.environ.get('BS_DNEAR', 15.0)); L_MIN = 60.0; AR_MIN = 8.0; W_MAX = 8.0; COV_MIN = 0.2
ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--key', required=True); ap.add_argument('--kplog', default='')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
S = json.load(open(a.inp)); cams = BS.cams_of(S); SP = RB.SemPts(a.key)
cand = set()
if a.kplog and os.path.exists(a.kplog):
    kl = json.load(open(a.kplog))
    for r in (kl.get('restored') or []) + (kl.get('new') or []):
        if isinstance(r, dict) and 'id' in r: cand.add(str(r['id']))
log = dict(key=a.key, inp=a.inp, rule=dict(D_NEAR=D_NEAR, L_MIN=L_MIN, AR_MIN=AR_MIN, W_MAX=W_MAX, COV_MIN=COV_MIN), checked=[], rejected=[])
rej = set(); trimmed = {}
for o in S['objects']:
    if o.get('category') not in ('building', 'house', 'facade'): continue
    i = str(o.get('id'))
    if not (i.startswith('bldrb_') or i in cand): continue
    try:
        m = BS.metrics(o, SP, cams)
    except Exception as e:
        log.setdefault('metric_err', []).append(f'{i}: {e}'[:120]); continue
    if m is None: continue
    m['id'] = i; log['checked'].append(m)
    if 0 <= m['dpath'] <= D_NEAR and m['L'] >= L_MIN and (m['AR'] >= AR_MIN or m['W'] < W_MAX) and m['cov'] < COV_MIN:
        try: t = trim(o, SP)
        except Exception: t = None
        if t is not None: trimmed[i] = t; m['trim_L'] = round(BS.obb(BS.footprint(t)[0])[0], 1); log.setdefault('trimmed', []).append(m); continue
        rej.add(i); log['rejected'].append(m)
if trimmed: S['objects'] = [trimmed.get(str(o.get('id')), o) for o in S['objects']]
if rej:
    S['objects'] = [o for o in S['objects'] if not (str(o.get('id')) in rej or any(str(o.get('id', '')).startswith(r + '_roof') for r in rej))]
log['n_rej'] = len(rej); log['n_trim'] = len(trimmed); log['changed'] = bool(rej or trimmed)
json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/shape_log.json', 'w'), indent=1)
print(json.dumps(dict(key=a.key, n_checked=len(log['checked']), n_rej=len(rej), rej=sorted(rej), n_trim=len(trimmed), trim=sorted(trimmed))))

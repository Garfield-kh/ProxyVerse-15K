"""gt_extra.py (GATE-RELAND GT1): geomchk-side extras for accept_gt.py.  Frozen detector code imported read-only.
  python gt_extra.py KEY BASE CAND OUT.json [--no_d12b] [--single]
  touched   : non-ground object ids in CAND whose geometry differs from BASE (or new), or whose ground support (ground raster z under
              the lowest part, max over 5 footprint points) changed by > 0.10 m (a ground swap 'touches' what stands on it).
  rebuilt   : ground object ids in CAND that are new or geometrically changed vs BASE.
  ground ids: D42_74 / D45 / D46 / EDGE_POKE (pairs a,b) / D77 hit ids in CAND (and BASE), same calls as accept.py CHK.
  d12b      : frozen D12b v2 (g4/treecrown/d12b_v2_frozen) flagged ids for BASE and CAND."""
import json, sys, os, hashlib
import numpy as np
from pathlib import Path
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22'); H = D + '/harness_gold_v3'
MOD = H + '/gate/final121_v2/modules'; C7 = H + '/gate/C7'; MAPD = Path(D + '/g4/g12/mods/ground_inputs/map')
F16 = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
sys.path.insert(0, MOD); sys.path.insert(0, C7); sys.path.insert(0, F16)
import _w1_ground as W
a = [x for x in sys.argv[1:] if not x.startswith('--')]
key, bp, cp, out = a[:4]
single = '--single' in sys.argv
B = json.load(open(bp)); C = json.load(open(cp))


def sig(o):
    o2 = {k: v for k, v in o.items() if k not in ('provenance', 'notes', 'meta', 'lane', 'tag')}
    return hashlib.sha1(json.dumps(o2, sort_keys=True, default=str).encode()).hexdigest()


def is_g(o):
    try:
        return bool(W.is_ground(o))
    except Exception:
        return False


res = dict(key=key)
if not single:
    import f16_ground as FG
    G = FG.G
    bs = {str(o.get('id')): sig(o) for o in B['objects']}
    Rb = G.Raster(dict(B, objects=[o for o in B['objects'] if is_g(o)]), res=0.25)
    Rc = G.Raster(dict(C, objects=[o for o in C['objects'] if is_g(o)]), res=0.25)
    touched, rebuilt, sup = [], [], []
    for o in C['objects']:
        i = str(o.get('id')); ch = bs.get(i) != sig(o)
        if is_g(o):
            if ch:
                rebuilt.append(i)
            continue
        if ch:
            touched.append(i); continue
        ps = [p for p in o.get('parts') or [] if 'center' in p and 'size' in p]
        if not ps:
            continue
        lo = min(ps, key=lambda p: p['center'][2] - abs(p['size'][2]) / 2)
        cx, cy = lo['center'][:2]; hx, hy = abs(lo['size'][0]) / 2, abs(lo['size'][1]) / 2
        q = np.array([[cx, cy], [cx - hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy], [cx + hx, cy - hy]])
        zb, zc = np.nanmax(Rb.ground_z(q)), np.nanmax(Rc.ground_z(q))
        if np.isfinite(zb) and np.isfinite(zc) and abs(zc - zb) > 0.10 or (np.isfinite(zb) != np.isfinite(zc)):
            touched.append(i); sup.append(i)
    res.update(touched=touched, n_support_changed=len(sup), rebuilt=rebuilt)
# ground hit ids (same detector calls as accept.py CHK)
import m_ground_tri as T, m_ground_z as Z, m_edge_poke as P, m_slab_thin as S, terrain_inside_drivable as D77
for lab, sc in (('cand', C),) if single else (('base', B), ('cand', C)):
    o = {}
    o['D42_74'] = [h.get('id') for h in T.detect(sc)]
    o['D45'] = [h.get('id') for h in Z.detect(sc, dict(key=key))]
    st = S.steep_plates(sc, S.lidar(key)) if hasattr(S, 'steep_plates') else S.steep_ground_grouped(sc, S.lidar(key))
    o['D46'] = [h.get('id') for h in st]
    pk = P.detect(sc, keep=0); o['EDGE_POKE_n'] = pk['EDGE_POKE']; o['EDGE_POKE_pairs'] = [[h.get('a'), h.get('b')] for h in pk['hits']]
    mp = MAPD / (key + '.json'); o['D77'] = None
    if mp.exists():
        gt = json.loads(mp.read_text())
        if gt.get('regions', {}).get('drivable_area'):
            d = D77.detect(sc, gt, B); o['D77'] = [x.get('id') for x in d.get('items', [])]; o['D77_n'] = d['n']
    res['g_' + lab] = o
if '--no_d12b' not in sys.argv:
    sys.path.insert(0, D + '/harness_gold_v3/ds/fill'); sys.path.insert(0, D + '/g4/treecrown/d12b_v2_frozen')
    import m_fill_ds as F
    import d12b2
    for lab, sc in (('cand', C),) if single else (('base', B), ('cand', C)):
        try:
            Cx = F.MP.Ctx(sc, key); fl, det = d12b2.env_flags_b2(sc, Cx, key, detail=True)
            res['d12b_' + lab] = [list(map(str, x)) if isinstance(x, (list, tuple)) else [str(x)] for x in fl]
            res['d12_env_' + lab] = len(det)
        except Exception as e:
            res['d12b_' + lab] = None; res['d12b_err_' + lab] = repr(e)[:400]
json.dump(res, open(out, 'w'), default=str)
print('gt_extra done', key, {k: (len(v) if isinstance(v, list) else v) for k, v in res.items() if not isinstance(v, dict)})

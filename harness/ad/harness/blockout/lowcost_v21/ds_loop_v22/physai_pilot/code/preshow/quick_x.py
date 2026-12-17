"""[preshow copy of quick_x.py: source harness_gold_v3/ds/gr5v3camgf4/mods/quick_chk_ds.py; only change = D77 wrapped in try;
without an official map (physai, source_kind not official) D77=None / D77_status=NOT_EVALUATED_NOMAP is recorded (no official map -> D77 not evaluated) instead of crashing the whole run.]
quick_chk_ds.py KEY SCENE BASE_SCENE : DS copy of gold GR5/quick_chk.py (absolute ground checks, one json line), same detectors
(final121_v2 m_ground_tri D42/D74, m_ground_z D45, m_slab_thin D46 grouped, m_edge_poke, C7 terrain_inside_drivable D77) imported from the
harness_gold_v3 archive copies.  D77 GT = DS copy of the official map (g4/g12/mods/ground_inputs/map), category source = BASE_SCENE, exactly
as G14 accept.py (gold read GM/C7 derived masks / GM/C6 gold base); Waymo without an official drivable polygon -> D77 None."""
import json, sys, os
from collections import Counter
H = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3')
sys.path.insert(0, f'{H}/gate/final121_v2/modules'); sys.path.insert(0, f'{H}/gate/C7')
import m_ground_tri as T, m_ground_z as Z, m_edge_poke as P, m_slab_thin as S, terrain_inside_drivable as D77
MAPD = os.path.dirname(H) + '/g4/g12/mods/ground_inputs/map'
key, p, base = sys.argv[1], sys.argv[2], sys.argv[3]
sc = json.load(open(p)); out = dict(key=key)
mine = lambda i: str(i).startswith('gr1_') or '~t' in str(i)
t = T.detect(sc); out['D42_74'] = dict(Counter(h['kind'] for h in t)); out['D42_74_n'] = len(t); out['D42_ids'] = [h['id'] for h in t][:40]
z = Z.detect(sc, dict(key=key)); out['D45'] = len(z); out['D45_hits'] = ([h for h in z if mine(h['id'])] + [h for h in z if not mine(h['id'])])[:12]
st = S.steep_plates(sc, S.lidar(key)) if hasattr(S, 'steep_plates') else S.steep_ground_grouped(sc, S.lidar(key))
out['D46'] = len(st); out['D46_hits'] = [dict(id=h.get('id'), xy=h.get('xy'), slope=h.get('slope'), rise=h.get('rise')) for h in ([h for h in st if mine(h.get('id'))] + [h for h in st if not mine(h.get('id'))])[:12]]
pk = P.detect(sc, keep=8); out['poke'] = pk['EDGE_POKE']; out['poke_area'] = pk.get('EDGE_POKE_AREA'); out['poke_hits'] = pk['hits'][:6]
mp = f'{MAPD}/{key}.json'; out['D77'] = None; out['D77_status'] = 'NO_MAP_COPY'
if os.path.exists(mp):
    gt = json.load(open(mp))
    if gt.get('regions', {}).get('drivable_area'):
        try:
            d = D77.detect(sc, gt, json.load(open(base))); out['D77'] = d['n']; out['D77_area'] = round(d['area_m2'], 3); out['D77_status'] = 'official'
        except ValueError as e:
            out['D77_status'] = 'NOT_EVALUATED_NOMAP'; out['D77_err'] = str(e)[:160]
    else:
        out['D77_status'] = 'MISSING_GT_POLYGON'
out['abs_total'] = out['D42_74_n'] + out['D45'] + out['D46'] + out['poke'] + (out['D77'] or 0)
print(json.dumps(out, default=str))

"""quick absolute ground checks: D42/D74 (m_ground_tri), D45 (m_ground_z), D46 (m_slab_thin grouped), poke, D77 -> one json line"""
import os
import json, sys
from collections import Counter
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'))
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/GM/C7'))
import m_ground_tri as T, m_ground_z as Z, m_edge_poke as P, m_slab_thin as S, terrain_inside_drivable as D77
key, p = sys.argv[1], sys.argv[2]
sc = json.load(open(p)); out = dict(key=key)
t = T.detect(sc); out['D42_74'] = dict(Counter(h['kind'] for h in t)); out['D42_ids'] = [h['id'] for h in t][:40]
z = Z.detect(sc, dict(key=key)); out['D45'] = len(z); mine = lambda i: str(i).startswith('gr1_') or '~t' in str(i); out['D45_hits'] = ([h for h in z if mine(h['id'])] + [h for h in z if not mine(h['id'])])[:12]
st = S.steep_plates(sc, S.lidar(key)) if hasattr(S, 'steep_plates') else S.steep_ground_grouped(sc, S.lidar(key))
out['D46'] = len(st); out['D46_hits'] = [dict(id=h.get('id'), xy=h.get('xy'), slope=h.get('slope'), rise=h.get('rise')) for h in ([h for h in st if mine(h.get('id'))] + [h for h in st if not mine(h.get('id'))])[:12]]
pk = P.detect(sc, keep=8); out['poke'] = pk['EDGE_POKE']; out['poke_hits'] = pk['hits'][:6]
d = D77.run(p, key); out['D77'] = d['n']; out['D77_area'] = round(d['area_m2'], 3); out['D77_items'] = [(i['id'], round(i['area_m2'], 4)) for i in d['items'] if str(i['id']).startswith('gr1_')][:20]; out['D77_old_n'] = sum(1 for i in d['items'] if not str(i['id']).startswith('gr1_'))
print(json.dumps(out))

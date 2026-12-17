

import json, sys
from collections import Counter
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'))
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/C7'))
import m_ground_tri as T, m_ground_z as Z, m_edge_poke as P, m_slab_thin as S, terrain_inside_drivable as D77
key, p = sys.argv[1], sys.argv[2]
sc = json.load(open(p)); out = dict(key=key)
t = T.detect(sc); out['D42_74'] = dict(Counter(h['kind'] for h in t)); out["D42_ids"] = [h["id"] for h in t]
z = Z.detect(sc, dict(key=key)); out['D45'] = len(z); out["D45_hits"] = z
st = S.steep_plates(sc, S.lidar(key)) if hasattr(S, 'steep_plates') else S.steep_ground_grouped(sc, S.lidar(key))
out['D46'] = len(st); out['D46_hits'] = [dict(id=h.get('id'), xy=h.get('xy'), slope=h.get('slope'), rise=h.get('rise')) for h in st]
pk = P.detect(sc, keep=8); out['poke'] = pk['EDGE_POKE']; out["poke_hits"] = pk["hits"]
d = D77.run(p, key, gt_path=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods/ground_inputs/map/') + key + '.json', source_path=(sys.argv[3] if len(sys.argv) > 3 else None)); out['D77'] = d['n']; out['D77_area'] = round(d['area_m2'], 3); out['D77_items'] = [(i['id'], round(i['area_m2'], 4)) for i in d["items"]]
print(json.dumps(out))

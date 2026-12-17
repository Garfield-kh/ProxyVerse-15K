import json, os, pickle, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lpad import P, LB, LBS
R = f'{P}/data/nuscenes/trainval'
M = f'{R}/v1.0-trainval'
J = lambda n: json.load(open(f'{M}/{n}.json'))
want = set(open(f'{LBS}/list_nuscenes.txt').read().split())
scenes = {s['name']: s for s in J('scene') if s['name'] in want}
s_tok = {s['token']: n for n, s in scenes.items()}
samples = {s['token']: s for s in J('sample') if s['scene_token'] in s_tok}
cs = {c['token']: c for c in J('calibrated_sensor')}
ep = {e['token']: e for e in J('ego_pose')}
sens = {s['token']: s['channel'] for s in J('sensor')}
cat = {c['token']: c['name'] for c in J('category')}
attr = {a['token']: a['name'] for a in J('attribute')}
inst = {i['token']: i for i in J('instance')}
print('tables', len(scenes), len(samples), flush=True)
by = defaultdict(lambda: dict(cams=[], lids=[], anns=defaultdict(list)))
for r in J('sample_data'):
    if r['sample_token'] not in samples:
        continue
    ch = sens[cs[r['calibrated_sensor_token']]['sensor_token']]
    if ch not in ('CAM_FRONT', 'LIDAR_TOP'):
        continue
    sc = s_tok[samples[r['sample_token']]['scene_token']]
    c, e = (cs[r['calibrated_sensor_token']], ep[r['ego_pose_token']])
    d = dict(ts=r['timestamp'], file=r['filename'], key=r['is_key_frame'], sample=r['sample_token'], ego_q=e['rotation'], ego_t=e['translation'], cs_q=c['rotation'], cs_t=c['translation'], K=c.get('camera_intrinsic'), W=r['width'], H=r['height'])
    by[sc]['cams' if ch == 'CAM_FRONT' else 'lids'].append(d)
print('sample_data done', flush=True)
for a in J('sample_annotation'):
    if a['sample_token'] not in samples:
        continue
    sc = s_tok[samples[a['sample_token']]['scene_token']]
    by[sc]['anns'][a['instance_token']].append(dict(ts=samples[a['sample_token']]['timestamp'], sample=a['sample_token'], t=a['translation'], s=a['size'], q=a['rotation'], npts=a['num_lidar_pts'] + a['num_radar_pts'], vis=a['visibility_token'], attr=[attr[x] for x in a['attribute_tokens']]))
os.makedirs(f'{LBS}/_nus_index', exist_ok=True)
for sc, d in by.items():
    d['cams'].sort(key=lambda x: x['ts'])
    d['lids'].sort(key=lambda x: x['ts'])
    anns = {}
    for it, lst in d['anns'].items():
        lst.sort(key=lambda x: x['ts'])
        anns[it] = dict(cls=cat[inst[it]['category_token']], boxes=lst)
    pickle.dump(dict(cams=d['cams'], lids=d['lids'], anns=anns, sample_ts={k: s['timestamp'] for k, s in samples.items() if s_tok[s['scene_token']] == sc}), open(f'{LBS}/_nus_index/{sc}.pkl', 'wb'))
print('scenes', len(by), flush=True)

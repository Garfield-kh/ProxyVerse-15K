
import json
from _class_io_ds import ds_file, label_files

def gt_riders(k, staging):
    fs = label_files(staging, k)
    out = {}
    if not fs:
        return out
    for o in json.loads(fs[0].read_text()):
        c = str(o.get('cls', '')).lower()
        fr = [t['f'] for t in o.get('track', []) if 'cycle.with_rider' in t.get('attr', [])] if 'cycle' in c else [t['f'] for t in o.get('track', [])] if c == 'cyclist' else []
        if fr:
            out[str(o.get('src_id') or o.get('id'))] = dict(frames=fr, H=max((t['size'][2] for t in o['track'])), cls=c)
    return out

def has_rider(o):
    lp = o.get('lparts')
    if lp:
        return any((str(p.get('role', '')) in ('head', 'torso') or str(p.get('role', '')).startswith('rider') for p in lp))
    if o.get('parts'):
        return any((str(p.get('role', '')).startswith('rider') for p in o['parts']))
    return max((b['size'][2] for b in o['boxes'])) > 1.2

def scan(k, sj, staging):
    return scan_scene(k, json.loads(ds_file(sj).read_text()), staging)

def scan_scene(k, S, staging):
    g = gt_riders(k, staging)
    miss = []
    n = 0
    for o in S['objects']:
        if o.get('category') not in ('motorcycle', 'bicycle', 'cyclist'):
            continue
        sid = str(o.get('v03_entity') or o['id']).split(':')[-1]
        if sid not in g:
            continue
        n += 1
        if not has_rider(o):
            miss.append(dict(id=o['id'], cat=o['category'], n_rider_frames=len(g[sid]['frames']), gtH=round(g[sid]['H'], 2), H=round(max((b['size'][2] for b in o['boxes'])), 2)))
    return dict(key=k, n_rider_gt=n, n_miss=len(miss), miss=miss)

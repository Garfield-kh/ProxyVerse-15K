"""GM5 class (2) detector: two-wheeler whose GT says it carries a rider (nuScenes attr cycle.with_rider / Waymo cls cyclist)
but the scene object draws no rider (vehicle_tmpl lparts without rider parts; generic bike template draws a rider only if box H>1.2).
usage: python det_rider.py [scene_json_override_map.json] -> prints jsonl per scene; summary at end."""
import json, glob, os, sys
R = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2')
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
RIDER_ROLES = {'rider', 'rider_torso', 'rider_head', 'rider_leg', 'rider_arm'}

def gt_riders(k):
    fs = glob.glob(f'{ST}/{k}/materials/labels/*/objects_gt.json')
    out = {}
    if not fs: return out
    for o in json.load(open(fs[0])):
        c = str(o.get('cls', '')).lower()
        fr = [t['f'] for t in o.get('track', []) if 'cycle.with_rider' in t.get('attr', [])] if 'cycle' in c else \
             ([t['f'] for t in o.get('track', [])] if c == 'cyclist' else [])
        if fr:
            out[str(o.get('src_id') or o.get('id'))] = dict(frames=fr, H=max(t['size'][2] for t in o['track']), cls=c)
    return out

def has_rider(o):
    lp = o.get('lparts')
    if lp:
        return any(str(p.get('role', '')) in ('head', 'torso') or str(p.get('role', '')).startswith('rider') for p in lp)
    if o.get('parts'):
        return any(str(p.get('role', '')).startswith('rider') for p in o['parts'])
    return max(b['size'][2] for b in o['boxes']) > 1.2

def scan(k, sj):
    S = json.load(open(sj)); g = gt_riders(k); miss = []; n = 0
    for o in S['objects']:
        if o.get('category') not in ('motorcycle', 'bicycle', 'cyclist'): continue
        sid = str(o.get('v03_entity') or o['id']).split(':')[-1]
        if sid not in g: continue
        n += 1
        if not has_rider(o):
            miss.append(dict(id=o['id'], cat=o['category'], n_rider_frames=len(g[sid]['frames']), gtH=round(g[sid]['H'], 2),
                             H=round(max(b['size'][2] for b in o['boxes']), 2)))
    return dict(key=k, n_rider_gt=n, n_miss=len(miss), miss=miss)

if __name__ == '__main__':
    ov = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}
    tot = dict(scenes=0, scenes_hit=0, riders=0, miss=0)
    for f in sorted(glob.glob(f'{R}/CANDIDATE/*/inputs.json')):
        d = json.load(open(f)); k = d['key']; sj = ov.get(k) or d.get('new')
        r = scan(k, sj); print(json.dumps(r))
        tot['scenes'] += 1; tot['riders'] += r['n_rider_gt']; tot['miss'] += r['n_miss']; tot['scenes_hit'] += r['n_miss'] > 0
    print('SUMMARY', json.dumps(tot))

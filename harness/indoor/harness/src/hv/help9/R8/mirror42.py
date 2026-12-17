# mirror42.py WINLIST OUT.json : W404 (mirror40 logic) on the published base scene of every window (base41), fixed copy -> e41w/m/WIN/
#  (scene.json with the mirror-person frames dropped, base.txt, items.json). Published dirs are never written.
import sys, json, os, numpy as np
sys.path.insert(0, os.environ['V2B_HV'] + '/help9/d41'); import base41
from importlib.machinery import SourceFileLoader
def seg_box(c, p, C, R, hs):
    a = (c - C) @ R; b = (p - C) @ R; d = b - a; t0, t1 = 0., 1.
    for i in range(3):
        if abs(d[i]) < 1e-9:
            if abs(a[i]) > hs[i]: return False
        else:
            u, v = (-hs[i] - a[i]) / d[i], (hs[i] - a[i]) / d[i]; u, v = min(u, v), max(u, v); t0, t1 = max(t0, u), min(t1, v)
            if t0 > t1: return False
    return True
res = []; O = os.environ.get('M42_OUT', os.environ['V2B_HV'] + '/e42w/n5m')   # R8 copy of d41 mirror41.py: output dir only
for w in [l.split()[0] for l in open(sys.argv[1]) if l.strip()]:
    b = base41.base(w)
    if not b: continue
    s = json.load(open(b + '/scene.json')); M = []
    for o in s['objects']:
        t = (str(o.get('category')) + ' ' + str(o['id']) + ' ' + str(o.get('name', ''))).lower()
        if 'mirror' not in t or str(o.get('category')) == 'wall': continue
        for p in o.get('parts') or []:
            if 'center' in p: M.append((o['id'], np.array(p['center'], float), np.array(p.get('R', np.eye(3)), float), np.array(p['size'], float) / 2 + .03))
    if not M: continue
    n = len(s['frames']); t0 = s['frames'][0]['t']; drop = {}; items = []
    for o in s['objects']:
        if o.get('category') != 'person': continue
        flag = np.zeros(n, bool); mid = {}
        for k, J in o['poses'].items():
            f = int(k)
            if not 0 <= f < n: continue
            J = np.asarray(J, float); c = np.asarray(s['frames'][f]['c2w'], float)[:3, 3]
            for mi, C, R, hs in M:
                if sum(seg_box(c, J[j], C, R, hs) for j in (0, 9, 15)) >= 2: flag[f] = True; mid[f] = mi; break
        st = None
        for i, v in enumerate(list(flag) + [False]):
            if v and st is None: st = i
            if not v and st is not None:
                if i - st >= 8:
                    e = dict(win=w, base=b, pid=o['id'], f=[st, i - 1], t=[round(t0 + st / 15, 2), round(t0 + (i - 1) / 15, 2)], mirror=mid[st]); res.append(e)
                    items.append(dict(fix='W404 drop mirror person', what=f"{o['id']} is behind mirror {mid[st]} (a mirror reflection recovered as a real person): drop these frames", t=e['t']))
                    drop.setdefault(o['id'], set()).update(range(st, i))
                st = None
    if drop:
        for o in s['objects']:
            if o['id'] in drop:
                o['poses'] = {k: v for k, v in o['poses'].items() if int(k) not in drop[o['id']]}; o['boxes'] = [x for x in o.get('boxes', []) if x['frame'] not in drop[o['id']]]
        s['objects'] = [o for o in s['objects'] if o.get('category') != 'person' or o['poses']]
        os.makedirs(f'{O}/{w}', exist_ok=True); json.dump(s, open(f'{O}/{w}/scene.json', 'w'))
        open(f'{O}/{w}/base.txt', 'w').write(b + '\n'); json.dump(items, open(f'{O}/{w}/items.json', 'w'), ensure_ascii=False, indent=0)
json.dump(res, open(sys.argv[2], 'w'), indent=0); print(len(res), 'runs', len({r['win'] for r in res}), 'windows')

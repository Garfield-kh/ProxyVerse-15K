import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
# static_n.py KEY : R8 batch final window scenes = build42c.py logic per key (rules unchanged): person-fixed scene (e42w/n6 pfix44 > n6m W404 > e18w)
#  + static fixes: W351 carve (e42w/n6c/KEY.carve.json, only windows where a camera centre was inside the old object >= 2 frames),
#  W382 (cut_opening/remove_pier/push_back from e42w/n6x/KEY.fix.json, windows overlapping the run, W391b camera pitch guard -.6..-.12). W381 open_front off.
#  Out e42w/n6f/WIN/{scene.json, items.json, base.txt} for every window of batch/wins/KEY.txt; batch/st/KEY/static.json.
import json, os, sys, numpy as np
k = sys.argv[1]; H = (V2B_HV); N = H + '/help9/R8/batch'; O = H + '/e42w/n6f'; C = H + '/e42w/n6c'; X = H + '/e42w/n6x'
NAME = {'cut_opening': 'W382 wall opening', 'remove_pier': 'W382 wall opening', 'push_back': 'W382 push wall back', 'doorway': 'W351 camera enters wall: open doorway', 'shrink': 'W351 camera enters furniture: shrink one side', 'shift': 'W351 camera enters furniture: shift'}
ws = [l.split()[0] for l in open(f'{N}/wins/{k}.txt') if l.strip()]
def tw(w): a, b = w.rsplit('_', 2)[1:]; return int(a), int(b)
def inside(o, Cc):
    hit = np.zeros(len(Cc), bool)
    for b in (o.get('parts') or o.get('boxes') or []):
        if 'center' not in b or b.get('frame', -1) not in (-1, None): continue
        R = np.asarray(b.get('R') or np.eye(3), float); q = (Cc - np.asarray(b['center'], float)) @ R; h = np.abs(np.asarray(b['size'], float)) / 2
        hit |= (np.abs(q) <= h).all(1)
    return hit
acts = []
if os.path.exists(f'{C}/{k}.carve.json'): acts += [dict(l, t=None, src=f'{C}/{k}.json') for l in json.load(open(f'{C}/{k}.carve.json'))]
if os.path.exists(f'{X}/{k}.fix.json'): acts += [dict(l, src=f'{X}/{k}.json') for l in json.load(open(f'{X}/{k}.fix.json')) if l['act'].split()[0] in NAME and l['act'].split()[0] not in ('doorway', 'shrink', 'shift')]
items = {}; GUARD = []
for l in acts:
    nm = NAME.get(l['act'].split()[0])
    if not nm: continue
    for w in ws:
        a, b = tw(w); bs = json.load(open(f'{H}/e18w/{w}/scene.json'))
        if l['t'] is not None:
            sp = [(t0, t1) for t0, t1 in l['t'] if not (t1 < a or t0 >= b)]
            if sp:
                fz = [np.asarray(f['c2w'], float)[2, 2] for f in bs['frames'] if sp[0][0] - .05 <= f['t'] <= sp[0][1] + .05]; pz = float(np.median(fz)) if fz else 0.
                if not (-.6 <= pz <= -.12): GUARD.append(dict(win=w, obj=l['id'], act=l['act'], pitch=round(pz, 2))); continue
                items.setdefault(w, []).append(dict(fix=nm, what=f"{l['id']} ({l.get('cat')}) {l['act']}", t=list(sp[0]), obj=l['id'], src=l['src']))
        else:
            ob = [o for o in bs['objects'] if o['id'] == l['id']]
            if not ob: continue
            Cc = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in bs['frames']]); hit = inside(ob[0], Cc)
            if hit.sum() >= 2:
                ts = [bs['frames'][i]['t'] for i in np.where(hit)[0]]
                items.setdefault(w, []).append(dict(fix=nm, what=f"{l['id']} ({l.get('cat')}) {l['act']}, camera inside it for {hit.sum()} frames", t=[round(min(ts), 2), round(max(ts), 2)], obj=l['id'], src=l['src']))
log = []
for w in ws:
    src = next(p for p in (f'{H}/e42w/n6/{w}/scene.json', f'{H}/e42w/n6m/{w}/scene.json', f'{H}/e18w/{w}/scene.json') if os.path.exists(p))
    s = json.load(open(src)); its = []
    for d in (f'{H}/e42w/n6m/{w}', f'{H}/e42w/n6/{w}'):
        if os.path.exists(d + '/items.json'):
            try: its += json.load(open(d + '/items.json'))
            except Exception: pass
    for it in items.get(w, []):
        fc = {o['id']: o for o in json.load(open(it['src']))['objects']}
        s['objects'] = [fc[it['obj']] if o['id'] == it['obj'] else o for o in s['objects'] if o['id'] in fc or o['id'] != it['obj']]
        its.append({kk: v for kk, v in it.items() if kk in ('fix', 'what', 't')})
    os.makedirs(f'{O}/{w}', exist_ok=True); json.dump(s, open(f'{O}/{w}/scene.json', 'w'))
    open(f'{O}/{w}/base.txt', 'w').write(f'{H}/e18w/{w}\n'); open(f'{O}/{w}/people_from.txt', 'w').write(src + '\n')
    json.dump(its, open(f'{O}/{w}/items.json', 'w'), ensure_ascii=False, indent=0); log.append(dict(win=w, n=len(its), people=src.split('/e42w/')[-1].split('/')[0] if '/e42w/' in src else 'e18w', static=[i['fix'] for i in items.get(w, [])]))
os.makedirs(f'{N}/st/{k}', exist_ok=True); json.dump(dict(log=log, w391b_blocked=GUARD), open(f'{N}/st/{k}/static.json', 'w'), ensure_ascii=False, indent=0)
print('STATIC_OK', k, 'windows', len(ws), 'with_static_fix', sum(1 for w in ws if items.get(w)), 'w391b_blocked', len(GUARD), 'fixed_windows', sum(1 for l in log if l['n']))

# pfix44.py (= pfix43, W411A .6) (R8 r2 = pfix42 with pd43 guards (a) (b); default steps dup,sit,occ (W413 off)). pfix42 = d41 pfix41.py using pd42 = image size from scene) WIN BASEDIR SAMDIR OUTDIR [STEPS] : d41 person-layer physical fixes (no DeepSeek), on top of the published window scene.
#  STEPS (default "own,dup,sit,occ"), each re-analysed with pd41 after the previous step:
#  W413 own : drop the wearer's-own-body runs (>= 8 frames, +-2); a track left with < 15 frames is removed.
#  W414 dup : drop the overlap frames (+-3) of the weaker of two overlapping rendered persons (lower mean SAM IoU; tie -> shorter track).
#  W412 sit : sitting run with drift (range .15..0.6 m or z std > .04): pelvis locked to the run median xy, z = seat top + .12 m when the seat top is
#             known (else run median z); whole body translated per frame; 6-frame blend at both ends.  Rejected if it makes body-in-furniture worse.
#  W411 occ : 'behind' -> push the whole body away from the camera along the horizontal camera->pelvis ray, 'front' -> pull it toward the camera;
#             smallest constant distance (.1 .. 2.0 m behind / .1 .. 1.5 m front) that clears >= 70% of the flagged frames without body-in-furniture
#             (pdet40 fraction < PEN_F); 8-frame ramps.  Not applied when nothing clears.
#  Writes OUTDIR/scene.json (only if something applied), items.json (SITE item list), fix.json (full log), base.txt.
import sys, json, os, copy, numpy as np
os.environ.setdefault("W411A", ".6")   # pfix44 = pfix43 with guard (a) at 60% (Loc05 was still blocked and good fixes were partly reverted)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pd43 as P
D = P.D
def jl(J): return [[round(float(v), 4) for v in r] for r in J]
def shift(o, f, d):
    if str(f) in o['poses']: o['poses'][str(f)] = jl(np.asarray(o['poses'][str(f)], float) + d)
    for b in o.get('boxes', []):
        if b['frame'] == f: b['center'] = [round(float(v), 4) for v in np.asarray(b['center'], float) + d]
def drop(o, fs):
    fs = set(fs); o['poses'] = {k: v for k, v in o['poses'].items() if int(k) not in fs}; o['boxes'] = [b for b in o.get('boxes', []) if b['frame'] not in fs]
def pen(o, fs, F):
    out = []
    for f in fs:
        if str(f) in o['poses']:
            B, sok = D.body_pts(np.asarray(o['poses'][str(f)], float), True); out.append(D.inside(B, F, sok)[0].mean())
    return out or [0.]
def main(win, base, samdir, out, steps='dup,sit,occ'):
    s = json.load(open(base + '/scene.json')); P.set_size(s.get('width', 640), s.get('height', 480)); P.set_screens(s); sam, M = P.load_sam(samdir); fr = s['frames']; n = len(fr); t0 = fr[0]['t']
    F = D.furn(s); Fw = P.furn_parts(s, walls=True); MK = P.Masks(M) if M is not None else None
    items = []; log = []; byid = lambda: {o['id']: o for o in s['objects'] if o.get('category') == 'person'}
    T = lambda f: round(t0 + f / 15, 2)
    r0 = P.analyze(s, sam, M); log.append(dict(step='before', res=r0))
    touched = set()
    def clean():
        for o in [o for o in s['objects'] if o.get('category') == 'person']:
            if o['id'] in touched and len(o['poses']) < 15:
                s['objects'].remove(o); items.append(dict(fix='W413/W414', what=f"{o['id']} has less than 1 s left, removed entirely", t=[T(min(map(int, o['poses']))) if o['poses'] else 0, T(max(map(int, o['poses']))) if o['poses'] else 0]))
    r = r0
    if 'own' in steps:
        for e in r['own']:
            if e['f'][1] - e['f'][0] + 1 < 8: continue
            o = byid().get(e['pid'])
            if not o: continue
            drop(o, range(e['f'][0] - 2, e['f'][1] + 3)); touched.add(o['id']); items.append(dict(fix='W413 remove the egocentric wearer body', what=f"{e['pid']} drawn as a person below the camera", t=e['t']))
        clean(); r = P.analyze(s, sam, M)
    if 'dup' in steps:
        for e in r['dup']:
            p, q = e['pids']; O = byid()
            if p not in O or q not in O: continue
            sp, sq = e['sam_iou'][p], e['sam_iou'][q]
            w = p if (sp, len(O[p]['poses'])) < (sq, len(O[q]['poses'])) else q
            drop(O[w], range(e['f'][0] - 3, e['f'][1] + 4)); touched.add(w); items.append(dict(fix='W414 remove duplicate', what=f"{w} and {q if w == p else p} drawn at the same spot, only one person in the photo", t=e['t']))
        clean(); r = P.analyze(s, sam, M)
    if 'sit' in steps:
        for e in r['sit']:
            if not e['drift'] or e['range_m'] > .6: continue
            if not any(k in str(e.get('seat') or '').lower() for k in ('chair', 'sofa', 'couch', 'stool', 'bench', 'bed', 'seat', 'toilet', 'ottoman', 'armchair', 'pouf')): continue   # R8 r2: seat must be a seat (Loc18 'sat on' a cell phone)
            o = byid().get(e['pid'])
            if not o: continue
            a, b = e['f']; fs = [f for f in range(a, b + 1) if str(f) in o['poses']]
            pel = np.array([np.asarray(o['poses'][str(f)], float)[0] for f in fs]); med = np.median(pel, 0)
            tz = e['seat_top'] + .12 if e['seat_top'] is not None else med[2]
            tgt = np.array([med[0], med[1], tz]); before = pen(o, fs, F); old = {f: o['poses'][str(f)] for f in fs}; oldb = copy.deepcopy(o.get('boxes', []))
            for i, f in enumerate(fs):
                w = min(1., (f - a + 1) / 6, (b - f + 1) / 6); shift(o, f, w * (tgt - pel[i]))
            after = pen(o, fs, F)
            if np.mean(after) > np.mean(before) + .02 or max(after) >= max(D.PEN_F, max(before) + .02):
                for f in fs: o['poses'][str(f)] = old[f]
                o['boxes'] = oldb; log.append(dict(step='sit', pid=e['pid'], t=e['t'], ok=False, before=round(float(np.mean(before)), 3), after=round(float(np.mean(after)), 3))); continue
            items.append(dict(fix='W412 sitting pose lock', what=f"{e['pid']} sitting on {e['seat']}: drift {e['range_m']} m / vertical jitter {e['zstd_m']} m, pelvis locked to the seat surface" + ('' if e['seat_top'] is not None else ' (seat height unknown, using median height)'), t=e['t']))
            log.append(dict(step='sit', pid=e['pid'], t=e['t'], ok=True))
        r = P.analyze(s, sam, M)
    if 'occ' in steps and MK is not None:
        for e in r['occ']:
            o = byid().get(e['pid'])
            if not o: continue
            a, b = e['f']; fs = [f for f in range(a, b + 1) if str(f) in o['poses']]
            flagged = []
            for f in fs[::2]:
                x = P.occ_frame(np.asarray(o['poses'][str(f)], float), fr[f], sam.get(f, []), MK, Fw)
                if x and x[e['kind']]: flagged.append(f)
            if not flagged: continue
            rays = {}
            for f in range(max(0, a - 8), min(n - 1, b + 8) + 1):
                if str(f) in o['poses']:
                    v = np.asarray(o['poses'][str(f)], float)[0] - np.asarray(fr[f]['c2w'], float)[:3, 3]; v[2] = 0; rays[f] = v / (np.linalg.norm(v) + 1e-9)
            sg = 1 if e['kind'] == 'behind' else -1; best = None
            for d in np.arange(.1, (2.0 if sg > 0 else 1.5) + 1e-6, .1):
                if sg < 0 and e['occluder'] and any(k in str(e['occluder']) for k in ('wall', 'door')) and d > .8: break
                okc = 0; bad = False
                for f in flagged:
                    J = np.asarray(o['poses'][str(f)], float) + sg * d * rays[f]
                    if sg < 0 and np.linalg.norm((J[0] - np.asarray(fr[f]['c2w'], float)[:3, 3])[:2]) < .5: bad = True; break
                    B, sok = D.body_pts(J, True)
                    if D.inside(B, F, sok)[0].mean() >= D.PEN_F: continue
                    x = P.occ_frame(J, fr[f], sam.get(f, []), MK, Fw)
                    if x is not None and not x['front'] and not x['behind']: okc += 1
                if bad: break
                if okc >= .7 * len(flagged): best = round(float(d), 2); break
            if best is None: log.append(dict(step='occ', pid=e['pid'], kind=e['kind'], t=e['t'], ok=False)); continue
            for f, rv in rays.items():
                w = min(1., (f - (a - 8) + 1) / 9, ((b + 8) - f + 1) / 9); shift(o, f, w * sg * best * rv)
            items.append(dict(fix='W411 occlusion order', what=f"{e['pid']} " + (f"behind {e['occluder']} in the photo, drawn in front: push back {best} m" if sg > 0 else f"in front of {e['occluder']} in the photo, drawn occluded: pull toward the camera {best} m"), t=e['t']))
            log.append(dict(step='occ', pid=e['pid'], kind=e['kind'], t=e['t'], ok=True, d=best))
    r1 = P.analyze(s, sam, M); log.append(dict(step='after', res=r1))
    os.makedirs(out, exist_ok=True)
    open(out + '/base.txt', 'w').write(base + '\n'); json.dump(items, open(out + '/items.json', 'w'), ensure_ascii=False, indent=0); json.dump(log, open(out + '/fix.json', 'w'), ensure_ascii=False)
    if items: json.dump(s, open(out + '/scene.json', 'w'))
    summ = lambda x: dict(occ=len(x['occ']), sitdrift=sum(e['drift'] for e in x['sit']), own=len(x['own']), dup=len(x['dup']))
    print(win, 'items', len(items), 'before', summ(r0), 'after', summ(r1)); [print('  ', i['fix'], i['what'], i['t']) for i in items]
if __name__ == '__main__': main(*sys.argv[1:])

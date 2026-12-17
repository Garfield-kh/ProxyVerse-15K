#!/usr/bin/env python3
"""fix6.py KEY [--steps BARE_A,POLE_A,SIGN_A,FENCE_A,TREE_A] [--ask DIR] [--out DIR] [--force]
In-chain 6 visual asks have not succeeded from the start (cams169 missing -> answer file absent -> m_*_a.py treats as empty answer -> NOCAND).
This tool redoes these layers on the latest scene of the completed chain segment using supplementary-ask answers, outputs to a new directory, and never touches raw data.

Approach = same as in-chain: directly call the in-chain consumer scripts code/r_v34/r26m/m_{bare,pole,sign,fence,tree}_a.py (no line changed), same environment as lane_*.sh
(geomchk python, BT_SEASON=0, OMP 2, CUDA empty), ASKROOT points to this segment's answer mapping directory. Order same as chain T_NEW: BARE_A -> POLE_A -> SIGN_A -> FENCE_A -> TREE_A.
SIGN_VER is not done.
Differences from the in-chain run:
  1) Input is the latest scene after nine-step + fixes (not the scene in the A9 chain);
  2) bare / treek answers are keyed by crown center round(x)_round(y); nine-step/cr_fix may move crown centers -> first remap answer keys to current scene keys by nearest crown center <=1.5 m, one-to-one
     (exact same key first), record remap/discard counts; pole by id, sign/fence by LiDAR coordinates, used as is;
  3) In-chain each layer has gate_r (err_c tolerance + guard) deciding PASS/reject; gates are not run here (no GPU / no nine-step rerun); BARE_A2 after BARE_A gate FAIL is also not done;
  4) After these layers in-chain, SIGN_FIT2 / POLE_EGO / SIGN_POST2 / CAT_COLOR / BOARD_POLE etc. are not rerun.
No silent handling: missing answer = no_answer, script error = fail, both written to counts, not mixed in as zero changes.
Input takes latest version: fix_day r3 (full/out_r3, state=post_done) > fix_day second round (full/out) > N340 (physai_fix340_v42/rout) > chain root final.
gold segment: read-only, pass through byte-for-byte (skip=gold).
Output OUT/: steps/<STEP>/<K>/{askroot/, scene.json (when changed), *_log.json, run.log, input.txt, .done}; final/<K> (pointer);
  state/<K>=post_done, state/<K>.src (input path), changed/<K> (which steps changed, empty=no re-render needed); counts/<K>.json. Layout same as fix_day run_r3m, render_fix.sh can be used directly.
"""
import argparse, hashlib, json, os, subprocess, sys, time
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
FD = PP + '/r_v37/fix_day_v42'
M = PP + '/code/r_v34/r26m'
GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
A = PP + '/r_v37/add605_v41'
ORDER = ['CONIFER_REV', 'BARE_A', 'POLE_A', 'SIGN_A', 'FENCE_A', 'TREE_A']
REVMAX = float(os.environ.get('ASK6_REV_MAXASPECT', '1.0') or 1.0)
FMIN_TRAJ = float(os.environ.get('ASK6_FENCE_MINTRAJ', '3.0') or 0)   # do not add new guardrail sections within 3 m of the camera trajectory (large gray plane close to the camera)


SIGN_GUARD = os.environ.get('ASK6_SIGN_GUARD', '0') == '1'   # two suspicious cases: sign too large, sign overlapped on bus shelter


def sign_guard(d):
    """SIGN_A output post-processing (enabled only when ASK6_SIGN_GUARD=1): newly added r23_sign_* from m_sign_a:
    1) sign face width or height hits m_sign_a clamp upper limit (width >=2.45 or height >=1.95) = LiDAR cluster larger than sign, probably not a single sign -> delete;
    2) within 1.5 m (xy) of sign center there is an existing shelter/building/wall/bus stop object part -> delete (sign is stacked on existing structure). Original output kept as scene_raw.json."""
    import math
    S = json.load(open(d + '/scene.json'))
    STRUCT = ('shelter', 'building', 'wall', 'bus stop', 'kiosk', 'booth')
    sc = [q['center'] for o in S['objects'] if not str(o.get('id', '')).startswith('r23_') and any(t in str(o.get('category', '')).lower() for t in STRUCT)
          for q in (o.get('parts') or []) if q.get('center') is not None]
    n = dict(sign_drop_cap=0, sign_drop_struct=0); keep = []
    for o in S['objects']:
        if not str(o.get('id', '')).startswith('r23_sign_'):
            keep.append(o); continue
        p = o['parts'][0]; w, h = p['size'][0], p['size'][2]
        if w >= 2.45 or h >= 1.95:
            n['sign_drop_cap'] += 1; continue
        if any(math.hypot(p['center'][0] - c[0], p['center'][1] - c[1]) < 1.5 for c in sc):
            n['sign_drop_struct'] += 1; continue
        keep.append(o)
    if n['sign_drop_cap'] or n['sign_drop_struct']:
        os.replace(d + '/scene.json', d + '/scene_raw.json'); S['objects'] = keep; wj(S, d + '/scene.json')
    n['sign_add_after_guard'] = sum(1 for o in keep if str(o.get('id', '')).startswith('r23_sign_'))
    if n['sign_add_after_guard'] == 0 and os.path.exists(d + '/scene.json'):   # all deleted = no change in this step; do not treat it as a changed segment
        os.replace(d + '/scene.json', d + '/scene_guard_empty.json')
    return n


def fence_guard(d, rmin):
    """FENCE_A output post-processing: for newly added r24_* objects from m_fence_a, compute each part's nearest distance to camera trajectory (frames c2w translation, xy), delete parts with distance < rmin;
    After deletion, delete the whole fence if it has no beams/piers (only posts remain or empty). Original output kept as scene_raw.json. Return counts."""
    import math
    S = json.load(open(d + '/scene.json'))
    P = [(f['c2w'][0][3], f['c2w'][1][3]) for f in S['frames']]
    def dist(c):
        return min(math.hypot(c[0] - x, c[1] - y) for x, y in P)
    n = dict(fence_part_drop=0, fence_obj_drop=0)
    keep = []
    for o in S['objects']:
        if not str(o.get('id', '')).startswith(('r24_guardrail_', 'r24_fence_', 'r24_barrier_')):
            keep.append(o); continue
        pts = [p for p in o.get('parts') or [] if dist(p['center']) >= rmin]
        n['fence_part_drop'] += len(o.get('parts') or []) - len(pts)
        if not any(p['size'][0] > .5 for p in pts):   # no lateral member remains (beam/pier, length >.5 m)
            n['fence_obj_drop'] += 1; continue
        o['parts'] = pts; keep.append(o)
    if n['fence_part_drop']:
        os.replace(d + '/scene.json', d + '/scene_raw.json'); S['objects'] = keep; wj(S, d + '/scene.json')
    n['fence_add_after_guard'] = sum(1 for o in keep if str(o.get('id', '')).startswith('r24_'))
    if n['fence_add_after_guard'] == 0 and n['fence_part_drop'] and os.path.exists(d + '/scene.json'):   # no object remains after guard = no change in this step
        os.replace(d + '/scene.json', d + '/scene_guard_empty.json')
    return n


def conifer_rev(k, cur, root, d):
    """CONIFER_REV: in the current scene, for trees whose provenance.m_v37 is conifer cone template, take the same-id original object from chain root 11_tw:
    if original crown height/width < REVMAX (wide crown) -> replace crown part with 11_tw original crown (shape, size, position as is), boxes also replaced with 11_tw; trunk unchanged.
    Safety condition: current trunk xy differs from 11_tw trunk xy by <=0.3 m (trees moved later by other fixes are unchanged, recorded as moved_skip). Originally narrow-tall trees keep the cone."""
    p11 = f'{root}/11_tw/{k}/scene.json' if root else ''
    if not (p11 and os.path.exists(p11)):
        return dict(status='no_11tw', conifer_revert=0)
    S = json.load(open(cur)); O11 = {o.get('id'): o for o in json.load(open(p11))['objects']}
    p12 = f'{root}/12_ts/{k}/scene.json'   # the template itself moves the trunk to the crown center, so check whether it was moved later against the 12_ts trunk, not 11_tw
    O12 = {o.get('id'): o for o in json.load(open(p12))['objects']} if os.path.exists(p12) else {}
    def cr(o):
        P = [q for q in o.get('parts') or [] if q.get('role') == 'crown' or q.get('shape') in ('ell', 'cone', 'sph')]
        return P[0] if P else None
    def tk(o):
        P = [q for q in o.get('parts') or [] if q.get('role') in ('trunk', 'tree_trunk') or q.get('shape') == 'cyl']
        return P[0] if P else None
    n = dict(status='ok', cand=0, conifer_revert=0, kept_slim=0, moved_skip=0, no_orig=0, ids=[])
    for o in S['objects']:
        pv = o.get('provenance')
        if not (isinstance(pv, dict) and 'conifer cone' in str(pv.get('m_v37', ''))):
            continue
        n['cand'] += 1; o0 = O11.get(o.get('id')); c0 = cr(o0) if o0 else None; c1 = cr(o)
        if not (c0 and c1):
            n['no_orig'] += 1; continue
        s = c0['size']
        if float(s[2]) / max(float(max(s[0], s[1])), 1e-3) >= REVMAX:
            n['kept_slim'] += 1; continue
        t0, t1 = (tk(O12[o['id']]) if o.get('id') in O12 else None), tk(o)
        if t0 and t1 and ((t0['center'][0] - t1['center'][0]) ** 2 + (t0['center'][1] - t1['center'][1]) ** 2) ** .5 > .3:
            n['moved_skip'] += 1; continue
        o['parts'] = [json.loads(json.dumps(c0)) if q is c1 else q for q in o['parts']]
        if o0.get('boxes'): o['boxes'] = json.loads(json.dumps(o0['boxes']))
        o['provenance'] = dict(pv, p19_conifer_revert='crown restored from 11_tw (orig crown h/w < %.2f)' % REVMAX)
        n['conifer_revert'] += 1; n['ids'].append(o['id'])
    if n['conifer_revert']:
        wj(S, d + '/scene.json')
    return n
CLS = dict(BARE_A='bare', POLE_A='pole', SIGN_A='sign', FENCE_A='fence', TREE_A='treek')
SCR = dict(BARE_A='m_bare_a.py', POLE_A='m_pole_a.py', SIGN_A='m_sign_a.py', FENCE_A='m_fence_a.py', TREE_A='m_tree_a.py')
ROOTS = [('p100', G4 + '/physai_p100_v41/out'), ('p167', G4 + '/physai_p100_v41/out167'), ('p288', G4 + '/physai_fix555_v41/out288'),
         ('new20', G4 + '/physai_new20_v41/out'), ('add605', G4 + '/physai_add605_v41/out')]


def rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return ''


def resolve(k):
    """Latest scene: r3 > second round > N340 > chain root final. Return (scene, tag, root). root = original chain output root (rendering reads vid/src.json)."""
    root = ''
    for n, r in ROOTS:
        if os.path.exists(f'{r}/final/{k}'):
            root = r; break
    if not root and os.path.exists(f'{G4}/physai_fix340_v42/rout/final/{k}'):
        root = G4 + '/physai_fix340_v42/rout'
    for tag, base in (('r3', FD + '/full/out_r3'), ('r2', FD + '/full/out')):
        if rd(f'{base}/state/{k}') == 'post_done':
            s = rd(f'{base}/final/{k}')
            if s and os.path.getsize(s) > 0:
                return s, tag, root
    s = rd(f'{G4}/physai_fix340_v42/rout/final/{k}')
    if s and os.path.exists(s):
        return s, 'n340', root
    if root:
        s = rd(f'{root}/final/{k}')
        if s and os.path.exists(s):
            return s, 'chain', root
    return '', '', root


def gold_set():
    return set(t.split('/')[-2] if '/' in t else t for x in (open(G4 + '/physai_wall_v40/list_gold.txt') if os.path.exists(G4 + '/physai_wall_v40/list_gold.txt') else ()) for t in x.split())


def sha(p):
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def crowns(S, cls):
    """Tree crown centers in the current scene that consumer scripts look at (same selection as m_bare_a / m_tree_a)."""
    out = []
    for o in S['objects']:
        if str(o.get('category')).lower() != 'tree':
            continue
        if cls == 'bare':
            P = [p for p in o.get('parts') or [] if p.get('role') == 'crown']
        else:
            P = [p for p in o.get('parts') or [] if p.get('role') == 'crown' or p.get('shape') == 'ell']
        if P and P[0].get('center') is not None:
            c = P[0]['center']; out.append((float(c[0]), float(c[1])))
    return out


NMIN = float(os.environ.get('ASK6_N_MINASPECT', '0') or 0)   # when >0: TREE_A answer N and current crown height/width < NMIN are unchanged (wide-crown pine keeps ellipsoid)
H9 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/runs/PHYSAI_S13_A9')


def crown_of(o, cls):
    if cls == 'bare':
        P = [p for p in o.get('parts') or [] if p.get('role') == 'crown']
    else:
        P = [p for p in o.get('parts') or [] if p.get('role') == 'crown' or p.get('shape') == 'ell']
    return P[0] if P and P[0].get('center') is not None else None


def remap(R, S, cls, k):
    """Answers were asked on the A9 chain-tail scene; key = crown center round(x)_round(y). Nine-step/fixes may move crowns, change categories, or change crown shapes, so match by id:
    in A9 scene key -> tree id (exact same key; otherwise nearest crown center <=1 m); current scene tree with same id -> current key.
    current is no longer tree (nine-step 12_ts changed to bare tree / 13_tc changed to palm tree etc.) -> superseded, unchanged (nine-step comes after these layers in the chain, its decision counts as later).
    treek additionally: crown shape differs from A9 (13_tc/14 already changed tree species) -> superseded_kind, unchanged; size-only change (cr_fix shrinks crown) does not count."""
    S9 = json.load(open(f'{H9}/{k}/final/scene.json'))
    k2id = {}; c9 = []; shp9 = {}
    for o in S9['objects']:
        if str(o.get('category')).lower() != 'tree':
            continue
        p = crown_of(o, cls)
        if p is None:
            continue
        x, y = float(p['center'][0]), float(p['center'][1])
        k2id.setdefault(f'{round(x)}_{round(y)}', o['id']); c9.append((x, y, o['id'])); shp9[o['id']] = p.get('shape')
    cur = {o.get('id'): o for o in S['objects']}
    out = {}; n = dict(n_ans=len(R), mapped=0, no_a9_tree=0, gone=0, superseded=0, superseded_kind=0, no_crown=0, collide=0)
    for key, v in R.items():
        oid = k2id.get(key)
        if oid is None:
            try:
                ax, ay = (float(t) for t in key.split('_'))
                d, oid = min((((x - ax) ** 2 + (y - ay) ** 2) ** .5, i) for x, y, i in c9) if c9 else (9e9, None)
                if d > 1.0:
                    oid = None
            except ValueError:
                oid = None
        if oid is None:
            n['no_a9_tree'] += 1; continue
        o = cur.get(oid)
        if o is None:
            n['gone'] += 1; continue
        if str(o.get('category')).lower() != 'tree':
            n['superseded'] += 1; continue
        p = crown_of(o, cls)
        if p is None:
            n['no_crown'] += 1; continue
        if cls == 'treek' and p.get('shape') != shp9.get(oid):
            n['superseded_kind'] += 1; continue
        ck = f"{round(float(p['center'][0]))}_{round(float(p['center'][1]))}"
        if cls == 'treek' and v == 'N' and NMIN > 0:   # wide-crown conifers (wide-crown pine) are not replaced with a narrow cone
            s_ = p.get('size') or [1, 1, 1]
            if float(s_[2]) / max(float(max(s_[0], s_[1])), 1e-3) < NMIN:
                n['n_broad_kept'] = n.get('n_broad_kept', 0) + 1; continue
        if ck in out:
            n['collide'] += 1; continue
        out[ck] = v; n['mapped'] += 1
    return out, n


def count(step, d):
    """Read the log written by the consumer script and produce change counts."""
    try:
        if step == 'BARE_A':
            L = json.load(open(d + '/bare_tree_log.json')); return dict(bare=len(L.get('done', [])), drop_dup=len(L.get('drop', [])))
        if step == 'POLE_A':
            return dict(lamp=len(json.load(open(d + '/pole_lamp_log.json'))))
        if step == 'SIGN_A':
            L = json.load(open(d + '/sign_plate_log.json')); return dict(sign_add=len(L), post_add=sum(1 for x in L if x.get('post')))
        if step == 'FENCE_A':
            L = json.load(open(d + '/fence_line_log.json')); n = {}
            for x in L:
                if 'typ' in x:
                    n[x['typ']] = n.get(x['typ'], 0) + 1
            return dict(fence_add=sum(n.values()), **{'fence_' + t: v for t, v in n.items()})
        if step == 'TREE_A':
            L = json.load(open(d + '/tree_a_log.json')); return dict(tree_cone=L.get('cone', 0), tree_palm=L.get('palm', 0), tree_ell=L.get('ell', 0))
    except (OSError, ValueError):
        return dict(log_missing=1)


def wj(o, p):
    t = p + '.tmp%d' % os.getpid(); json.dump(o, open(t, 'w'), indent=1, ensure_ascii=False); os.replace(t, p)


def wt(s, p):
    t = p + '.tmp%d' % os.getpid(); open(t, 'w').write(s); os.replace(t, p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('key'); ap.add_argument('--steps', default=','.join(ORDER))
    ap.add_argument('--ask', default=A + '/p16_byp/ask_all'); ap.add_argument('--out', default=A + '/ask6fix/out'); ap.add_argument('--force', action='store_true')
    ap.add_argument('--src', default='', help='explicit input scene.json (omitted = take latest by r3 > second round > N340 > chain root)')
    ap.add_argument('--readylog', default=os.environ.get('ASK6_READYLOG', ''), help='comma-separated ask run.log; if given, only answers with "<segment>\\t<ask>\\trc=0" are accepted')
    x = ap.parse_args(); k = x.key; OUT = x.out
    want = [s for s in x.steps.split(',') if s]
    bad = [s for s in want if s not in ORDER]
    if bad:
        sys.exit('bad steps %s' % bad)
    steps = [s for s in ORDER if s in want]
    for d in ('final', 'state', 'changed', 'counts'):
        os.makedirs(f'{OUT}/{d}', exist_ok=True)
    src, tag, root = resolve(k)
    if x.src:   # explicit input scene (for another new directory); root still found by resolve, only for recording
        src, tag = x.src, 'given'
    C = dict(key=k, src=src, src_tag=tag, root=root, ask=x.ask, t=(time.strftime('%m-%d %H:%M') if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), steps={})
    if not src:
        C['skip'] = 'no_scene'; wj(C, f'{OUT}/counts/{k}.json'); print(k, 'no_scene'); return 3
    if k in gold_set():
        C['skip'] = 'gold'; wt(src + '\n', f'{OUT}/final/{k}'); wt(src + '\n', f'{OUT}/state/{k}.src'); wt('\n', f'{OUT}/changed/{k}')
        wt('post_done\n', f'{OUT}/state/{k}'); wj(C, f'{OUT}/counts/{k}.json'); print(k, 'gold passthrough'); return 0
    cur = src; ch = []; env = dict(os.environ, NUMPY_MADVISE_HUGEPAGE='0', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
                                   CUDA_VISIBLE_DEVICES='', BT_SEASON='0')
    env.pop('BT_MAX', None)
    for st in steps:
        if st == 'CONIFER_REV':   # step 12_ts changed the broad-crown tree to a conifer cone; crown restored to the 11_tw original ellipsoid
            d = f'{OUT}/steps/{st}/{k}'; os.makedirs(d, exist_ok=True)
            sig = f'{cur}\t{sha(cur)}\trev{REVMAX}'
            if not x.force and os.path.exists(d + '/.done') and rd(d + '/input.txt') == sig:
                info = json.load(open(d + '/info.json'))
            else:
                if os.path.exists(d + '/scene.json'):
                    os.makedirs(d + '/_trash', exist_ok=True); os.rename(d + '/scene.json', f'{d}/_trash/scene.json.{time.time_ns()}')
                info = conifer_rev(k, cur, root, d)
                wj(info, d + '/info.json'); wt(sig + '\n', d + '/input.txt'); open(d + '/.done', 'w').close()
            C['steps'][st] = info
            if info.get('status') == 'ok' and info.get('conifer_revert', 0) > 0 and os.path.exists(d + '/scene.json'):
                ch.append(st); cur = d + '/scene.json'
            continue
        c = CLS[st]; d = f'{OUT}/steps/{st}/{k}'; os.makedirs(d, exist_ok=True)
        af = f'{x.ask}/{c}/{k}.json'
        if not os.path.exists(af):
            C['steps'][st] = dict(status='no_answer'); continue
        if x.readylog:   # the answer script overwrites directly, not atomically: trust rc=0 for this segment and question in the Q&A log
            ok = False
            for lg in x.readylog.split(','):
                try:
                    ok = ok or any(l.startswith(f'{k}\t{st}\trc=0') for l in open(lg))
                except OSError:
                    pass
            if not ok:
                C['steps'][st] = dict(status='answer_not_ready'); continue
        elif time.time() - os.path.getmtime(af) < 120:
            C['steps'][st] = dict(status='answer_not_ready'); continue
        try:
            R = json.load(open(af))
        except ValueError:
            C['steps'][st] = dict(status='answer_unreadable'); continue
        gfl = {'SIGN_A': f"sg{int(SIGN_GUARD or os.path.exists(OUT + '/conf/sign_guard_on'))}", 'FENCE_A': f'ft{FMIN_TRAJ}', 'TREE_A': f'nm{NMIN}'}.get(st, '')   # recompute when the gate parameters change
        sig = f'{cur}\t{sha(cur)}\t{sha(af)}\t{gfl}'
        if not x.force and os.path.exists(d + '/.done') and rd(d + '/input.txt') == sig:
            info = json.load(open(d + '/info.json'))
        else:
            if os.path.exists(d + '/.done'):
                os.rename(d + '/.done', d + '/.done.old')
            for f in ('scene.json',):
                if os.path.exists(f'{d}/{f}'):
                    os.makedirs(d + '/_trash', exist_ok=True); os.rename(f'{d}/{f}', f'{d}/_trash/{f}.{time.time_ns()}')
            ar = d + '/askroot/' + c; os.makedirs(ar, exist_ok=True); info = dict(status='ok')
            if c in ('bare', 'treek'):
                S = json.load(open(cur)); R2, mi = remap(R, S, c, k); info['map'] = mi; wj(R2, f'{ar}/{k}.json')
            else:
                wj(R, f'{ar}/{k}.json')
            e = dict(env, ASKROOT=d + '/askroot')
            with open(d + '/run.log', 'w') as lg:
                r = subprocess.run(['nice', '-n', '19', GPY, '-W', 'ignore', f'{M}/{SCR[st]}', '--key', k, '--in', cur, '--out', d],
                                   env=e, stdout=lg, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=3600)
            info['rc'] = r.returncode
            if r.returncode != 0:
                info['status'] = 'fail'
            info.update(count(st, d) or {})
            if st == 'SIGN_A' and (SIGN_GUARD or os.path.exists(OUT + '/conf/sign_guard_on')) and os.path.exists(d + '/scene.json'):
                info.update(sign_guard(d)); info['sign_add_raw'] = info.get('sign_add', 0); info['sign_add'] = info['sign_add_after_guard']
            if st == 'FENCE_A' and FMIN_TRAJ > 0 and os.path.exists(d + '/scene.json'):
                info.update(fence_guard(d, FMIN_TRAJ)); info['fence_add_raw'] = info.get('fence_add', 0); info['fence_add'] = info['fence_add_after_guard']
            wj(info, d + '/info.json'); wt(sig + '\n', d + '/input.txt'); open(d + '/.done', 'w').close()
        C['steps'][st] = info
        if info.get('status') == 'ok' and os.path.exists(d + '/scene.json') and os.path.getsize(d + '/scene.json') > 0:
            ch.append(st); cur = d + '/scene.json'
    tot = 0
    for st, i in C['steps'].items():
        for kk in ('conifer_revert', 'bare', 'lamp', 'sign_add', 'fence_add', 'tree_cone', 'tree_palm', 'tree_ell'):
            tot += int(i.get(kk, 0) or 0)
    C['changed'] = ch; C['total'] = tot
    wt(cur + '\n', f'{OUT}/final/{k}'); wt(src + '\n', f'{OUT}/state/{k}.src'); wt(' '.join(ch) + '\n', f'{OUT}/changed/{k}')
    wt('post_done\n', f'{OUT}/state/{k}'); wj(C, f'{OUT}/counts/{k}.json')
    print(k, tag, 'changed=' + ','.join(ch), 'total', tot, {s: i.get('status') for s, i in C['steps'].items()})
    return 0


if __name__ == '__main__':
    sys.exit(main())

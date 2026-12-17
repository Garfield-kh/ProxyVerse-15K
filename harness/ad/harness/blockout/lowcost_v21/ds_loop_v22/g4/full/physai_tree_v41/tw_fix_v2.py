#!/usr/bin/env python3
"""tw_fix.py SCENE_IN SCENE_OUT KEY [--log LOG.json] (physai_tree_v41 task 3: trees where there are none -> delete)
The generic chain step 16_treedel (treepos_v40/tree_nonexist.py) improved only 3 of 8 flagged physai segments; main reason: Qwen answered not_tree in both views,
but the rule "vegetation LiDAR points inside the crown < 5" blocked it (ne4ae37ea: photo is a grassy slope + sky, 863 grass/shrub points on the slope under the crown). Here the evidence is replaced:
 1) photo camera z-buffer (every 5th frame, 512x288, all non-ground objects): for each tree (tree/palm tree/shrub/bush; not bare tree, hedge) as the nearest surface,
    the vegetation fraction veg in photo segmentation. Candidates: visible >= 3000 px, >= 3 frames with >= 200 px each, veg <= TW_VEG(0.12), vehicle/person <= 0.2 (occluded by vehicles does not count); v2: vegetation + terrain <= 0.3, sky < 0.7.
 2) candidates go to the shared vlm_tree.py (--ids; counts only if two different photos both answer not_tree; shared module only called, unchanged), Qwen qwen3.8 gateway, 4 requests inside QWEN_LOCK.
 3) LiDAR: vegetation points (points_static_sem) inside the crown footprint and > 2 m above local ground < TW_LV(15) -- only high points; grass on slopes does not count.
 Deleted only if all three hold. Gold, night (night_tier or median upper-half brightness < 70), no change: copied byte-identical."""
import json, os, sys, shutil, glob, subprocess, numpy as np, cv2
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
V13 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v37/v13')
PY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
sys.path.insert(0, G4 + '/physai_wall_v40'); import pwall_fix_final as PW
GOLD = set(t.split('/')[-2] if '/' in t else t for x in (open(G4 + '/physai_wall_v40/list_gold.txt') if os.path.exists(G4 + '/physai_wall_v40/list_gold.txt') else ()) for t in x.split())
NIGHT = set((json.load(open(G4 + '/chain_physai_v40/night_tier.json'))['keys'] if os.path.exists(G4 + '/chain_physai_v40/night_tier.json') else []))
FLAT = ('terrain','road','ground','sidewalk','marking','curb','crosswalk','lane','parking','grass')
TCAT = ('tree', 'palm tree', 'shrub', 'bush')
VEGT = float(os.environ.get('TW_VEG', 0.12)); LVT = int(os.environ.get('TW_LV', 15))
EP = os.environ.get('VLM_EP', ((__import__("os").environ.get('V2B_QWEN_BASE', '<unset:V2B_QWEN_BASE>') + '/v1/chat/completions')))
ENV = dict(os.environ, VLM_EP2=EP, VLM_MODEL='qwen3.8', VLM_PAR='4', NUMPY_MADVISE_HUGEPAGE='0')
def qlock():
    p = os.environ.get('QWEN_LOCK')
    if not p: return None
    import fcntl; f = open(p, 'a'); fcntl.flock(f, fcntl.LOCK_EX); return f
def pbox(p):
    c = np.asarray(p['center'], float); e = np.abs(np.asarray(p.get('R') or np.eye(3), float)) @ (np.asarray(p['size'], float) / 2); return c - e, c + e
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    log = dict(key=key); W0 = os.path.join(os.path.dirname(os.path.abspath(logp or sout)), 'tw_work'); os.makedirs(W0, exist_ok=True)
    def wl():
        if logp: json.dump(log, open(logp + '.new', 'w'), ensure_ascii=False, indent=1); os.replace(logp + '.new', logp)
    def same(why):
        log['skip'] = why; shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, why)
    if key in GOLD and not os.environ.get('TW_GOLD_RULE_ONLY'): return same('gold')
    if key in NIGHT: return same('night_tier')
    st = f'{PW.ST}/{key}/materials'; br = []
    for fp in sorted(glob.glob(st + '/frames_all/*.jpg'))[::25]:
        im = cv2.imread(fp, 0)
        if im is not None: br.append(float(np.median(im[: im.shape[0] // 2])))
    if not br or float(np.median(br)) < 70: return same('night_dark')
    S = json.load(open(sin))
    allo = [o for o in S['objects'] if (o.get('poly') or o.get('parts')) and str(o.get('category')).lower() not in FLAT and o.get('kind') != 'dynamic']
    ti = [i for i, o in enumerate(allo) if str(o.get('category')).lower() in TCAT and o.get('parts')]
    if not ti: return same('no_tree')
    tset = np.zeros(len(allo) + 1, bool); tset[ti] = True; HI = {i: np.zeros(20, np.int64) for i in ti}; FR = {i: 0 for i in ti}
    for f in range(0, len(S['frames']), 5):
        sp = f'{st}/labels/seg/{f:05d}.png'
        if not os.path.exists(sp): continue
        ID, DZ, _, _, _ = PW.zbuf(S, f, allo, 512, 288)
        idx = np.where(ID >= 0, ID, len(allo)); mt = tset[idx] & (DZ < 80)
        if not mt.any(): continue
        sg = cv2.resize(cv2.imread(sp, -1), (512, 288), interpolation=cv2.INTER_NEAREST); sg = np.where(sg > 18, 19, sg)
        for i in np.unique(idx[mt]):
            m = mt & (idx == i); HI[i] += np.bincount(sg[m].ravel(), minlength=20)[:20]; FR[i] += int(m.sum()) >= 200
    z = np.load(st + '/points_static_sem.npz'); X = z['xyz'].astype(float); sem = z['sem']; V = list(z['seg_classes']).index('vegetation')
    cand = []; rows = {}
    for i in ti:
        tot = int(HI[i].sum())
        if tot < 3000 or FR[i] < 3: continue
        veg = HI[i][8] / tot; car = HI[i][11:19].sum() / tot
        r = dict(cat=allo[i].get('category'), px=tot, nfr=FR[i], veg=round(float(veg), 3), car=round(float(car), 2),
                 sky=round(float(HI[i][10] / tot), 2), terr=round(float(HI[i][9] / tot), 2), bw=round(float(HI[i][[2, 3]].sum() / tot), 2))
        if veg > VEGT or car > 0.2: continue
        if veg + HI[i][9] / tot > 0.3 or HI[i][10] / tot >= 0.7: continue   # v2: shrubs on grass (often segmented as terrain) and trees against the sky (bare winter branches often segmented as sky) are not candidates; gold rule candidates 37->5
        B = [pbox(p) for p in allo[i]['parts'] if p.get('center') is not None and p.get('size') is not None]
        lo = np.min([b[0] for b in B], 0); hi = np.max([b[1] for b in B], 0)
        m = (X[:, 0] >= lo[0]) & (X[:, 0] <= hi[0]) & (X[:, 1] >= lo[1]) & (X[:, 1] <= hi[1])
        mm = m | ((np.abs(X[:, 0] - (lo[0] + hi[0]) / 2) < (hi[0] - lo[0]) / 2 + 3) & (np.abs(X[:, 1] - (lo[1] + hi[1]) / 2) < (hi[1] - lo[1]) / 2 + 3))
        g = float(np.percentile(X[mm, 2], 5)) if mm.sum() >= 10 else lo[2]
        r['lv_hi'] = int(((sem == V) & m & (X[:, 2] > g + 2.0) & (X[:, 2] <= hi[2] + 1)).sum()); r['lv_all'] = int(((sem == V) & m).sum())
        rows[allo[i]['id']] = r
        if r['lv_hi'] < LVT: cand.append(allo[i]['id'])
        else: r['act'] = 'keep_lidar_veg'
    log['cand'] = rows
    if not cand: return same('none')
    if key in GOLD: log['gold_rule_cand'] = cand; return same('gold_rule_only')
    vj = W0 + '/vlm.jsonl'
    if os.path.exists(vj): os.replace(vj, vj + '.old')
    L = qlock()
    try: rr = subprocess.run([PY, V13 + '/vlm_tree.py', sin, key, vj, '--ids', ','.join(cand), '--crops', W0 + '/crops'], env=ENV, cwd=W0, capture_output=True, text=True, timeout=2400)
    finally:
        if L: L.close()
    log['qwen_calls'] = len(cand)
    if rr.returncode != 0 or not os.path.exists(vj): log['vlm_err'] = rr.stderr[-300:]; log['fail'] = 'vlm_fail'; wl(); raise SystemExit('tw: vlm request failed (v2: not treated as no change)')
    A = {}
    for l in open(vj):
        d = json.loads(l); A[d['id']] = d
    dele = []
    for i in cand:
        if i not in A or A[i].get('ans') is None: log['fail'] = 'vlm_missing:' + str(i); wl(); raise SystemExit('tw: vlm answer missing for ' + str(i))
        a = A.get(i, {}); rows[i]['vlm'] = a.get('ans'); rows[i]['raw'] = a.get('raw')
        if a.get('ans') == 'not_tree' and len(set(a.get('frames') or [])) >= 2: rows[i]['act'] = 'delete'; dele.append(i)   # deleted only with images from at least two different views (no delete from a single view)
        else: rows[i]['act'] = 'keep_vlm'
    log['deleted'] = dele
    if not dele: return same('none_after_vlm')
    D = set(dele); S['objects'] = [o for o in S['objects'] if o.get('id') not in D]
    json.dump(S, open(sout + '.new', 'w')); os.replace(sout + '.new', sout); wl(); print(key, 'delete', len(dele))
if __name__ == '__main__':
    a = sys.argv[1:]; lg = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    main(a[0], a[1], a[2], lg)

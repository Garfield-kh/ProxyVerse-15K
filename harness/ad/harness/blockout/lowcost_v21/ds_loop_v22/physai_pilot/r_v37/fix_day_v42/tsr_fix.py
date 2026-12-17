#!/usr/bin/env python3
"""tsr_fix.py SCENE_IN SCENE_OUT KEY --chain <chain output root> [--log LOG.json] (driving fix, class 3: wrong tree species)
Problem: step 12_ts in the chain replaces some trees with a pointed-conifer template per the Qwen answer; in broadleaf-dominated segments these "minority conifers" are mostly wrong answers (a 32 m pointed cone standing in a broadleaf forest in n8c2572e1).
Detection: TSR_MODE=list (default) = only process segments in the named list TSR_LIST (default tsr_keys.txt in the same directory, one segment name per line, from human review of the footage); all trees that 12_ts switched to conifer in the segment are hits.
  TSR_MODE=rule = scene-data rule: in this segment's 12_ts answers conifer/(conifer+leafy) < TSR_SHARE(0.3) and leafy >= TSR_NL(10), optionally TSR_PX (only counts if the max visible pixels in one frame recorded by 12_ts >= that value).
  Pilot result: rule mode cannot tell right from wrong -- of 7 sampled segments, n0a1a56b5/n273f4536/n5cd0e277/n1298081a are real conifers (spruce/cypress) in the photos and reverting them makes things worse; so the default uses only the named list, rule is kept for future use with visual re-check.
Fix: for each hit tree, revert it to the object with the same id in the control version (chain root/14_tcnots/<seg>/scene.json = result of crown adjustment without species swap); other objects (palm/deciduous species swaps, changes from other steps) are left alone.
Re-check: after reverting the tree no longer has a cone crown (unless it was a cone before the swap); log tree height/crown width before and after per tree. Gold segments, no hits: byte-identical copy. Write .new then mv; reject output = input."""
import json, os, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fixlib import *
SHARE = float(os.environ.get('TSR_SHARE', 0.3)); NL = int(os.environ.get('TSR_NL', 10)); HMIN = float(os.environ.get('TSR_H', 0)); PXMIN = int(os.environ.get('TSR_PX', 0))
MODE = os.environ.get('TSR_MODE', 'list'); LISTF = os.environ.get('TSR_LIST', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tsr_keys.txt'))
def listed(): return set(x.split()[0] for x in open(LISTF) if x.strip() and not x.startswith('#')) if os.path.exists(LISTF) else set()
def detect(chain, key):
    """Return (list of hit ids, stats); reads the chain records only"""
    lp = f'{chain}/12_ts/{key}/log.json'
    if not os.path.exists(lp): return [], dict(why='no_ts_log')
    L = json.load(open(lp)); ans = list((L.get('answers') or {}).values()); nl = ans.count('leafy'); nc = ans.count('conifer')
    con = [i for i, x in (L.get('changed') or {}).items() if x == 'conifer']
    st = dict(leafy=nl, conifer=nc, share=round(nc / max(nc + nl, 1), 3), changed_conifer=len(con))
    st['mode'] = MODE
    if not con: st['why'] = 'no_conifer_change'; return [], st
    if MODE == 'list':
        if key not in listed(): st['why'] = 'not_listed'; return [], st
        return con, st
    if not (st['share'] < SHARE and nl >= NL): st['why'] = 'conifer_not_minority'; return [], st
    if PXMIN: vp = L.get('vis_px') or {}; con = [i for i in con if vp.get(i, 0) >= PXMIN]
    if not con: st['why'] = 'none_big_enough'
    return con, st
def dims(o):
    cb = crown_box(o); ob = obj_box(o)
    if cb is None or ob is None: return None
    return dict(H=round(float(ob[1][2] - ob[0][2]), 2), w=round(float(max((cb[1] - cb[0])[:2])), 2), shape=[p.get('shape') for p in crown_parts(o)])
def main(sin, sout, key, logp=None, chain=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    if not chain: raise SystemExit('need --chain')
    log = dict(key=key, tool='tsr_fix', params=dict(mode=MODE, share=SHARE, nl=NL, hmin=HMIN, px=PXMIN))
    def wl():
        if logp: wjson(log, logp, indent=1)
    def same(why):
        log['skip'] = why; shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, why)
    if key in gold_set(): return same('gold')
    ids, st = detect(chain, key); log['detect'] = st
    if not ids: return same(st.get('why', 'none'))
    cp = f'{chain}/14_tcnots/{key}/scene.json'
    if not os.path.exists(cp): log['fail'] = 'no_control'; wl(); raise SystemExit('tsr: control scene missing ' + cp)
    S = json.load(open(sin)); C = {o['id']: o for o in json.load(open(cp))['objects']}; rows = []; n = 0
    for j, o in enumerate(S['objects']):
        if o.get('id') not in ids: continue
        r = dict(id=o['id'], before=dims(o))
        if HMIN and (r['before'] or {}).get('H', 0) < HMIN: r['act'] = 'small_keep'; rows.append(r); continue
        c = C.get(o['id'])
        if c is None or not c.get('parts'): r['act'] = 'no_control_obj'; rows.append(r); continue
        if 'cone' not in ((r['before'] or {}).get('shape') or []): r['act'] = 'not_cone_now'; rows.append(r); continue
        c = json.loads(json.dumps(c)); add_prov(c, 'tsr_fix_v42', 'minority conifer swap reverted to no-species-swap control (14_tcnots)')
        S['objects'][j] = c; r['after'] = dims(c); r['act'] = 'revert'; n += 1; rows.append(r)
    log['trees'] = rows; log['reverted'] = [r['id'] for r in rows if r.get('act') == 'revert']
    if not n: return same('none_applicable')
    # Re-check: reverted trees that still have a cone (were cones before the swap) are logged but not blocked
    log['recheck'] = dict(reverted=n, still_cone=[r['id'] for r in rows if r.get('act') == 'revert' and 'cone' in ((r['after'] or {}).get('shape') or [])])
    vp = f'{chain}/12_ts/{key}/ts_work/vlm.jsonl'; fr = []
    try:
        for l in open(vp):
            x = json.loads(l)
            if x['id'] in log['reverted']: fr += list(x.get('frames') or [])
    except Exception: pass
    log['show_frames'] = fr
    S.setdefault('fix_day_v42', {})['tsr'] = dict(reverted=n)
    wjson(S, sout); wl(); print(key, 'revert', n)
if __name__ == '__main__':
    a, lg, ch = parse_args(sys.argv[1:]); main(a[0], a[1], a[2], lg, ch)

#!/usr/bin/env python3
"""hg_fix.py SCENE_IN SCENE_OUT KEY [--log LOG.json] (driving lane, physai_hedge_v41: hedges drawn as gray walls -> hedge, without Qwen; v2: entries whose provenance says rock cut / retaining wall are not changed)
Candidates = physai_cls_v41/cls_probe (building/house/wall/fence, height >= 1.5 m, <= 40 m from the trajectory, z-buffer statistics of photo segmentation), --nocrop.
Rules (all must hold): photo vegetation >= 0.5, building/wall <= 0.3, visible pixels >= 3000; >= 30 real LiDAR points in the footprint with p95 height above ground <= 3.0 m; footprint long side >= 2 m and >= 1.5 x short side (a strip along the road).
Matches are written to ask.json {id: hedge} and passed to cls_fix_v2 to swap the geometry as is (hedge, green, height = LiDAR p95 clamped to [0.8,3.0] and <= original height; thickness > 4 m is blocked).
gold, night (night_tier or upper-half brightness < 70), no change: byte-identical copy."""
import json, os, sys, shutil, numpy as np
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
sys.path.insert(0, G4 + '/physai_cls_v41'); import cls_probe, cls_fix_v2
PW = cls_fix_v2.PW
GOLD = set(t.split('/')[-2] if '/' in t else t for x in (open(G4 + '/physai_wall_v40/list_gold.txt') if os.path.exists(G4 + '/physai_wall_v40/list_gold.txt') else ()) for t in x.split())
NIGHT = set((json.load(open(G4 + '/chain_physai_v40/night_tier.json'))['keys'] if os.path.exists(G4 + '/chain_physai_v40/night_tier.json') else []))
VEG = float(os.environ.get('HG_VEG', 0.5)); BW = float(os.environ.get('HG_BW', 0.3)); HMAX = float(os.environ.get('HG_HMAX', 3.0))
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    log = dict(key=key)
    def wl():
        if logp: json.dump(log, open(logp + '.new', 'w'), ensure_ascii=False, indent=1); os.replace(logp + '.new', logp)
    def same(why):
        log['skip'] = why; shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, why)
    if key in GOLD and not os.environ.get('HG_GOLD_TEST'): return same('gold')
    if key in NIGHT: return same('night_tier')
    td = os.path.join(os.path.dirname(os.path.abspath(sout)), '_hg'); wd = f'{td}/{key}'; os.makedirs(wd, exist_ok=True)
    cls_probe.main(sin, key, wd, nocrop=True)
    R = json.load(open(wd + '/cand.json'))
    if not R.get('day'): return same('night_dark')
    S = json.load(open(sin)); OB = {o.get('id'): o for o in S['objects']}
    P = np.load(f'{PW.ST}/{key}/materials/points.npz')['P'][:, :3]
    ask = {}; rows = []
    for c in R['cands']:
        sg = c.get('seg')
        if not sg: continue
        r = dict(id=c['id'], cat=c['cat'], veg=sg['veg'], bw=sg['bw'], px=c.get('pxtot', 0), smin=c['smin'], smax=c['smax'], h=c['h'])
        if not (sg['veg'] >= VEG and sg['bw'] <= BW and c.get('pxtot', 0) >= 3000 and c['smax'] >= 2.0 and c['smax'] >= 1.5 * max(c['smin'], 0.1)): continue
        pv = json.dumps(OB[c['id']].get('provenance', {})).lower()   # v2 (chain v3 self-test n42ac1dc3): grass on rock cuts / retaining walls is not a hedge
        if 'rock' in pv or 'retaining' in pv or 'retaining' in str(c['cat']).lower(): r['why'] = 'rock_or_retaining'; rows.append(r); continue
        U = cls_fix_v2.units(OB[c['id']])
        if not U: r['why'] = 'tilt'; rows.append(r); continue
        z0 = min(u[5] for u in U); z1 = max(u[6] for u in U)
        G = np.concatenate([cls_fix_v2.pts_in(P, u, 1.5, 1.5) for u in U]); base = z0
        if len(G) >= 30:
            g = float(np.percentile(G[:, 2], 3))
            if z0 + 0.3 < g < z0 + 3.0: base = g
        Q = np.concatenate([cls_fix_v2.pts_in(P, u) for u in U]); Q = Q[(Q[:, 2] > base + 0.2) & (Q[:, 2] < z1 + 1.0)]
        r['nlid'] = int(len(Q))
        if len(Q) < 30: r['why'] = 'few_lidar'; rows.append(r); continue
        r['lid95'] = round(float(np.percentile(Q[:, 2], 95) - base), 2)
        if r['lid95'] > HMAX: r['why'] = 'lidar_tall'; rows.append(r); continue
        r['why'] = 'hedge'; rows.append(r); ask[c['id']] = dict(cls='hedge', ans='rule')
    log['cands'] = rows
    if not ask: return same('no_hedge')
    json.dump(ask, open(wd + '/ask.json.new', 'w')); os.replace(wd + '/ask.json.new', wd + '/ask.json')
    cls_fix_v2.main(sin, sout, key, td, wd + '/fix_log.json')
    st = json.load(open(wd + '/fix_log.json'))['stat']; log['fix'] = st
    if not st.get('hedge'): return same('blocked')
    wl(); print(key, 'hedge', st['hedge'])
if __name__ == '__main__':
    a = sys.argv[1:]; lg = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    main(a[0], a[1], a[2], lg)

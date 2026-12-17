#!/usr/bin/env python3
"""fl_fix.py SCENE_IN SCENE_OUT KEY [--log LOG.json] (fix_day_v42 class 6: unsupported floating objects). Detection in fl_detect.py.
Only two cases are fixed (other categories are only counted, not fixed: shrubs are often on slopes/terraces where ground estimate is unstable; streetlights/signals/signs have gaps between template parts, not truly floating):
 T1 whole tree floating (tree/bare tree/palm tree/conifer, bottom - ground > 1.5 m, nothing except vegetation supports it below) -> delete.
 T2 crown separated from trunk (crown part group not connected to trunk, height above ground > 1.5 m, touches nothing else; usually trunk is not under crown and offset several meters laterally) -> move trunk horizontally directly below crown center,
    extend trunk top to crown center height, trunk bottom fixed; after move check trunk does not go into building (if trunk footprint intersects building footprint >30%, delete whole tree instead).
gold segments unchanged. Write .new then mv; on reject, output = input."""
import json, os, sys, shutil, copy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fixlib import skip_reason, wjson, add_prov, parse_args, is_trunk, is_crown, part_fp, buildings, bld_overlap
import fl_detect as F
TREE = ('tree', 'bare tree', 'palm tree', 'conifer')
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    log = dict(key=key, tool='fl_fix', params=dict(gap=F.GAP))
    def wl():
        if logp: wjson(log, logp, indent=1)
    def same(why):
        log['skip'] = why; shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, why)
    sk = skip_reason(key, photo=False)
    if sk: return same(sk)
    S = json.load(open(sin)); h, info = F.detect(S); P = info.pop('_parts', {})
    log['detected_obj'] = {i: v for i, v in info.items()}; log['detected_parts'] = P
    B = buildings(S); dele = set(); rows = []
    for i, v in info.items():
        if v['cat'] in TREE: dele.add(i); rows.append(dict(id=i, act='delete_floating_tree', gap=v['gap']))
    byid = {}
    for n, o in enumerate(S['objects']): byid.setdefault(o.get('id'), n)
    for i, v in P.items():
        if v['cat'] not in TREE or i in dele: continue
        n = byid[i]; o = copy.deepcopy(S['objects'][n]); parts = o.get('parts') or []
        tr = [p for p in parts if is_trunk(p) and p.get('center') is not None]; cr = [p for p in parts if is_crown(p) and p.get('center') is not None]
        if len(tr) != 1 or not cr or not set(v['parts']) <= {j for j, p in enumerate(parts) if is_crown(p)}: rows.append(dict(id=i, act='skip_shape')); continue
        t = tr[0]; cc = np.mean([np.asarray(p['center'], float) for p in cr], 0); bot = t['center'][2] - t['size'][2] / 2
        top = cc[2]; t['center'] = [float(cc[0]), float(cc[1]), float((bot + top) / 2)]; t['size'] = [t['size'][0], t['size'][1], float(top - bot)]
        if bld_overlap(part_fp(t), bot, top, B)[0] > 0.3: dele.add(i); rows.append(dict(id=i, act='delete_trunk_in_bld', gap=v['gap'])); continue
        for b in o.get('boxes') or []:
            pass
        add_prov(o, 'fl_fix_v42', 'crown not connected to trunk (floating crown): trunk moved under crown centre')
        S['objects'][n] = o; rows.append(dict(id=i, act='move_trunk', gap=v['gap']))
    if dele: S['objects'] = [o for o in S['objects'] if o.get('id') not in dele]
    log['rows'] = rows
    if not any(r['act'] in ('delete_floating_tree', 'move_trunk', 'delete_trunk_in_bld') for r in rows): return same('none_actionable')
    h2, i2 = F.detect(S); p2 = i2.pop('_parts', {})
    log['recheck'] = dict(tree_obj_after=sum(v['cat'] in TREE for v in i2.values()), tree_parts_after=sum(v['cat'] in TREE for v in p2.values()))
    S.setdefault('fix_day_v42', {})['fl'] = dict(deleted=len(dele), moved=sum(r['act'] == 'move_trunk' for r in rows))
    wjson(S, sout); wl(); print(key, 'fl', log['recheck'], len(rows))
if __name__ == '__main__':
    a, lg, _ = parse_args(sys.argv[1:]); main(a[0], a[1], a[2], lg)

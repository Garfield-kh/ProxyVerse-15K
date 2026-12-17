#!/usr/bin/env python3
"""mk_affected_b.py (= mk_affected.py + conifer_revert column, used by fix6b)
mk_affected.py [OUT] (p19 ask6): summarizes OUT/counts/*.json -> OUT/affected.tsv (sorted by total, descending; 0 = no re-render needed) + totals on screen.
columns: seg total bare_tree pole_to_lamp added_sign added_guardrail tree_to_cone tree_to_palm tree_to_ellipsoid steps_changed step_status input_version mapping (bare/treek answer counts: exact/moved key/dropped)"""
import glob, json, os, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/r_v37/add605_v41/ask6fix/out')
rows = []; agg = {}; st = {}
for f in glob.glob(OUT + '/counts/*.json'):
    try:
        C = json.load(open(f))
    except ValueError:
        continue
    S = C.get('steps', {}); g = lambda s, k: int((S.get(s) or {}).get(k, 0) or 0)
    v = [g('CONIFER_REV', 'conifer_revert'), g('BARE_A', 'bare'), g('POLE_A', 'lamp'), g('SIGN_A', 'sign_add'), g('FENCE_A', 'fence_add'), g('TREE_A', 'tree_cone'), g('TREE_A', 'tree_palm'), g('TREE_A', 'tree_ell')]
    stat = ' '.join(f"{s}:{(i or {}).get('status')}" for s, i in S.items()) or C.get('skip', '')
    for s, i in S.items():
        st.setdefault(s, {}); st[s][i.get('status')] = st[s].get(i.get('status'), 0) + 1
    mp = ' '.join(f"{s}:" + ','.join(f'{a}={b}' for a, b in i['map'].items() if b) for s, i in S.items() if i.get('map'))
    rows.append([C['key'], sum(v)] + v + [','.join(C.get('changed', [])) or '-', stat, C.get('src_tag', ''), mp or '-'])
    for j, n in enumerate(['conifer_revert', 'bare', 'lamp', 'sign_add', 'fence_add', 'tree_cone', 'tree_palm', 'tree_ell']):
        agg[n] = agg.get(n, 0) + v[j]
rows.sort(key=lambda r: (-r[1], r[0]))
H = ['key', 'total', 'conifer_revert', 'bare', 'lamp', 'sign_add', 'fence_add', 'tree_cone', 'tree_palm', 'tree_ell', 'changed', 'status', 'src', 'map']
t = OUT + '/affected.tsv.tmp'
with open(t, 'w') as fo:
    fo.write('\t'.join(H) + '\n')
    for r in rows:
        fo.write('\t'.join(map(str, r)) + '\n')
os.replace(t, OUT + '/affected.tsv')
print('segs', len(rows), 'affected(total>0)', sum(r[1] > 0 for r in rows), 'sum', agg)
for s, d in st.items():
    print(' ', s, d)

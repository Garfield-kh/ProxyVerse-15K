

import sys, os, json, re, subprocess, shutil, importlib.util
import numpy as np
D = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
PY = ((__import__("os").environ.get("PV_PY_GEOMCHK") or "python"))
INNER = os.environ.get('D44V2_INNER', f'{D}/g4/bldkeep/gate_bldmiss.py')
E2P = f'{D}/g4/full/qa_next2/m_ground_edge_d44v2.py'
key, cand, base, out = sys.argv[1:5]
rc = subprocess.call([PY, INNER] + sys.argv[1:])
vj = os.path.join(out, 'verdict_gt.json')
if not os.path.exists(vj):
    sys.exit(rc)
d = json.load(open(vj))
shutil.copy(vj, os.path.join(out, 'verdict_gt_d44old.json'))
blk = {}
try:
    sys.path.insert(0, f'{D}/g4/gate_rl'); import gtlib_gt1b as L
    acc = d.get('acc_dir')
    if not acc:
        raise RuntimeError('no acc_dir in verdict')
    ev = acc + '/_eval/g'
    K = ('GROUND_HOLE', 'GROUND_BAY')
    reg = {lab: [it for it in (L.reg_det(ev, lab, key).get('w1_ground', {}).get('items') or []) if it.get('cls') in K] for lab in ('base', 'cand')}
    E2 = None
    def v2items(lab, path):
        global E2
        if not any(it['cls'] == 'GROUND_HOLE' for it in reg[lab]):
            return reg[lab], 'reuse'
        if E2 is None:
            sp = importlib.util.spec_from_file_location('E2', E2P); E2 = importlib.util.module_from_spec(sp); sp.loader.exec_module(E2)
        S = json.load(open(path))
        return [dict(cls=h['kind'], id=None, at=h['xy'], area=h.get('area')) for h in E2.detect(S) if h['kind'] in K], 'redetect'
    def count(ci, bi):
        bh = [np.asarray(it['at'][:2], float) for it in bi if it.get('at')]
        return [it for it in ci if not it.get('at') or not any(np.linalg.norm(np.asarray(it['at'][:2], float) - b) < 3.0 for b in bh)]
    nb, mb = v2items('base', base); nc, mc = v2items('cand', cand)
    old_n = len(count(reg['cand'], reg['base'])); new_items = count(nc, nb); new_n = len(new_items)
    cap = (d.get('cap') or {}).get('D44')
    inner_n = ((d.get('info') or {}).get('cand') or {}).get('D44')
    blk = dict(old=old_n, new=new_n, cap=cap, inner_info_D44=inner_n, consistent=(inner_n is None or inner_n == old_n), base_mode=mb, cand_mode=mc,
               reg_cand=len(reg['cand']), reg_base=len(reg['base']), v2_cand=len(nc), v2_base=len(nb), new_items=new_items)
    if cap is None:
        raise RuntimeError('no D44 cap in verdict')
    rs = [x for x in (d.get('reasons') or []) if not x.startswith('GT D44 touched=')]
    if new_n > cap:
        rs.append(f'GT D44 touched={new_n} > cap {cap}')
    if rs != list(d.get('reasons') or []):
        blk['changed'] = dict(before=d.get('reasons'), after=rs)
    d['reasons'] = rs; d['passed'] = not rs
except Exception as e:
    blk = dict(error=repr(e)); d.setdefault('LOUD', []).append(f'D44V2 failed {e!r} -> inner verdict kept')
d['d44v2'] = blk
json.dump(d, open(vj, 'w'), indent=1, default=str)
print('gate_d44v2', key, 'passed', d.get('passed'), 'D44 old', blk.get('old'), 'new', blk.get('new'), 'cap', blk.get('cap'), 'consistent', blk.get('consistent'), blk.get('error', ''))
sys.exit(rc)

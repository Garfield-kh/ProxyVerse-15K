

import json, os, re, subprocess, sys, glob
from pathlib import Path
H = Path((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3'))
GPY = ((__import__("os").environ.get("PV_PY_GEOMCHK") or "python"))
REO = Path((__import__("os").environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_v2_bld/exp_v24/registry_eval3'))
MAX_TRY = 4
NEWRE = re.compile(r'fill_rail_\d{3}')

def case_dets(cid):
    for f in sorted((REO / 'defect_registry').glob(f'{cid}*.yaml')):
        t = open(f).read()
        if not re.search(r'^id: *' + cid + r' *$', t, re.M):
            continue
        m = re.search(r'^detector:\n(?:  .*\n)*?  names:\n((?:  - .*\n)+)', t, re.M)
        return [x.strip()[2:].strip() for x in m.group(1).splitlines()] if m else []
    return []

def ids_in(x):
    return set(NEWRE.findall(json.dumps(x, default=str)))

def flagged(key, ad, reasons, new_ids):
    E = ad / '_eval/g'; out = {}
    lab = (E / 'reglabel_cand.txt').read_text().strip() if (E / 'reglabel_cand.txt').exists() else None
    labb = (E / 'reglabel_base.txt').read_text().strip() if (E / 'reglabel_base.txt').exists() else None
    det = det0 = {}
    if lab and (REO / f'runs/{lab}/scenes/{key}.json').exists():
        det = json.load(open(REO / f'runs/{lab}/scenes/{key}.json')).get('det', {})
    if labb and (REO / f'runs/{labb}/scenes/{key}.json').exists():
        det0 = json.load(open(REO / f'runs/{labb}/scenes/{key}.json')).get('det', {})
    for r in reasons:
        m = re.match(r'reg (D\d+) ', r); hit = set()
        if m:
            for dn in case_dets(m.group(1)):
                hit |= ids_in(det.get(dn, {})) - ids_in(det0.get(dn, {}))
        else:
            for sub in ('ca/cand', 'hard/cand', 'traj/cand'):
                for f in glob.glob(str(E / sub / '**/*.json'), recursive=True):
                    try:
                        hit |= ids_in(json.load(open(f)))
                    except Exception:
                        pass
        out[r] = sorted(hit & new_ids)
    return out

def main():
    key, inp, od = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    sc = od / 'rail/scene.json'; rec = dict(key=key, tries=[])
    vs = [v.strip() for v in (od / 'variants.txt').read_text().split()] if (od / 'variants.txt').exists() else []
    if 'rail' not in vs or not sc.exists():
        rec['status'] = 'no_candidate'; json.dump(rec, open(od / 'retry_g18.json', 'w'), indent=1); return
    S = json.load(open(sc)); allp = od / 'rail/scene_all.json'
    if not allp.exists():
        json.dump(S, open(allp, 'w'))
    base = os.environ.get('RAIL_GATE_BASE') or inp; ground = os.environ.get('RAIL_GATE_GROUND') == '1'
    new_ids = {str(o['id']) for o in S['objects'] if NEWRE.fullmatch(str(o.get('id')))}
    rec.update(base=base, ground=ground, n_new0=len(new_ids)); dropped = []
    for t in range(MAX_TRY):
        ad = od / f'gate_g18_t{t}'
        p = subprocess.run([GPY, str(H / 'ds/accept_ng.py'), key, str(sc), base, str(ad)] + (['--ground'] if ground else []),
                           capture_output=True, text=True)
        try:
            v = json.load(open(ad / 'verdict.json'))
        except Exception as e:
            rec['tries'].append(dict(t=t, error=repr(e), stderr=p.stderr[-300:])); rec['status'] = 'gate_error'; break
        tr = dict(t=t, passed=v['passed'], reasons=v.get('reasons', []), abs_reasons=v.get('abs_reasons', []), n_new=len(new_ids))
        rec['tries'].append(tr)
        if v['passed']:
            rec['status'] = 'passed'; break
        if v.get('abs_reasons'):
            pass
        fl = flagged(key, ad, v.get('reasons', []) + v.get('abs_reasons', []), new_ids); tr['flagged'] = fl
        drop = set(x for ids in fl.values() for x in ids)
        unexplained = [r for r, ids in fl.items() if not ids]
        tr['unexplained'] = unexplained
        if not drop:
            rec['status'] = 'failed_unattributed'; break
        S['objects'] = [o for o in S['objects'] if str(o.get('id')) not in drop]; new_ids -= drop; dropped += sorted(drop)
        if not new_ids:
            rec['status'] = 'all_dropped'; break
        json.dump(S, open(str(sc) + '.tmp', 'w')); os.replace(str(sc) + '.tmp', sc)
    else:
        rec['status'] = 'max_tries'
    rec['dropped'] = dropped; rec['n_new'] = len(new_ids)
    ok = rec['status'] == 'passed'
    (od / 'variants.txt').write_text('rail\n' if ok else '')
    lj = json.load(open(od / 'lane.json')); lj['variants'] = ['rail'] if ok else []; lj['g18_retry'] = dict(status=rec['status'], dropped=dropped, n_new=len(new_ids))
    lj['n_added'] = len(new_ids) if ok else 0
    json.dump(lj, open(od / 'lane.json', 'w'), indent=1)
    json.dump(rec, open(od / 'retry_g18.json', 'w'), indent=1)
    print('RAIL_RETRY', key, rec['status'], 'dropped', dropped, 'kept', len(new_ids))

if __name__ == '__main__':
    main()

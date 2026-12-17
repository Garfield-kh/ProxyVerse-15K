
"""m_rider_ds.py (release copy; see the README)"""

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0,(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import sys as _g12_sys
if (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds') not in _g12_sys.path: _g12_sys.path.insert(1, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'))
from _ds_input_policy import default_ds_staging
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from _class_io_ds import ds_file, label_files, write_entities, tag_changes
from det_rider_ds import scan, scan_scene

GPY = ((__import__("os").environ.get("PV_PY_GEOMCHK") or "python"))
SV = Path((__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/sv_v25/sv_addriders.py'))
READY = True

def conversion_only(original, proposed, log, eligible):

    added = {a['id'] for a in log.get('added', [])}
    converted = {a['id'] for a in log.get('converted', [])}
    from reg_ds.io_ds import objects
    previous = objects(original)
    now = objects(dict(proposed, objects=[o for o in proposed['objects'] if o['id'] not in added]))
    if (converted & set(eligible)) - set(previous):
        raise ValueError('reported rider identity is absent or ambiguous')
    permitted = converted & set(previous) & set(eligible)
    if permitted - set(now):
        raise ValueError('reported conversion missing from rider output')
    result = dict(original, objects=[now[o['id']] if o['id'] in permitted else o for o in original['objects']])
    return result, len(added), len(permitted)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--key', required=True)
    ap.add_argument('--staging', default=default_ds_staging())
    ap.add_argument('--frozen', action='store_true')
    ap.add_argument('--detect-only', action='store_true')
    a = ap.parse_args()
    inp = ds_file(a.inp)
    label_files(a.staging, a.key)
    source = inp.read_text()
    scene = json.loads(source)
    before = scan(a.key, inp, a.staging)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    result, dropped, converted = scene, 0, 0
    if not a.detect_only and before['n_miss']:
        if not SV.is_file():
            raise FileNotFoundError('accepted rider CODE dependency unavailable: ' + str(SV))
        work = out / '_sv'
        env = dict(os.environ, DS_STAGING=str(ds_file(a.staging)), CUDA_VISIBLE_DEVICES='',
                   PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
        cmd = [GPY, str(Path((__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'))/'_rider_runtime_ds.py'), '--script', str(SV),
               '--key', a.key, '--base', str(inp), '--out', str(work), '--staging', str(ds_file(a.staging))]
        with (out/'sv_addriders.log').open('x') as stream:
            subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        raw = json.loads((work/'added_riders.json').read_text())
        result, dropped, converted = conversion_only(scene, json.loads((work/'scene.json').read_text()),
                                                     raw, {x['id'] for x in before['miss']})
    result = tag_changes(scene, result, 'm_rider_ds')
    if a.detect_only:
        after = before
    else:

        from _class_io_ds import preserve_source_entities
        encoded = preserve_source_entities(source, scene, result)
        after = scan_scene(a.key, result, a.staging)
    report = dict(module='m_rider_ds', key=a.key, frozen=a.frozen, detect_only=a.detect_only,
                  before=before, after=after, converted=converted, dropped_added=dropped)
    write_entities(out, 'm_rider_ds', scene, result, before['miss'], after['miss'], 'RIDER_MISSING', report)
    with (out/'m_rider_ds_log.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    if not a.detect_only:
        with (out/'scene.json').open('x') as stream:
            stream.write(encoded)
    print(json.dumps(dict(before=before['n_miss'], after=after['n_miss'], converted=converted, dropped_added=dropped)))

if __name__ == '__main__':
    main()

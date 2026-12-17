

import argparse, json, os, subprocess, sys
import numpy as np
D = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22'); H = D + '/harness_gold_v3'
sys.path.insert(0, H + '/ds/pole')
import m_pole_ds as MP

def probe(path, out, key):
    env = dict(os.environ, OMP_NUM_THREADS='8', RE3_THREADS='3')
    subprocess.run([((__import__("os").environ.get("PV_PY_MAIN") or "python")), H + '/gate/registry_eval3/probe.py', '--scene', path, '--out', out,
                    '--det', 'lamp_float', '--ref', 'none', '--nosky', '--key', key], env=env, cwd='/tmp', capture_output=True)
    return json.load(open(out))['det']['lamp_float'].get('items') or []

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cur = a.inp; log = dict(passes=[])
    for it in range(2):
        items = probe(cur, a.out + f'/probe_{it}.json', a.key); log['passes'].append(items)
        if not items:
            break
        S = json.load(open(cur)); byid = {o.get('id'): o for o in S['objects']}; n = 0
        for h in items:
            lift = float(h.get('lift', 0))
            for i in h.get('ids') or []:
                o = byid.get(i)
                if o is None or not o.get('parts') or str(o.get('kind', '')).lower() == 'dynamic':
                    continue
                pl = min(o['parts'], key=lambda p: float(np.asarray(MP.corners(p))[:, 2].min()))
                c = list(map(float, pl['center'])); s = list(map(float, pl['size'])); d = lift + 0.05
                c[2] -= d / 2; s[2] += d; pl['center'] = c; pl['size'] = s; n += 1
                if o.get('boxes'):
                    allc = np.array([MP.corners(p) for p in o['parts']]).reshape(-1, 3); lo, hi = allc.min(0), allc.max(0)
                    for bx in o['boxes']:
                        bx['center'] = ((lo + hi) / 2).tolist(); bx['size'] = (hi - lo).tolist(); bx['R'] = np.eye(3).tolist()
                o.setdefault('w7_fix', []).append(f'sink_tail: lowest part extended {d:.2f} m to the ground (D15)')
        if not n:
            break
        cur = a.out + f'/scene_{it}.json'; json.dump(S, open(cur, 'w'))
    S = json.load(open(cur)); json.dump(S, open(a.out + '/scene.json', 'w'))
    json.dump(log, open(a.out + '/sink_log.json', 'w'), indent=1)
    print(json.dumps(dict(key=a.key, passes=[len(p) for p in log['passes']])))

if __name__ == '__main__':
    main()



import argparse, json, os, subprocess
import numpy as np
H = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3")
OPY = ((__import__('os').environ.get('PV_PY_MAIN') or 'python'))
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--base", required=True); ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

def floats(scene, tag):
    o = f"{a.out}/_float_{tag}.json"
    subprocess.run([OPY, f"{H}/gate/registry_eval3/probe.py", "--scene", scene, "--out", o, "--key", a.key, "--ref", "none", "--nosky", "--det", "float_parts"],
                   stdout=open(f"{a.out}/_float_{tag}.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    return json.load(open(o))["det"]["float_parts"]

B = json.load(open(a.base)); S = json.load(open(a.inp))
old = {str(o.get("id")): json.dumps(o, sort_keys=True) for o in B["objects"]}
byid = {str(o.get("id")): o for o in S["objects"]}
f0 = floats(a.inp, "before"); log = dict(module="m_bld_float_revert", float_before=f0["n"], items=[])
nfix = 0; f1 = f0; bold = {str(o.get("id")): o for o in B["objects"]}
for rnd in range(3):
    n = 0; idx = {str(o.get("id")): k for k, o in enumerate(S["objects"])}
    for it in f1["items"]:
        ids = [str(x) for x in it.get("ids") or []]
        ents = [S["objects"][idx[i]] if i in idx else None for i in ids]
        if not ids or any(e is None for e in ents) or any(str(e.get("category", "")).lower() not in ("building", "house") for e in ents):
            continue
        if any(i not in bold for i in ids) or all(old.get(i) == json.dumps(e, sort_keys=True) for i, e in zip(ids, ents)):
            continue
        for i in ids:
            if old.get(i) != json.dumps(S["objects"][idx[i]], sort_keys=True):
                mem = [m for m in S["objects"][idx[i]].get("bld_group_members") or [] if m != i and m in bold]
                S["objects"][idx[i]] = json.loads(json.dumps(bold[i])); n += 1
                S["objects"] += [json.loads(json.dumps(bold[m])) for m in mem if m not in idx]
        log["items"].append(dict(ids=ids, lift=it["lift"], vol=it.get("vol"), round=rnd, res="reverted"))
    if not n:
        break
    nfix += n; tmp = f"{a.out}/_cand.json"; json.dump(S, open(tmp, "w")); f1 = floats(tmp, f"r{rnd}")
tmp = f"{a.out}/_cand.json"; json.dump(S, open(tmp, "w"))
log.update(entities_reverted=nfix, float_after=f1["n"])
if nfix and f1["n"] < f0["n"]:
    os.replace(tmp, f"{a.out}/scene.json"); log["kept"] = True
else:
    json.dump(json.load(open(a.inp)), open(f"{a.out}/scene.json", "w")); log["kept"] = False
json.dump(log, open(f"{a.out}/float_revert.json", "w"), indent=1)
print({k: v for k, v in log.items() if k != "items"})

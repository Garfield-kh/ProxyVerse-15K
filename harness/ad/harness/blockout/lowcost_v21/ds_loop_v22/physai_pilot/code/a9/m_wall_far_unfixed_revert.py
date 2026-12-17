

import argparse, json, os, sys
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD); os.chdir(MOD)
import m_thin_bld as M

ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--base", required=True); ap.add_argument("--in", dest="inp", required=True)
ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
B = json.load(open(a.base)); S = json.load(open(a.inp)); ctx = dict(key=a.key)
bold = {str(o.get("id")): o for o in B["objects"]}
h0 = M.detect(S, ctx); ids = []
for h in h0:
    o = S["objects"][h["i"]]; oid = str(o.get("id"))
    if "wall_far" in json.dumps(o.get("provenance_a9", "")) and oid in bold and oid not in ids:
        ids.append(oid)
idx = {str(o.get("id")): k for k, o in enumerate(S["objects"])}; add = []
for oid in ids:
    o = S["objects"][idx[oid]]
    mem = [m for m in o.get("bld_group_members") or [] if m != oid and m in bold and m not in idx]
    S["objects"][idx[oid]] = json.loads(json.dumps(bold[oid])); add += [json.loads(json.dumps(bold[m])) for m in mem]
S["objects"] += add
h1 = M.detect(S, ctx)
json.dump(S, open(f"{a.out}/scene.json", "w"))
log = dict(module="m_wall_far_unfixed_revert", thin_before=len(h0), thin_after=len(h1), reverted=ids, members_restored=len(add))
json.dump(log, open(f"{a.out}/unfixed_revert.json", "w"), indent=1); print(log)

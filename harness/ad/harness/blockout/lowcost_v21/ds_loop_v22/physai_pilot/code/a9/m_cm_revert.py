

import argparse, json, os
ap = argparse.ArgumentParser()
for k in ("base", "cand", "base_reg", "cand_reg", "out"): ap.add_argument("--" + k, required=True)
a = ap.parse_args()

def find(o, k):
    if isinstance(o, dict):
        if k in o and isinstance(o[k], dict) and "n" in o[k]: return o[k]
        for v in o.values():
            r = find(v, k)
            if r: return r
    return None

def bad_ids(reg):
    R = json.load(open(reg)); s = set()
    w = find(R, "w7_thin") or {}; s |= {str(i.get("id")) for i in w.get("items") or [] if i.get("id") is not None}
    f = find(R, "float_parts") or {}
    for i in f.get("items") or []: s |= {str(x) for x in i.get("ids") or []}
    return s

new = bad_ids(a.cand_reg) - bad_ids(a.base_reg)
B = {str(o.get("id")): o for o in json.load(open(a.base))["objects"]}
S = json.load(open(a.cand)); out, rev = [], []
for o in S["objects"]:
    i = str(o.get("id"))
    if i in new and i in B: out.append(B[i]); rev.append(i)
    else: out.append(o)
S["objects"] = out
os.makedirs(a.out, exist_ok=True)
json.dump(S, open(f"{a.out}/scene.json", "w"))
json.dump(dict(module="m_cm_revert", new_bad=sorted(new), reverted=rev), open(f"{a.out}/m_cm_revert_log.json", "w"), indent=1)
print("CM_REVERT new_bad", len(new), "reverted", len(rev))

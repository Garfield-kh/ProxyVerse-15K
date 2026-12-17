

import argparse, json, os, sys
import numpy as np
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD)
import w2lib as W
OCC, ROWS = 0.7, 0.95
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
S = json.load(open(a.inp)); log = dict(module="m_bridge_gate", occ_min=OCC, rows_min=ROWS, kept=[], removed=[])
decks = [o for o in S["objects"] if o.get("role") == "bridge_deck"]
if decks:
    Ld = W.Lidar(a.key); X = Ld.Xs
    bad = set()
    for o in decks:
        p = o["parts"][0]; c = np.array(p["center"]); s = np.array(p["size"]); R = np.array(p["R"])
        loc = (X - c) @ R
        inb = (np.abs(loc[:, 0]) <= s[0] / 2) & (np.abs(loc[:, 1]) <= s[1] / 2) & (np.abs(loc[:, 2]) <= s[2] / 2 + 0.5)
        nx, ny = max(int(np.ceil(s[0])), 1), max(int(np.ceil(s[1])), 1)
        ix = np.clip((loc[inb, 0] + s[0] / 2).astype(int), 0, nx - 1); iy = np.clip((loc[inb, 1] + s[1] / 2).astype(int), 0, ny - 1)
        occ = len(set(zip(ix.tolist(), iy.tolist()))) / (nx * ny); rows = len(set(iy.tolist())) / ny
        r = dict(id=o["id"], size=[round(float(x), 1) for x in s], pts=int(inb.sum()), occ=round(occ, 3), rows=round(rows, 3))
        if occ >= OCC and rows >= ROWS: log["kept"].append(r)
        else: log["removed"].append(r); bad.add(o["id"])
    S["objects"] = [o for o in S["objects"] if o.get("id") not in bad]
os.makedirs(a.out, exist_ok=True)
json.dump(S, open(os.path.join(a.out, "scene.json"), "w"))
json.dump(log, open(os.path.join(a.out, "m_bridge_gate_log.json"), "w"), indent=1)
print("BRIDGE_GATE kept", len(log["kept"]), "removed", len(log["removed"]))

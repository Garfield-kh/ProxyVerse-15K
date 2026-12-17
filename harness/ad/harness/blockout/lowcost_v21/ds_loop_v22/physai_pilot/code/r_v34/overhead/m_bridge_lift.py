

import argparse, copy, json, os
import numpy as np
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", default=""); a.add_argument("--scan", action="store_true"); x = a.parse_args()
S = json.load(open(x.i)); K = x.key; O = S["objects"]; d = np.load(f"{PP}/a6/pts/{K}.npz"); X = d["X"].astype(float); L = d["L"]; dyn = np.isin(L, [11, 12, 13, 14, 15, 16, 17, 18])
log = []; extra = []; drop = []
for o in O:
    if str(o.get("category")).lower() not in ("building", "wall"): continue
    new = []; ch = False
    for p in o.get("parts") or []:
        s = p.get("size"); c = p.get("center"); new.append(p)
        if not s or c is None or p.get("shape") not in (None, "box"): continue
        R = np.asarray(p.get("R") or np.eye(3), float); c = np.asarray(c, float); s = np.asarray(s, float)
        if abs(R[2, 2]) < .95: continue
        ax = 0 if s[0] >= s[1] else 1
        if s[ax] < 20 or s[1 - ax] > 12: continue
        u = R[:, ax]; w = R[:, 1 - ax]; half = s[ax] / 2; dx = X - c; ss = dx @ u; ww = dx @ w; A = (np.abs(ss) <= half) & (np.abs(ww) <= s[1 - ax] / 2 + 1)
        rd = A & (L == 0)
        if rd.sum() < 100: continue
        g = float(np.percentile(X[rd, 2], 20)); hz = X[:, 2] - g; nb = int(np.ceil(2 * half)); b = np.clip(np.floor(ss + half).astype(int), 0, nb - 1)
        cnt = lambda m: np.bincount(b[m], minlength=nb)
        lo = cnt(A & ~dyn & (hz > .5) & (hz < 3.4)); up = cnt(A & (hz >= 3.4) & (hz < 14)); rb = cnt(rd)
        opn = (lo <= np.maximum(3, .2 * up)) & (rb >= 3); best = 0; i0 = None; span = None
        for i in range(nb + 1):
            if i < nb and opn[i]:
                if i0 is None: i0 = i
            else:
                if i0 is not None and i - i0 > best: best = i - i0; span = (i0, i)
                i0 = None
        e = dict(id=o.get("id"), size=np.round(s, 1).tolist(), road=int(rd.sum()), open=best, up=int(up.sum()), lo=int(lo.sum()))
        if best < 6 or up[span[0]:span[1]].sum() < 100: e["act"] = "keep"; log.append(e); continue
        B = A & (hz > 3.4) & (hz < 14) & (b >= span[0]) & (b < span[1]); zb = float(np.clip(np.percentile(hz[B], 5), 4.2, 8.)); top = c[2] + s[2] / 2; zt = max(float(np.percentile(hz[B], 95)) + .2 + g, g + zb + .8); zt = min(zt, max(top, g + zb + .8))
        if c[2] - s[2] / 2 - g >= 3: e["act"] = "keep_high"; log.append(e); continue
        z1 = g + zb; z2 = max(zt, z1 + .8); e.update(act="deck", zb=round(zb, 2), z2=round(z2 - g, 2), span=[span[0] - half, span[1] - half]); log.append(e)

        hit = []
        for o2 in O:
            if o2 is o or str(o2.get("category")).lower() in ("road", "terrain", "marking", "curb", "sidewalk", "ground", "crosswalk"): continue
            for p2 in o2.get("parts") or []:
                c2 = p2.get("center"); s2 = p2.get("size")
                if c2 is None or not s2: continue
                q2 = np.asarray(c2, float) - c
                if abs(q2 @ u) < half and abs(q2 @ w) < s[1 - ax] / 2 and c2[2] + s2[2] / 2 > z1 and c2[2] - s2[2] / 2 < z2: hit.append(o2.get("id"))

        tid = {str(o2.get("id")) for o2 in O if str(o2.get("id")) in set(map(str, hit)) and str(o2.get("category")).lower() in ("tree", "shrub", "bare tree")}
        other = sorted(set(map(str, hit)) - tid); e["press"] = other[:6]; e["buried_trees"] = sorted(tid)
        if zb < 4.5 or other: e["act"] = "keep_fail"; continue
        if not x.scan: drop += list(tid)
        if not x.scan:
            p["center"] = [float(c[0]), float(c[1]), (z1 + z2) / 2]; p["size"] = [float(s[0]), float(s[1]), z2 - z1]; extra.append(1); o["category"] = "bridge"
            for bx in o.get("boxes") or []:
                if len(o["parts"]) == 1: bx["center"] = p["center"]; bx["size"] = p["size"]
    if ch:
        o["parts"] = new
        if not new: drop.append(o.get("id"))
print("BRIDGE_LIFT", K[7:13], [(e["id"], e["size"], e["act"], e["open"], e["road"], e["up"], e["lo"]) for e in log])
if x.scan: raise SystemExit
os.makedirs(x.out, exist_ok=True); json.dump(log, open(x.out + "/bridge_lift_log.json", "w"), indent=0)
if extra:
    S["objects"] = [o for o in O if str(o.get("id")) not in set(map(str, drop))]
    json.dump(S, open(x.out + "/scene.json", "w"))

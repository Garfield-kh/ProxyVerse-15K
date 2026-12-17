

import argparse, json, os
import numpy as np
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
NPTS = 30; PAD = 0.5

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    GC = json.load(open(f"{PP}/code/a9/gold_crown.json"))
    S = json.load(open(a.scene)); z = np.load(f"{PP}/a6/pts/{a.key}.npz"); X = z["X"].astype(np.float64); V = X[z["L"] == 8]
    log = dict(key=a.key, gold=GC, lidar=0, capped=0, unchanged=0, items=[])
    for o in S["objects"]:
        if o.get("category") not in ("tree", "palm tree", "palm"): continue
        for p in o.get("parts") or []:
            if not (p.get("role") == "crown" or p.get("shape") in ("ell", "sphere", "cone")): continue
            c = np.array(p["center"], float); s = np.abs(np.array(p["size"], float)); R = np.array(p.get("R", np.eye(3)), float)
            z0, z1 = c[2] - s[2] / 2, c[2] + s[2] / 2
            near = (np.abs(V[:, 0] - c[0]) < s[:2].max() / 2 + PAD) & (np.abs(V[:, 1] - c[1]) < s[:2].max() / 2 + PAD) & (V[:, 2] >= z0) & (V[:, 2] <= z1)
            Q = V[near]
            if len(Q):
                loc = (Q - c) @ R; e = (loc[:, 0] / (s[0] / 2 + PAD)) ** 2 + (loc[:, 1] / (s[1] / 2 + PAD)) ** 2; Q, loc = Q[e <= 1], loc[e <= 1]
            old = (s.tolist(), c.tolist())
            if len(Q) >= NPTS:
                top = min(z1, float(np.percentile(Q[:, 2], 97))); hx = min(s[0] / 2, float(np.percentile(np.abs(loc[:, 0]), 95)) + PAD)
                hy = min(s[1] / 2, float(np.percentile(np.abs(loc[:, 1]), 95)) + PAD); bot = min(z0, top - 0.5); mode = "lidar"
            else:
                top = min(z1, z0 + GC["h_max"]); hx = min(s[0] / 2, GC["half_w_max"]); hy = min(s[1] / 2, GC["half_w_max"]); bot = z0; mode = "capped"
            ns = [2 * hx, 2 * hy, top - bot]
            if np.allclose(ns, s, atol=0.05): log["unchanged"] += 1; continue
            p["size"] = [float(x) for x in ns]; p["center"] = [float(c[0]), float(c[1]), float((top + bot) / 2)]
            log[mode] += 1; log["items"].append(dict(id=o.get("id"), mode=mode, n=int(len(Q)), old=[round(x, 1) for x in old[0]], new=[round(x, 1) for x in ns]))
            prov = o.get("provenance") if isinstance(o.get("provenance"), dict) else {}
            prov["a9_crown_lidar"] = f"{mode}: crown {old[0][2]:.1f} m tall -> {ns[2]:.1f}, width {max(old[0][:2]):.1f} -> {max(ns[:2]):.1f} ({len(Q)} veg LiDAR pts)"; o["provenance"] = prov
        if o.get("boxes") and o.get("parts"):
            allz = [(q["center"][2] - abs(q["size"][2]) / 2, q["center"][2] + abs(q["size"][2]) / 2) for q in o["parts"] if "center" in q]
            b = o["boxes"][0]
            if b.get("frame", -1) in (-1, None) and allz:
                lo, hi = min(x for x, _ in allz), max(y for _, y in allz); b["center"] = [b["center"][0], b["center"][1], (lo + hi) / 2]; b["size"] = [b["size"][0], b["size"][1], hi - lo]
    json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/crown_lidar.json", "w"), indent=1)
    print({k: log[k] for k in ("lidar", "capped", "unchanged")})

if __name__ == "__main__":
    main()

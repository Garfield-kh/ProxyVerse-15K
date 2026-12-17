

import argparse, copy, json, os, time
import numpy as np
from scipy.spatial import cKDTree

AD = (__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_adref")
VEG = {"tree", "palm tree", "palm", "shrub", "bush", "hedge", "vegetation"}
GAP_T = float(os.environ.get("FLOAT_GAP_T", 0.7)); R_G = 4.0; TRUNK_D = 0.3
BARK = [0.32, 0.27, 0.22]

def hull_box(o):
    if not (o.get("boxes") and len(o["boxes"]) == 1 and o["boxes"][0].get("frame", -1) == -1):
        return
    pts = []
    for q in o["parts"]:
        qR = np.array(q["R"], float); qs = np.array(q["size"], float) / 2; qc = np.array(q["center"], float)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append(qc + qR @ (qs * np.array([sx, sy, sz])))
    pts = np.array(pts); bR = np.array(o["boxes"][0]["R"], float); loc = pts @ bR
    lo, hi = loc.min(0), loc.max(0); o["boxes"][0]["center"] = (bR @ ((lo + hi) / 2)).tolist(); o["boxes"][0]["size"] = (hi - lo).tolist()

def zext(p):
    R = np.array(p["R"], float); s = np.array(p["size"], float) / 2; c = np.array(p["center"], float)
    h = np.abs(R[2]) @ s
    return c[2] - h, c[2] + h

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--detect_only", action="store_true"); a = ap.parse_args(); t0 = time.time()
    sc = json.load(open(a.scene)); G = np.load(f"{AD}/{a.key}/ground.npz")["G"].astype(np.float64); kd = cKDTree(G[:, :2])
    out = copy.deepcopy(sc); rep = dict(key=a.key, n_veg=0, FLOAT_NOTRUNK=0, FLOAT_GAP=0, PANCAKE=0, PANCAKE_FLOAT=0, ground_unknown=0, fixed=0, items=[])
    for o in out["objects"]:
        if o.get("category") not in VEG or o.get("kind", "static") != "static":
            continue
        cr = [p for p in o.get("parts") or [] if p.get("shape") in ("ell", "cone") and p.get("role") in (None, "crown", "head")]
        if not cr:
            continue
        rep["n_veg"] += 1; p = cr[0]; c = np.array(p["center"], float); s = np.array(p["size"], float)
        tr = [q for q in o["parts"] if q.get("role") == "trunk" and q.get("shape") == "cyl"]
        zb, zt = zext(p); ext = max(s[0], s[1]); flat = s[2] / max(ext, 1e-6)
        pan = flat < 0.35 and ext >= 3.0; rep["PANCAKE"] += int(pan)
        idx = kd.query_ball_point(c[:2], R_G)
        if not idx:
            rep["ground_unknown"] += 1; continue
        gz = float(np.median(G[idx, 2])); row = dict(id=o["id"], cat=o.get("category"), bottom_above_ground=round(zb - gz, 2), flat=round(flat, 2))
        if not tr and zb - gz >= GAP_T:
            rep["FLOAT_NOTRUNK"] += 1; rep["PANCAKE_FLOAT"] += int(pan); row["det"] = "FLOAT_NOTRUNK"
            if not a.detect_only:
                top = zb + 0.3 * (zt - zb); hgt = top - gz; d = float(min(TRUNK_D, max(hgt / 1.6, 0.055)))
                o["parts"].insert(0, dict(shape="cyl", center=[c[0], c[1], gz + hgt / 2], size=[d, d, hgt], R=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                                          rgb=BARK, role="trunk", axis=2))
                if p.get("role") is None:
                    p["role"] = "crown"
                o["category"] = "tree"; hull_box(o); rep["fixed"] += 1
                ot = o.get("obj_tmpl")
                if isinstance(ot, dict):
                    for it in ot.get("items", []):
                        it["template"] = "tree.broadleaf"; it["how"] = (it.get("how", "") + "; m_float_crown_v1 trunk to LiDAR ground").strip("; ")
                pv = o.get("provenance"); pv = pv if isinstance(pv, dict) else ({"orig": pv} if pv else {}); o["provenance"] = pv
                pv["float_crown"] = f"m_float_crown_v1: crown bottom {zb - gz:.2f} m above LiDAR ground, no trunk -> trunk added"
        elif tr:
            q = tr[0]; tb, tt = zext(q)
            if zb - tt >= GAP_T:
                rep["FLOAT_GAP"] += 1; row["det"] = "FLOAT_GAP"
                if not a.detect_only:
                    nt = zb + 0.3 * (zt - zb); qc = np.array(q["center"], float); qs = np.array(q["size"], float)
                    q["center"] = [qc[0], qc[1], (tb + nt) / 2]; q["size"] = [qs[0], qs[1], nt - tb]; hull_box(o); rep["fixed"] += 1
        if "det" in row:
            rep["items"].append(row)
    rep["secs"] = round(time.time() - t0, 1)
    os.makedirs(a.out, exist_ok=True)
    if not a.detect_only:
        json.dump(out, open(f"{a.out}/scene.json", "w"))
    json.dump(rep, open(f"{a.out}/float_report{'_det' if a.detect_only else ''}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "items"}))

if __name__ == "__main__":
    main()

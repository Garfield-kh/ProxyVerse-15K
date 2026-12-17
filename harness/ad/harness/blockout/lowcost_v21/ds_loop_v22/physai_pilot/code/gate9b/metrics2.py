

import json, os, re, subprocess, tempfile
import numpy as np
from shapely.geometry import Polygon, LineString
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot"); GPY = ((__import__('os').environ.get('PV_PY_GEOMCHK') or 'python'))
F = PP + "/../g4/full"
VEH = re.compile(r"^(car|truck|bus|vehicle|van|suv|trailer|motorcycle|bicycle|rider|moped|scooter|ambulance|cyclist)", re.I); PED = re.compile(r"person|pedestrian|human|people|walker|rider|cyclist", re.I)
def overhead(S):
    cams = np.array([np.array(c["c2w"])[:3, 3] for c in (S.get("cameras") or S.get("frames") or []) if "c2w" in c], float)
    corr = LineString(cams[:, :2]).buffer(2.5)
    hv = max([b["size"][2] for o in S["objects"] if o.get("category") in ("car", "truck", "bus", "vehicle") for b in o.get("boxes") or [] if "size" in b] or [3.0])
    rows = []
    for o in S["objects"]:
        if "poly" in o: continue
        for p in o.get("parts") or o.get("boxes", [])[:1]:
            if "center" not in p or "size" not in p: continue
            c = np.asarray(p["center"], float); s = np.asarray(p["size"], float); R = np.asarray(p.get("R", np.eye(3)), float)
            Q = np.array([c + R @ (s * np.array([x, y, z])) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
            g = Polygon(Q[:, :2]).convex_hull
            if not g.intersects(corr): continue
            k = np.argmin(np.linalg.norm(cams[:, :2] - c[:2], axis=1)); gz = cams[k, 2] - 1.6
            if Q[:, 2].min() - gz > hv: rows.append((round(g.area, 2), str(o.get("id")), str(o.get("category"))))
    return rows
def gt_file(k):
    s = k.replace("physai_", "")
    return f"{F}/mvcache/physai/{s}/objects_gt_360.json"
def gt_cov(S, k):
    p = gt_file(k)
    if not os.path.exists(p): return None
    O = json.load(open(p))["objects"]; O = [o for o in O if o.get("box_src") == "gt" and o.get("track")]
    ents = {}
    for o in S["objects"]:
        c = str(o.get("category") or "")
        if not (VEH.search(c) or PED.search(c)): continue
        for b in o.get("boxes") or o.get("parts") or []:
            if "center" in b: ents.setdefault((int(b.get("frame", -1)), "ped" if PED.search(c) else "veh"), []).append(b["center"][:3])
    ents = {k_: np.array(v, float) for k_, v in ents.items()}
    def seen(tr, ty, R):
        for b in tr:
            c = np.array(b["center"][:2], float)
            for fk in (int(b.get("f", b.get("frame", -1))), -1):
                E = ents.get((fk, ty))
                if E is not None and (np.linalg.norm(E[:, :2] - c, axis=1) < R).any(): return True
        return False
    out = dict(gt_veh=0, gt_veh_cov=0, gt_ped=0, gt_ped_cov=0, miss_veh=[], miss_ped=[])
    for o in O:
        ty = "ped" if str(o.get("cls")) == "pedestrian" else "veh" if str(o.get("cls")) == "vehicle" else None
        if ty is None: continue
        sz = max(o["track"][0]["size"][:2]); ok = seen(o["track"], ty, 1.5 if ty == "ped" else max(3.0, 0.75 * sz))
        out[f"gt_{ty}"] += 1; out[f"gt_{ty}_cov"] += int(ok)
        if not ok: out[f"miss_{ty}"].append(str(o.get("id")))
    return out
def road45(scene, k):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as t:
        o = t + "/r.json"
        r = subprocess.run([GPY, PP + "/code/road45/det_road45.py", scene, k, o], capture_output=True, env=dict(os.environ, OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=""), cwd=PP + "/code/road45")
        if not os.path.exists(o): return None
        return json.load(open(o))
def m2(scene, k):
    S = json.load(open(scene)); rows = overhead(S); d = dict(ovh_n=len(rows), ovh_m2=round(sum(r[0] for r in rows), 1), ovh_max_m2=max([r[0] for r in rows] or [0]), ovh_ids=sorted({r[1] for r in rows}))
    g = gt_cov(S, k) or {}; d.update(g)
    rj = road45(scene, k) or {}; tot = rj.get("totals") or rj
    d["narrow"] = tot.get("NARROW"); d["count45"] = tot.get("count45"); d["road_m2"] = tot.get("road_m2")
    return d

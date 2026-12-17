

import argparse, json, os, sys
import numpy as np
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/regression_v22"))
import regression_check as RC
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--pack"); ap.add_argument("--dataset", default="waymo")
a = ap.parse_args()
sc = RC.Scene(a.inp, a.dataset)
ctx = RC.load_pack(a.pack, sc)
sol = sc.static_solids(); sk = None
if sol:
    C, BB, rmax = [], [], 0.0
    for k, kind, g, h in sol:
        if kind == "box":
            c, R, s = g; C.append(c[:2]); rmax = max(rmax, float(np.linalg.norm(s[:2])) / 2)
            cn = RC.box_corners(*g); BB.append([*cn.min(0), *cn.max(0)])
        else:
            C.append(g[:, :2].mean(0)); rmax = max(rmax, float(np.max(np.linalg.norm(g[:, :2] - g[:, :2].mean(0), axis=1))))
            BB.append([*g[:, :2].min(0), g[:, 2].min(), *g[:, :2].max(0), g[:, 2].max() + h])
    sk = (cKDTree(np.array(C)), rmax + 0.05, np.array(BB))
TH = RC.TH; m = sc.mpu
raw = json.load(open(a.inp)); byid = {str(o.get("id")): o for o in raw["objects"]}
n_frames = n_fix = 0; per = {}
for o in sc.objects:
    c = RC.cat_of(o)
    if not (("person" in c or "pedestrian" in c) and o.get("boxes")):
        continue
    ro = byid.get(str(o["id"]))
    poses = o.get("poses") or {}
    for bi, b in enumerate(o["boxes"]):
        f = int(b.get("frame", -1)); n_frames += 1
        if f in poses:
            J = poses[f]; jj = J[np.argmin(J[:, 2])]; zlow = float(J[:, 2].min()) - 0.05; xy = jj[:2]
        else:
            zlow = RC.box_bottom(b); xy = b["center"][:2]
        zs, _ = sc.gidx.zs(float(xy[0]), float(xy[1]))
        if not len(zs):
            continue
        lv = [zs.max()]
        for v in np.sort(zs)[::-1]:
            if lv[-1] - v > 0.6:
                lv.append(v)
        g = float(np.array(lv)[np.argmin(np.abs(np.array(lv) - zlow))])
        st = RC.solid_top(sol, sk, xy, g + 0.05, zlow + TH["person_step_up"])
        sup = st if st is not None else g
        gap = zlow - sup
        if gap > TH["person_float"] or gap < -TH["person_sink"]:
            dz = -gap / m
            rb = ro["boxes"][bi]; rb["center"] = [rb["center"][0], rb["center"][1], float(rb["center"][2]) + dz]
            if f in (ro.get("poses") or {}) or str(f) in (ro.get("poses") or {}):
                P = ro["poses"]; key = f if f in P else str(f)
                P[key] = [[q[0], q[1], q[2] + dz] for q in P[key]]
            if f == -1:
                for p in ro.get("parts") or []:
                    if "center" in p:
                        p["center"] = [p["center"][0], p["center"][1], float(p["center"][2]) + dz]
            n_fix += 1; per[str(o["id"])] = per.get(str(o["id"]), 0) + 1
os.makedirs(a.out, exist_ok=True)
json.dump(raw, open(os.path.join(a.out, "scene.json"), "w"))
json.dump(dict(person_frames=n_frames, fixed_frames=n_fix, per_person=per), open(os.path.join(a.out, "m_person_land_log.json"), "w"), indent=1)
print("PERSON_LAND frames", n_frames, "fixed", n_fix, "persons", len(per))

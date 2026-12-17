#!/usr/bin/env python3
"""car_fix.py KEY SCENE_IN OUT_DIR [--vlm X.jsonl] [--no-restore] [--no-retmpl]
car_v40 rule-based fix (vehicles only, other objects unchanged; never overwrites the input):
 C00 GT vehicle infill: dataset GT vehicle tracks (objects_merged box_src=gt), first restricted to scene frames; if in **every frame** there is no v6 vehicle within 1.5 m -> add the whole track back
     (a vehicle in any frame = partially present / uncertain association -> no infill, logged). Template = replace_vehicles_v4.size_fallback (nuScenes: in-class candidates; Waymo has no category -> all FOUR candidates),
     no feasible template -> no infill. Parts from vehicle_templates_v5 (with sealed window seams). id conflict -> no infill.
 C01 generic block -> vehicle type: vehicles with vehicle_tmpl.template=='vehicle' and how in size_generic/undetermined_generic, where car_vlm.py gives the same answer on two valid views (re-checked per consumer)
     -> the matching template; that template's size window is widened by 35%, a dynamic vehicle must fit the window in every frame; semi_truck outside the semi_tractor window -> unchanged (no fallback category change).
     Static vehicles: horizontal position = original box center (offset < 15 cm), else the old part center; vertical: new template bottom face = old part bottom face (support surface unchanged).
Output: always writes the complete scene.json for this run (no change = input unchanged); input and output being the same file -> refused."""
import json, os, sys, ast, argparse, hashlib, collections
import numpy as np
VTD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/vehicle_tmpl')
sys.path.insert(0, VTD)
import vehicle_templates_v5 as VT
import replace_vehicles_v4 as RV
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
L = lambda x: ast.literal_eval(x) if isinstance(x, str) else (x or [])
VEHC = {"car", "truck", "bus", "trailer", "vehicle", "construction_vehicle", "motorcycle", "bicycle", "rider_vehicle", "emergency_vehicle", "van", "other_vehicle"}
MAPV = {"sedan": "sedan", "hatchback": "hatchback", "suv": "suv", "minivan": "mpv", "van": "van", "pickup": "pickup",
        "box_truck": "box_truck", "semi_truck": "semi_tractor", "bus": "bus", "trailer": "trailer"}
TOL = 0.35
HOWS = ("size_generic", "undetermined_generic")

def isveh_gt(c):
    c = str(c).lower(); return ("vehicle" in c or c in ("car", "truck", "bus", "trailer")) and "human" not in c and "bicycle" not in c and "motorcycle" not in c

def tmpl_parts(t, size, oid):
    P = VT.vehicle_parts(t, float(size[0]), float(size[1]), float(size[2]), oid, head=VT.HEADS.get(t))
    ok = VT.check_parts(P, *[float(x) for x in size])[0]
    return P, ok

def restore(sc, key, rep):
    gt = json.load(open(f"{ST}/{key}/materials/labels/objects_merged.json"))["objects"]
    ds = "nuscenes" if key.startswith("nuscenes") else "waymo"
    G = collections.OrderedDict()
    for o in gt:
        if o.get("box_src") == "gt" and isveh_gt(o.get("src_cls")):
            G.setdefault(o["phys_id"], [o, []])[1].extend(L(o["track"]))
    V = []
    for o in sc["objects"]:
        if o.get("kind") == "stuff" or "poly" in o: continue
        if str(o.get("category")).lower() in VEHC or o.get("vehicle_tmpl"):
            V.append({b["frame"]: np.array(b["center"]) for b in L(o["boxes"])})
    fr = {f["frame"] for f in sc["frames"]}; ids = {str(o.get("id")) for o in sc["objects"]}
    for pid, (o0, tr) in G.items():
        tr = sorted([t for t in tr if t["frame"] in fr], key=lambda t: t["frame"])   # first restrict to scene frames
        if not tr: continue
        nhit = 0
        for t in tr:                                                               # check every frame
            c = np.array(t["center"])
            if any((b := v.get(t["frame"], v.get(-1))) is not None and np.linalg.norm(b[:2] - c[:2]) < 1.5 for v in V): nhit += 1
        if nhit:
            if nhit < len(tr): rep["restore_skip"].append(dict(pid=pid, why="partial %d/%d frames have a car nearby" % (nhit, len(tr))))
            continue
        size = np.median([t["size"] for t in tr], 0)
        t, how, det = RV.size_fallback(ds, o0["src_cls"] if ds == "nuscenes" else "vehicle", size, [], None)   # Waymo: do not invent a category
        if t == "vehicle":
            rep["restore_skip"].append(dict(pid=pid, size=size.round(2).tolist(), why="no size-feasible template")); continue
        oid = ("gt_" + hashlib.sha256(pid.encode()).hexdigest()[:14]) if ds == "waymo" else pid
        if oid in ids: rep["restore_skip"].append(dict(pid=pid, why="id exists")); continue
        P, ok = tmpl_parts(t, size, oid)
        if not ok: rep["restore_skip"].append(dict(pid=pid, why="parts outside")); continue
        boxes = [dict(frame=int(b["frame"]), center=[float(x) for x in b["center"]], size=[float(x) for x in b["size"]], R=[[float(y) for y in r] for r in b["R"]]) for b in tr]
        no = dict(id=oid, category=RV.CAT_OF.get(t, "car"), kind="dynamic", boxes=boxes, lparts=P, lparts_size=[float(x) for x in size], src="car_v40_restore",
                  v03_entity=oid, vehicle_tmpl=dict(template=t, how="car_v40_restore+" + how, src_cls=o0.get("src_cls"), size_ref=[float(x) for x in size], version="vehicle_tmpl_v5_car_v40"),
                  provenance=dict(src="dataset GT box track (objects_merged box_src=gt)", phys_id=pid, note="restore the GT vehicles missing in C00 v6"))
        sc["objects"].append(no); ids.add(oid); rep["restored"].append(dict(pid=pid, id=oid, template=t, n=len(boxes), size=size.round(2).tolist()))

def retmpl(sc, vlm, rep):
    A = {}; dup = set()
    for l in open(vlm):
        r = json.loads(l); k = str(r["id"])
        if k in A: dup.add(k)
        A[k] = r
    for o in sc["objects"]:
        vt = o.get("vehicle_tmpl") or {}
        if vt.get("template") != "vehicle" or not str(vt.get("how", "")).startswith(HOWS): continue   # target re-checked per consumer
        k = str(o["id"]); r = A.get(k)
        if not r: continue
        if k in dup: rep["retmpl_keep"].append(dict(id=k, why="duplicate vlm record")); continue
        per = r.get("per") or []; frs = r.get("frames") or []
        if r.get("scene") != os.path.realpath(SCENE) or r.get("box_fp") != hashlib.sha1(json.dumps(L(o["boxes"]), sort_keys=True).encode()).hexdigest()[:16]:
            rep["retmpl_keep"].append(dict(id=k, why="vlm record not from this scene/box")); continue
        t = MAPV.get(r.get("ans"))
        if t is None or len(per) < 2 or any(p != r["ans"] for p in per) or len(frs) != len(per) or abs(frs[0] - frs[1]) < 8:
            rep["retmpl_keep"].append(dict(id=k, ans=r.get("ans"))); continue
        bx = L(o["boxes"]); static = len(bx) == 1 and bx[0]["frame"] == -1
        size = np.array(vt.get("size_ref") or o.get("lparts_size") or bx[0]["size"], float)
        sizes = [size] + ([] if static else [np.array(b["size"], float) for b in bx])
        if not all(RV.size_ok_tol(t, s, TOL) for s in sizes):                     # per-frame size check; no fallback category change
            rep["retmpl_keep"].append(dict(id=k, ans=r["ans"], why="size outside window+35%", size=size.round(2).tolist())); continue
        P, ok = tmpl_parts(t, size, o["id"])
        if not ok: rep["retmpl_keep"].append(dict(id=k, ans=r["ans"], why="parts outside")); continue
        if not static:
            o["boxes"] = bx; o["lparts"] = P; o["lparts_size"] = [float(x) for x in size]
        else:
            old = L(o["parts"]); b = bx[0]
            body = max([p for p in old if p.get("shape", "box") == "box"], key=lambda p: float(np.prod(p["size"])))
            # v3: part frame = full rotation of the old body parts (including the small box tilt, consistent with the old parts; v2 used pure yaw and wrongly rejected boxes tilted by 1 deg)
            U, _, Vt = np.linalg.svd(np.array(body["R"], float)); R = U @ Vt
            C = np.vstack([VT.part_corners(p) for p in old]); bc = np.array(b["center"], float)
            loc = (C - bc) @ R; lo, hi = loc.min(0), loc.max(0); off = (lo + hi) / 2
            oxy = off[:2] if np.linalg.norm(off[:2]) >= 0.15 else np.zeros(2)
            c = bc + R @ np.array([oxy[0], oxy[1], lo[2] + size[2] / 2])        # new template bottom face = old part bottom face
            wp = RV.to_world(P, c, R)
            Cn = np.vstack([VT.part_corners(p) for p in wp]); bR = np.array(b["R"], float); hs = np.array(b["size"], float) / 2
            if np.any(np.abs((Cn - bc) @ bR) > hs + 0.05) or abs(((Cn - bc) @ R)[:, 2].min() - lo[2]) > 0.06:
                rep["retmpl_keep"].append(dict(id=k, ans=r["ans"], why="new parts outside static box / support moved")); continue
            o["boxes"] = bx; o["parts"] = wp
        o["vehicle_tmpl"] = dict(vt, template=t, how=str(vt.get("how")) + "+car_v40_vlm(%s)" % "|".join(per), template_before="vehicle", version="vehicle_tmpl_v5_car_v40")
        rep["retmpl"].append(dict(id=k, ans=r["ans"], template=t, size=size.round(2).tolist(), dyn=not static))

def main():
    a = argparse.ArgumentParser(); a.add_argument("key"); a.add_argument("scene"); a.add_argument("out")
    a.add_argument("--vlm"); a.add_argument("--no-restore", action="store_true"); a.add_argument("--no-retmpl", action="store_true"); A = a.parse_args()
    dst = os.path.join(A.out, "scene.json")
    if os.path.realpath(dst) == os.path.realpath(A.scene) or (os.path.exists(dst) and os.path.samefile(dst, A.scene)):
        raise SystemExit("refuse: output == input")                                    # checker #1
    global SCENE; SCENE = A.scene
    sc = json.load(open(A.scene)); orig = json.dumps(sc, sort_keys=True)
    rep = dict(key=A.key, src=A.scene, restored=[], restore_skip=[], retmpl=[], retmpl_keep=[])
    if not A.no_restore: restore(sc, A.key, rep)
    if A.vlm and not A.no_retmpl and os.path.exists(A.vlm): retmpl(sc, A.vlm, rep)
    s = json.dumps(sc)
    if "NaN" in s or "Infinity" in s: raise SystemExit("NaN in output")
    changed = json.dumps(sc, sort_keys=True) != orig
    if changed:
        sc.setdefault("converted_from", {})["carv40"] = "car_fix.py C00 GT vehicle restore %d / C01 generic block vehicle template swap %d" % (len(rep["restored"]), len(rep["retmpl"]))
    rep["changed"] = changed
    os.makedirs(A.out, exist_ok=True)
    with open(dst + ".new", "w") as f: json.dump(sc, f)                                # always write this run's result
    os.replace(dst + ".new", dst)
    with open(A.out + "/car_report.json.new", "w") as f: json.dump(rep, f, ensure_ascii=False, indent=1)
    os.replace(A.out + "/car_report.json.new", A.out + "/car_report.json")
    print(A.key, "changed" if changed else "UNCHANGED", "restored", len(rep["restored"]), "skip", collections.Counter(x["why"].split(" ")[0] for x in rep["restore_skip"]).most_common(), "retmpl", len(rep["retmpl"]), "keep", collections.Counter(x.get("why", x.get("ans")) for x in rep["retmpl_keep"]).most_common())

if __name__ == "__main__": main()

#!/usr/bin/env python3
"""veh_fix.py SCENE_IN SCENE_OUT KEY [--log LOG.json] [--night] (physai_veh_v41: static vehicles drawn as "buses / big blocks")
Cause: boxes of static PhysicalAI-AV vehicles are axis-aligned bounds (R = identity) of the oriented annotation boxes; the vehicle template is stretched to those bounds -> a car parked at an angle becomes a 4x4 m block.
Fix (dataset annotation boxes only, no large model): static vehicles with vehicle_tmpl.size_ref and box R ~ identity; find the same annotation box (box_src=gt) in labels/objects_merged.json by size (3 decimals),
changed only if "the bounds of the annotation box rotated by yaw ~ the current box" (xy each within 0.5 m): template parts are scaled about the box centre along the long/wide axes to the annotated length/width, then rotated about z to the annotated heading (template front = +long axis),
box centre xy from the annotation, z unchanged. boxes become the annotation box. Gold segments output unchanged; night/rain tier segments (night_tier.json or median upper-half brightness < 70) unchanged by default (--night changes them too: annotation boxes only, no photos). Writes .new then mv; rejects output == input."""
import json, os, sys, copy, math, numpy as np
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
G4 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
GOLD = set(t.split("/")[-2] if "/" in t else t for x in (open(G4 + "/physai_wall_v40/list_gold.txt") if os.path.exists(G4 + "/physai_wall_v40/list_gold.txt") else ()) for t in x.split())
NIGHT = set((json.load(open(G4 + "/chain_physai_v40/night_tier.json"))["keys"] if os.path.exists(G4 + "/chain_physai_v40/night_tier.json") else []))
def is_day(key):
    # as in cls_probe/oh_probe/cw_step: daytime only when the median brightness of the upper photo half >= 70
    import glob, cv2
    br = []
    for fp in sorted(glob.glob(f"{ST}/{key}/materials/frames_all/*.jpg"))[::25]:
        im = cv2.imread(fp, 0)
        if im is not None: br.append(float(np.median(im[: im.shape[0] // 2])))
    return bool(br) and float(np.median(br)) >= 70
def Rz(t): c, s = math.cos(t), math.sin(t); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def main(sin, sout, key, logp=None, night=False):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit("refuse: out aliases in")
    S = json.load(open(sin)); log = dict(key=key, fixed=[], skipped=[])
    def write():
        json.dump(S, open(sout + ".new", "w")); os.replace(sout + ".new", sout)
        if logp: json.dump(log, open(logp + ".new", "w"), ensure_ascii=False, indent=1); os.replace(logp + ".new", logp)
    if key in GOLD: log["skip"] = "gold"; write(); print(key, "skip gold"); return
    if key in NIGHT and not night: log["skip"] = "night_tier"; write(); print(key, "skip night"); return
    if not night and not is_day(key): log["skip"] = "night_dark"; write(); print(key, "skip night (dark)"); return
    mp = f"{ST}/{key}/materials/labels/objects_merged.json"
    gts = {}
    if os.path.exists(mp):
        for g in json.load(open(mp))["objects"]:
            if g.get("box_src") == "gt" and g.get("track"):
                t = g["track"][0]; gts.setdefault(tuple(np.round(t["size"], 3)), []).append(t)
    for o in S["objects"]:
        vt = o.get("vehicle_tmpl")
        if o.get("kind") != "static" or not isinstance(vt, dict) or not vt.get("size_ref") or not o.get("parts") or not o.get("boxes"): continue
        b = o["boxes"][0]; Rb = np.asarray(b.get("R") or np.eye(3), float)
        if np.abs(Rb - np.eye(3)).max() > 1e-3: continue
        ref = np.asarray(vt["size_ref"], float); A = np.asarray(b["size"], float); c0 = np.asarray(b["center"], float)
        cands = gts.get(tuple(np.round(ref, 3)), [])
        cands = [t for t in cands if np.hypot(*(np.asarray(t["center"][:2]) - c0[:2])) < 1.5]
        if len(cands) != 1: log["skipped"].append((o["id"], "gt_match_%d" % len(cands))); continue
        t = cands[0]; R = np.asarray(t["R"], float); yaw = math.atan2(R[1, 0], R[0, 0]); L, W = float(t["size"][0]), float(t["size"][1])
        ax = L * abs(math.cos(yaw)) + W * abs(math.sin(yaw)); ay = L * abs(math.sin(yaw)) + W * abs(math.cos(yaw))
        if abs(ax - A[0]) > 0.5 or abs(ay - A[1]) > 0.5: log["skipped"].append((o["id"], "aabb_mismatch", [round(ax, 2), round(ay, 2)], [round(A[0], 2), round(A[1], 2)])); continue
        if max(abs(A[0] - L), abs(A[1] - W)) < 0.3 or max(abs(A[0] - W), abs(A[1] - L)) < 0.3: continue   # bounds already close to the annotation box (parked nearly straight)
        lx = A[0] >= A[1]                                    # template long axis: x or y
        sx, sy = (L / A[0], W / A[1]) if lx else (W / A[0], L / A[1])
        th = yaw - (0.0 if lx else math.pi / 2); Q = Rz(th); S3 = np.diag([sx, sy, 1.0])
        new = []
        for p in o["parts"]:
            p = copy.deepcopy(p); d = np.asarray(p["center"], float) - c0
            Rp = np.asarray(p.get("R") or np.eye(3), float)
            # world-axis scaling applied to parts: centres scaled; sizes scaled by the projection of each part's own axes onto world xy
            sz = np.asarray(p["size"], float); k = np.sqrt(((S3 @ Rp) ** 2).sum(0))   # length factor of each part axis after scaling
            p["size"] = (sz * k).tolist()
            Rn = Rp
            p["center"] = (np.r_[c0[:2] + (Q @ (S3 @ d))[:2] - c0[:2] + np.asarray(t["center"][:2]), c0[2] + d[2]]).tolist()
            p["R"] = (Q @ Rn).tolist(); new.append(p)
        o["parts"] = new
        o["boxes"] = [dict(b, center=[float(t["center"][0]), float(t["center"][1]), float(c0[2])], size=[L, W, float(t["size"][2])], R=Rz(yaw).tolist())]
        o["veh_v41"] = "AABB box → annotated oriented box (yaw %.1f°)" % math.degrees(yaw)
        log["fixed"].append((o["id"], vt.get("template"), [round(A[0], 2), round(A[1], 2)], [round(L, 2), round(W, 2)], round(math.degrees(yaw), 1)))
    S["veh_v41"] = dict(n_fixed=len(log["fixed"]), n_skipped=len(log["skipped"]))
    write(); print(key, S["veh_v41"])
if __name__ == "__main__":
    a = sys.argv[1:]; lg = None; nt = "--night" in a; a = [x for x in a if x != "--night"]
    if "--log" in a: i = a.index("--log"); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    main(*a[:3], logp=lg, night=nt)

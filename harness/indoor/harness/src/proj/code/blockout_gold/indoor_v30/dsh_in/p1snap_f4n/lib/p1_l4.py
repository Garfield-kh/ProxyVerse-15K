"""L4 dynamic (local_p1).
People: truth layers first (ADT GT skeleton / EgoBody GT SMPL-X: the start chain's GT conversion, kept as is = report only), otherwise the
repaired PromptHMR layers (LaMAR hp_* chain with W208-W215 fixes: starts/<sid>/humans_fix.json; Nymeria nym_phmr_v2: humans_fix.json, else the
package humans.json).  Estimated tracks: whole-track id kept, stature fixed (box size of the track median), feet on the P1 floor: per frame
sole (lowest foot / ankle joint - 2 cm) vs the floor under it; track offset = median gap, then per-frame residuals > 10 cm median-filtered
(9 frames) and clipped to +-0.30 m; box and every joint shifted together.
Moved objects (ADT GT, dyn_tracks.json): per-frame boxes from the ADT GT poses (p1_adt_dyn.py) if present.
usage: python p1_l4.py SID SHELL.json -> <sid>/l4_humans.json"""
import sys, os, json, numpy as np
from scipy.ndimage import median_filter
from tcommon import *
sid, shell = sys.argv[1], sys.argv[2]; o = od(sid)
src = None; H = []
fx = f"{GOLD}/starts/{sid}/humans_fix.json"
if ds_of(sid) in ("adt", "egobody"):
    H = [h for h in jload(start_scene(sid))["objects"] if h.get("kind") == "human"]; src = "GT (start chain conversion of dataset GT)"
elif os.path.exists(fx):
    H = jload(fx)["objects"]; src = "repaired PromptHMR humans_fix.json"
elif os.path.exists(f"{pkg(sid)}/materials/labels/humans.json"):
    H = jload(f"{pkg(sid)}/materials/labels/humans.json")["humans"]; src = "package humans.json (PromptHMR v1)"
fl = [x for x in jload(shell)["objects"] if x.get("category") == "floor" and "poly" in x]
from matplotlib.path import Path
polys = [(Path(np.array(x["poly"])[:, :2]), float(np.array(x["poly"])[0][2])) for x in fl]
fz0 = jload(f"{sd(sid)}/floor_candidates.json")["floor_z"]


def floor_at(xy):
    zs = [z for p, z in polys if p.contains_point(xy)]
    return max(zs) if zs else fz0


# Nymeria GT adapter (gt_table.py: first available source wins; P1_NYMGT=0 -> off)
import gt_table
hsrc, _ = gt_table.route(sid, "humans"); wsrc, _ = gt_table.route(sid, "hands"); nrep = None; WEAR = []
if ds_of(sid) == "nymeria" and (hsrc == "nymeria_gt" or wsrc == "nymeria_wearer_gt"):
    import p1_nymgt
    if hsrc == "nymeria_gt" and not os.path.exists(fx) and os.path.exists(start_scene(sid)):
        # DEV10 / test segments: the package humans.json is PHMR v1 (no observer / pt2 GT); the start scene carries nym_humans_v2
        # (observer GT head + pt2 XSens GT, is_observer / is_gt flags) -> use it
        Hs = [h for h in jload(start_scene(sid))["objects"] if h.get("kind") == "human"]
        H, mrep = p1_nymgt.merge_start(sid, H, Hs); src = f"{src} + start GT tracks {mrep}"
    H, WEAR, nrep = p1_nymgt.build(sid, H if hsrc == "nymeria_gt" else [], floor_at) if hsrc == "nymeria_gt" else (H, *p1_nymgt.build(sid, [], floor_at)[1:])
    if wsrc != "nymeria_wearer_gt": WEAR = []
    src = f"{src} + Nymeria GT adapter ({hsrc}, {wsrc})"

rep = []
for h in H:
    gt = "ground-truth" in json.dumps({k: h.get(k) for k in ("src", "provenance", "pose_src", "h_src")}).lower() or ds_of(sid) in ("adt", "egobody") \
        or bool(h.get("gt_locked") or h.get("gt_anchor"))      # Nymeria pt2 XSens GT / observer GT head (p1_nymgt) are not floor-shifted
    fr = [b["frame"] for b in h["boxes"]]; gaps = []
    for b in h["boxes"]:
        J = np.array(h["poses"].get(str(b["frame"]), h["poses"].get(b["frame"], [])) or [[*b["center"][:2], b["center"][2] - b["size"][2] / 2 + 0.02]])
        sole = (J[[7, 8, 10, 11], 2].min() if len(J) > 11 else J[:, 2].min()) - 0.02
        gaps.append(sole - floor_at(b["center"][:2]))
    gaps = np.array(gaps); r = dict(id=h["id"], gt=bool(gt), n=len(fr), gap_med=round(float(np.median(gaps)), 3) if len(gaps) else None,
                                    float_frames=int((gaps > 0.10).sum()), sunk_frames=int((gaps < -0.10).sum()))
    if not gt and len(gaps):
        dz = -np.full(len(gaps), np.median(gaps)) if abs(np.median(gaps)) > 0.05 else np.zeros(len(gaps))
        res = gaps + dz; big = np.abs(res) > 0.10
        if big.any():
            dz = dz + np.where(big, -np.clip(median_filter(res, 9, mode="nearest"), -0.3, 0.3), 0)
        hs = float(np.median([b["size"][2] for b in h["boxes"]]))
        for i, b in enumerate(h["boxes"]):
            b["center"][2] += float(dz[i]); b["size"][2] = hs; k = str(b["frame"]) if str(b["frame"]) in h["poses"] else b["frame"]
            if k in h["poses"]:
                h["poses"][k] = [[p[0], p[1], p[2] + float(dz[i])] for p in h["poses"][k]]
        h["fixed_by"] = "local_p1 L4 feet-on-floor"; r["dz_med"] = round(float(np.median(dz)), 3); r["after_float"] = int(((gaps + dz) > 0.10).sum())
    rep.append(r)
jdump(dict(objects=H, src=src, report=rep, gt_route=dict(humans=hsrc, hands=wsrc), nymgt=nrep), f"{o}/l4_humans.json")
hp = f"{o}/l4_hands.json"          # after l4_humans.json: p1_hands (fallback inside finalize_wearer) reads the other people from it
if ds_of(sid) == "nymeria":
    if WEAR:
        WEAR, grep_ = p1_nymgt.finalize_wearer(sid, WEAR); nrep["wearer"]["gate"] = grep_
        jdump(dict(objects=H, src=src, report=rep, gt_route=dict(humans=hsrc, hands=wsrc), nymgt=nrep), f"{o}/l4_humans.json")
        jdump(dict(objects=WEAR, report=nrep.get("wearer"), src="GROUND TRUTH Nymeria XSens wearer body (p1_nymgt.py) + photo gate / p1_hands fallback for arms"), hp)
    elif os.path.exists(hp) and "XSens" in str(jload(hp).get("src")):
        os.remove(hp)
print(sid, "L4", src, len(H), rep)

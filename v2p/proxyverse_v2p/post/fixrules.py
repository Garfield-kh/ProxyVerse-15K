#!/usr/bin/env python3
"""two display rules applied to an export scene (scene_r41.json written by post/export_ad.py or post/export_outdoor.py); new output dir, inputs are never changed.
Rule 1 (thin walls): objects of WALL_LIKE (head A boxes; head D polygons are not touched) whose shorter horizontal box edge is > THIN_MAX (0.5 m) get that edge set
  to THIN (0.15 m); centre, yaw, long edge and height unchanged, so the box is drawn as a thin slab along its long axis.
  Reason: out20k/exp/outdoor_wbx203810 had a fence box 27.8 x 8.4 x 1.1 m drawn as a solid platform that buried people and cars.
Rule 2 (vegetation caps): objects of VEG_CAP get long horizontal edge, short horizontal edge and height capped at the p95 of the same class in the TRAINING
  labels (configs/vegcap.json, computed on the training labels only). The box bottom stays where it was when the height is capped
  (centre z moved down by half of the cut), x / y centre and yaw unchanged. bush / shrub / plant use the bush caps.
Applied to the object "size" and to every per-frame box (the renderer-scene converter reads the per-frame boxes).
Axes: the up axis of a box is the axis of R closest to world z; the two others are the horizontal edges.
usage: python -B post/fixrules.py --export <dir with <key>/scene_r41.json> --keys k1,k2 --out <dir> [--caps configs/vegcap.json]
output <out>/<key>/scene_r41.json (+ fixrules_r56.json: every changed object with sizes before / after)"""
import argparse, json, os, sys
sys.dont_write_bytecode = True
import numpy as np
WALL_LIKE = {"fence", "wall", "retaining_wall", "guardrail", "railing", "handrail"}
THIN_MAX, THIN = 0.5, 0.15
VEG_CAP = {"tree": "tree", "bush": "bush", "shrub": "bush", "plant": "bush"}


def axes(R, s):
    R = np.array(R, float); up = int(np.argmax(np.abs(R[2, :]))); hz = sorted([i for i in range(3) if i != up], key=lambda i: -s[i]); return hz[0], hz[1], up


def fix_box(b, cat, caps, R=None):
    """returns the new size list (and new centre or None) for one box with size b["size"] and rotation R (b["R"] when present)"""
    s = [float(v) for v in b["size"]]; R = b.get("R", R)
    if R is None: R = np.eye(3)
    lo, sh, up = axes(R, s); c = None
    if cat in WALL_LIKE:
        if s[sh] > THIN_MAX: s[sh] = THIN
    elif cat in VEG_CAP:
        cp = caps[VEG_CAP[cat]]; s[lo] = min(s[lo], cp["long"]); s[sh] = min(s[sh], cp["short"])
        if s[up] > cp["h"] and "center" in b:
            cut = s[up] - cp["h"]; c = [float(v) for v in b["center"]]; c[2] -= cut / 2.0
        s[up] = min(s[up], cp["h"])
        if s[sh] > s[lo]: s[lo], s[sh] = s[sh], s[lo]
    return s, c


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--export", required=True); ap.add_argument("--keys", required=True); ap.add_argument("--out", required=True); ap.add_argument("--caps", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "configs", "vegcap.json"))
    a = ap.parse_args(); cj = json.load(open(a.caps)); caps = {c: {k: cj[c][k]["p95"] for k in ("long", "short", "h")} for c in ("tree", "bush")}
    print("caps (p95 of training labels):", json.dumps(caps), flush=True)
    for key in a.keys.split(","):
        sc = json.load(open(os.path.join(a.export, key, "scene_r41.json"))); log = []
        for o in sc["objects"]:
            cat = o.get("category")
            if cat not in WALL_LIKE and cat not in VEG_CAP: continue
            if "poly" in o or "size" not in o: continue
            R0 = o["boxes"][0]["R"] if o.get("boxes") else None; before = [float(v) for v in o["size"]]
            o["size"], _ = fix_box(dict(size=o["size"]), cat, caps, R0); nb = 0
            for b in o.get("boxes", []):
                ns, nc = fix_box(b, cat, caps)
                if ns != [float(v) for v in b["size"]] or nc is not None: nb += 1
                b["size"] = ns
                if nc is not None: b["center"] = nc
            if o["size"] != before or nb: log.append(dict(id=o["id"], category=cat, rule=1 if cat in WALL_LIKE else 2, size_before=before, size_after=o["size"], boxes_changed=nb, boxes=len(o.get("boxes", []))))
        sc["fixrules_r56"] = dict(rules="rule 1: %s shorter horizontal edge > %.2f m -> %.2f m; rule 2: tree / bush capped at training p95 %s" % (sorted(WALL_LIKE), THIN_MAX, THIN, json.dumps(caps)), changed=len(log), source=os.path.join(a.export, key, "scene_r41.json"))
        od = os.path.join(a.out, key); os.makedirs(od, exist_ok=True); json.dump(sc, open(os.path.join(od, "scene_r41.json"), "w")); json.dump(log, open(os.path.join(od, "fixrules_r56.json"), "w"), indent=1)
        print(key, "changed", len(log), "| rule 1:", sum(1 for l in log if l["rule"] == 1), "rule 2:", sum(1 for l in log if l["rule"] == 2), flush=True)
        for l in log: print("  ", l["id"], l["category"], "rule", l["rule"], [round(v, 2) for v in l["size_before"]], "->", [round(v, 2) for v in l["size_after"]], "boxes", l["boxes_changed"], "/", l["boxes"], flush=True)
    print("FIXRULES_DONE")

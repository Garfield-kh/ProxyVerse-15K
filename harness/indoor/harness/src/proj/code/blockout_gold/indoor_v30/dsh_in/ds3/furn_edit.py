#!/usr/bin/env python3
"""furn_edit.py IN.json OUT.json OPS...   Template edits, you never write boxes by hand. Sources are the gold scenes in examples/same_home/*.json.
  --add SRC:ID[,SRC:ID]     copy a whole object (all its parts) from examples/same_home/SRC.json (id gets the prefix f3_)
  --del ID[,ID]             delete objects
  --move ID DX DY [DYAW_DEG]  move an object, keeps its template; rotate around its own centre
  --swap ID SRC:ID2         replace ID by the template of SRC:ID2, placed at ID's centre on the same floor height
Run with no arguments to see this text."""
import json, sys, glob, os, copy, math
import numpy as np
def walk(o, fn):
    if isinstance(o, dict):
        if "center" in o and isinstance(o["center"], list) and len(o["center"]) == 3: fn(o)
        for v in o.values(): walk(v, fn)
    elif isinstance(o, list):
        for v in o: walk(v, fn)
def ctr(o):
    c = []; walk({"b": o.get("boxes")}, lambda b: c.append(b["center"])); return np.mean(c, 0) if c else None
def shift(o, d, yaw=0.0):
    m = ctr(o); ca, sa = math.cos(yaw), math.sin(yaw); Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.]])
    def f(b):
        c = np.asarray(b["center"], float); b["center"] = (m + Rz @ (c - m) + np.asarray(d, float)).tolist()
        if yaw and "R" in b: b["R"] = (Rz @ np.asarray(b["R"], float)).tolist()
    walk({"b": o.get("boxes"), "p": o.get("parts")}, f)
def src(ref):
    s, i = ref.split(":", 1); fs = glob.glob(f"examples/same_home/{s}.json") or glob.glob(f"same_home/{s}.json")
    assert fs, f"no source {s}; have " + ",".join(os.path.basename(x)[:-5] for x in glob.glob("examples/same_home/*.json"))
    for o in json.load(open(fs[0]))["objects"]:
        if str(o.get("id")) == i: return copy.deepcopy(o)
    raise SystemExit(f"no object {i} in {s}")
a = sys.argv[1:]
if len(a) < 3: print(__doc__); sys.exit(0)
sc = json.load(open(a[0])); out = a[1]; a = a[2:]; by = lambda i: next((o for o in sc["objects"] if str(o.get("id")) == i), None); log = []
while a:
    op = a.pop(0)
    if op == "--add":
        for r in a.pop(0).split(","):
            o = src(r); o["id"] = "f3_" + str(o["id"]); o.setdefault("source", {}); o["source"] = dict(tier="ds3_template", from_ref=r); sc["objects"].append(o); log.append("added " + o["id"])
    elif op == "--del":
        ids = set(a.pop(0).split(",")); n = len(sc["objects"]); sc["objects"] = [o for o in sc["objects"] if str(o.get("id")) not in ids or o.get("kind") == "human"]; log.append(f"deleted {n - len(sc['objects'])}")
    elif op == "--move":
        i = a.pop(0); dx, dy = float(a.pop(0)), float(a.pop(0)); yw = 0.0
        if a and not a[0].startswith("--"): yw = math.radians(float(a.pop(0)))
        o = by(i); assert o, f"no id {i}"; shift(o, [dx, dy, 0], yw); log.append(f"moved {i}")
    elif op == "--swap":
        i = a.pop(0); o = by(i); assert o, f"no id {i}"; n = src(a.pop(0)); d = ctr(o) - ctr(n); lo = lambda e: min(b["center"][2] - b["size"][2] / 2 for b in e["boxes"]); d[2] = lo(o) - lo(n); shift(n, d); n["id"] = "f3_" + str(i); sc["objects"][sc["objects"].index(o)] = n; log.append(f"swapped {i}")
    else: raise SystemExit("unknown op " + op)
json.dump(sc, open(out, "w")); print("; ".join(log), "objects", len(sc["objects"]))

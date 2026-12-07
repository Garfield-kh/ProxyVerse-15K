

import json, sys, os, shutil, argparse
O = (__import__('os').environ['V2B_PROJ'] + "/data/indoor_v30/gold")
ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("--humans", default=""); ap.add_argument("--shell", default="")
a = ap.parse_args(); S = f"{O}/starts/{a.key}"; f = f"{S}/init_scene.json"
if not os.path.exists(f"{S}/init_scene_auto.json"):
    shutil.copy(f, f"{S}/init_scene_auto.json")
s = json.load(open(f"{S}/init_scene_auto.json")); rep = {}
def is_shell(o):
    c = str(o.get("category", "")).lower(); return c in ("wall", "floor", "ceiling", "ground", "roof") or c.startswith("wall")
if a.humans:
    h = json.load(open(a.humans)); hh = h.get("humans", h.get("objects", []))
    rep["humans_removed"] = [o["id"] for o in s["objects"] if o.get("kind") == "human"]
    s["objects"] = [o for o in s["objects"] if o.get("kind") != "human"] + hh; rep["humans_added"] = [o["id"] for o in hh]
if a.shell:
    st = json.load(open(a.shell)); ids = {o["id"] for o in st["objects"]}
    rep["shell_removed"] = [o["id"] for o in s["objects"] if is_shell(o)]
    s["objects"] = [o for o in s["objects"] if not is_shell(o) and o["id"] not in ids] + st["objects"]; rep["shell_added"] = len(st["objects"])
ids = [o["id"] for o in s["objects"]]; assert len(ids) == len(set(ids)), "duplicate ids"
json.dump(s, open(f, "w")); json.dump(rep, open(f"{S}/merge_layers_t.json", "w"), indent=1)
print(a.key, {k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()})

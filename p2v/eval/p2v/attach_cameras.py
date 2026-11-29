"""Attach the per-clip scene camera to the stored driving evaluation windows.

For every driving key in --inputs, a view directory --out/<key> is created with symlinks to arrays.npz / ctrl.mp4 / ref.mp4 and an
item.json that additionally holds scene_json and cam_json (the camera file the proxy renderer used: per frame "frame", "K", "c2w",
plus "width"/"height"). Camera metrics (video_metrics.py) and object recall (object_recall.py) read cam_json.
  python attach_cameras.py --inputs <inputs> --cameras cameras.tsv --out <inputs_with_cameras>
cameras.tsv columns: key, scene_json, cam_file [, cam_sha1 (checked if present)]
"""
import os, json, csv, hashlib, argparse
ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True); ap.add_argument("--cameras", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
T = {r["key"]: r for r in csv.DictReader(open(a.cameras), delimiter="\t")}
n = 0
for k in sorted(os.listdir(a.inputs)):
    d = f"{a.inputs}/{k}"
    if not os.path.exists(f"{d}/arrays.npz"): continue
    it = json.load(open(f"{d}/item.json"))
    if it.get("domain", "ad") != "ad": continue
    t = T[k]   # KeyError = clip without a camera file
    if t.get("cam_sha1"): assert hashlib.sha1(open(t["cam_file"], "rb").read()).hexdigest() == t["cam_sha1"], k
    o = f"{a.out}/{k}"; os.makedirs(o, exist_ok=True)
    for f in ("arrays.npz", "ctrl.mp4", "ref.mp4"):
        if not os.path.lexists(f"{o}/{f}"): os.symlink(os.path.abspath(f"{d}/{f}"), f"{o}/{f}")
    it["scene_json"] = t["scene_json"]; it["cam_json"] = t["cam_file"]
    json.dump(it, open(f"{o}/item.json", "w"), ensure_ascii=False, indent=1); n += 1
print("attached cameras to", n, "driving clips ->", a.out)

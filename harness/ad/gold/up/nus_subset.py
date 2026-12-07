#!/usr/bin/env python3
"""One-scene subset of nuScenes trainval (the sample input of the driving gold chain), in the original nuScenes layout.

  python nus_subset.py ROOT SCENE OUT [--version v1.0-trainval]

Keeps the scene, its log / map, its samples, the sample_data of CAM_FRONT and LIDAR_TOP (key frames and sweeps: the only
channels the chain reads), the ego poses / calibrations they reference, the annotations of the samples and their instances;
sensor / category / attribute / visibility tables are copied whole. The image / point files of the kept sample_data, the map
mask of the log and maps/expansion/<location>.json are copied. Table rows are unchanged (same tokens, same fields)."""
import argparse, json, os, shutil

ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--version", default="v1.0-trainval")
a = ap.parse_args()
T = lambda n: json.load(open(f"{a.root}/{a.version}/{n}.json"))
O = f"{a.out}/{a.version}"; os.makedirs(O, exist_ok=True)
dump = lambda n, rows: json.dump(rows, open(f"{O}/{n}.json", "w"), indent=0)
scene = [s for s in T("scene") if s["name"] == a.scene]; assert len(scene) == 1, a.scene
log = [l for l in T("log") if l["token"] == scene[0]["log_token"]]
maps = [dict(m, log_tokens=[t for t in m["log_tokens"] if t == log[0]["token"]]) for m in T("map") if log[0]["token"] in m["log_tokens"]]
samples = [s for s in T("sample") if s["scene_token"] == scene[0]["token"]]; st = {s["token"] for s in samples}
sensor = T("sensor"); chan = {s["token"]: s["channel"] for s in sensor}
cal = T("calibrated_sensor"); calch = {c["token"]: chan[c["sensor_token"]] for c in cal}
sd = [d for d in T("sample_data") if d["sample_token"] in st and calch[d["calibrated_sensor_token"]] in ("CAM_FRONT", "LIDAR_TOP")]
ep_t = {d["ego_pose_token"] for d in sd}; cal_t = {d["calibrated_sensor_token"] for d in sd}
ego = [e for e in T("ego_pose") if e["token"] in ep_t]
ann = [x for x in T("sample_annotation") if x["sample_token"] in st]; it = {x["instance_token"] for x in ann}
inst = [i for i in T("instance") if i["token"] in it]
for n, rows in (("scene", scene), ("log", log), ("map", maps), ("sample", samples), ("sample_data", sd), ("ego_pose", ego),
                ("calibrated_sensor", [c for c in cal if c["token"] in cal_t]), ("sample_annotation", ann), ("instance", inst), ("sensor", sensor)):
    dump(n, rows)
for n in ("category", "attribute", "visibility"):
    shutil.copy(f"{a.root}/{a.version}/{n}.json", f"{O}/{n}.json")
files = [d["filename"] for d in sd] + [m["filename"] for m in maps] + [f"maps/expansion/{log[0]['location']}.json"]
for f in files:
    os.makedirs(os.path.dirname(f"{a.out}/{f}"), exist_ok=True); shutil.copy(f"{a.root}/{f}", f"{a.out}/{f}")
if os.path.exists(f"{a.root}/LICENSE"):
    shutil.copy(f"{a.root}/LICENSE", f"{a.out}/LICENSE")
print(a.scene, "samples", len(samples), "sample_data", len(sd), "annotations", len(ann), "instances", len(inst), "files", len(files), flush=True)

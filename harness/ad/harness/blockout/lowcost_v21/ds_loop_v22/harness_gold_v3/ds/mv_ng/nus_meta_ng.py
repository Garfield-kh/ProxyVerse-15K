

import json, os, sys, time
P = (__import__('os').environ['V2B_PROJ'])
M = f"{P}/data/nuscenes/trainval/v1.0-trainval"
OUT = (__import__("os").environ.get("MV_ROOT") or f"{P}/labels/_multiview_v24") + "/nuscenes"
t0 = time.time()
names = sorted(k.split("_", 1)[1] for k in sys.argv[1:] if k.startswith("nuscenes_"))
L = lambda n: json.load(open(f"{M}/{n}.json"))
scene = {s["name"]: s for s in L("scene") if s["name"] in names}
assert len(scene) == len(names), (len(scene), len(names))
sensor = {s["token"]: s for s in L("sensor")}
calib = {c["token"]: c for c in L("calibrated_sensor")}
cs_chan = {t: sensor[c["sensor_token"]]["channel"] for t, c in calib.items()}
sample = L("sample")
s2scene = {s["token"]: s["scene_token"] for s in sample}
tok2name = {s["token"]: n for n, s in scene.items()}
print("small loaded", round(time.time() - t0), flush=True)
sd = L("sample_data"); print("sample_data", len(sd), round(time.time() - t0), flush=True)
keep = []
for r in sd:
    n = tok2name.get(s2scene.get(r["sample_token"]))
    if n is None:
        continue
    ch = cs_chan[r["calibrated_sensor_token"]]
    if not ch.startswith("CAM_"):
        continue
    keep.append((n, ch, r))
del sd
need_ego = {r["ego_pose_token"] for _, _, r in keep}
ego = {}
for e in L("ego_pose"):
    if e["token"] in need_ego:
        ego[e["token"]] = e
print("kept", len(keep), "ego", len(ego), round(time.time() - t0), flush=True)
res = {n: {} for n in names}
for n, ch, r in keep:
    c = calib[r["calibrated_sensor_token"]]; e = ego[r["ego_pose_token"]]
    res[n].setdefault(ch, []).append(dict(token=r["token"], ts=r["timestamp"], file=r["filename"], key=r["is_key_frame"], W=r["width"], H=r["height"],
                                          cs_t=c["translation"], cs_q=c["rotation"], K=c["camera_intrinsic"], ego_t=e["translation"], ego_q=e["rotation"]))
for n in res:
    for ch in res[n]:
        res[n][ch].sort(key=lambda x: x["ts"])
json.dump(dict(scenes=res, note="nuScenes v1.0-trainval subset, quaternions w,x,y,z; cs = sensor->ego, ego = ego->global"), open(f"{OUT}/_nus_meta_subset.json", "w"))
want = sorted({x["file"] for n in res for ch, xs in res[n].items() if ch != "CAM_FRONT" for x in xs})
open(f"{OUT}/_nus_wanted_files.txt", "w").write("\n".join(want) + "\n")
print("scenes", len(res), "per-chan counts e.g.", {ch: len(v) for ch, v in res[names[0]].items()}, "wanted", len(want), round(time.time() - t0), "s")

"""Build v2p driving inputs for external segments through the dataset adapters.
usage: python prep.py <W> <key>[,<key>...] [--pandaset_root DIR] [--av2_root DIR]      key = pandaset_<seq> | av2_<log uuid>
Writes <W>/data/<key>/frames/00000.jpg.. (1024x576), <W>/v2p_in/{cams,labels_ad_test,bevlab_test/test}/<key>.*, items.tsv, times.npz,
<W>/data/<key>/gt_boxes.json (dataset 3D boxes in the converted world, used by the projection check and the pedestrian edits).
World after this step: z up, metres, origin = first camera centre (the adapter's source world shifted, not rotated)."""
import sys, os, json, pickle, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adapters
from adapters.common import OW, OH

CLS15 = ['vehicle', 'person', 'two_wheeler', 'cone', 'barrier', 'tree', 'bush', 'pole', 'street lamp', 'traffic light', 'traffic sign', 'building', 'fence', 'guardrail', 'railing']
ap = argparse.ArgumentParser(); ap.add_argument("W"); ap.add_argument("keys"); ap.add_argument("--pandaset_root", default=None); ap.add_argument("--av2_root", default=None)
A = ap.parse_args(); W = A.W; keys = A.keys.split(",")
ROOTS = {"pandaset": A.pandaset_root, "av2": A.av2_root}
V = f"{W}/v2p_in"
for d in ("cams", "labels_ad_test", "bevlab_test/test"): os.makedirs(f"{V}/{d}", exist_ok=True)
rows = []; times = dict(np.load(f"{V}/times.npz")) if os.path.isfile(f"{V}/times.npz") else {}
if os.path.isfile(f"{V}/items.tsv"):
    rows = [l.rstrip("\n").split("\t") for l in open(f"{V}/items.tsv")][1:]
for key in keys:
    ds, sid, AD = adapters.get(key); fd = f"{W}/data/{key}/frames"; os.makedirs(fd, exist_ok=True)
    seg = AD.prepare(sid, fd, ROOTS[ds])
    n, c2w, K, t, (SW, SH), s, gt = seg["n"], seg["c2w"], seg["K"], seg["t"], seg["src_size"], seg["scale"], seg["gt"]
    down = c2w[:, :3, 1].mean(0); print(key, "mean camera-down in source world", np.round(down, 3), "(want ~ 0,0,-1)")
    p0 = c2w[0, :3, 3].copy(); c2w = c2w.copy(); c2w[:, :3, 3] -= p0
    for g in gt: g["center"] = (np.array(g["center"]) - p0).tolist()
    # camera height from dataset box bottoms near the camera (only used by the BEV record's label row, not by the prediction chain)
    bots = [g["center"][2] - g["size"][2] / 2 for g in gt if np.linalg.norm(np.array(g["center"][:2]) - c2w[g["frame"], :2, 3]) < 25]
    gz = float(np.median(bots)) if bots else -1.6
    camh = c2w[:, 2, 3] - gz
    json.dump(gt, open(f"{W}/data/{key}/gt_boxes.json", "w"))
    fps = float((n - 1) / (t[-1] - t[0]))
    cams = dict(width=OW, height=OH, up="z", units="m", camera_axes="OpenCV: x right, y down, z forward; c2w = camera-to-world 4x4; K for the frames/ image size",
                original_size=[SW, SH], image_scale=s, source=ds, source_id=sid, origin_shift=p0.tolist(),
                clips=[dict(clip=key, first_frame=0, n_frames=n)],
                frames=[dict(frame=i, clip=key, clip_frame=i, t=float(t[i]), K=K.tolist(), c2w=c2w[i].tolist()) for i in range(n)])
    cj = f"{V}/cams/{key}.json"; json.dump(cams, open(cj, "w"))
    Ks = np.repeat(K[None], n, 0)
    np.savez(f"{V}/labels_ad_test/{key}.npz", frames=np.arange(n, dtype=np.int32), K=Ks, c2w=c2w, wh=np.array([OW, OH], np.int32), box=np.zeros((0, 24)))
    json.dump(dict(key=key, subset=ds, split="test_holdout", group=f"{ds}:seg:{key}", frames_dir=fd, cams_json=cj, model_wh=[OW, OH], scene_wh=[OW, OH],
                   n_frames=n, n_scene_frames=n, n_missing=0, cls_names=CLS15, n_box=0, n_kept=0, fps=fps, sec=float(t[-1])), open(f"{V}/labels_ad_test/{key}.json", "w"), indent=1)
    rec = dict(camh=camh, key=key, dom="ad", split="test_holdout", frames_dir=fd, model_wh=[OW, OH], frames=np.arange(n, dtype=np.int32), K=Ks, c2w=c2w,
               structs=[], mpu=1.0, stats={}, scene="", scene_sha1="", cls_names=CLS15, ver="r38a",
               occ_s_rect=np.zeros((0, 4, 2), np.float32), occ_s_ztop=np.zeros((0,), np.float32), occ_s_cls=np.zeros((0,), np.int16),
               occ_d_fi=np.zeros((0,), np.int32), occ_d_rect=np.zeros((0, 4, 2), np.float32), occ_d_ztop=np.zeros((0,), np.float32), occ_d_cls=np.zeros((0,), np.int16))
    pickle.dump(rec, open(f"{V}/bevlab_test/test/{key}.pkl", "wb"))
    times[key] = np.asarray(t, np.float64)
    rows = [r for r in rows if r[0] != key] + [[key, ds, "test_holdout", fd, "0", "100000", str(OW), str(OH), f"{fps:.4f}", cj, "r17"]]
    print(key, "frames", n, "fps", round(fps, 3), "K", np.round(K, 1).tolist(), "camh med", round(float(np.median(camh)), 2), "gt boxes", len(gt), flush=True)
np.savez(f"{V}/times.npz", **times)
with open(f"{V}/items.tsv", "w") as f:
    f.write("\t".join("key subset split frames_dir start n W H fps cams_json cams_kind".split()) + "\n"); f.writelines("\t".join(r) + "\n" for r in rows)
print("PREP_DONE", keys)

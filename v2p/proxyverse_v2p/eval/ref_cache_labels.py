#!/usr/bin/env python3
"""reference cache for eval/fasteval.py `score` built from the TEST LABEL files instead of
re-reading the scene with proxyverse_v2p/eval/eval3d.py (fasteval `build`). Why: the outdoor test scenes are in scene units (metres_per_unit ~30) and the
indoor gold scenes keep people without R; the label files already hold, per frame, the scorer's own reference_frame() result in metres (r30 rule,
visibility at --vis_scale 0.5). Per label row: reason 0 (kept) -> reference box (G) in metric world coords (centre = c2w * centre_cam, R = R_c2w * R_cam,
size as stored, depth = camera z), any other reason -> ignore region (I) with its clipped 2D box. Only the 5 A classes (vehicle person two_wheeler
cone barrier; label class names = fasteval merged names). Differences to the driving cache: no far-vehicle rule (driving datasets only),
no model-view remap (label image = model image), no _dupN id merge (object id = label oidhash), visibility from the half-resolution raster.
Output = fasteval cache format (<cache>/<key>.pkl + cache_cfg.json) -> score with the unchanged eval/fasteval.py score --cache <cache> --pred_dir <st>.
usage: python -B eval/ref_cache_labels.py <label dir> <cache dir> [workers] [keys txt]"""
import json, os, sys, glob, pickle
sys.dont_write_bytecode = True
import numpy as np
from multiprocessing import Pool
A_CLS = ["vehicle", "person", "two_wheeler", "cone", "barrier"]
RN = {1: "occluded", 2: "tiny", 3: "outframe", 4: "outside_model_view", 5: "other_ignore", 6: "partly_in_frame"}


def one(arg):
    lab, cache, key = arg
    m = json.load(open(os.path.join(lab, key + ".json")))
    assert m["split"] in ("val_holdout", "test_holdout"), key     # val only for the one consistency check vs cache_val19
    d = np.load(os.path.join(lab, key + ".npz")); fr, K, c2w, box = d["frames"], d["K"], d["c2w"], d["box"]
    names = m["cls_names"]; W, H = map(int, m["model_wh"])
    by = {}
    for b in box: by.setdefault(int(b[0]), []).append(b)
    out = dict(key=key, sha_ok=None, Wr=W, Hr=H, far_thr=None, frames=[], src="labels_r62c", scene_sha1=m.get("scene_sha1"))
    ng = ni = 0
    for i, f in enumerate(fr):
        Rw, tw = c2w[i][:3, :3], c2w[i][:3, 3]; cls = {}
        for b in by.get(i, []):
            cn = names[int(b[1])]
            if cn not in A_CLS: continue
            e = cls.setdefault(cn, dict(G=[], I=[])); rs = int(b[2])
            if rs == 0:
                cc = b[3:6]; e["G"].append(dict(oid="%s_%d" % (cn, int(b[23])), c=Rw @ cc + tw, s=np.array(b[6:9], float), R=Rw @ b[9:18].reshape(3, 3), depth=float(cc[2]))); ng += 1
            else:
                e["I"].append([float(x) for x in b[18:22]] + [RN.get(rs, "other_ignore")]); ni += 1
        out["frames"].append(dict(f=int(f), K=np.array(K[i], float), c2w=np.array(c2w[i], float), mk=None, cls=cls))
    pickle.dump(out, open(os.path.join(cache, key + ".pkl.tmp"), "wb")); os.replace(os.path.join(cache, key + ".pkl.tmp"), os.path.join(cache, key + ".pkl"))
    return key, len(fr), ng, ni


if __name__ == "__main__":
    lab, cache = sys.argv[1], sys.argv[2]; nw = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    os.makedirs(cache, exist_ok=True)
    keys = sorted(os.path.basename(p)[:-4] for p in glob.glob(lab + "/*.npz") if os.path.isfile(p[:-4] + ".json"))
    if len(sys.argv) > 4: ks = set(l.strip() for l in open(sys.argv[4]) if l.strip()); keys = [k for k in keys if k in ks]; assert len(keys) == len(ks), (len(keys), len(ks))
    with Pool(nw) as p: res = p.map(one, [(lab, cache, k) for k in keys])
    json.dump(dict(ext=["--far_ign", "", "--skip_frame0_keys", "", "--oriented_tsv", ""], items="", pairs="", ref_col="labels_r62c:" + os.path.abspath(lab), kpred="", keys=keys,
                   note="built by proxyverse_v2p/eval/ref_cache_labels.py from test label files"), open(os.path.join(cache, "cache_cfg.json"), "w"), indent=1)
    print("segments", len(res), "frames", sum(r[1] for r in res), "ref boxes", sum(r[2] for r in res), "ignore boxes", sum(r[3] for r in res))
    print("CACHE_LAB_DONE", len(res))

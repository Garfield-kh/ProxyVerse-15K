

import json, os, sys
os.environ.setdefault("WALK_RENDERER", "v2"); os.environ.setdefault("FV_RENDERER", "v2")
C = (__import__('os').environ['V2B_PROJ'] + "/data/_scout/static_dynamic_v30/code"); sys.path.insert(0, C); os.chdir(C)
import numpy as np, cv2
sys.argv, _a = [sys.argv[0]], sys.argv
_SC = (__import__('os').environ['V2B_PROJ'] + "/data/_scout"); sys.path.insert(0, f"{_SC}/fix_vehicle/renderer_v2"); sys.path.insert(0, f"{_SC}/gt3dpw_v30/code")
import gpu_render as _GR, near_patch; near_patch.install(_GR)
import chk_static_v2 as K
p, tag = _a[1], _a[2]; sc = json.load(open(p)); ph = K.Photo(tag); W, H = sc["width"], sc["height"]; N = len(sc["frames"]); objs = sc["objects"]
cat = np.array(["__bg__"] + [str(o.get("category")) for o in objs]); isb = np.isin(cat, list(K.BLD_CATS)); segs = ph.preds["seg_mapi"]; h, w = segs.shape[1:]
fr = [g for g in range(0, N, 3) if not sc["frames"][g].get("pose_flag")]; res = K.render(sc, fr, w / W, os.path.dirname(os.path.abspath(p))); per = []
for g in fr:
    idx = res[g][1]; idx = idx.cpu().numpy() if hasattr(idx, "cpu") else np.asarray(idx)
    if idx.shape != (h, w): idx = cv2.resize(idx.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)
    eb = np.isin(segs[g], list(K.MAPI_BLD)); m = eb & ~isb[idx]; a = int(eb.sum())
    if a < 0.02 * h * w: continue
    cols = [round(float(m[:, i * w // 10:(i + 1) * w // 10].sum() / a), 3) for i in range(10)]
    per.append(dict(frame=g, miss=round(float(m.sum() / a), 3), photo_bld=round(a / (h * w), 3), cols=cols))
print(json.dumps(dict(miss_mean=round(float(np.mean([x["miss"] for x in per])), 4) if per else None, n=len(per), worst=sorted(per, key=lambda x: -x["miss"] * x["photo_bld"])[:5])))

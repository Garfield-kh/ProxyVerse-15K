"""errrank_in.py SID [SCENE] [--json OUT] : where the referee-depth error err_c comes from (indoor P1).
per referee frame pixel (valid GT depth): rel = min(|render - gt| / gt, 1), or 1 when nothing is rendered ("hole");
the pixel's rel is charged to the object rendered there (or to "hole"), split into
  front = the object is in FRONT of the GT surface (> 10 %: occludes what is really there),  behind = it is behind (the real surface is missing).
output: share of err_c per layer (wall / floor / ceiling / object / opening / human / hole) and the top ids by contribution."""
import sys, os, json, re, numpy as np, cv2, torch, collections
from tcommon import *
import chk_in as CK
sid = sys.argv[1]; sp = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else f"{od(sid)}/scene.json"
pk = CK.Pkg(pkg(sid)); M = CK.Metric(pk); sc = jload(sp); frs = [f for f in pk.ref if f in pk.cam]
S2 = json.loads(json.dumps(sc)); byid = {int(f["frame"]): f for f in S2["frames"]}; n = max(max(byid), max(frs)) + 1; lst = []
for i in range(n):
    f = dict(byid.get(i) or byid[min(byid, key=lambda k: abs(k - i))]); f["frame"] = i
    if i in pk.cam: K, c2w = pk.cam[i]; f["K"] = K.tolist(); f["c2w"] = c2w.tolist()
    lst.append(f)
S2["frames"] = lst; R = M.GR.passes(S2, frs, 0.5, raster=M.raster, scene_dir=os.path.dirname(os.path.abspath(sp)))
OPN = re.compile(r"door|window|glass|opening", re.I)
def layer(x):
    c = str(x.get("category", "")); i = x["id"]
    if c in ("wall", "floor", "ceiling"): return c
    if x.get("kind") in ("human",) or re.search(r"smpl|person|human", i + c, re.I): return "human"
    if OPN.search(c + " " + i): return "opening"
    return "object"
byid_ = collections.Counter(); front = collections.Counter(); tot_err = 0.0; tot_px = 0; nfr = 0
for f in frs:
    d, idx = R[f]; d = d.cpu().numpy() if torch.is_tensor(d) else np.asarray(d); idx = idx.cpu().numpy() if torch.is_tensor(idx) else np.asarray(idx)
    g = pk.depth(f, referee=True)
    if g is None: continue
    g = cv2.resize(g, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST); v = (g > 0.1) & (g < 30)
    if v.sum() < 50: continue
    rel = np.ones_like(g); hv = v & (idx > 0); rel[hv] = np.minimum(np.abs(d[hv] - g[hv]) / g[hv], 1.0)
    w = 1.0 / v.sum()       # err_c is the mean over frames of the per-frame mean
    ids, inv = np.unique(idx[v], return_inverse=True); e = rel[v]; fr_ = (d[v] < g[v] * 0.9) & (idx[v] > 0)
    s = np.bincount(inv, weights=e) * w; sf = np.bincount(inv, weights=e * fr_) * w
    for k, i in enumerate(ids):
        key = "hole" if i == 0 else sc["objects"][int(i) - 1]["id"]; byid_[key] += s[k]; front[key] += sf[k]
    nfr += 1
L = collections.Counter(); Lf = collections.Counter(); lay = {}
for key, v_ in byid_.items():
    l_ = "hole" if key == "hole" else layer(next(x for x in sc["objects"] if x["id"] == key)); lay[key] = l_; L[l_] += v_ / nfr; Lf[l_] += front[key] / nfr
err = sum(L.values())
res = dict(sid=sid, err_c=round(err, 4), layers={k: dict(err=round(v, 4), share=round(v / err, 3), front=round(Lf[k], 4)) for k, v in L.most_common()},
           top=[dict(id=k, layer=lay[k], err=round(v / nfr, 4), front=round(front[k] / nfr, 4)) for k, v in byid_.most_common(12)])
print(json.dumps(res, ensure_ascii=False))
if "--json" in sys.argv: jdump(res, sys.argv[sys.argv.index("--json") + 1])

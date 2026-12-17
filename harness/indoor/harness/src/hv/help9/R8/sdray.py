"""sdray.py WIN [WIN...] : 'see-through' signal for oversized / phantom static boxes.
Per sampled frame, project Aria semidense points; per 16 px bin take the nearest point (observed surface). A static solid object is
contradicted in a bin when the observed surface lies BEYOND the object's far side (line of sight passes through it), supported when the
observed surface is at its near face (+-0.15 m). Points inside the box (open fridge interior) are neutral."""
import os
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, json, numpy as np
sys.path.insert(0, (V2B_HV + "/help9/R8")); import phys_fix as PF
SKIP = ("wall", "floor", "ceiling", "rug", "mat", "window", "door", "curtain", "picture", "mirror", "lamp", "textile", "blanket", "plant", "potted_plant", "human_hand", "human_forearm", "person", "phone")
B = 16
def run(w, step=30, path=None):
    k = w.rsplit("_", 2)[0]; Z = np.load(f"{os.environ['V2B_PROJ']}/data/indoor_v30/nymeria_work/segs/{k}/points_sd.npz")
    X = Z[Z.files[0]].astype(float)[:, :3]
    sc = json.load(open(path or f"{os.environ['V2B_HV']}/e42w/n6f/{w}/scene.json")); W, H = int(sc["width"]), int(sc["height"])
    objs = []
    for o in sc["objects"]:
        if o.get("kind") != "static" or PF.cat(o) in SKIP: continue
        L = [PF.obb(p) for p in PF.sparts(o)]
        if L: objs.append((o["id"], PF.cat(o), L))
    gu, gv = np.meshgrid(np.arange(B / 2, W, B), np.arange(B / 2, H, B)); nb = gu.size
    st = {o[0]: [0, 0, 0] for o in objs}   # contra, support, frames-visible
    for f in sc["frames"][::step]:
        Kc = np.asarray(json.loads(f["K"]) if isinstance(f["K"], str) else f["K"], float); T = np.asarray(json.loads(f["c2w"]) if isinstance(f["c2w"], str) else f["c2w"], float)
        Rc, c = T[:3, :3], T[:3, 3]; Xc = (X - c) @ Rc
        m = (Xc[:, 2] > 0.15) & (Xc[:, 2] < 8); Xc = Xc[m]; uv = Xc[:, :2] / Xc[:, 2:3] * Kc[[0, 1], [0, 1]] + Kc[:2, 2]
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H); uv, z = uv[ok], Xc[ok, 2]
        bi = (uv[:, 1] // B).astype(int) * gu.shape[1] + (uv[:, 0] // B).astype(int)
        near = np.full(nb, np.inf); np.minimum.at(near, bi, z); cnt = np.bincount(bi, minlength=nb)
        d = np.stack([(gu.ravel() - Kc[0, 2]) / Kc[0, 0], (gv.ravel() - Kc[1, 2]) / Kc[1, 1], np.ones(nb)], 1)   # camera ray, z = 1
        dw = d @ Rc.T
        for oid, _, L in objs:
            tin = np.full(nb, np.inf); tout = np.full(nb, -np.inf)
            for cc, R, h in L:
                o_ = (c - cc) @ R; dd = dw @ R; dd = np.where(np.abs(dd) < 1e-9, 1e-9, dd)
                t1 = (-h - o_) / dd; t2 = (h - o_) / dd; a = np.minimum(t1, t2).max(1); b = np.maximum(t1, t2).min(1)
                hit = (b > np.maximum(a, 0.05)); tin = np.where(hit, np.minimum(tin, np.maximum(a, 0.05)), tin); tout = np.where(hit, np.maximum(tout, b), tout)
            hb = np.isfinite(tin) & (cnt >= 3)
            if hb.sum() < 4: continue
            st[oid][2] += 1
            st[oid][0] += int((near[hb] > tout[hb] + 0.25).sum()); st[oid][1] += int((np.abs(near[hb] - tin[hb]) < 0.15).sum())
    rows = sorted(((v[0] / max(v[0] + v[1], 1), v[0], v[1], v[2], oid, cat) for (oid, cat, _), v in zip(objs, [st[o[0]] for o in objs])), reverse=True)
    return rows
if __name__ == "__main__":
    out = open(sys.argv[1], "a")
    for w in sys.argv[2:]:
        try: rows = run(w)
        except Exception as e: out.write(f"{w}\tERR\t{str(e)[:80]}\n"); continue
        for r in rows:
            if r[1] + r[2] >= 20: out.write("%s\t%.3f\t%d\t%d\t%d\t%s\t%s\n" % ((w,) + r))
        out.flush()

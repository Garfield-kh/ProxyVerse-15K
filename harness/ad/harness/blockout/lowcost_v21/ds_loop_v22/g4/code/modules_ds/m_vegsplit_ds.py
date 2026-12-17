

if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0,(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import argparse, copy, json, math, os, sys, time
import numpy as np
M = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
OC = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_seqrun_v20/object_tmpl")
sys.path.insert(0, M); sys.path.insert(0, OC)
import m_lampveg as LV, w2lib as W2
import obj_templates as OT
SPLIT_MIN = 10.0; RETMPL_MIN = 3.0; CELL = 1.0; SEP = 4.0; TALL = 2.5; TRUNK_GAP_MIN = 1.5; MIN_VEG = 30; SIGMA = 1.0
VERSION = "g4_vegsplit_v25 (object_tmpl tree template)"

def world(parts, c, R):
    out = []
    for p in parts:
        q = dict(p); q["center"] = (np.asarray(c, float) + R @ np.asarray(p["center"], float)).tolist()
        q["R"] = (R @ np.asarray(p["R"], float)).tolist(); out.append(q)
    return out

def real_tmpl(o):

    t = o.get("obj_tmpl")
    if not isinstance(t, dict):
        return bool(t)
    return any(str(it.get("how", "")) not in ("already_template", "") for it in (t.get("items") or []))

def own_subtype(o):
    t = o.get("obj_tmpl")
    if isinstance(t, dict):
        for it in t.get("items") or []:
            s = str(it.get("template", ""))
            if s.startswith("tree."):
                return s.split(".", 1)[1]
    return "palm" if "palm" in LV.cat(o) else None

def candidates(S, pts):
    out = []
    for i, o in enumerate(S["objects"]):
        if not LV.is_veg(o) or any(w in LV.cat(o) for w in ("shrub", "hedge", "bush")):
            continue
        mc = LV.main_crown(o)
        if mc is None or mc[3] is None:
            continue
        c, s, R, cp = mc
        if max(s[0], s[1]) < RETMPL_MIN:
            continue
        idx, L, a, bb = LV.column(pts, c, s, R)
        idx = idx[pts["veg"][idx]]
        if len(idx) >= MIN_VEG:
            out.append(dict(i=i, id=o.get("id"), crown=np.round(s, 2).tolist(), idx=idx))
    return out

def split_one(o, idx, pts, lid):
    from scipy import ndimage
    X = pts["X"][idx]
    tr = LV.trunks_of(o)
    gz_tr = min(float(np.asarray(t["center"])[2] - t["size"][2] / 2) for t in tr) if tr else None
    def gz(xy):
        g = lid.ground_z(xy) if (lid is not None and getattr(lid, "ok", False)) else None
        return g if g is not None else gz_tr
    lo = X[:, :2].min(0); ij = np.floor((X[:, :2] - lo) / CELL).astype(int); sh = ij.max(0) + 1
    chm = np.full(sh, -np.inf); np.maximum.at(chm, (ij[:, 0], ij[:, 1]), X[:, 2])
    occ = np.isfinite(chm)
    g0 = gz(X[:, :2].mean(0))
    if g0 is None:
        return None, "no ground"
    base = np.where(occ, chm, g0)
    sm = ndimage.gaussian_filter(base, SIGMA)
    w = int(max(1, round(SEP / CELL)))
    mx = (sm == ndimage.maximum_filter(sm, size=2 * w + 1)) & occ & (sm >= g0 + TALL)
    peaks = np.argwhere(mx)
    if len(peaks) == 0:
        return None, "no crown peak"
    mk = np.zeros(sh, np.int32)
    for k, (a, b) in enumerate(peaks):
        mk[a, b] = k + 1
    inv = (sm.max() - sm); inv = np.clip(inv / max(inv.max(), 1e-6) * 65000, 0, 65000).astype(np.uint16)
    lab = ndimage.watershed_ift(inv, mk)
    lab[~occ] = 0
    pl = lab[ij[:, 0], ij[:, 1]]
    d0 = 0.0
    if tr:
        d0 = float(max(tr[0]["size"][:2]))
    sub0 = own_subtype(o) or "broadleaf"
    trees = []
    for k in range(1, len(peaks) + 1):
        P = X[pl == k]
        if len(P) < MIN_VEG:
            continue
        a, b = peaks[k - 1]; pxy = lo + (np.array([a, b]) + 0.5) * CELL
        g = gz(pxy)
        if g is None:
            continue
        hi = P[P[:, 2] > g + TRUNK_GAP_MIN]
        if len(hi) < MIN_VEG:
            continue
        top = float(np.percentile(hi[:, 2], 99)); zb = float(np.percentile(hi[:, 2], 5))
        if top - g < TALL or zb - g < TRUNK_GAP_MIN * 0.5:
            continue
        x0, x1 = np.percentile(hi[:, 0], [3, 97]); y0, y1 = np.percentile(hi[:, 1], [3, 97])
        L, Wd = float(x1 - x0) + 0.5, float(y1 - y0) + 0.5
        if len(peaks) == 1:
            c_, s_, R_, _ = LV.main_crown(o); ext = np.abs(R_[:2, :2]) @ (np.asarray(s_[:2], float))
            L, Wd = min(L, float(ext[0])), min(Wd, float(ext[1]))
        cc = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        m = dict(H=top - g, zb=zb - g, L=L, W=Wd, d=min(d0, 0.8) if d0 > 0 else OT.MIN_T, off=(cc - pxy).tolist())
        trees.append(dict(foot=[float(pxy[0]), float(pxy[1]), float(g)], m=m, n=int(len(hi)), sub=sub0))
    if not trees:
        return None, "no crown with evidence"
    if len(trees) == 1:
        c_, s_, R_, _ = LV.main_crown(o); m_ = trees[0]["m"]
        if abs(max(m_["L"], m_["W"]) - max(s_[0], s_[1])) < 1.0 and abs((trees[0]["foot"][2] + m_["zb"]) - (c_[2] - s_[2] / 2)) < 1.0:
            return None, "LiDAR crown = drawn crown"
    return trees, ("split" if len(trees) > 1 else "retemplate")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--detect-only", action="store_true"); ap.add_argument("--frozen", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    if os.path.exists(f"{a.out}/scene.json") and not a.detect_only:
        sys.exit(f"refuse: {a.out}/scene.json exists")
    S = json.load(open(a.inp)); pts = LV.load_pts(a.key)
    os.makedirs(a.out, exist_ok=True)
    log = dict(module="m_vegsplit_ds", key=a.key, inp=a.inp, items=[])
    if pts is None:
        log["skipped"] = "no LiDAR"; cands = []
    else:
        cands = candidates(S, pts)
    log["n_candidates"] = len(cands)
    if not a.detect_only and cands:
        lid = W2.Lidar(a.key); drop = set(); add = []
        for cd in cands:
            o = S["objects"][cd["i"]]
            trees, why = split_one(o, cd["idx"], pts, lid)
            rec = dict(id=cd["id"], crown=cd["crown"], result=why)
            if trees:
                drop.add(cd["i"]); rec["n_trees"] = len(trees)
                for k, t in enumerate(trees):
                    q = copy.deepcopy(o); nid = f"{o.get('id')}_v{k}"; q["id"] = nid
                    P = OT.tree_parts(t["sub"], t["m"], nid)
                    q["parts"] = world(P, t["foot"], np.eye(3))
                    for b in q.get("boxes") or []:
                        if b.get("frame", -1) == -1:
                            b["R"] = np.eye(3).tolist()
                    LV.refit_box(q)
                    q["obj_tmpl"] = dict(version=VERSION, family="tree", items=[dict(item=nid, template=f"tree.{t['sub']}", how="lidar_canopy_split",
                                                                                     confidence=1.0, n_pts=t["n"], split_from=o.get("id"))])
                    prov = q.get("provenance") if isinstance(q.get("provenance"), dict) else {"orig": q.get("provenance")}
                    q["provenance"] = dict(prov, g4_vegsplit=f"split from {o.get('id')} ({len(trees)} LiDAR crowns)")
                    add.append(q)
            log["items"].append(rec)
        S = dict(S, objects=[o for i, o in enumerate(S["objects"]) if i not in drop] + add)
        log.update(split=len(drop), new_trees=len(add))
    if not a.detect_only:
        json.dump(S, open(f"{a.out}/scene.json.tmp", "w")); os.replace(f"{a.out}/scene.json.tmp", f"{a.out}/scene.json")
    log["secs"] = round(time.time() - t0, 1)
    json.dump(log, open(f"{a.out}/m_vegsplit_ds_log.json", "w"), indent=1, default=float)
    print(json.dumps(dict(key=a.key, cands=len(cands), split=log.get("split"), new=log.get("new_trees"), secs=log["secs"])))

if __name__ == "__main__":
    main()

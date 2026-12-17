
"""m_lampveg.py (release copy; see the README)"""

import argparse, copy, json, math, os, sys
import numpy as np

NAME = "m_lampveg"
P = (__import__('os').environ['V2B_PROJ'])
STG = f"{P}/blockout/gold_seqrun_v20/v2far/_staging"
VEG = ("tree", "palm", "vegetation", "shrub", "bush", "hedge", "plant")
TREEISH = ("tree", "palm")
FLAT_H = 1.5; BLOB_MIN = 10.0; BLOB_CELL = 1.0; BLOB_KEEP = 0.75; MIN_VEG = 30; TRUNK_W = 1.0; GAP = 0.5; WELL_OBS = 200

def cat(o):
    return str(o.get("category", "")).lower()

def is_veg(o):
    c = cat(o)
    return any(w in c for w in VEG) and str(o.get("kind", "static")).lower() in ("static", "") and any(
        b.get("frame", -1) == -1 for b in (o.get("boxes") or []))

def load_pts(key):
    f = (__import__("sys").path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/gm_360")) or __import__("mat360")).sem_path(key, f"{STG}/{key}/materials/points_static_sem.npz")
    if not os.path.exists(f):
        return None
    d = np.load(f); cls = [str(x) for x in d["seg_classes"]]
    vi = cls.index("vegetation") if "vegetation" in cls else -1
    X = d["xyz"].astype(np.float64)
    from scipy.spatial import cKDTree
    return dict(X=X, veg=(d["sem"] == vi) if vi >= 0 else np.zeros(len(X), bool), kd=cKDTree(X[:, :2]))

def crowns_of(o):
    parts = o.get("parts") or []
    return [p for p in parts if p.get("role") == "crown" or (p.get("shape") in ("ell", "cone") and p.get("role") != "trunk")]

def trunks_of(o):
    out = []
    for p in o.get("parts") or []:
        R = np.asarray(p.get("R", np.eye(3)), float)
        if p.get("role") == "trunk" or (p.get("shape") == "cyl" and abs(R[2, 2]) > 0.95 and p["size"][2] > 1.5 * max(p["size"][:2])):
            out.append(p)
    return out

def main_crown(o):

    cr = crowns_of(o)
    if cr:
        cp = max(cr, key=lambda p: float(np.prod(p["size"])))
        return np.asarray(cp["center"], float), np.abs(np.asarray(cp["size"], float)), np.asarray(cp["R"], float), cp
    if o.get("parts"):
        return None
    b = [b for b in o["boxes"] if b.get("frame", -1) == -1][0]
    return np.asarray(b["center"], float), np.abs(np.asarray(b["size"], float)), np.asarray(b["R"], float), None

def column(pts, c, s, R, zpad=1.0, grow=0.0):
    a, bb = max(s[0] / 2, 0.3) + grow, max(s[1] / 2, 0.3) + grow
    idx = pts["kd"].query_ball_point(c[:2], max(a, bb))
    if not idx:
        return np.zeros(0, int), np.zeros((0, 2)), a, bb
    idx = np.asarray(idx); L = (pts["X"][idx, :2] - c[:2]) @ R[:2, :2]
    z = pts["X"][idx, 2]
    m = ((L[:, 0] / a) ** 2 + (L[:, 1] / bb) ** 2 <= 1.0) & (z >= c[2] - s[2] / 2 - zpad) & (z <= c[2] + s[2] / 2 + zpad)
    return idx[m], L[m], a, bb

def own_cluster(pts, o, c, s, R):

    from scipy import ndimage
    idx, L, a, bb = column(pts, c, s, R)
    v = pts["veg"][idx]; idx, L = idx[v], L[v]
    if len(idx) < MIN_VEG:
        return None, len(idx)
    ij = np.floor((L - L.min(0)) / BLOB_CELL).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool); grid[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    tr = trunks_of(o)
    anchor = np.asarray(tr[0]["center"], float)[:2] if tr else c[:2]
    la = (anchor - c[:2]) @ R[:2, :2]
    d = np.linalg.norm(L - la, axis=1)
    near = pl[d <= max(2.0, np.min(d) + 0.01)]
    cnt = np.bincount(pl, minlength=n + 1)
    if len(near) and np.min(d) <= 3.0:
        k = int(np.bincount(near).argmax())
    else:
        k = int(cnt[1:].argmax() + 1)
    m = pl == k
    return dict(idx=idx[m], L=L[m], n_comp=int(n), n_own=int(m.sum()), n_veg=int(len(idx))), int(len(idx))

def corners(c, R, s):
    c = np.asarray(c, float); R = np.asarray(R, float); s = np.asarray(s, float)
    sg = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
    return c + (sg * s) @ R.T

def refit_box(o):
    parts = o.get("parts") or []
    if not parts:
        return
    for b in o.get("boxes") or []:
        if b.get("frame", -1) != -1:
            continue
        Rb = np.asarray(b["R"], float)
        C = np.vstack([corners(p["center"], p.get("R", np.eye(3)), p["size"]) for p in parts]) @ Rb
        lo, hi = C.min(0), C.max(0); b["center"] = (Rb @ ((lo + hi) / 2)).tolist(); b["size"] = (hi - lo).tolist()

def detect(S, pts):
    hits = []
    for i, o in enumerate(S["objects"]):
        if not is_veg(o):
            continue
        mc = main_crown(o)
        if mc is None:
            continue
        c, s, R, cp = mc
        hz, hw = s[2], max(s[0], s[1])
        tree = any(w in cat(o) for w in TREEISH)
        if tree and hz < FLAT_H and hw >= 3 * hz:
            hits.append(dict(id=o["id"], kind="VEG_FLAT", crown=np.round(s, 2).tolist(), z=round(float(c[2]), 2)))
        if hw >= BLOB_MIN and pts is not None and cp is not None:
            oc, nv = own_cluster(pts, o, c, s, R)
            if oc is not None:
                Lr = np.abs(oc["L"])
                a2 = float(np.percentile(Lr[:, 0], 99)) + 0.5; b2 = float(np.percentile(Lr[:, 1], 99)) + 0.5
                fa, fb = min(1.0, max(a2, 1.0) / (s[0] / 2)), min(1.0, max(b2, 1.0) / (s[1] / 2))
                if fa < BLOB_KEEP or fb < BLOB_KEEP:
                    hits.append(dict(id=o["id"], kind="VEG_BLOB", crown=np.round(s, 2).tolist(), own=[round(2 * a2, 1), round(2 * b2, 1)],
                                     scale=[round(fa, 2), round(fb, 2)], n_veg=nv, n_own=oc["n_own"], n_comp=oc["n_comp"]))
        for tp in trunks_of(o):
            d = max(tp["size"][:2])
            if d > TRUNK_W and pts is not None:
                w = trunk_width(pts, o, tp)
                if w is not None and w < d * 0.8:
                    hits.append(dict(id=o["id"], kind="TRUNK_WIDE", d=round(d, 2), lidar_w=round(w, 2)))
        tr = trunks_of(o)
        if tr and cp is not None:
            ttop = max(np.asarray(t["center"])[2] + t["size"][2] / 2 for t in tr)
            cbot = min(np.asarray(p["center"])[2] - p["size"][2] / 2 for p in crowns_of(o))
            if cbot - ttop > GAP:
                hits.append(dict(id=o["id"], kind="CROWN_GAP", gap=round(cbot - ttop, 2)))
    return hits

def trunk_width(pts, o, tp):
    c = np.asarray(tp["center"], float); s = np.asarray(tp["size"], float); d = max(s[:2])
    foot = c[2] - s[2] / 2
    cr = crowns_of(o)
    zt = min(foot + 2.5, min([np.asarray(p["center"])[2] - p["size"][2] / 2 for p in cr], default=foot + 2.5))
    if zt - foot < 1.0:
        return None
    idx = pts["kd"].query_ball_point(c[:2], d / 2 + 0.3)
    if not idx:
        return None
    X = pts["X"][np.asarray(idx)]; X = X[(X[:, 2] >= foot + 0.5) & (X[:, 2] <= zt)]
    if len(X) < 15:
        return None
    m = X[:, :2].mean(0); r = np.linalg.norm(X[:, :2] - m, axis=1)
    return float(2 * np.percentile(r, 90))

def fix(S, pts, hits):
    log = []; drop = set()
    byid = {}
    for h in hits:
        byid.setdefault(h["id"], []).append(h)
    for i, o in enumerate(S["objects"]):
        hs = byid.get(o.get("id"))
        if not hs:
            continue
        kinds = {h["kind"] for h in hs}
        rec = dict(id=o["id"], cat=cat(o), actions=[])
        if "VEG_FLAT" in kinds:
            c, s, R, cp = main_crown(o)
            idx, L, a, bb = column(pts, c, s, R, zpad=12.0) if pts is not None else (np.zeros(0, int), None, 0, 0)
            nall = len(idx); v = pts["veg"][idx] if nall else np.zeros(0, bool); vz = pts["X"][idx[v], 2] if nall else np.zeros(0)
            if len(vz) >= MIN_VEG:
                z0, z1 = float(np.percentile(vz, 3)), float(np.percentile(vz, 99))
                if z1 - z0 >= FLAT_H:
                    tgt = [cp] if cp is not None else None
                    if tgt:
                        for p in crowns_of(o):
                            pc = np.asarray(p["center"], float); ps = np.asarray(p["size"], float)
                            ps[2] = z1 - z0; pc[2] = (z0 + z1) / 2; p["center"] = pc.tolist(); p["size"] = ps.tolist()
                        refit_box(o)
                    else:
                        b = [b for b in o["boxes"] if b.get("frame", -1) == -1][0]
                        bc = np.asarray(b["center"], float); bs = np.asarray(b["size"], float)
                        gz = bc[2] - bs[2] / 2
                        zlo = min(gz, z0)
                        bs[2] = z1 - zlo; bc[2] = (z1 + zlo) / 2; b["center"] = bc.tolist(); b["size"] = bs.tolist()
                    rec["actions"].append(dict(rule="V1", how="crown_z_to_lidar", z=[round(z0, 2), round(z1, 2)], n_veg=int(len(vz))))
                else:
                    rec["actions"].append(dict(rule="V1", how="logged_lidar_also_flat", n_veg=int(len(vz)), dz=round(z1 - z0, 2)))
            elif (not o.get("parts")) or nall >= WELL_OBS:
                drop.add(i); rec["actions"].append(dict(rule="V1", how="removed_no_veg_evidence", n_veg=int(len(vz)), n_pts=int(nall)))
            else:
                rec["actions"].append(dict(rule="V1", how="logged_unobserved", n_veg=int(len(vz)), n_pts=int(nall)))
        if "VEG_BLOB" in kinds and i not in drop:
            h = [h for h in hs if h["kind"] == "VEG_BLOB"][0]
            c, s, R, cp = main_crown(o)
            fa, fb = h["scale"]
            for p in crowns_of(o):
                ps_ = np.asarray(p["size"], float); Rp = np.asarray(p["R"], float); pc = np.asarray(p["center"], float)
                M = np.abs(R[:2, :2].T @ Rp[:2, :2])
                ps_[0] *= fa * M[0, 0] + fb * M[1, 0]; ps_[1] *= fa * M[0, 1] + fb * M[1, 1]
                off = R[:2, :2].T @ (pc[:2] - c[:2]); off *= [fa, fb]; pc[:2] = c[:2] + R[:2, :2] @ off
                p["size"] = ps_.tolist(); p["center"] = pc.tolist()
            refit_box(o)
            rec["actions"].append(dict(rule="V2", how="crown_plan_to_own_cluster", scale=[fa, fb], own=h["own"], n_own=h["n_own"]))
        if "TRUNK_WIDE" in kinds and i not in drop:
            for tp in trunks_of(o):
                d = max(tp["size"][:2])
                if d <= TRUNK_W:
                    continue
                w = trunk_width(pts, o, tp)
                if w is None or w >= d * 0.8:
                    continue
                nd = max(w, 0.2); f = nd / d
                tp["size"] = [tp["size"][0] * f, tp["size"][1] * f, tp["size"][2]]
                rec["actions"].append(dict(rule="V3", how="trunk_d_to_lidar", d=round(d, 2), new_d=round(nd, 2)))
            refit_box(o)
        if "CROWN_GAP" in kinds and i not in drop:
            cbot = min(np.asarray(p["center"])[2] - p["size"][2] / 2 for p in crowns_of(o))
            for tp in trunks_of(o):
                tc = np.asarray(tp["center"], float); ts = np.asarray(tp["size"], float); z0 = tc[2] - ts[2] / 2
                z1 = max(tc[2] + ts[2] / 2, cbot + 0.2); ts[2] = z1 - z0; tc[2] = (z0 + z1) / 2
                tp["center"] = tc.tolist(); tp["size"] = ts.tolist()
            refit_box(o)
            rec["actions"].append(dict(rule="V4", how="trunk_to_crown"))
        if rec["actions"]:
            o.setdefault("m_lampveg", []).extend(rec["actions"])
            log.append(rec)
    if drop:
        S["objects"] = [o for j, o in enumerate(S["objects"]) if j not in drop]
    return log

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--detect-only", action="store_true"); ap.add_argument("--frozen", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(f"{a.out}/scene.json"):
        sys.exit(f"refuse: {a.out}/scene.json exists")
    S = json.load(open(a.inp)); pts = load_pts(a.key)
    hits = detect(S, pts)
    L = dict(input=a.inp, key=a.key, rule=__doc__.split("\n")[0], before=hits, n_before=len(hits))
    if not a.detect_only:
        S2 = copy.deepcopy(S); L["fix"] = fix(S2, pts, hits)
        after = detect(S2, pts); L["after"] = after; L["n_after"] = len(after)
        json.dump(S2, open(f"{a.out}/scene.json", "w"))
    json.dump(L, open(f"{a.out}/{NAME}_log.json", "w"), indent=1)
    from collections import Counter
    print(json.dumps(dict(key=a.key, before=dict(Counter(h["kind"] for h in hits)),
                          after=None if a.detect_only else dict(Counter(h["kind"] for h in L["after"])))))

if __name__ == "__main__":
    main()

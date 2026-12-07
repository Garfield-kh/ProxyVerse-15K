

import numpy as np, cv2
from hp_common import SMPL2OP, FOOT_J, stature_from_joints, seated_score

def W208(sc, tr):
    gaps, anch, planar, gsz, dscan = [], [], [], [], []
    for f, J in zip(tr["frames"], tr["J"]):
        d = sc.depth(f)
        if d is None: continue
        m = None
        for q in tr["sam_ids"]:
            m = sc.mask(q, f)
            if m is not None: break
        if m is None: continue
        me = cv2.erode(m.astype(np.uint8), np.ones((5, 5) if m.sum() > 600 else (3, 3), np.uint8)) > 0
        if me.sum() < 10: me = m
        dv = d[me & (d > 0.2)]
        if len(dv) < 10: continue
        ds = float(np.median(dv)); _, zc = sc.project(f, J[[0]]); dz_ = tr.get("dsize", {}).get(f, tr.get("dsize", {}).get(str(f)))
        gaps.append(ds - float(zc[0])); gsz.append(ds - dz_ if dz_ is not None else np.nan); dscan.append(ds)
        ys, xs = np.nonzero(me & (d > 0.2)); u, v = xs.mean(), ys.mean(); K = sc.K[f]
        ray = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]) * ds
        anch.append(sc.c2w[f, :3, :3] @ ray + sc.c2w[f, :3, 3])

        sel = np.random.default_rng(f).choice(len(xs), min(len(xs), 300), replace=False); zz = d[ys[sel], xs[sel]]
        Pc = np.stack([(xs[sel] - K[0, 2]) / K[0, 0] * zz, (ys[sel] - K[1, 2]) / K[1, 1] * zz, zz], 1) @ sc.c2w[f, :3, :3].T
        Pm = Pc - Pc.mean(0); _, sv, vt = np.linalg.svd(Pm, full_matrices=False); nrm = vt[2]
        res = np.abs(Pm @ nrm); planar.append(bool(np.percentile(res, 80) < 0.05 and abs(nrm[2]) < 0.35))
    if len(gaps) < 3: return dict(flag=False, n=len(gaps))
    g = np.array(gaps); A = np.array(anch); spread = float(np.percentile(np.linalg.norm(A - np.median(A, 0), axis=1), 80))
    frac = float(np.mean(g < 0.15)); pl = float(np.mean(planar)); gm = float(np.median(g)); gs = np.array(gsz); dsm = float(np.median(dscan))
    if np.isfinite(gs).sum() >= 3:
        gsm = float(np.nanmedian(gs)); flag = frac >= 0.6 and spread <= 0.30 and gsm < -max(0.5, 0.2 * dsm)
    else:
        gsm = None; flag = frac >= 0.6 and spread <= 0.30 and (pl >= 0.6 or gm < -0.5)
    return dict(flag=bool(flag), n=len(g), frac_on_scan=round(frac, 2), gap_med=round(gm, 2), gap_size_med=None if gsm is None else round(gsm, 2),
                anchor_spread=round(spread, 2), planar_frac=round(pl, 2))

def W209(sc, tr):

    J = np.asarray(tr["J"]); pel = J[:, 0, :2]; spread = float(np.percentile(np.linalg.norm(pel - np.median(pel, 0), axis=1), 90))
    a = W208(sc, tr).get("anchor_spread")
    if a is not None: spread = min(spread, a)
    st = tr.get("stature_implied")
    if st is None and tr.get("state") is not None and all(x == "sit" for x in tr["state"]):
        return dict(flag=False, spread=round(spread, 2), stature=None)
    if st is None:
        ss = [stature_from_joints(j) for j in J if seated_score(j) >= 0.6]; st = float(np.median(ss)) if ss else float(np.median([stature_from_joints(j) for j in J]))
    return dict(flag=bool(spread < 0.30 and not (1.2 <= st <= 2.1)), spread=round(spread, 2), stature=round(st, 2))

def contact_gap(sc, J, sit):
    if sit:
        hip = J[0, 2] - 0.10
        seat = sc.support(J[0, :2], sc.floor_z + 0.25, sc.floor_z + 0.65, r=0.3)
        if seat is None: seat = sc.floor_z + 0.46
        return hip - seat
    sole = J[FOOT_J, 2].min() - 0.03
    sup = sc.support(J[FOOT_J, :2].mean(0), sole - 0.5, sole + 0.3)
    if sup is None: sup = sc.floor_z
    return sole - sup

def W210(sc, tr):
    st = tr.get("state"); bad = 0; gaps = []
    for i, J in enumerate(tr["J"]):
        sit = (st[i] == "sit") if st is not None else seated_score(J) < 0.6
        g = contact_gap(sc, J, sit); gaps.append(g)
        if abs(g) > (0.12 if sit else 0.10): bad += 1
    return dict(n_bad=bad, n=len(gaps), gap_abs_med=round(float(np.median(np.abs(gaps))), 3) if gaps else None)

def W211(tracks, sc=None):
    pairs = []
    for a in range(len(tracks)):
        for b in range(len(tracks)):
            if a == b: continue
            A, B = tracks[a], tracks[b]; fa, fb = list(A["frames"]), list(B["frames"])
            sa = A.get("stature_implied") or stature_from_joints(np.median(A["J"], 0)); sb = B.get("stature_implied") or stature_from_joints(np.median(B["J"], 0))
            ov = sorted(set(fa) & set(fb))
            if ov and a < b and sc is not None and A.get("key") is not None and B.get("key") is not None:

                ka = {f for f, k in zip(fa, A["key"]) if k}; kb = {f for f, k in zip(fb, B["key"]) if k}
                co = bool(ka & kb)
                if not co or len(ov) >= 5:
                    hits = []; hd = []
                    for f in ov[::max(1, len(ov) // 12)]:
                        ua, _ = sc.project(f, np.asarray(A["J"])[fa.index(f)]); ub, _ = sc.project(f, np.asarray(B["J"])[fb.index(f)])
                        hits.append(iou([*ua.min(0), *ua.max(0)], [*ub.min(0), *ub.max(0)]) >= (0.6 if co else 0.4))
                        hd.append(np.linalg.norm(ua[15] - ub[15]) / max(ua[:, 1].ptp(), ub[:, 1].ptp(), 10))
                    if np.mean(hits) >= (0.8 if co else 0.7) or (len(ov) >= 5 and np.median(hd) < 0.3):
                        pairs.append(dict(a=A["id"], b=B["id"], kind="dup2d", n_ov=len(ov), dist=round(float(1 - np.mean(hits)), 2))); continue
            if ov and a < b:
                ia = [fa.index(f) for f in ov]; ib = [fb.index(f) for f in ov]
                d = float(np.mean(np.linalg.norm(np.asarray(A["J"])[ia, 0] - np.asarray(B["J"])[ib, 0], axis=1)))
                if d < 0.35: pairs.append(dict(a=A["id"], b=B["id"], kind="dup", dist=round(d, 2), n_ov=len(ov)))
            if not ov and a < b and A.get("static_ok", True) and B.get("static_ok", True):
                JA, JB = np.asarray(A["J"])[:, 0], np.asarray(B["J"])[:, 0]
                spA = np.percentile(np.linalg.norm(JA[:, :2] - np.median(JA[:, :2], 0), axis=1), 90)
                spB = np.percentile(np.linalg.norm(JB[:, :2] - np.median(JB[:, :2], 0), axis=1), 90)
                dd = float(np.linalg.norm(np.median(JA, 0)[:2] - np.median(JB, 0)[:2]))

                far = A if A.get("depth_med", 0) >= B.get("depth_med", 0) else B
                dv = far.get("view_dir"); dlt = np.median(JA, 0)[:2] - np.median(JB, 0)[:2]
                if dv is not None:
                    along = abs(float(np.dot(dlt, dv))); lat = abs(float(dv[0] * dlt[1] - dv[1] * dlt[0]))
                    same = along < 0.4 + 0.10 * far.get("depth_med", 0) and lat < 0.5
                else:
                    same = dd < 0.5
                if spA < 0.4 and spB < 0.4 and same:
                    pairs.append(dict(a=A["id"], b=B["id"], kind="same_spot", gap=int(min(abs(fb[0] - fa[-1]), abs(fa[0] - fb[-1]))), dist=round(dd, 2))); continue
            if not ov and fa[-1] < fb[0]:
                g = fb[0] - fa[-1]; d = float(np.linalg.norm(np.asarray(A["J"])[-1, 0] - np.asarray(B["J"])[0, 0]))
                if g <= 15 and d <= 0.5 + 1.8 * g / 5.0 and abs(sa - sb) <= 0.12:
                    pairs.append(dict(a=A["id"], b=B["id"], kind="split", gap=int(g), dist=round(d, 2)))
    return pairs

def W212(sc, tr):
    J = np.asarray(tr["J"]); fr = np.asarray(tr["frames"]); bad = 0
    st = np.array([stature_from_joints(j) for j in J]); sit = np.array([seated_score(j) < 0.6 for j in J])
    for i in range(1, len(J)):
        if fr[i] - fr[i - 1] != 1: continue
        if np.linalg.norm(J[i, 0] - J[i - 1, 0]) > 0.5 or (sit[i] == sit[i - 1] and abs(st[i] - st[i - 1]) > 0.15): bad += 1
    return dict(n_bad=bad, n=len(J))

SMPL2COCO = [(16, 5), (17, 6), (18, 7), (19, 8), (20, 9), (21, 10), (1, 11), (2, 12)]

def W213(sc, tr, det):

    if det is None: return dict(n_bad=0, n=0, err_med=None)
    F, B, K = det["f"], det["box"], det["kps"]; bad = n = 0; errs = []
    for f, J in zip(tr["frames"], tr["J"]):
        ii = np.where(F == int(f))[0]
        if not len(ii): continue
        uv, z = sc.project(int(f), np.asarray(J))
        if (z < 0.1).any(): continue
        pb = [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]
        o = [iou(B[i], pb) for i in ii]; j = int(np.argmax(o))
        if o[j] < 0.1: continue
        i = ii[j]; ok = [(s_, c) for s_, c in SMPL2COCO if K[i, c, 2] >= 0.05]
        if len(ok) < 3: continue
        e = float(np.median([np.linalg.norm(uv[s_] - K[i, c, :2]) for s_, c in ok])) / max(B[i, 3] - B[i, 1], pb[3] - pb[1], 10)
        n += 1; errs.append(e)
        if e > 0.15: bad += 1
    return dict(n_bad=bad, n=n, err_med=round(float(np.median(errs)), 3) if errs else None)

def W214(sc, tracks, det, excl=()):
    if det is None: return dict(n_bad=0, n=0, missing=[])
    F, B, S = det["f"], det["box"], det["score"]; ok = (S >= 0.8) & ((B[:, 3] - B[:, 1]) >= 25)
    proj = {}
    for t in tracks:
        for f, J in zip(t["frames"], t["J"]):
            uv, z = sc.project(int(f), np.asarray(J))
            if (z > 0.1).all(): proj.setdefault(int(f), []).append(uv)
    bad, n, miss = 0, 0, []
    for i in np.where(ok)[0]:
        f = int(F[i]); b = B[i]
        if any(ff == f and iou(b, bb) > 0.3 for ff, bb in excl): continue
        n += 1; hit = False
        for uv in proj.get(f, []):
            pb = [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]
            ins = np.mean((uv[:, 0] >= b[0]) & (uv[:, 0] <= b[2]) & (uv[:, 1] >= b[1]) & (uv[:, 1] <= b[3]))
            inter = max(0, min(b[2], pb[2]) - max(b[0], pb[0])) * max(0, min(b[3], pb[3]) - max(b[1], pb[1]))
            if iou(b, pb) >= 0.3 or ins >= 0.5 or inter / max((b[2] - b[0]) * (b[3] - b[1]), 1e-6) >= 0.6: hit = True; break
        if not hit: bad += 1; miss.append(f)
    return dict(n_bad=bad, n=n, missing=sorted(set(miss)))

def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-6)

def run_all(sc, tracks, kp_lookup, det=None, excl=()):
    per = {}
    for t in tracks:
        per[t["id"]] = dict(W208=W208(sc, t), W209=W209(sc, t), W210=W210(sc, t), W212=W212(sc, t), W213=W213(sc, t, det))
    w211 = W211(tracks, sc)
    cnt = dict(n_tracks=len(tracks),
               W208=sum(per[k]["W208"]["flag"] for k in per), W209=sum(per[k]["W209"]["flag"] for k in per),
               W210=sum(per[k]["W210"]["n_bad"] for k in per), W210_n=sum(per[k]["W210"]["n"] for k in per),
               W211=len(w211), W212=sum(per[k]["W212"]["n_bad"] for k in per),
               W213=sum(per[k]["W213"]["n_bad"] for k in per), W213_n=sum(per[k]["W213"]["n"] for k in per))
    w214 = W214(sc, tracks, det, excl); cnt.update(W214=w214["n_bad"], W214_n=w214["n"], W214_frames=w214["missing"][:60])
    return cnt, per, w211

def layer_from_blk(objs, meta=None):

    out = []; meta = meta or {}
    for o in objs:
        o = dict(o, **meta.get(o["id"], {}))
        fr = sorted(int(k) for k in o["poses"]); J = np.array([o["poses"][str(f)] for f in fr], float) * o.get("pose_units_to_m", 1.0)
        sids = o.get("sam_ids") or ([int(o["id"].split("_")[-1])] if o["id"].split("_")[-1].isdigit() else [])
        st = None
        if "state" in o: st = [o["state"].get(str(f), "stand") for f in fr]
        out.append(dict(id=o["id"], sam_ids=sids, frames=fr, J=J, state=st, dsize=o.get("dsize", {}), stature_implied=o.get("person_h_m")))
    return out

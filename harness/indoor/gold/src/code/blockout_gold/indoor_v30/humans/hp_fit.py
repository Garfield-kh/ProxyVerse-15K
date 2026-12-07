

import sys, os, json, math, time
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hp_common import Scene, WH, OUT, TR, SMPL2OP, FOOT_J, jload, jdump, stature_from_joints, seated_score
import hp_det as D

key = sys.argv[1]; t0 = time.time(); WD = f"{WH}/{key}"
meta = jload(f"{WD}/phmr_meta.json"); sc = Scene(key, meta.get("sam_person"))
raw = np.load(f"{WD}/phmr_raw.npz") if meta.get("persons") else None
DETMODE = "det_person" in str(meta.get("sam_person"))
VLM = jload(f"{WD}/vlm_tracks.json") if os.path.exists(f"{WD}/vlm_tracks.json") else {}
FZ = sc.floor_z; GRID = np.exp(np.linspace(np.log(0.3), np.log(3.0), 161))
kp_lookup = {}
if raw is not None:
    for pm in meta["persons"]:
        q = pm["id"]
        for f, k in zip(raw[f"p{q}_frames"], raw[f"p{q}_kp2d"]): kp_lookup[(q, int(f))] = k

def solve_contact(f, base_c, off_c, sit, prior, scale_off=False):

    R = sc.c2w[f, :3, :3]; C = sc.c2w[f, :3, 3]; bw = R @ base_c; Ow = off_c @ R.T
    if scale_off:
        imin = int(np.argmin(Ow[:, 2])); fo = Ow[:, :2][np.argsort(Ow[:, 2])[:60]].mean(0)
        if sit: Ow = np.zeros_like(Ow)
    if sit:
        hip_off = -0.10; xy0 = C[:2]; rs = []
        for mu in GRID:
            p = C + mu * bw; seat = sc.support(p[:2], FZ + 0.25, FZ + 0.65, r=0.3)
            rs.append((p[2] + hip_off - (seat if seat is not None else FZ + 0.46), seat is not None, seat if seat is not None else FZ + 0.46))
    else:
        imin = int(np.argmin(Ow[:, 2])); fo = Ow[:, :2][np.argsort(Ow[:, 2])[:60]].mean(0); rs = []; k = 1.0
        for mu in GRID:
            k = mu if scale_off else 1.0
            sole = C[2] + mu * bw[2] + k * Ow[imin, 2]; xy = C[:2] + mu * bw[:2] + k * fo
            sup = sc.support(xy, sole - 0.6, sole + 0.25, r=0.2)
            rs.append((sole - (sup if sup is not None else FZ), sup is not None, sup if sup is not None else FZ))
    cands = []
    for i in range(len(GRID) - 1):
        r0, r1 = rs[i][0], rs[i + 1][0]
        if r0 == 0 or (r0 > 0) != (r1 > 0):
            if abs(r0) < 0.3 and abs(r1) < 0.3:
                mu = GRID[i] + (GRID[i + 1] - GRID[i]) * (r0 / (r0 - r1) if r0 != r1 else 0)
                supz = rs[i][2]; pen = 0.0
                if not sit and supz > FZ + 0.3: pen = 0.5
                if sit and not rs[i][1]: pen = 0.3
                cands.append((abs(math.log(mu / prior)) + pen, mu, supz, "scan" if rs[i][1] else "nominal"))
    if cands:
        c = min(cands); mu = c[1]
        b = bw[2] + (0.0 if sit else (mu_k(scale_off) * Ow[int(np.argmin(Ow[:, 2])), 2]))
        return c[1], c[2], c[3], b

    tgt = (FZ + 0.46 + 0.10) if sit else FZ
    zoff = 0.0 if sit else Ow[int(np.argmin(Ow[:, 2])), 2]
    if scale_off and bw[2] + zoff < -1e-6:
        mu = (tgt - C[2]) / (bw[2] + zoff)
        if 0.2 < mu < 5: return float(mu), tgt, "plane", bw[2] + zoff
    elif not scale_off and bw[2] < -1e-6:
        mu = (tgt - C[2] - zoff) / bw[2]
        if 0.2 < mu < 5: return float(mu), tgt, "plane", bw[2]
    return float(prior), None, "none", 0.0

def mu_k(scale_off):
    return 1.0 if scale_off else 0.0

SIG_Z = {("stand", "scan"): 0.04, ("stand", "nominal"): 0.06, ("stand", "plane"): 0.08, ("sit", "scan"): 0.06, ("sit", "nominal"): 0.12, ("sit", "plane"): 0.12}

def fuse(mu_c, b, kind, sit, mu_s, sig_s):

    if kind == "none" or abs(b) < 1e-6: return mu_s, 1.0
    sc_ = SIG_Z[("sit" if sit else "stand", kind)] / abs(b) / max(mu_c, 1e-3)
    wc, ws = 1 / sc_ ** 2, 1 / sig_s ** 2
    return float(math.exp((wc * math.log(max(mu_c, 1e-3)) + ws * math.log(mu_s)) / (wc + ws))), float(sc_)

def sit_legs(Q):

    Q = Q.copy(); hips = Q[2] - Q[1]; fwd = np.cross([0, 0, 1.0], hips); n = np.linalg.norm(fwd)
    fwd = fwd / n if n > 1e-6 else np.array([1.0, 0, 0])
    for h, k, a, ft in [(1, 4, 7, 10), (2, 5, 8, 11)]:
        th = max(np.linalg.norm(Q[k] - Q[h]), 0.35); sh = max(np.linalg.norm(Q[a] - Q[k]), 0.35)
        Q[k] = Q[h] + fwd * th; Q[k, 2] = Q[h, 2] + 0.02
        Q[a] = Q[k].copy(); Q[a, 2] = max(Q[k, 2] - sh, FZ + 0.08)
        Q[ft] = Q[a] + fwd * 0.12; Q[ft, 2] = Q[a, 2] - 0.05
    return Q

def fit_track(q):
    fr = raw[f"p{q}_frames"].astype(int); src = raw[f"p{q}_src"]; kp = raw[f"p{q}_kp2d"]; Jc = raw[f"p{q}_Jc"].astype(np.float64)
    Vc = raw[f"p{q}_Vc"].astype(np.float64); L = len(fr); S0 = [p for p in meta["persons"] if p["id"] == q][0]["stature_m"]

    dlt = np.full((L, 2), np.nan); rho = np.full(L, np.nan); e_before = []; kpok = np.zeros(L, bool)
    for i in range(L):
        f = fr[i]; K = sc.K[f]; p = (K @ Jc[i].T).T; p = p[:, :2] / p[:, 2:]
        ok = [(s, o) for s, o in SMPL2OP if kp[i, o, 2] >= 0.5]
        if len(ok) < 4 or src[i] != "key": continue
        kpok[i] = True; S = np.array([s for s, o in ok]); O_ = np.array([o for s, o in ok])
        dlt[i] = np.median(kp[i, O_, :2] - p[S], 0)
        a = kp[i, O_, :2]; b = p[S]; sa = np.linalg.norm(a - a.mean(0), axis=1).mean(); sb = np.linalg.norm(b - b.mean(0), axis=1).mean()
        if sb > 3: rho[i] = sa / sb
    good = ~np.isnan(dlt[:, 0])
    if good.sum() >= 1:
        for j in range(2): dlt[:, j] = np.interp(np.arange(L), np.where(good)[0], dlt[good, j])
        dlt = median_filter(dlt, size=(5, 1), mode="nearest")
    else: dlt[:] = 0
    gr = ~np.isnan(rho)
    rho = np.interp(np.arange(L), np.where(gr)[0], rho[gr]) if gr.sum() else np.ones(L)
    rho = np.clip(median_filter(rho, size=7, mode="nearest"), 0.8, 1.25)
    pc = Jc[:, 0].copy(); pc2 = pc.copy()
    for i in range(L):
        K = sc.K[fr[i]]; pc2[i, 0] += pc[i, 2] * dlt[i, 0] / K[0, 0]; pc2[i, 1] += pc[i, 2] * dlt[i, 1] / K[1, 1]

    sscore = np.array([seated_score(Jc[i] @ sc.c2w[fr[i], :3, :3].T) for i in range(L)])

    hiph = np.full(L, 9.0)
    for i in range(L):
        if src[i] != "key": continue
        Pw = sc.c2w[fr[i], :3, :3] @ ((1.70 / (rho[i] * S0)) * pc2[i]) + sc.c2w[fr[i], :3, 3]; hiph[i] = Pw[2] - FZ
    thigh_sit = sscore < 0.6

    vl = VLM.get(str(int(q) // 10), {}) if DETMODE else {}; vpost = vl.get("posture")
    sit_raw = np.zeros(L, bool)
    for i in range(L):
        k = kp[i]; sh = [j for j in (2, 5) if k[j, 2] >= 0.5]; hp_ = [j for j in (9, 12) if k[j, 2] >= 0.5]; an = [j for j in (11, 14) if k[j, 2] >= 0.5]
        vote = (1 if thigh_sit[i] else -1) + (1 if hiph[i] < 0.72 else (-1 if hiph[i] < 8 and hiph[i] > 0.85 else 0))\
            + (1 if vpost == "sitting" else (-1 if vpost in ("standing", "walking") else 0))
        if not (sh and hp_ and an):
            vote += (1 if vpost == "sitting" else (-1 if vpost in ("standing", "walking") else 0))
        if src[i] == "key" and sh and hp_ and an:
            tor = k[hp_, 1].mean() - k[sh, 1].mean()
            if tor > 3:
                r_ = (k[an, 1].mean() - k[hp_, 1].mean()) / tor
                vote += 2 if r_ < 1.0 else (1 if r_ < 1.3 else (-2 if r_ > 1.5 else 0))
        sit_raw[i] = vote > 0
    sit = median_filter(sit_raw.astype(float), size=9, mode="nearest") > 0.5

    lam = np.ones(L); kinds = []; sigc = np.ones(L)
    for i in range(L):
        f = fr[i]; off = rho[i] * (Vc[i] - pc[i])
        mu, _, kd, b = solve_contact(f, pc2[i], off, bool(sit[i]), 1.0, scale_off=True); lam[i] = mu; kinds.append(kd)
        sigc[i] = (SIG_Z[("sit" if sit[i] else "stand", kd)] / abs(b) / max(mu, 1e-3)) if kd != "none" and abs(b) > 1e-6 else 9.0

    rel = np.zeros(L, bool)
    for i in range(L):
        m = sc.mask(q, fr[i])
        if m is None or not kpok[i] or kinds[i] == "none": continue
        ys = np.nonzero(m.any(1))[0]
        if not sit[i] and ys.max() >= sc.H - 3: continue
        rel[i] = True
    wgt = np.full(L, 0.05)
    for i in range(L):
        m = sc.mask(q, fr[i])
        if m is None: continue
        wgt[i] = 1.0 if rel[i] else (0.6 if kpok[i] else 0.3)
        ys, xs = np.nonzero(m)
        if xs.min() <= 2 or xs.max() >= sc.W - 3 or ys.min() <= 2: wgt[i] *= 0.4

    use = rel & (sigc < 0.06)
    if use.sum() < 3: use = (wgt >= 0.3) & (sigc < 0.06)
    S_imp = float(np.median(lam[use] * rho[use]) * S0) if use.sum() >= 3 else 1.70
    S_out = float(np.clip(S_imp, 1.45, 2.0)); sb = S_out / S0; sig_s = 0.05 if use.sum() >= 3 else 0.10

    J = np.zeros((L, 24, 3)); mus = np.ones(L); dep = np.zeros(L)
    dsz = {int(fr[i]): float((1.70 / (rho[i] * S0)) * pc2[i, 2]) for i in range(L) if src[i] == "key"}
    vd = [(sc.c2w[fr[i], :3, :3] @ pc2[i])[:2] for i in range(L) if wgt[i] >= 0.3] or [(sc.c2w[fr[i], :3, :3] @ pc2[i])[:2] for i in range(L)]
    vd = np.median(np.array(vd), 0); vd = vd / max(np.linalg.norm(vd), 1e-9)
    for i in range(L):
        f = fr[i]; off = sb * (Vc[i] - pc[i])
        mu_s = S_out / (rho[i] * S0)
        mu_c, _, kd, b = solve_contact(f, pc2[i], off, bool(sit[i]), mu_s)
        mu, _ = fuse(mu_c, b, kd, bool(sit[i]), mu_s, sig_s); mus[i] = mu; dep[i] = mu * np.linalg.norm(pc2[i])
        Jcam = mu * pc2[i] + sb * (Jc[i] - pc[i]); J[i] = Jcam @ sc.c2w[f, :3, :3].T + sc.c2w[f, :3, 3]

    nrep = 0
    for i in range(L):
        if sit[i] and not thigh_sit[i]:
            J[i] = sit_legs(J[i]); nrep += 1
    return dict(id=f"smpl_hp_{q}", sam_ids=[int(q)], n_repose=nrep, dsize=dsz, view_dir=vd, depth_med=float(np.median(dep[wgt >= 0.3])) if (wgt >= 0.3).any() else float(np.median(dep)), frames=[int(x) for x in fr], J=J, sit=sit, key=np.array([s == "key" for s in src]), kpok=kpok, w=wgt,
                stature_implied=S_imp, stature=S_out, S0=S0, n_rel=int(rel.sum()), rho_med=float(np.median(rho)), lam_med=float(np.median(lam)), n_wellcond=int(use.sum()), sigc_med=float(np.median(sigc)),
                kinds={k: kinds.count(k) for k in set(kinds)})

def wspline(X, w, lam_a=6.0, lam_v=0.3):

    from scipy.sparse import diags, csc_matrix
    from scipy.sparse.linalg import spsolve
    L = len(X); sh = X.shape; Xf = X.reshape(L, -1)
    D2 = diags([1, -2, 1], [0, 1, 2], shape=(L - 2, L)); D1 = diags([-1, 1], [0, 1], shape=(L - 1, L))
    A = csc_matrix(diags(w) + lam_a * (D2.T @ D2) + lam_v * (D1.T @ D1))
    out = spsolve(A, (w[:, None] * Xf))
    return np.asarray(out).reshape(sh)

def smooth_track(t):

    fr = np.array(t["frames"]); J = np.array(t["J"]); L = len(fr); sit = np.array(t["sit"], bool); w = np.array(t["w"], float)
    P = J[:, 0].copy(); Rj = J - P[:, None]
    if L >= 5:
        ww = np.maximum(w, 1e-3)
        for _ in range(2):
            ref = wspline(P, ww, 20.0); out = np.linalg.norm(P - ref, axis=1) > 0.35; ww = np.where(out, 1e-3, np.maximum(w, 1e-3))
        P = wspline(P, ww, 6.0)
        Rj = wspline(Rj, np.maximum(w, 0.05), 0.5, 0.0)
    J = P[:, None] + Rj
    dz = np.array([D.contact_gap(sc, J[i], bool(sit[i])) for i in range(L)])
    dz = median_filter(dz, size=5, mode="nearest") if L >= 5 else dz
    dz = np.clip(dz, -0.6, 0.6)
    J = J - np.stack([np.zeros(L), np.zeros(L), dz], 1)[:, None]
    t = dict(t); t["J"] = J; return t

def merge(A, B, kind=""):

    keep, other = (A, B) if A["n_rel"] >= B["n_rel"] else (B, A)
    if kind == "same_spot":
        near, far = (A, B) if A.get("depth_med", 0) <= B.get("depth_med", 0) else (B, A)
        off = np.median(np.asarray(near["J"])[:, 0], 0) - np.median(np.asarray(far["J"])[:, 0], 0); off[2] = 0
        dv = far.get("view_dir")
        if dv is not None: off[:2] = float(np.dot(off[:2], dv)) * np.asarray(dv)
        far = dict(far); far["J"] = np.asarray(far["J"]) + off
        A, B = (near, far) if near is A else (far, near)
        keep, other = (near, far)
    S = keep["stature"]; fa = {f: i for i, f in enumerate(A["frames"])}; fb = {f: i for i, f in enumerate(B["frames"])}
    def rescale(T, i):
        J = np.array(T["J"][i]); s = S / T["stature"]; P = J[0]; Jn = P + s * (J - P)
        Jn[:, 2] += (J[:, 2].min() - Jn[:, 2].min()) if not T["sit"][i] else 0; return Jn
    frs = sorted(set(fa) | set(fb)); Js, sits, keys, ws = [], [], [], []
    for f in frs:
        c = []
        if f in fa: c.append((A, fa[f]))
        if f in fb: c.append((B, fb[f]))
        wc = np.array([T["w"][i] for T, i in c]) + 1e-6
        if len(c) == 2 and abs(wc[0] - wc[1]) > 0.05: c = [c[int(np.argmax(wc))]]; wc = wc[[int(np.argmax(wc))]]
        Js.append(np.einsum("k,kij->ij", wc / wc.sum(), np.array([rescale(T, i) for T, i in c]))); sits.append(any(T["sit"][i] for T, i in c))
        keys.append(any(T["key"][i] for T, i in c)); ws.append(float(wc.max()))
    full = list(range(frs[0], frs[-1] + 1)); Jf = np.zeros((len(full), 24, 3)); sitf = []; keyf = []; wf = []
    have = np.array(frs); Jh = np.array(Js)
    for k, f in enumerate(full):
        if f in frs:
            i = frs.index(f); Jf[k] = Jh[i]; sitf.append(sits[i]); keyf.append(keys[i]); wf.append(ws[i])
        else:
            i1 = np.searchsorted(have, f); i0 = i1 - 1; w = (f - have[i0]) / (have[i1] - have[i0])
            P = (1 - w) * Jh[i0, 0] + w * Jh[i1, 0]; Rr = (1 - w) * (Jh[i0] - Jh[i0, 0]) + w * (Jh[i1] - Jh[i1, 0])
            Jf[k] = P + Rr; sitf.append(sits[i0] if w < 0.5 else sits[i1]); keyf.append(False); wf.append(0.05)
    out = dict(keep); out.update(id=keep["id"], sam_ids=sorted(set(A["sam_ids"]) | set(B["sam_ids"])), frames=full, J=Jf, sit=np.array(sitf), key=np.array(keyf), w=np.array(wf),
                                n_rel=A["n_rel"] + B["n_rel"], dsize={**A.get("dsize", {}), **B.get("dsize", {})}, view_dir=(A if A.get("depth_med", 99) <= B.get("depth_med", 99) else B).get("view_dir"), depth_med=min(A.get("depth_med", 99), B.get("depth_med", 99)), n_repose=A.get("n_repose", 0) + B.get("n_repose", 0), merged_from=keep.get("merged_from", [keep["id"]]) + other.get("merged_from", [other["id"]]))
    return out

def to_blk(t, idx):
    fr = t["frames"]; J = np.array(t["J"]); sit = np.array(t["sit"], bool); S = t["stature"]
    boxes, poses = [], {}
    for i, f in enumerate(fr):
        Q = J[i]; hips = Q[2] - Q[1]; fwd = np.cross([0, 0, 1.0], hips); yaw = math.atan2(fwd[1], fwd[0]) if np.linalg.norm(fwd) > 1e-9 else 0.0
        c, s_ = math.cos(yaw), math.sin(yaw); zlo = Q[:, 2].min() - 0.05; cxy = Q[:, :2].mean(0)
        hz = (Q[15, 2] + 0.12 - zlo) if sit[i] else S
        boxes.append({"frame": int(f), "center": [float(cxy[0]), float(cxy[1]), float(zlo + hz / 2)], "size": [0.5, 0.5, float(hz)], "R": [[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]})
        poses[str(f)] = np.round(Q, 4).tolist()
    nsit = int(sit.sum()); post = "seated" if nsit > 0.6 * len(fr) else ("standing/walking" if nsit < 0.2 * len(fr) else "mixed")
    sid = "+".join(str(s) for s in t["sam_ids"])
    o = {"id": f"smpl_hp_{idx}", "category": "person", "kind": "human", "boxes": boxes, "poses": poses, "pose_units_to_m": 1.0, "label_id": 1,
         "person_h_m": round(S, 3), "h_src": "implied stature (PromptHMR body x contact ray scale), clipped 1.45-2.0 m",
         "src": f"LaMAR {key} SAM3 person track(s) {sid}",
         "pose_src": "PromptHMR-video in-camera SMPL (ViTPose-H fixed) re-fit to the 2D keypoints and slid along the GT-camera ray onto the laser-scan support (feet on floor / hip on seat), temporally smoothed (humans/hp_fit.py)",
         "yaw_src": "PromptHMR hips", "provenance": "estimated", "layer": "dynamic", "r2_layer": "human", "name": f"person {idx} ({post}, estimated)"}
    return o, dict(dsize={str(k): round(v, 2) for k, v in t.get("dsize", {}).items()}, sam_ids=t["sam_ids"], state={str(f): ("sit" if s else "stand") for f, s in zip(fr, sit)}, posture=post,
                   frames=[fr[0], fr[-1]], stature_implied=round(t["stature_implied"], 3), merged_from=t.get("merged_from", [t["id"]]))

rep = dict(key=key, t=time.strftime("%m-%d %H:%M"))
det = dict(np.load(f"{WD}/det2d.npz")) if os.path.exists(f"{WD}/det2d.npz") else None
prev = []
for fn in ["humans_blk.json", "humans_blk_phmr_rejected.json", "humans_blk_phmr_posters.json"]:
    p = f"{TR}/segs/{key}/{fn}"
    if os.path.exists(p): prev += jload(p)
if prev:
    sc_prev = Scene(key, f"{TR}/segs/{key}/obj_work/sam_person.json")
    c, per, w211 = D.run_all(sc_prev, D.layer_from_blk(prev), kp_lookup, det); rep["prev_layer"] = dict(counts=c, per=per, w211=w211)
bad_ids = [pm["id"] for pm in meta.get("persons", []) if raw is not None and not (np.isfinite(raw[f"p{pm['id']}_Jc"]).all() and np.isfinite(raw[f"p{pm['id']}_Vc"].astype(np.float32)).all())]
tracks = [fit_track(pm["id"]) for pm in meta.get("persons", []) if pm["id"] not in bad_ids] if raw is not None else []
rep["nonfinite_phmr_tracks"] = bad_ids
rep["raw_tracks"] = len(tracks)

c, per, w211 = D.run_all(sc, tracks, kp_lookup, det); rep["fit_prefilter"] = dict(counts=c, per=per, w211=w211)
rep["fit_info"] = {t["id"]: dict(frames=[t["frames"][0], t["frames"][-1]], n=len(t["frames"]), n_rel=t["n_rel"], S0=t["S0"], S_imp=round(t["stature_implied"], 3),
                                 rho=round(t["rho_med"], 3), lam=round(t["lam_med"], 3), n_wellcond=t["n_wellcond"], sigc=round(t["sigc_med"], 3), sit_frac=round(float(np.mean(t["sit"])), 2), n_repose=t["n_repose"], depth=round(t["depth_med"], 1), kinds=t["kinds"]) for t in tracks}
drop = {}; conflicts = []
DETSCORE = {}
if DETMODE and os.path.exists(f"{WD}/det_tracks.json"):
    for tt in jload(f"{WD}/det_tracks.json"): DETSCORE[tt["track"]] = float(np.median([d["score"] for d in tt["dets"]]))
for t in tracks:
    v = VLM.get(str(t["sam_ids"][0] // 10), {}) if DETMODE else {}
    w8 = per[t["id"]]["W208"]; moving = (w8.get("anchor_spread") or 0) > 0.8; dsc = DETSCORE.get(t["sam_ids"][0] // 10, 0)
    if v.get("real_person") is False and not (moving and dsc >= 0.9 and not w8["flag"]):
        drop[t["id"]] = "W215 VLM: not a real person (%s)" % v.get("kind")
    elif w8["flag"] and v.get("real_person") is not True:
        drop[t["id"]] = "W208 on scan surface (poster/photo/statue)"
    elif w8["flag"]: conflicts.append(dict(id=t["id"], W208=w8, vlm=v.get("kind")))
    elif per[t["id"]]["W209"]["flag"]: drop[t["id"]] = "W209 static + stature %.2f m" % per[t["id"]]["W209"]["stature"]
    elif t["n_rel"] < 3 and int(np.sum(t["key"])) < 5 and not (v.get("real_person") is True and int(np.sum(t["key"])) >= 3):
        drop[t["id"]] = "too little evidence (<5 masked frames, <3 reliable, not VLM-confirmed with >= 3)"
kept = [t for t in tracks if t["id"] not in drop]
excl = []
for t in tracks:
    if t["id"] in drop and drop[t["id"]].startswith(("W208", "W209", "W215")):
        for q in t["sam_ids"]:
            for f in t["frames"]:
                m = sc.mask(q, f)
                if m is not None: ys, xs = np.nonzero(m); excl.append((f, [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]))
        if DETMODE:
            for tt in jload(f"{WD}/det_tracks.json"):
                for d_ in tt["dets"]:
                    if d_["sid"] in t["sam_ids"]: excl.append((d_["f"], d_["box"]))

merges = []
if "det_person" in str(meta.get("sam_person")):
    while True:
        grp = {}
        for t in kept: grp.setdefault(t["sam_ids"][0] // 10, []).append(t)
        pair = next(((g[0], g[1]) for g in grp.values() if len(g) > 1), None)
        if pair is None: break
        A, B = pair; M = merge(A, B); M["sam_ids"] = [A["sam_ids"][0]] + [x for x in M["sam_ids"] if x != A["sam_ids"][0]]
        merges.append(dict(a=A["id"], b=B["id"], kind="same hp_track person"))
        kept = [t for t in kept if t["id"] not in (A["id"], B["id"])] + [M]

while True:
    pairs = D.W211(kept, sc)
    if not pairs: break
    pr = sorted(pairs, key=lambda p: (p["kind"] not in ("dup", "dup2d"), p["dist"]))[0]
    A = [t for t in kept if t["id"] == pr["a"]][0]; B = [t for t in kept if t["id"] == pr["b"]][0]
    M = merge(A, B, pr["kind"]); merges.append(pr); kept = [t for t in kept if t["id"] not in (pr["a"], pr["b"])] + [M]
kept = [smooth_track(t) for t in kept]
while True:
    pairs = D.W211(kept, sc)
    if not pairs: break
    pr = sorted(pairs, key=lambda p: (p["kind"] not in ("dup", "dup2d"), p["dist"]))[0]
    A = [t for t in kept if t["id"] == pr["a"]][0]; B = [t for t in kept if t["id"] == pr["b"]][0]
    M = smooth_track(merge(A, B, pr["kind"])); merges.append(pr); kept = [t for t in kept if t["id"] not in (pr["a"], pr["b"])] + [M]
kept.sort(key=lambda t: t["frames"][0])
objs, mt = [], {}
for i, t in enumerate(kept):
    o, m = to_blk(t, i); objs.append(o); mt[o["id"]] = m
rep.update(dropped=drop, merges=merges, w208_vlm_conflicts_kept=conflicts)
if "prev_layer" in rep:
    w = D.W214(sc, D.layer_from_blk(prev), det, excl); rep["prev_layer"]["counts"].update(W214=w["n_bad"], W214_n=w["n"], W214_frames=w["missing"][:60])
c, per, w211 = D.run_all(sc, D.layer_from_blk(objs, mt), kp_lookup, det, excl); rep["final"] = dict(counts=c, per=per, w211=w211)
nsit = sum(m["posture"] == "seated" for m in mt.values())
fr_txt = "; ".join(f"#{i} f{m['frames'][0]}-{m['frames'][1]} {m['posture']}" for i, m in enumerate(mt.values()))
note = (f"PromptHMR (ViTPose bug fixed) re-fit to 2D keypoints and slid along the GT camera rays onto the laser-scan support (feet on floor, hip on seat), "
        f"poster/static-oddsize tracks dropped, split tracks merged, temporally smoothed: {len(objs)} people ({nsit} seated) of {len(tracks)} raw tracks. {fr_txt}.")
jdump({"objects": objs, "note": note}, f"{WD}/humans_fix.json")
if "--publish" in sys.argv: jdump({"objects": objs, "note": note}, f"{OUT}/starts/{key}/humans_fix.json")
jdump(mt, f"{WD}/humans_fix_meta.json"); rep["runtime_s"] = round(time.time() - t0, 1); jdump(rep, f"{WD}/hp_report.json")
print(key, "raw", len(tracks), "dropped", len(drop), "merges", len(merges), "final", len(objs), "seated", nsit, f"{time.time() - t0:.0f}s")
for nm in ["prev_layer", "fit_prefilter", "final"]:
    if nm in rep: print(" ", nm, json.dumps(rep[nm]["counts"]))
print("  drop", json.dumps(drop)); print("  merges", json.dumps(merges)); print("  fit", json.dumps(rep["fit_info"])[:1500])

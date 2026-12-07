

import argparse, json, math, copy, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

PERSON = {"person", "pedestrian", "rider"}
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
VMAX = 3.0

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0

def proj(K, c2w, X):
    R = c2w[:3, :3]; t = c2w[:3, 3]; Xc = (np.atleast_2d(X) - t) @ R; z = Xc[:, 2]
    zz = np.where(z > 1e-9, z, np.nan)
    return np.stack([Xc[:, 0] / zz * K[0, 0] + K[0, 2], Xc[:, 1] / zz * K[1, 1] + K[1, 2]], 1), z

def box_corners(b):
    c = np.asarray(b["center"]); s = np.asarray(b["size"]) / 2; R = np.asarray(b["R"])
    pts = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
    return pts @ R.T + c

def bhatt(a, b):
    a = a.astype(float); b = b.astype(float)
    a = a / (a.sum() + 1e-9); b = b / (b.sum() + 1e-9)
    return math.sqrt(max(0.0, 1 - np.sum(np.sqrt(a * b))))

class UF:
    def __init__(self):
        self.p = {}

    def f(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x

def yaw_of(R):
    return math.atan2(R[1][0], R[0][0])

def Rz(y):
    c, s = math.cos(y), math.sin(y); return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]

def run(a):
    sc = json.load(open(a.scene)); N = len(sc["frames"]); W, H = sc["width"], sc["height"]
    mpu = float((sc.get("scale_ref") or {}).get("metres_per_unit") or 1.0)
    cams = [(np.asarray(f["K"], float), np.asarray(f["c2w"], float)) for f in sc["frames"]]
    t = np.array([float(f.get("t", i)) for i, f in enumerate(sc["frames"])]); dt = float(np.median(np.diff(t)))
    rep = dict(scene=a.scene, track2d=a.track2d, mpu=mpu, N=N)

    persons = [o for o in sc["objects"] if o.get("category") in PERSON]
    others = [o for o in sc["objects"] if o.get("category") not in PERSON]
    obs = []
    for ti, o in enumerate(persons):
        P = o.get("poses") or {}
        for b in o["boxes"]:
            f = int(b.get("frame", -1))
            if f < 0 or f >= N:
                continue
            J = np.asarray(P[str(f)], float) if str(f) in P else None
            X = J if J is not None else box_corners(b)
            uv, z = proj(*cams[f], X)
            ok = np.isfinite(uv).all(1) & (z > 0)
            bb = None
            if ok.sum() >= 3:
                u, v = uv[ok, 0], uv[ok, 1]; hh = v.max() - v.min()
                if J is not None:
                    bb = [u.min() - 0.15 * hh, v.min() - 0.12 * hh, u.max() + 0.15 * hh, v.max() + 0.05 * hh]
                else:
                    bb = [u.min(), v.min(), u.max(), v.max()]
            obs.append(dict(ti=ti, f=f, box=b, J=J, bb=bb, c=np.asarray(b["center"], float)))
    rep["n_tracklets_in"] = len(persons); rep["n_obs_in"] = len(obs)

    z = np.load(a.track2d)
    D_src, D_key, D_box, D_tid, D_app, D_conf = z["src"], z["key"], z["box"], z["tid"], z["app"], z["conf"]
    dense = list(z["dense"]); dpos = {s: i for i, s in enumerate(dense)}; fps_d = float(z["src_fps"]) / float(z["step"])
    tr = {}
    for i in range(len(D_tid)):
        if D_tid[i] < 0:
            continue
        tr.setdefault(int(D_tid[i]), []).append(i)
    T2 = {}
    for k, ix in tr.items():
        ix = sorted(ix, key=lambda i: D_src[i])
        T2[k] = dict(ix=ix, d0=dpos[int(D_src[ix[0]])], d1=dpos[int(D_src[ix[-1]])], app=np.mean([D_app[i].astype(float) for i in ix], 0),
                     keys={int(D_key[i]): i for i in ix if D_key[i] >= 0})
    rep["n_dense_tracks"] = len(T2)

    byf = {}
    for j, ob in enumerate(obs):
        byf.setdefault(ob["f"], []).append(j)
    kbox = {}
    for i in range(len(D_tid)):
        if D_key[i] >= 0 and D_tid[i] >= 0:
            kbox.setdefault(int(D_key[i]), []).append(i)
    n_att = 0
    for f, js in byf.items():
        ds = kbox.get(f, [])
        if not ds:
            continue
        js2 = [j for j in js if obs[j]["bb"] is not None]
        if not js2:
            continue
        C = np.zeros((len(js2), len(ds)))
        for r, j in enumerate(js2):
            q = obs[j]["bb"]; hq = max(q[3] - q[1], 1.0)
            for c, i in enumerate(ds):
                d = D_box[i]; hd = max(d[3] - d[1], 1.0)
                foot = math.hypot((q[0] + q[2]) / 2 - (d[0] + d[2]) / 2, q[3] - d[3]) / max(hq, hd)
                hr = max(hq, hd) / min(hq, hd)
                C[r, c] = iou(q, d) + (0.5 * max(0.0, 1 - foot / 0.5) if hr <= 1.6 else 0.0)
        rr, cc = linear_sum_assignment(-C)
        for r, c in zip(rr, cc):
            if C[r, c] >= 0.35:
                obs[js2[r]]["tid"] = int(D_tid[ds[c]]); obs[js2[r]]["di"] = int(ds[c]); n_att += 1
    rep["attached_obs"] = n_att

    nb = 0
    if a.track2d_b:
        zb = np.load(a.track2d_b); kbb = {}
        for i in range(len(zb["tid"])):
            if zb["key"][i] >= 0 and zb["tid"][i] >= 0:
                kbb.setdefault(int(zb["key"][i]), []).append(i)
        for f, js in byf.items():
            ds = kbb.get(f, []); js2 = [j for j in js if obs[j]["bb"] is not None]
            if not ds or not js2:
                continue
            C = np.array([[iou(obs[j]["bb"], zb["box"][i]) for i in ds] for j in js2])
            rr, cc = linear_sum_assignment(-C)
            for r, c in zip(rr, cc):
                if C[r, c] >= 0.4:
                    obs[js2[r]]["tidb"] = int(zb["tid"][ds[c]]); nb += 1
    rep["attached_obs_b"] = nb

    links2d = []
    if not a.no_stitch:
        ks = sorted(T2, key=lambda k: T2[k]["d1"]); cand = []
        maxgap = int(3.0 * fps_d)
        for ka in ks:
            A = T2[ka]; ba = D_box[A["ix"][-1]]; ha = ba[3] - ba[1]
            for kb, B in T2.items():
                g = B["d0"] - A["d1"]
                if kb == ka or not (0 < g <= maxgap):
                    continue
                bb = D_box[B["ix"][0]]; hb = bb[3] - bb[1]
                if not (1 / 1.5 <= hb / max(ha, 1) <= 1.5):
                    continue
                dc = math.hypot((bb[0] + bb[2]) / 2 - (ba[0] + ba[2]) / 2, (bb[1] + bb[3]) / 2 - (ba[1] + ba[3]) / 2)
                if dc > ha * (1.5 + 0.2 * g * 10 / fps_d):
                    continue
                ap = bhatt(A["app"], B["app"])
                if ap > 0.35:
                    continue
                cand.append((ap + 0.3 * dc / max(ha, 1) + 0.02 * g, ka, kb))
        cand.sort(); usedA, usedB = set(), set()
        for cst, ka, kb in cand:
            if ka in usedA or kb in usedB:
                continue
            usedA.add(ka); usedB.add(kb); links2d.append((ka, kb, cst))
    rep["links2d"] = len(links2d)

    uf = UF(); members = {}
    for j, ob in enumerate(obs):
        r = uf.f(("t", ob["ti"])); members.setdefault(r, []).append(j)
    for k in T2:
        uf.f(("d", k)); members.setdefault(("d", k), [])

    def conflict(r1, r2):
        fa = {}
        for j in members[r1]:
            fa.setdefault(obs[j]["f"], []).append(j)
        for j in members[r2]:
            f = obs[j]["f"]
            for i in fa.get(f, []):
                if np.linalg.norm((obs[i]["c"] - obs[j]["c"])[:2]) * mpu > 1.0:

                    if obs[i]["bb"] is not None and obs[j]["bb"] is not None and iou(obs[i]["bb"], obs[j]["bb"]) >= 0.5:
                        continue
                    return True
        return False

    def union(x, y):
        r1, r2 = uf.f(x), uf.f(y)
        if r1 == r2:
            return True
        if conflict(r1, r2):
            return False
        uf.p[r2] = r1; members[r1] += members.pop(r2); return True

    n_rej = 0; n_e = 0

    votes = {}
    for ob in obs:
        if "tid" in ob:
            votes[(ob["ti"], ob["tid"])] = votes.get((ob["ti"], ob["tid"]), 0) + 1
    for (ti, k), v in sorted(votes.items(), key=lambda x: -x[1]):
        n_e += 1
        if not union(("t", ti), ("d", k)):
            n_rej += 1
    vb = {}
    for ob in obs:
        if "tidb" in ob:
            vb[(ob["ti"], ob["tidb"])] = vb.get((ob["ti"], ob["tidb"]), 0) + 1
    nbj = 0
    for (ti, k), v in sorted(vb.items(), key=lambda x: -x[1]):
        if v < 2:
            continue
        uf.f(("b", k)); members.setdefault(("b", k), [])
        n_e += 1
        if not union(("t", ti), ("b", k)):
            n_rej += 1; nbj += 1
    rep["edges_b_rejected"] = nbj

    tb = {}
    for ob in obs:
        if ob["bb"] is not None:
            tb.setdefault(ob["ti"], {})[ob["f"]] = ob["bb"]
    st_dup = 0
    for ta in tb:
        for tb_ in tb:
            if tb_ <= ta:
                continue
            sh = set(tb[ta]) & set(tb[tb_])
            if len(sh) >= 2 and sum(1 for f in sh if iou(tb[ta][f], tb[tb_][f]) >= 0.5) >= 0.6 * len(sh):
                n_e += 1; st_dup += 1
                if not union(("t", ta), ("t", tb_)):
                    n_rej += 1
    rep["dup_tracklet_edges"] = st_dup
    for ka, kb, cst in links2d:
        n_e += 1
        if not union(("d", ka), ("d", kb)):
            n_rej += 1
    rep["edges"] = n_e; rep["edges_rejected_conflict"] = n_rej

    groups = {}
    for ti in range(len(persons)):
        groups.setdefault(uf.f(("t", ti)), {"t": [], "d": []})["t"].append(ti)
    for k in T2:
        r = uf.f(("d", k))
        if r in groups:
            groups[r]["d"].append(k)
    new = []; st = dict(dup_obs=0, fill2d=0, fill2d_rejected=0, interp=0, dormant_gaps=0, ids=0, id_frames=0)
    units = []; st["split_jump"] = 0
    for r, G in sorted(groups.items(), key=lambda x: min(x[1]["t"])):
        per = {}
        for j in members[r]:
            per.setdefault(obs[j]["f"], []).append(j)
        keep = {}
        for f, l in per.items():
            l.sort(key=lambda j: ("di" not in obs[j], obs[j]["J"] is None, -len(persons[obs[j]["ti"]]["boxes"])))
            keep[f] = l[0]; st["dup_obs"] += len(l) - 1
        dk = {}
        for k in G["d"]:
            for f, i in T2[k]["keys"].items():
                dk.setdefault(f, i)

        frs0 = sorted(keep); cuts = []
        for q0, q1 in zip(frs0[:-1], frs0[1:]):
            j0, j1 = keep[q0], keep[q1]
            if (obs[j0]["ti"] != obs[j1]["ti"] or q1 - q0 > 1) and np.linalg.norm((obs[j1]["c"] - obs[j0]["c"])[:2]) * mpu > VMAX * (t[q1] - t[q0]):
                cuts.append(q1)
        st["split_jump"] += len(cuts)
        bnd = [-1] + cuts + [N + 1]
        for s0, s1 in zip(bnd[:-1], bnd[1:]):
            ks = {f: j for f, j in keep.items() if s0 <= f < s1}
            if ks:
                lo = s0 if s0 >= 0 else -1; hi = s1
                units.append(({f: i for f, i in dk.items() if (lo <= f < hi)}, ks))
    used = set(ob["di"] for ob in obs if "di" in ob)

    def place(f, bx, zg, Hm):

        K, c2w = cams[f]; R = c2w[:3, :3]; tc = c2w[:3, 3]
        ray = R @ np.array([((bx[0] + bx[2]) / 2 - K[0, 2]) / K[0, 0], (bx[3] - K[1, 2]) / K[1, 1], 1.0])
        if ray[2] >= -1e-6:
            return None
        s_ = (zg - tc[2]) / ray[2]
        if s_ <= 0:
            return None
        trunc = bx[1] < 3 or bx[3] > H - 3
        dep_h = K[1, 1] * (Hm / mpu) / max(bx[3] - bx[1], 1)
        if not trunc and abs(s_ - dep_h) / dep_h > 0.35:
            return None
        return tc + s_ * ray

    def seek(f, X, zg, Hm):

        K, c2w = cams[f]; Xs = np.array([[X[0], X[1], zg], [X[0], X[1], zg + Hm / mpu]])
        uv, zz = proj(K, c2w, Xs)
        if not (np.isfinite(uv).all() and (zz > 0).all()):
            return None
        he = abs(uv[0, 1] - uv[1, 1])
        if he < 8 or not (-0.1 * W < uv[0, 0] < 1.1 * W):
            return None
        best = None
        for i in kbox_all.get(f, []):
            if i in used:
                continue
            d = D_box[i]; hd = d[3] - d[1]
            if not (1 / 1.5 <= hd / he <= 1.5):
                continue
            fd = math.hypot((d[0] + d[2]) / 2 - uv[0, 0], d[3] - uv[0, 1]) / he
            if fd < 0.35 and (best is None or fd < best[0]):
                best = (fd, i)
        return best[1] if best else None

    PH = {"ph": None, "dc": {}}
    if a.occl_gate:
        sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/data/_scout/static_dynamic_v30/code"))
        import sd_common
        tg = sd_common.tag_of(sc)
        PH["ph"] = sd_common.Photo(tg) if sd_common.t_root(tg) else None

    def occluded(f, X, zg, Hm_):

        if PH["ph"] is None or not Hm_:
            return True
        if f not in PH["dc"]:
            PH["dc"][f] = PH["ph"].depth(f)
        d = PH["dc"][f]
        if d is None:
            return True
        K, c2w = cams[f]; hp = np.array([X[0], X[1], zg + 0.92 * Hm_ / mpu])
        uv, z = proj(K, c2w, hp[None])
        if not (np.isfinite(uv).all() and z[0] > 0):
            return True
        hh, ww = d.shape; u = int(np.clip(uv[0, 0] * ww / W, 0, ww - 1)); v = int(np.clip(uv[0, 1] * hh / H, 0, hh - 1))
        if not (0 <= uv[0, 0] < W and 0 <= uv[0, 1] < H):
            return True
        win = d[max(0, v - 2):v + 3, max(0, u - 2):u + 3]; win = win[win > 0]
        return (not win.size) or float(np.median(win)) < 1.25 * float(z[0])

    kbox_all = {}
    for i in range(len(D_key)):
        if D_key[i] >= 0:
            kbox_all.setdefault(int(D_key[i]), []).append(i)

    def uinfo(u):
        ks = u[1]; fr = sorted(ks); c = {f: obs[ks[f]]["c"] for f in fr}
        hs = [float(persons[obs[ks[f]]["ti"]].get("person_h_m") or 0) for f in fr]; hs = [h for h in hs if h > 0]
        v1 = (c[fr[-1]] - c[fr[-2]]) / (fr[-1] - fr[-2]) if len(fr) > 1 else np.zeros(3)
        v0 = (c[fr[1]] - c[fr[0]]) / (fr[1] - fr[0]) if len(fr) > 1 else np.zeros(3)
        return dict(f0=fr[0], f1=fr[-1], c0=c[fr[0]], c1=c[fr[-1]], v0=v0, v1=v1, h=float(np.median(hs)) if hs else None, fr=set(fr))
    st["link3d"] = 0
    if not a.no_stitch:
        while True:
            info = [uinfo(u) for u in units]; cand = []
            for ia, A in enumerate(info):
                for ib, B in enumerate(info):
                    g = B["f0"] - A["f1"]
                    if ia == ib or not (0 < g <= 8) or (A["fr"] & B["fr"]):
                        continue
                    if A["h"] and B["h"] and max(A["h"], B["h"]) / min(A["h"], B["h"]) > 1.2:
                        continue
                    v = A["v1"].copy(); sp = np.linalg.norm(v[:2]) * mpu / dt
                    if sp > 2.0:
                        v = v * 2.0 / sp
                    d1 = np.linalg.norm((A["c1"] + v * g - B["c0"])[:2]) * mpu; d2 = np.linalg.norm((A["c1"] - B["c0"])[:2]) * mpu
                    d = min(d1, d2)
                    if d <= max(0.8, 0.5 * VMAX * dt * g):
                        cand.append((d + 0.1 * g, ia, ib))
            if not cand:
                break
            cand.sort(); ua, ub, merged = set(), set(), []
            for d, ia, ib in cand:
                if ia in ua or ib in ub or ia in ub or ib in ua:
                    continue
                ua.add(ia); ub.add(ib); merged.append((ia, ib))
            drop = set()
            for ia, ib in merged:
                dka, ka = units[ia]; dkb, kb = units[ib]
                dd = dict(dkb); dd.update(dka); kk = dict(kb); kk.update(ka); units[ia] = (dd, kk); drop.add(ib); st["link3d"] += 1
            units = [u for i, u in enumerate(units) if i not in drop]
    units.sort(key=lambda u: -len(u[1]))
    st.update(ext=0, gapfill=0)
    for gi, (dk, keep) in enumerate(units):
        tis = sorted(set(obs[j]["ti"] for j in keep.values()))
        base = persons[max(tis, key=lambda ti: len(persons[ti]["boxes"]))]

        hs, ws = [], []
        for ti in tis:
            h = persons[ti].get("person_h_m")
            if h:
                hs.append(float(h)); ws.append(sum(1 for j in keep.values() if obs[j]["ti"] == ti))
        Hm = float(np.average(hs, weights=ws)) if hs and sum(ws) > 0 else None
        if hs and sum(ws) > 0:
            o_ = np.argsort(hs); cw = np.cumsum(np.array(ws)[o_]); Hm = float(np.array(hs)[o_][np.searchsorted(cw, cw[-1] / 2)])
        frs = sorted(keep)
        Js = {f: obs[keep[f]]["J"] for f in frs if obs[keep[f]]["J"] is not None}

        Lc = None
        if Js:
            nj = max(set(J.shape[0] for J in Js.values()), key=lambda n: sum(1 for J in Js.values() if J.shape[0] == n))
            L = np.array([[np.linalg.norm(J[c] - J[PARENTS[c]]) for c in range(1, nj)] for J in Js.values() if J.shape[0] == nj])
            Lc = np.median(L, 0)

            chain = [7, 4, 1, 0, 3, 6, 9, 12, 15]
            span = sum(Lc[c - 1] for c in chain[:3]) + sum(Lc[c - 1] for c in chain[4:])
            if Hm and span > 0:
                Lc = Lc * (Hm / mpu * 0.86) / span
        sz = np.median([obs[keep[f]]["box"]["size"] for f in frs], 0)

        Cn = {f: obs[keep[f]]["c"].copy() for f in frs}
        sole = {f: (Js[f][:, 2].min() if f in Js else Cn[f][2] - sz[2] / 2) for f in frs}
        yaw = {f: yaw_of(obs[keep[f]]["box"]["R"]) for f in frs}
        src = {f: "obs" for f in frs}

        if not a.no_fill and Hm:
            dkeys = dk
            for f, i in sorted(dkeys.items()):
                if f in Cn:
                    continue
                near = min(frs, key=lambda q: abs(q - f))
                if i in used:
                    continue
                zg = sole[near]; Xf = place(f, D_box[i], zg, Hm); ok = Xf is not None
                if ok:
                    prv = [q for q in frs if q < f]; nxt = [q for q in frs if q > f]
                    for q in ([prv[-1]] if prv else []) + ([nxt[0]] if nxt else []):
                        if np.linalg.norm(Xf[:2] - Cn[q][:2]) * mpu > VMAX * abs(t[f] - t[q]):
                            ok = False
                    if ok and prv and nxt:
                        q0, q1 = prv[-1], nxt[0]; w = (f - q0) / (q1 - q0); Xi = (1 - w) * Cn[q0] + w * Cn[q1]
                        if np.linalg.norm(Xf[:2] - Xi[:2]) * mpu > 0.6:
                            ok = False
                    elif ok:
                        side = prv if prv else nxt; q = side[-1] if prv else side[0]
                        q2 = (side[-2] if prv else side[1]) if len(side) > 1 else q
                        v = (Cn[q] - Cn[q2]) / (q - q2) if q2 != q else np.zeros(3)
                        Xp = Cn[q] + v * (f - q)
                        if np.linalg.norm(Xf[:2] - Xp[:2]) * mpu > 0.6 + 0.2 * abs(f - q):
                            ok = False
                if not ok:
                    st["fill2d_rejected"] += 1; continue
                c = Cn[near].copy(); c[:2] = Xf[:2]; c[2] = zg + (Cn[near][2] - sole[near])
                Cn[f] = c; sole[f] = zg; yaw[f] = yaw[near]; src[f] = "fill2d"; st["fill2d"] += 1; used.add(int(i))
                if near in Js:
                    Js[f] = Js[near] + (c - Cn[near])
            frs = sorted(Cn)

        if not a.no_fill and Hm:
            for direction in (1, -1):
                for _ in range(6):
                    frs = sorted(Cn); e = frs[-1] if direction > 0 else frs[0]; g = e + direction
                    if g < 0 or g >= N:
                        break
                    e2 = frs[-2] if direction > 0 and len(frs) > 1 else (frs[1] if len(frs) > 1 else e)
                    v = (Cn[e] - Cn[e2]) / max(abs(e - e2), 1) if e2 != e else np.zeros(3)
                    sp = np.linalg.norm(v[:2]) * mpu / dt
                    if sp > 2.0:
                        v = v * 2.0 / sp
                    Xp = Cn[e] + v * (1 if direction > 0 else 1) * abs(g - e)
                    i = seek(g, Xp, sole[e], Hm)
                    if i is None:
                        break
                    Xf = place(g, D_box[i], sole[e], Hm)
                    if Xf is None or np.linalg.norm(Xf[:2] - Cn[e][:2]) * mpu > VMAX * dt + 0.5:
                        break
                    c = Cn[e].copy(); c[:2] = Xf[:2]; Cn[g] = c; sole[g] = sole[e]; yaw[g] = yaw[e]; src[g] = "ext"
                    if e in Js:
                        Js[g] = Js[e] + (c - Cn[e])
                    used.add(int(i)); st["ext"] += 1
            frs = sorted(Cn)
            for q0, q1 in zip(frs[:-1], frs[1:]):
                if not (1 < q1 - q0 <= 9):
                    continue
                if np.linalg.norm((Cn[q1] - Cn[q0])[:2]) * mpu > VMAX * (t[q1] - t[q0]) + 0.5:
                    continue
                picks = []
                for f in range(q0 + 1, q1):
                    w = (f - q0) / (q1 - q0); Xi = (1 - w) * Cn[q0] + w * Cn[q1]; zg = (1 - w) * sole[q0] + w * sole[q1]
                    i = seek(f, Xi, zg, Hm)
                    if i is None:
                        break
                    Xf = place(f, D_box[i], zg, Hm)
                    picks.append((f, i, Xf if Xf is not None else Xi, zg, w))
                if len(picks) != q1 - q0 - 1:
                    continue
                for f, i, Xf, zg, w in picks:
                    c = (1 - w) * Cn[q0] + w * Cn[q1]; c[:2] = Xf[:2]; Cn[f] = c; sole[f] = zg
                    dy = (yaw[q1] - yaw[q0] + math.pi) % (2 * math.pi) - math.pi; yaw[f] = yaw[q0] + w * dy; src[f] = "gapfill"
                    qn = q0 if w <= 0.5 else q1
                    if qn in Js:
                        Js[f] = Js[qn] + (c - Cn[qn])
                    used.add(int(i)); st["gapfill"] += 1
            frs = sorted(Cn)

        allf = []
        for q0, q1 in zip(frs[:-1], frs[1:]):
            allf.append(q0)
            g = q1 - q0
            seen2d = all((f in dk) for f in range(q0 + 1, q1))
            fast = np.linalg.norm((Cn[q1] - Cn[q0])[:2]) * mpu > VMAX * (t[q1] - t[q0])
            if (1 < g <= a.interp_max or (g > a.interp_max and seen2d)) and not fast:
                for f in range(q0 + 1, q1):
                    w = (f - q0) / g
                    if a.occl_gate and g > 3 and not occluded(f, (1 - w) * Cn[q0] + w * Cn[q1], (1 - w) * sole[q0] + w * sole[q1], Hm):
                        st["interp_skipped_visible"] = st.get("interp_skipped_visible", 0) + 1; continue
                    Cn[f] = (1 - w) * Cn[q0] + w * Cn[q1]; sole[f] = (1 - w) * sole[q0] + w * sole[q1]
                    dy = (yaw[q1] - yaw[q0] + math.pi) % (2 * math.pi) - math.pi; yaw[f] = yaw[q0] + w * dy; src[f] = "interp"
                    qn = q0 if w <= 0.5 else q1
                    if qn in Js:
                        Js[f] = Js[qn] + (Cn[f] - Cn[qn])
                    allf.append(f); st["interp"] += 1
            elif g > 1:
                st["dormant_gaps"] += 1
        allf.append(frs[-1]); allf = sorted(set(allf))

        changed = True
        while changed and len(allf) > 1:
            changed = False
            for q0, q1 in zip(allf[:-1], allf[1:]):
                if np.linalg.norm((Cn[q1] - Cn[q0])[:2]) * mpu > VMAX * max(t[q1] - t[q0], 1e-3):
                    bad = q1 if src[q1] != "obs" else (q0 if src[q0] != "obs" else None)
                    if bad is not None:
                        allf.remove(bad); st["jump_dropped"] = st.get("jump_dropped", 0) + 1; changed = True; break

        runs, cur = [], [allf[0]]
        for f in allf[1:]:
            if f == cur[-1] + 1:
                cur.append(f)
            else:
                runs.append(cur); cur = [f]
        runs.append(cur)
        for rn in runs:
            if len(rn) < 3:
                continue
            X = np.array([Cn[f][:2] for f in rn])
            for k in range(1, len(rn) - 1):
                med = np.median(X[k - 1:k + 2], 0)
                if np.linalg.norm(X[k] - med) * mpu > 0.6:
                    X[k] = (X[k - 1] + X[k + 1]) / 2
            Y = X.copy()
            for k in range(len(rn)):
                ws_ = np.array([math.exp(-0.5 * ((m - k) / 0.7) ** 2) for m in range(max(0, k - 2), min(len(rn), k + 3))])
                Y[k] = (ws_[:, None] * X[max(0, k - 2):min(len(rn), k + 3)]).sum(0) / ws_.sum()
            for k, f in enumerate(rn):
                d = np.r_[Y[k] - Cn[f][:2], 0.0]; Cn[f] = Cn[f] + d
                if f in Js:
                    Js[f] = Js[f] + d

            for k in range(1, len(rn) - 1):
                f0, f, f1 = rn[k - 1], rn[k], rn[k + 1]
                vin = np.linalg.norm((Cn[f] - Cn[f0])[:2]) * mpu / max(t[f] - t[f0], 1e-3)
                vout = np.linalg.norm((Cn[f1] - Cn[f])[:2]) * mpu / max(t[f1] - t[f], 1e-3)
                if vin > VMAX and vout > VMAX:
                    d = np.r_[((Cn[f0] + Cn[f1]) / 2 - Cn[f])[:2], 0.0]; Cn[f] = Cn[f] + d
                    if f in Js:
                        Js[f] = Js[f] + d
                    st["spike_fixed"] = st.get("spike_fixed", 0) + 1

            for k, f in enumerate(rn):
                if 0 < k < len(rn) - 1:
                    dv = (Cn[rn[k + 1]] - Cn[rn[k - 1]])[:2]; sp = np.linalg.norm(dv) * mpu / max(t[rn[k + 1]] - t[rn[k - 1]], 1e-3)
                    if sp > 0.5:
                        hd = math.atan2(dv[1], dv[0]); df = (yaw[f] - hd + math.pi) % (2 * math.pi) - math.pi
                        if abs(df) > math.radians(60):
                            yaw[f] = hd
                if k > 0:
                    df = (yaw[f] - yaw[rn[k - 1]] + math.pi) % (2 * math.pi) - math.pi
                    if abs(df) > math.radians(90):
                        yaw[f] = yaw[rn[k - 1]]
            ys = np.array([yaw[f] for f in rn])
            for k, f in enumerate(rn):
                sl = ys[max(0, k - 1):k + 2]; yaw[f] = math.atan2(np.sin(sl).mean(), np.cos(sl).mean())

        poses = {}
        for f in allf:
            if f not in Js:
                continue
            J = Js[f]; Jn = J.copy()
            for c in (range(1, J.shape[0]) if (Lc is not None and J.shape[0] == len(Lc) + 1) else []):
                p = PARENTS[c]; d = J[c] - J[p]; n = np.linalg.norm(d)
                Jn[c] = Jn[p] + (d / n * Lc[c - 1] if (Lc is not None and n > 1e-9) else d)
            Jn[:, 2] += sole[f] - Jn[:, 2].min()
            poses[str(f)] = np.round(Jn, 6).tolist()
        boxes = []
        for f in allf:
            c = Cn[f].copy(); c[2] = sole[f] + sz[2] / 2
            boxes.append(dict(frame=int(f), center=c.tolist(), size=[float(x) for x in sz], R=Rz(yaw[f]), **({"ht": src[f]} if src[f] != "obs" else {})))
        o = {k: copy.deepcopy(v) for k, v in base.items() if k not in ("boxes", "poses", "id")}
        o["id"] = f"ht_{gi}"; o["boxes"] = boxes
        if poses:
            o["poses"] = poses

            o["pose_units_to_m"] = float(base.get("pose_units_to_m") or mpu)
        elif "poses" in o:
            del o["poses"]
        if Hm:
            o["person_h_m"] = round(Hm, 3); o["h_src"] = "ht fixed per identity (weighted median of source tracklets)"
        o["kind"] = "human"; o["layer"] = "dynamic"
        o["ht"] = dict(src_ids=[persons[ti]["id"] for ti in tis], n_obs=sum(1 for f in allf if src[f] == "obs"),
                       n_fill2d=sum(1 for f in allf if src[f] == "fill2d"), n_interp=sum(1 for f in allf if src[f] == "interp"), n_ext=sum(1 for f in allf if src[f] == "ext"),
                       n_gapfill=sum(1 for f in allf if src[f] == "gapfill"),
                       fixed_skeleton=Lc is not None)
        new.append(o); st["ids"] += 1; st["id_frames"] += len(allf)
    rep.update(st)
    sc["objects"] = others + new
    sc.setdefault("provenance", {})["humans_temporal_v30"] = dict(module="HT ht_link.py", in_scene=a.scene, track2d=a.track2d, counts=st)
    json.dump(sc, open(a.out, "w"))
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in rep if k not in ("scene", "track2d")}))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("track2d"); ap.add_argument("out")
    ap.add_argument("--report"); ap.add_argument("--no-fill", action="store_true")
    ap.add_argument("--track2d-b", help="second id source in track2d format (ht_h3r2track.py: Human3R continuous-state ids)")
    ap.add_argument("--occl-gate", action="store_true", help="long gaps (> 2 missing keyframes) not drawn on frames where the photo sees through the interpolated person")
    ap.add_argument("--interp-max", type=int, default=3, help="interpolate gaps up to this many keyframes (3 = <= 2 missing frames)"); ap.add_argument("--no-stitch", action="store_true")
    run(ap.parse_args())

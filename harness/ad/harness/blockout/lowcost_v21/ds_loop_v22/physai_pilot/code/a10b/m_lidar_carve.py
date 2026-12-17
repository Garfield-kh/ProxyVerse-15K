

import json, os, sys, copy, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
TH_PEAK, TH_PF, MARGIN, CELL, MAXR, MINA, FSTEP, PSTEP = 0.05, 0.3, 1.5, 1.0, 3, 4.0, 2, 2
import re
NONSOLID = re.compile(r"road|terrain|sidewalk|marking|curb|ground|tree|shrub|hedge|bush|plant|veg|pole|lamp|light|sign|person|ped|car|vehicle|truck|bus|bike|cycl|motor|grass|water|sky|fence|guardrail|rail|barrier", re.I)

def rays(key):
    M = f"{PP}/_staging/{key}/materials"; C = json.load(open(f"{M}/cameras.json")); fr = {f["frame"]: f for f in C["frames"]}; O, Dv, Fi = [], [], []
    fs = sorted(int(x[:-4]) for x in os.listdir(f"{M}/sensor_depth") if x.endswith(".png"))[::FSTEP]
    for i, f in enumerate(fs):
        d = cv2.imread(f"{M}/sensor_depth/{f:05d}.png", -1).astype(np.float32) * 0.001; h, w = d.shape; K = np.array(fr[f]["K"]); c2w = np.array(fr[f]["c2w"])
        sx, sy = w / C["width"], h / C["height"]; v, u = np.nonzero(d > 0.5); ii = np.arange(0, len(u), PSTEP); u, v = u[ii], v[ii]; z = d[v, u]
        x = (u + .5 - K[0, 2] * sx) / (K[0, 0] * sx) * z; y = (v + .5 - K[1, 2] * sy) / (K[1, 1] * sy) * z
        Dv.append(np.c_[x, y, z] @ c2w[:3, :3].T); O.append(np.repeat(c2w[:3, 3][None], len(z), 0)); Fi.append(np.full(len(z), i))
    cams = np.array([np.array(f["c2w"])[:3, 3] for f in C["frames"]])
    return np.concatenate(O), np.concatenate(Dv), np.concatenate(Fi), len(fs), cams

def biggest_rect(mask):

    h = np.zeros(mask.shape[1], int); best = (0, 0, 0, 0, 0)
    for r in range(mask.shape[0]):
        h = (h + 1) * mask[r]; st = []
        for c in range(len(h) + 1):
            cur = h[c] if c < len(h) else 0; start = c
            while st and st[-1][1] > cur:
                c0, hh = st.pop(); a = hh * (c - c0)
                if a > best[0]: best = (a, r - hh + 1, r + 1, c0, c)
                start = c0
            if not st or st[-1][1] < cur: st.append((start, cur))
    return best

def carve_box(c, e, R, O, Dv, gz):
    ax_up = int(np.argmax(np.abs(R[2]))); hor = [i for i in range(3) if i != ax_up]; iu, iw = (hor[0], hor[1]) if e[hor[0]] >= e[hor[1]] else (hor[1], hor[0])
    o2 = (O - c) @ R; d2 = Dv @ R; L = np.linalg.norm(Dv, axis=1)
    nu = max(1, int(np.ceil(2 * e[iu] / CELL))); nv = max(1, int(np.ceil(2 * e[ax_up] / CELL))); P = np.zeros((nv, nu)); H = np.zeros((nv, nu))
    sgn = np.sign(R[2, ax_up]) or 1.0
    with np.errstate(divide="ignore", invalid="ignore"): tm = -o2[:, iw] / d2[:, iw]
    q = o2 + tm[:, None] * d2; ok = (tm > 0) & (tm < 1) & (np.abs(q[:, iu]) <= e[iu]) & (np.abs(q[:, ax_up]) <= e[ax_up]) & ((1 - tm) * L > MARGIN + e[iw])
    cu = np.clip(((q[ok, iu] + e[iu]) / (2 * e[iu]) * nu).astype(int), 0, nu - 1); cv_ = np.clip(((sgn * q[ok, ax_up] + e[ax_up]) / (2 * e[ax_up]) * nv).astype(int), 0, nv - 1); np.add.at(P, (cv_, cu), 1)
    end = o2 + d2; ok = (np.abs(end[:, iw]) <= e[iw] + 1.0) & (np.abs(end[:, iu]) <= e[iu]) & (np.abs(end[:, ax_up]) <= e[ax_up])
    cu = np.clip(((end[ok, iu] + e[iu]) / (2 * e[iu]) * nu).astype(int), 0, nu - 1); cv_ = np.clip(((sgn * end[ok, ax_up] + e[ax_up]) / (2 * e[ax_up]) * nv).astype(int), 0, nv - 1); np.add.at(H, (cv_, cu), 1)
    FREE = (P >= 3) & (P > 2 * H); SOLID = (H >= 2) & ~FREE; UNK = ~FREE & ~SOLID; col = SOLID.any(0); mask = SOLID | (UNK & col[None, :])

    k = np.ones((1, 2), np.uint8); mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    rects = []; M = mask.copy(); tot = mask.sum(); cu_, cv_s = 2 * e[iu] / nu, 2 * e[ax_up] / nv; zb = c[2] - abs(R[2, ax_up]) * e[ax_up]
    for _ in range(MAXR):
        a, r0, r1, c0, c1 = biggest_rect(M)
        if a * cu_ * cv_s < MINA: break
        if r0 * cv_s <= 2.0: r0 = 0
        rects.append((r0, r1, c0, c1)); M[r0:r1, c0:c1] = False
    keep = []
    for r0, r1, c0, c1 in rects:
        grounded = r0 == 0
        nb = any(q[0] == 0 and not (q[3] < c0 or q[2] > c1) for q in rects if q != (r0, r1, c0, c1))
        solid_f = SOLID[r0:r1, c0:c1].mean()
        if grounded or (nb and solid_f >= 0.1) or (zb + r0 * cv_s - gz >= 3.5 and solid_f >= 0.3): keep.append((r0, r1, c0, c1))
    out = []
    for r0, r1, c0, c1 in keep:
        s = np.array(e) * 2; cl = np.zeros(3); s[iu] = (c1 - c0) * cu_; s[ax_up] = (r1 - r0) * cv_s; cl[iu] = -e[iu] + (c0 + c1) / 2 * cu_; cl[ax_up] = sgn * (-e[ax_up] + (r0 + r1) / 2 * cv_s)
        out.append((c + R @ cl, s))
    return out, dict(P=int(P.sum()), H=int(H.sum()), free=int(FREE.sum()), solid=int(SOLID.sum()), cells=int(nu * nv), rects=len(out))

def gantry_merge(newparts, gz, cams):

    def bot(p):
        R = np.array(p["R"]); return p["center"][2] - 0.5 * float(np.abs(R[2]) @ np.array(p["size"]))
    over = [p for p in newparts if bot(p) - gz >= 3.5 and p.get("provenance_lc")]; grnd = [p for p in newparts if p not in over]
    if not over: return newparts, 0
    m = max(over, key=lambda p: np.prod(np.sort(p["size"])[-2:])); R = np.array(m["R"]); c0 = np.array(m["center"], float); ax_up = int(np.argmax(np.abs(R[2]))); hor = [i for i in range(3) if i != ax_up]; iu, iw = (hor[0], hor[1]) if m["size"][hor[0]] >= m["size"][hor[1]] else (hor[1], hor[0])
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for p in over:
        Rp = np.array(p["R"]); cor = np.array([[a, b, g] for a in (-.5, .5) for b in (-.5, .5) for g in (-.5, .5)]) * np.array(p["size"]) @ Rp.T + np.array(p["center"]); q = (cor - c0) @ R; lo = np.minimum(lo, q.min(0)); hi = np.maximum(hi, q.max(0))
    lo[iw], hi[iw] = -0.5 * m["size"][iw], 0.5 * m["size"][iw]
    cl = (lo + hi) / 2; sz = hi - lo
    if sz[iu] < 8.0 or sz[ax_up] > 3.5 or sz[iu] < 3 * sz[ax_up]: return newparts, 0
    beam = dict(m, center=[float(x) for x in c0 + R @ cl], size=[float(x) for x in sz], role="beam", provenance_lc="lidar_carve_gantry"); out = grnd + [beam]; nposts = 0
    for u in (lo[iu], hi[iu]):
        q = np.zeros(3); q[iu] = u; q[iw] = cl[iw]; end = c0 + R @ q
        near = any(np.hypot(*(np.array(p["center"][:2]) - end[:2])) <= 1.5 + 0.5 * max(p["size"]) for p in grnd)
        if near or float(np.sqrt(((cams[:, :2] - end[:2]) ** 2).sum(1)).min()) < 3.0: continue
        bz = end[2] + (lo[ax_up] * np.sign(R[2, ax_up]) if R[2, ax_up] > 0 else hi[ax_up] * np.sign(R[2, ax_up])); h = max(bz - gz, 0.5)
        post = dict(m, center=[float(end[0]), float(end[1]), float(gz + h / 2)], size=[0.4, 0.4, float(h)], R=[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], role="post", provenance_lc="lidar_carve_gantry"); out.append(post); nposts += 1
    return out, nposts + 1

def main(key, inp, out, rep):
    S = json.load(open(inp)); O, Dv, Fi, nf, cams = rays(key); cnt = np.bincount(Fi, minlength=nf).astype(float); Ln = np.linalg.norm(Dv, axis=1); new = []; R_ = []; beams = []
    def boxes(o):
        parts = [p for p in (o.get("parts") or []) if p.get("shape", "box") == "box"]; other = [p for p in (o.get("parts") or []) if p.get("shape", "box") != "box"]
        return (parts or ([b for b in (o.get("boxes") or [])[:1] if b.get("frame", -1) == -1] if not o.get("parts") else [])), other
    def stats(B):
        pm = np.zeros(len(O), bool); hm = np.zeros(len(O), bool); per = []; z1 = -1e9; xy = []
        for b in B:
            c, e, R = np.array(b["center"], float), np.maximum(np.array(b["size"], float) / 2, 0.01), np.array(b["R"], float); o2 = (O - c) @ R; d2 = Dv @ R
            with np.errstate(divide="ignore", invalid="ignore"): t1 = (-e - o2) / d2; t2 = (e - o2) / d2
            tn = np.nanmax(np.minimum(t1, t2), axis=1); tf = np.nanmin(np.maximum(t1, t2), axis=1); p = (tf > tn) & (tf > 0) & (tn < 1) & ((1 - tf) * Ln > MARGIN) & ((tf - np.maximum(tn, 0)) * Ln > 0.02)
            hit = np.all(np.abs(o2 + d2) <= e + 1.0, axis=1); pm |= p; hm |= hit; per.append(int(p.sum())); cor = np.array([[a, b_, g] for a in (-1, 1) for b_ in (-1, 1) for g in (-1, 1)]) * e @ R.T + c; z1 = max(z1, cor[:, 2].max()); xy.append(cor[:, :2])
        pm &= ~hm; np_, nh = int(pm.sum()), int(hm.sum()); xy = np.concatenate(xy); k = int(np.argmin(((cams[:, :2] - xy.mean(0)) ** 2).sum(1))); gz = cams[k, 2] - 1.6
        peak = float((np.bincount(Fi[pm], minlength=nf) / np.maximum(cnt, 1)).max()) if np_ else 0.; return peak, np_ / max(np_ + nh, 1), z1, gz, per
    def apply(o, B, other, peak, pf, gz, per, gm=True):
        newparts = []; info = []
        for b, pn in zip(B, per):
            c, e, R = np.array(b["center"], float), np.maximum(np.array(b["size"], float) / 2, 0.01), np.array(b["R"], float)
            if pn < 5: newparts.append(dict(b, shape="box")); info.append(dict(keep=1)); continue
            rs, inf = carve_box(c, e, R, O, Dv, gz); info.append(inf)
            for cc, ss in rs:
                d = {k_: v for k_, v in b.items() if k_ not in ("frame",)}; d.update(shape="box", center=[float(x) for x in cc], size=[float(x) for x in ss], R=[[float(x) for x in r] for r in R], role=b.get("role", "body"), provenance_lc="lidar_carve"); newparts.append(d)
        ng = 0
        if gm: newparts, ng = gantry_merge(newparts, gz, cams)
        if ng: beams.extend(p for p in newparts if p.get("role") == "beam")
        o2 = copy.deepcopy(o); act = "gantry" if ng else "carve"
        if not newparts and not other: act = "remove"; o2 = None
        else:
            if o.get("parts") or newparts: o2["parts"] = other + newparts
            if newparts:
                cor = np.concatenate([np.array([[a, b_, g] for a in (-.5, .5) for b_ in (-.5, .5) for g in (-.5, .5)]) * np.array(p["size"]) @ np.array(p["R"]).T + np.array(p["center"]) for p in newparts])
                o2["boxes"] = [dict(frame=-1, center=[float(x) for x in (cor.min(0) + cor.max(0)) / 2], size=[float(x) for x in cor.max(0) - cor.min(0)], R=[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])]
            o2.setdefault("provenance_a10b", "LIDAR_CARVE")
        R_.append(dict(id=o.get("id"), cat=str(o.get("category")), act=act, peak=round(peak, 3), pf=round(pf, 3), parts=len(B), parts1=len(newparts), info=info)); return o2
    for o in S["objects"]:
        cat = str(o.get("category", ""))
        if o.get("kind") == "dynamic" or NONSOLID.search(cat): new.append(o); continue
        B, other = boxes(o)
        if not B: new.append(o); continue
        peak, pf, z1, gz, per = stats(B)
        if not (peak >= TH_PEAK and pf >= TH_PF and z1 - gz >= 4): new.append(o); continue
        o2 = apply(o, B, other, peak, pf, gz, per)
        if o2 is not None: new.append(o2)

    done = {r["id"] for r in R_}; out2 = []
    for o in new:
        cat = str(o.get("category", ""))
        if not beams or o.get("id") in done or o.get("kind") == "dynamic" or NONSOLID.search(cat): out2.append(o); continue
        B, other = boxes(o)
        near = False
        for b in B:
            for bm in beams:
                q = (np.array(b["center"][:2]) - np.array(bm["center"][:2])); Rb = np.array(bm["R"]); e = np.array(bm["size"]) / 2; l = np.abs(np.array([q[0], q[1], 0.0]) @ Rb)
                if np.all(l[:2] <= e[:2] + 1.5): near = True
        if not near or not B: out2.append(o); continue
        peak, pf, z1, gz, per = stats(B)
        if pf < TH_PF or peak < 0.005: out2.append(o); continue
        o2 = apply(o, B, other, peak, pf, gz, per, gm=False)
        if o2 is not None: out2.append(o2)
    S["objects"] = out2; os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(S, open(out, "w")); json.dump(dict(key=key, inp=inp, n=len(R_), items=R_), open(rep, "w"), indent=0)
    print(key, "changed", len(R_), [(r["id"], r["act"], r["parts"], r["parts1"], r["peak"]) for r in R_], flush=True)
main(*sys.argv[1:5])



import argparse, json, os, sys, time, math
import numpy as np, cv2
from scipy.spatial import cKDTree

P = (__import__('os').environ['V2B_PROJ'])
GB = f"{P}/blockout/gold_seqrun_v20/gold_v2_bld"
sys.path.insert(0, f"{P}/code/blockout_gold/gold_v2_bld")
import gv2_shape as GS
sys.path.insert(0, f"{P}/code/blockout_gold/gold_v2_bld/v3")
import e_zone as EZ

E_ALIGN = float(os.environ.get("E_ALIGN", 20.0)); E_NEAR = float(os.environ.get("E_NEAR", 15.0))
ZONE = None
E_LOG = dict(aligned=[], clipped=[], moved=[], flipped=[], street_depth=[])

UB = 0.5
STEP = 0.25
ATTACHED = ("canopy", "awning", "portico", "roof", "balcony", "marquee")
USE_FREE = True

HARD_PEOPLE = True
MARCH_OBST = False
KEEP_VOL_W = 3.0
CROWN_SHARE = 0.1
TOP_TOL = 1.5
VMAX = 40.0

FB_MIN = float(os.environ.get("V3_FB_MIN", 6.0)); FB_K = float(os.environ.get("V3_FB_K", 0.5))
DH_MIN = float(os.environ.get("V3_DH_MIN", 1.5)); DH_K = float(os.environ.get("V3_DH_K", 0.1))
FREE_N = int(os.environ.get("V3_FREE_N", 8))

def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d

def ang(u1, u2):
    c = abs(float(np.dot(u1, u2))); return math.degrees(math.acos(min(1.0, c)))

def poly_xy(o):
    return np.asarray(o["poly"], float)[:, :2]

def seg_dist(p, a, b):
    ab = b - a; t = np.clip(np.dot(p - a, ab) / max(1e-9, np.dot(ab, ab)), 0, 1); return float(np.linalg.norm(p - (a + t * ab)))

class Member:
    def __init__(self, i, o):
        self.i = i; self.o = o; self.id = str(o["id"])
        Q = np.asarray(o["poly"], float); self.xy = Q[:, :2]
        self.z0 = float(Q[:, 2].min()) - float(o.get("thickness") or 0) * 0
        self.zb = float(Q[:, 2].min()); self.h = float(o.get("height") or 0); self.top = self.zb + self.h
        L, W, u, v, c = GS.obb(self.xy); self.L, self.W, self.u, self.v, self.c = L, W, u, v, c
        a = (self.xy - c) @ u; self.e0 = c + u * a.min(); self.e1 = c + u * a.max()
        self.thin = W < 1.5

def pair_geom(A, B):

    an = ang(A.u, B.u)
    if an <= 12:
        dperp = max(abs((B.c - A.c) @ A.v), abs((A.c - B.c) @ B.v)) - (A.W + B.W) / 2
        aA = sorted([(A.e0 - A.c) @ A.u, (A.e1 - A.c) @ A.u]); aB = sorted([(B.e0 - A.c) @ A.u, (B.e1 - A.c) @ A.u])
        gap = max(aB[0] - aA[1], aA[0] - aB[1])
        if dperp <= 1.2 and gap <= 2.0:
            return ("coplanar", dict(angle=round(an, 1), offset=round(max(0.0, dperp), 2), gap=round(gap, 2)))
    if 78 <= an <= 102:

        best = None
        for X, Y in ((A, B), (B, A)):
            for e in (X.e0, X.e1):
                d = seg_dist(e, Y.e0, Y.e1) - (X.W + Y.W) / 2
                if best is None or d < best[0]:
                    best = (d, X.id)
        if best[0] <= 1.5:
            return ("corner", dict(angle=round(an, 1), end_dist=round(max(0.0, best[0]), 2), end_of=best[1]))

    m = 0.2
    lo = np.maximum(A.xy.min(0), B.xy.min(0)) - m; hi = np.minimum(A.xy.max(0), B.xy.max(0)) + m
    if (hi > lo).all() and (an <= 12 or 78 <= an <= 102):
        g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 12), np.linspace(lo[1], hi[1], 12)), -1).reshape(-1, 2)
        ia = GS.pip(A.xy, g); ib = GS.pip(B.xy, g)
        if (ia & ib).sum() >= 2:
            return ("overlap", dict(angle=round(an, 1)))
    return None

DETAIL = None

def sam_votes(key, ids, pairs):

    det = DETAIL or f"{GB}/{key}"; R = f"{det}/rend_dlv"; Sm = f"{det}/sam"; cams = jl(f"{R}/cams.json"); out = {p: [0, 0] for p in pairs}
    if not cams or not os.path.isdir(Sm):
        return out, "no render / SAM"
    idmap = {s: k for k, s in enumerate(cams["ids"])}
    need = sorted({x for p in pairs for x in p})
    oi = {x: idmap.get(x) for x in need}
    meta = jl(f"{Sm}/meta.json"); hw = meta["image_hw"]; ds = meta["ds"]; hs, ws = hw[0] // ds, hw[1] // ds
    nfr = 0
    for g in cams["rows"]:
        fz = f"{R}/{g:05d}.npz"; fs = f"{Sm}/{g:05d}.npz"
        if not (os.path.exists(fz) and os.path.exists(fs)):
            continue
        idx = np.load(fz)["idx"][:hs, :ws]; z = np.load(fs)
        if "building__m" not in z.files or len(z["building__m"]) == 0:
            continue
        M = np.unpackbits(z["building__m"], axis=1)[:, :hs * ws].reshape(-1, hs, ws).astype(bool); nfr += 1
        inst = {}
        for x in need:
            if oi[x] is None:
                continue
            pm = idx == oi[x]; n = int(pm.sum())
            if n < 150:
                continue
            ov = M[:, pm].sum(1) / n; j = int(np.argmax(ov))
            inst[x] = j if ov[j] >= 0.5 else None
        for p in pairs:
            a, b = p
            if a in inst and b in inst and inst[a] is not None and inst[b] is not None:
                out[p][0 if inst[a] == inst[b] else 1] += 1
    return out, f"{nfr} frames"

class Scene3(GS.Scene):
    def build_free3(self, lo, hi, zlo, zhi):
        self.build_free(lo, hi, zlo, zhi)
        n = self.n; Fc = np.zeros(int(np.prod(n)), np.int16)
        o_all = self.O[self.fi]; d = self.X - o_all; L = np.linalg.norm(d, axis=1); u = d / np.maximum(L, 1e-6)[:, None]

        def lin(Q):
            ij = np.floor((Q - self.lo) / GS.RES).astype(np.int64); ok = ((ij >= 0) & (ij < n)).all(1)
            return ij[ok, 0] * n[1] * n[2] + ij[ok, 1] * n[2] + ij[ok, 2]
        for f in np.unique(self.fi):
            k = np.nonzero(self.fi == f)[0]; acc = []
            Lk = L[k]; ok_ = Lk
            for s in np.arange(1.0, float(Lk.max()), 0.4):
                kk = s < Lk - 0.6
                if not kk.any():
                    break
                acc.append(lin(o_all[k[kk]] + u[k[kk]] * s))
            if acc:
                Fc[np.unique(np.concatenate(acc))] += 1
        self.Fc = Fc.reshape(n)

    def column3(self, xy, z0, z1):
        i, j = self.ij2(xy)
        if not (0 <= i < self.n[0] and 0 <= j < self.n[1]):
            return 0, 0, 0
        k0 = max(0, int((z0 - self.lo[2]) / GS.RES)); k1 = min(self.n[2], int((z1 - self.lo[2]) / GS.RES) + 1)
        return int(self.T[i, j, k0:k1].sum()), int(self.H[i, j, k0:k1].sum()), int(self.Fc[i, j, k0:k1].max()) if k1 > k0 else 0

def group_frame(S, mem):
    longest = max(mem, key=lambda m: m.L * (1.0 if m.thin else 0.7))
    u = longest.u.copy(); v = np.array([-u[1], u[0]])
    pts = np.concatenate([m.xy for m in mem]); zb = min(m.zb for m in mem); top = max(m.top for m in mem)
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(float)
    fo = GS.facade_of(S, dict(poly=[[x, y, zb] for x, y in hull], height=top - zb))
    s = float(fo["n_in"] @ v)
    n_in = v if s > 0 else -v
    if abs(s) < 0.7:
        c = pts.mean(0); dc = np.linalg.norm(S.cam[:, :2] - c, axis=1); near = S.cam[np.argsort(dc)[:10], :2].mean(0)
        n_in = -v if (near - c) @ v > 0 else v
    if ZONE is not None:
        c0 = pts.mean(0); a0 = (pts - c0) @ u; cnt = []
        for sg in (1, -1):
            n_ = 0
            for t in np.linspace(a0.min(), a0.max(), max(2, int(np.ptp(a0) / 2) + 1)):
                for dv in np.arange(1.0, E_NEAR + 0.01, 1.0):
                    n_ += int(ZONE.at(ZONE.forb, c0 + u * t + v * sg * (dv + float(np.ptp(pts @ v)) / 2)))
            cnt.append(n_)
        if max(cnt) >= 5 and min(cnt) <= 0.3 * max(cnt):
            nz = -v if cnt[0] > cnt[1] else v
            if float(nz @ n_in) < 0:
                E_LOG["flipped"].append(dict(members=[m.id for m in mem][:4], cells=cnt))
            n_in = nz
    a_ = (pts @ u); b_ = (pts @ n_in)
    origin = u * a_.min() + n_in * b_.min()
    return dict(u=u, n=n_in, o=origin, L=float(np.ptp(a_)), W=float(np.ptp(b_)), zb=zb, top=top, face=fo["face"], dcam=fo["dcam"],
                c=pts.mean(0))

def to_uv(F, xy):
    q = np.asarray(xy, float) - F["o"]; return np.c_[q @ F["u"], q @ F["n"]]

def to_xy(F, uv):
    uv = np.atleast_2d(uv); return F["o"] + np.outer(uv[:, 0], F["u"]) + np.outer(uv[:, 1], F["n"])

def segments_back(B, tol=2.5, minb=6, maxseg=3):

    nb = len(B)
    for t in (tol, 4.0, 6.0, 9.0, 1e9):
        segs = GS.segments(B, UB, minlen=min(3.0, 0.8 * nb * UB), tol=t)
        if len(segs) <= maxseg:
            break
    return [(b0, b1, float(np.min(B[b0:b1]))) for b0, b1, _ in segs]

def box_part(F, u0, u1, v0, v1, z0, z1, name, role="body", **kw):
    c = to_xy(F, [[(u0 + u1) / 2, (v0 + v1) / 2]])[0]; u = F["u"]; n = F["n"]
    R = np.array([[u[0], n[0], 0.0], [u[1], n[1], 0.0], [0.0, 0.0, 1.0]])
    if np.linalg.det(R) < 0:
        R[:, 1] *= -1
    d = dict(center=[float(c[0]), float(c[1]), float((z0 + z1) / 2)], size=[float(u1 - u0), float(v1 - v0), float(z1 - z0)], R=R.tolist(),
             shape="box", role=role, name=name)
    d.update(kw); return d

def envelope(parts):
    R = np.asarray(parts[0]["R"], float); pts = []
    for p in parts:
        c = np.asarray(p["center"]); Rp = np.asarray(p["R"]); s = np.asarray(p["size"])
        for i in (-1, 1):
            for j in (-1, 1):
                for k in (-1, 1):
                    pts.append(c + Rp @ (s * np.array([i, j, k]) / 2))
    loc = np.array(pts) @ R; lo, hi = loc.min(0), loc.max(0)
    return dict(frame=-1, center=(R @ ((lo + hi) / 2)).tolist(), size=(hi - lo).tolist(), R=R.tolist())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--out", required=True); ap.add_argument("--src", default="")
    ap.add_argument("--detail", default="", help="dir with rend_dlv/ + sam/ (default gold_v2_bld/<key>)")
    ap.add_argument("--pre", default="", help="json: {'delete': [ids], 'poly': {id: poly}} applied to the source before merging (replayed light-fix edits)")
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    global DETAIL
    DETAIL = a.detail or None
    src = a.src or GS.gold_of(a.key)
    sc = jl(src); pre = jl(a.pre, {}) if a.pre else {}
    if pre:
        sc["objects"] = [o for o in sc["objects"] if str(o.get("id")) not in set(pre.get("delete", []))]
        for o in sc["objects"]:
            if str(o.get("id")) in pre.get("poly", {}):
                o["poly"] = pre["poly"][str(o["id"])]
        tmp = f"{a.out}/_src_pre.json"; json.dump(sc, open(tmp, "w")); src = tmp
    S = Scene3(a.key, src); sc = S.S
    global ZONE
    _bp = []
    for o in sc["objects"]:
        if o.get("category") == "building":
            if "poly" in o:
                _bp.append(np.asarray(o["poly"], float)[:, :2])
            for p_ in (o.get("parts") or []):
                _bp.append(EZ.part_rect(p_)[0])
    ZONE = EZ.Zone(a.key, bld_polys=_bp); Z = ZONE
    E_LOG.update(road_w=round(Z.road_w, 2), corridor_ext=Z.ext, n_edges=len(Z.segs))
    for o in sc["objects"]:
        if o.get("category") != "building" or "poly" not in o or float(o.get("height") or 0) <= 0.5:
            continue
        Q = np.asarray(o["poly"], float); xy = Q[:, :2]; L_, W_, u_, v_, c_ = GS.obb(xy)

        de, ed = Z.nearest_edge(c_)
        if ed is not None and de <= E_NEAR + W_ / 2:
            an_ = ang(u_, ed)
            if 0.5 < an_ <= E_ALIGN:
                cr = float(u_ @ ed); sg = 1.0 if cr >= 0 else -1.0; e2 = ed * sg
                th = math.atan2(u_[0] * e2[1] - u_[1] * e2[0], float(u_ @ e2))
                Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]); xy = (xy - c_) @ Rm.T + c_
                E_LOG["aligned"].append(dict(id=str(o["id"]), deg=round(an_, 1), edge_dist=round(de, 1)))
                L_, W_, u_, v_, c_ = GS.obb(xy)

        uu = np.linspace(-L_ / 2 + 0.05, L_ / 2 - 0.05, max(3, int(L_ / 0.25))); vv = np.arange(-W_ / 2 + 0.05, W_ / 2, 0.1) if W_ > 0.2 else np.array([0.0])
        fr = np.array([Z.sample(Z.forb, c_ + np.outer(uu, u_) + v_ * b_).mean() for b_ in vv])
        new = None
        if fr.max() >= 0.5:
            ok = fr < 0.5
            if ok.any():

                side = 1.0 if fr[-1] <= fr[0] else -1.0
                idx = np.nonzero(ok)[0]; k_ = idx[-1] if side > 0 else idx[0]; run = [k_]
                while 0 <= run[-1] - int(side) < len(vv) and ok[run[-1] - int(side)]:
                    run.append(run[-1] - int(side))
                v0n, v1n = float(min(vv[run])) - 0.05, float(max(vv[run])) + 0.05
                if v1n - v0n < 0.1:
                    v0n, v1n = (v1n - 0.2, v1n) if side < 0 else (v0n, v0n + 0.2)
                new = (v0n, v1n, "clipped", side)
            else:

                dc = np.linalg.norm(S.cam[:, :2] - c_, axis=1); near = S.cam[np.argsort(dc)[:10], :2].mean(0); side = -1.0 if (near - c_) @ v_ > 0 else 1.0
                t = 0.0
                while t < 30 and Z.at(Z.forb, c_ + v_ * side * (W_ / 2 + t)):
                    t += 0.25
                if t < 30:
                    w2 = min(W_, 0.3) if W_ < 1.5 else 0.3
                    b0 = side * (W_ / 2 + t); new = (min(b0, b0 + side * w2), max(b0, b0 + side * w2), "moved", side)
        if new is not None:
            v0n, v1n, kind_, side = new
            xy = np.array([c_ + u_ * (-L_ / 2) + v_ * v0n, c_ + u_ * (L_ / 2) + v_ * v0n, c_ + u_ * (L_ / 2) + v_ * v1n, c_ + u_ * (-L_ / 2) + v_ * v1n])
            E_LOG["clipped" if kind_ == "clipped" else "moved"].append(dict(id=str(o["id"]), W0=round(W_, 2), W1=round(v1n - v0n, 2), forb_rows=round(float((fr >= 0.5).mean()), 2)))
        if new is not None or (E_LOG["aligned"] and E_LOG["aligned"][-1]["id"] == str(o["id"])):
            zb_ = float(Q[:, 2].min()); o["poly"] = [[float(x), float(y), zb_] for x, y in xy]
            pv_ = o.get("provenance"); pv_ = dict(pv_) if isinstance(pv_, dict) else ({"facade": pv_} if pv_ else {})
            pv_["street_e"] = dict(rule="variant E: aligned to nearest road edge (<= 20 deg) / cut at the road+sidewalk+camera-corridor zone edge", orig_poly=Q.tolist())
            o["provenance"] = pv_
    bl = [(i, o) for i, o in enumerate(sc["objects"]) if o.get("category") == "building" and "poly" in o and float(o.get("height") or 0) > 0.5]
    mem = {i: Member(i, o) for i, o in bl}
    if not mem:
        json.dump(sc, open(f"{a.out}/scene.json", "w"))
        json.dump(dict(key=a.key, src=src, n_buildings_in=0, n_groups=0, n_merged_groups=0, groups=[], pairs=[], note="no poly buildings"), open(f"{a.out}/build_report.json", "w"), indent=1)
        print(a.key, "in 0 groups 0 merged_groups 0 out 0 (no poly buildings)", flush=True); return
    allxy = np.concatenate([m.xy for m in mem.values()]); lo = allxy.min(0) - VMAX; hi = allxy.max(0) + VMAX
    zlo = min(m.zb for m in mem.values()) - 1; zhi = zlo + 20
    S.build_free3(lo, hi, zlo, zhi); t_free = time.time() - t0
    _ii, _jj = np.meshgrid(np.arange(S.n[0]), np.arange(S.n[1]), indexing="ij")
    _cxy = np.c_[(_ii.ravel() + 0.5) * GS.RES + S.lo[0], (_jj.ravel() + 0.5) * GS.RES + S.lo[1]]
    S.road = np.maximum(S.road, (ZONE.sample(ZONE.forb, _cxy) > 0).reshape(S.n[:2]).astype(np.uint8))
    rep = dict(key=a.key, src=src, n_buildings_in=len(bl), secs_free=round(t_free, 1), pairs=[], groups=[])

    ids = {i: m.id for i, m in mem.items()}; keys = list(mem)
    cand = []
    for x in range(len(keys)):
        for y in range(x + 1, len(keys)):
            A, B = mem[keys[x]], mem[keys[y]]
            if np.linalg.norm(A.c - B.c) > (A.L + B.L) / 2 + 3.0:
                continue
            g = pair_geom(A, B)
            if g:
                cand.append((keys[x], keys[y], g))
    votes, vnote = sam_votes(a.key, ids, [(ids[i], ids[j]) for i, j, _ in cand])
    parent = {i: i for i in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    veto = {(i, j) for i, j, _ in cand if votes[(ids[i], ids[j])][1] >= 2 and votes[(ids[i], ids[j])][1] > votes[(ids[i], ids[j])][0]}

    near_pairs = []
    for x in range(len(keys)):
        for y in range(x + 1, len(keys)):
            A, B = mem[keys[x]], mem[keys[y]]
            if np.linalg.norm(A.c - B.c) <= (A.L + B.L) / 2 + 30 and (keys[x], keys[y]) not in {(i, j) for i, j, _ in cand}:
                near_pairs.append((keys[x], keys[y]))
    v2, _ = sam_votes(a.key, ids, [(ids[i], ids[j]) for i, j in near_pairs])
    for i, j in near_pairs:
        s_, d_ = v2[(ids[i], ids[j])]
        if d_ >= 2 and d_ > s_:
            veto.add((i, j))
    comp = {i: {i} for i in keys}

    order = sorted(cand, key=lambda t: ({"coplanar": 0, "corner": 1, "overlap": 2}[t[2][0]], t[2][1].get("gap", t[2][1].get("end_dist", 0))))
    for i, j, (kind, det) in order:
        A, B = mem[i], mem[j]; s_, d_ = votes[(ids[i], ids[j])]
        rec = dict(a=A.id, b=B.id, kind=kind, **det, sam_same=s_, sam_diff=d_, top_a=round(A.top, 2), top_b=round(B.top, 2))
        dh = abs(A.top - B.top); lim = max(DH_MIN, DH_K * max(A.h, B.h))
        why = None
        if (i, j) in veto:
            why = "SAM3: different building instances"
        elif dh > lim and not (s_ >= 2 and d_ == 0):
            why = f"height band differs {dh:.1f} m > {lim:.1f} m (no SAM3 same-building support)"
        elif not (A.thin or B.thin) and kind != "overlap":
            why = "both already volumes (not facade slabs)"
        else:
            ra, rb = find(i), find(j)
            if ra == rb:
                rec.update(result="same group already"); rep["pairs"].append(rec); continue
            cross = [(x, y) for x in comp[ra] for y in comp[rb]]
            bad = [(ids[x], ids[y]) for x, y in cross if (min(x, y), max(x, y)) in veto]
            if bad:
                why = f"component veto: SAM3 says {bad[0][0]} / {bad[0][1]} are different buildings"
            else:
                parent[rb] = ra; comp[ra] |= comp.pop(rb)
                rec.update(result="merged"); rep["pairs"].append(rec); continue
        rec.update(result="refused", why=why); rep["pairs"].append(rec)
    groups = {}
    for i in keys:
        groups.setdefault(find(i), []).append(i)
    rep["sam_votes_note"] = vnote

    def tree_trunks(o):

        out_ = []
        cyl = [p for p in (o.get("parts") or []) if p.get("shape") == "cyl"]
        for p in cyl:
            cc = np.asarray(p["center"], float); r_ = max(0.15, float(max(p["size"][0], p["size"][1])) / 2)
            out_.append(np.array([[cc[0] - r_, cc[1] - r_], [cc[0] + r_, cc[1] - r_], [cc[0] + r_, cc[1] + r_], [cc[0] - r_, cc[1] + r_]]))
        if not cyl:
            for bx in o.get("boxes") or []:
                cc = np.asarray(bx["center"], float); r_ = 0.3
                out_.append(np.array([[cc[0] - r_, cc[1] - r_], [cc[0] + r_, cc[1] - r_], [cc[0] + r_, cc[1] + r_], [cc[0] - r_, cc[1] + r_]]))
        return out_
    S.obst = np.zeros(S.n[:2], np.uint8)
    for o in sc["objects"]:
        c = str(o.get("category", "")).lower()
        if any(w in c for w in ATTACHED):
            continue
        if "tree" in c or "palm" in c:
            for q_ in tree_trunks(o):
                S.paint(S.obst, q_, 1)
            continue
        if (HARD_PEOPLE and c in ("person", "pedestrian")) or c in ("car", "truck", "bus", "vehicle", "van", "trailer") or (o.get("kind") == "static" and o.get("boxes") and c not in ("building",)):
            for bx in o.get("boxes") or []:
                cc = np.asarray(bx["center"], float); sz = np.asarray(bx["size"], float); R = np.asarray(bx["R"], float)
                hx = R[:2, 0] * sz[0] / 2; hy = R[:2, 1] * sz[1] / 2
                poly = np.array([cc[:2] - hx - hy, cc[:2] + hx - hy, cc[:2] + hx + hy, cc[:2] - hx + hy])
                S.paint(S.obst, poly, 1)
            for p in (o.get("parts") or []) if o.get("kind") == "static" and c not in ("building",) else []:
                cc = np.asarray(p["center"], float); sz = np.asarray(p["size"], float); R = np.asarray(p["R"], float)
                hx = R[:2, 0] * sz[0] / 2; hy = R[:2, 1] * sz[1] / 2
                S.paint(S.obst, np.array([cc[:2] - hx - hy, cc[:2] + hx - hy, cc[:2] + hx + hy, cc[:2] - hx + hy]), 1)
        elif c == "building" and o.get("parts") and "poly" not in o:
            for p in o["parts"]:
                cc = np.asarray(p["center"], float); sz = np.asarray(p["size"], float); R = np.asarray(p["R"], float)
                hx = R[:2, 0] * sz[0] / 2; hy = R[:2, 1] * sz[1] / 2
                S.paint(S.obst, np.array([cc[:2] - hx - hy, cc[:2] + hx - hy, cc[:2] + hx + hy, cc[:2] - hx + hy]), 1)
        elif "poly" in o and o.get("kind") in ("static", "stuff") and c not in ("building",) and float(o.get("height") or 0) > 0.5:
            S.paint(S.obst, np.asarray(o["poly"], float)[:, :2], 1)
    for i in keys:
        S.paint(S.orig, mem[i].xy, find(i))

    OBS = []
    def _rect(cc, sz, R):
        hx = R[:2, 0] * sz[0] / 2; hy = R[:2, 1] * sz[1] / 2; zh = abs(R[2]) @ sz / 2
        return np.array([cc[:2] - hx - hy, cc[:2] + hx - hy, cc[:2] + hx + hy, cc[:2] - hx + hy]), cc[2] - zh, cc[2] + zh
    for o in sc["objects"]:
        c = str(o.get("category", "")).lower()
        if c in ("car", "truck", "bus", "vehicle", "van", "trailer"):
            for bx in o.get("boxes") or []:
                q, z0, z1 = _rect(np.asarray(bx["center"], float), np.asarray(bx["size"], float), np.asarray(bx["R"], float)); OBS.append((-1, q, z0, z1, str(o["id"])))
            continue
        if o.get("kind") in ("dynamic",):
            continue
        if "tree" in c or "palm" in c:
            for q_ in tree_trunks(o):
                OBS.append((-1, q_, -1e3, 1e3, str(o["id"]) + ":trunk"))
            continue
        if c in ("person", "pedestrian") and not HARD_PEOPLE:
            continue
        if c in ("person", "pedestrian") or (o.get("kind") not in ("dynamic", "human") and o.get("boxes") and c != "building" and not any(g_ in c for g_ in GS.GROUNDC)):
            srcs = (o.get("parts") or []) if (o.get("parts") and c not in ("person", "pedestrian")) else (o.get("boxes") or [])
            for bx in srcs:
                q, z0, z1 = _rect(np.asarray(bx["center"], float), np.asarray(bx["size"], float), np.asarray(bx["R"], float)); OBS.append((-1, q, z0, z1, str(o["id"])))
        elif c == "building" and o.get("parts") and "poly" not in o:
            for bx in o["parts"]:
                q, z0, z1 = _rect(np.asarray(bx["center"], float), np.asarray(bx["size"], float), np.asarray(bx["R"], float)); OBS.append((-1, q, z0, z1, str(o["id"])))
        elif "poly" in o and float(o.get("height") or 0) > 0.5 and o.get("kind") in ("static", "stuff"):
            Q = np.asarray(o["poly"], float); z0 = float(Q[:, 2].min())
            own = -1
            for i in keys:
                if mem[i].o is o:
                    own = find(i)
            OBS.append((own, Q[:, :2], z0, z0 + float(o.get("height") or 0), str(o["id"])))

    OBSCAT = {str(o["id"]): str(o.get("category", "")).lower() for o in sc["objects"]}
    OBS_CATS = ("building", "wall", "fence", "shrub", "hedge", "bush", "vegetation", "car", "truck", "bus", "vehicle", "van", "trailer")

    CROWNS = []

    ot_trees = [o for o in (jl(f"{P}/blockout/gold_seqrun_v20/object_tmpl/rollout121/{a.key}/scene.json", {}) or {}).get("objects", [])
                if any(w in str(o.get("category", "")).lower() for w in ("tree", "palm"))]
    for o in ot_trees:
        for p in (o.get("parts") or []):
            sz = p["size"]
            if p.get("shape") == "cyl" and max(sz[0], sz[1]) <= 1.0:
                cc = np.asarray(p["center"], float); r_ = max(0.15, float(max(sz[0], sz[1])) / 2)
                OBS.append((-1, np.array([[cc[0] - r_, cc[1] - r_], [cc[0] + r_, cc[1] - r_], [cc[0] + r_, cc[1] + r_], [cc[0] - r_, cc[1] + r_]]), -1e3, 1e3, "ot:" + str(o["id"]) + ":trunk"))

    _bid = {str(o["id"]): o for o in sc["objects"]}
    for _lp in (f"{P}/blockout/gold_seqrun_v20/vehicle_tmpl/rollout121_v4_final/{a.key}/scene.json",
                f"{P}/blockout/gold_seqrun_v20/object_tmpl/rollout121/{a.key}/scene.json"):
        for o in (jl(_lp, {}) or {}).get("objects", []):
            oid = str(o.get("id")); c = str(o.get("category", "")).lower()
            if _bid.get(oid) == o or c == "building" or "poly" in o or o.get("kind") in ("dynamic", "human") or "tree" in c or "palm" in c:
                continue
            if any(g_ in c for g_ in GS.GROUNDC) or any(w in c for w in ATTACHED) or c in ("person", "pedestrian"):
                continue
            if not (o.get("boxes") and len(o["boxes"]) == 1 and o["boxes"][0].get("frame") == -1):
                continue
            for bx in (o.get("parts") or o.get("boxes")):
                q, z0, z1 = _rect(np.asarray(bx["center"], float), np.abs(np.asarray(bx["size"], float)), np.asarray(bx["R"], float))
                OBS.append((-1, q, z0, z1, oid))
            OBSCAT.setdefault(oid, c)
    for o in list(sc["objects"]) + ot_trees:
        c = str(o.get("category", "")).lower()
        if not ("tree" in c or "palm" in c):
            continue
        cr = [p for p in (o.get("parts") or []) if p.get("shape") != "cyl"] or ((o.get("boxes") or [])[:1] if not o.get("parts") else [])
        for bx in cr:
            q, z0, z1 = _rect(np.asarray(bx["center"], float), np.abs(np.asarray(bx["size"], float)), np.asarray(bx["R"], float)); CROWNS.append((q, z0, z1, str(o["id"]) + ":crown"))

    def trim(parts_, own, F):

        out_ = []; log_ = []
        for p in parts_:
            obsv = p["provenance"] != "inferred"
            if obsv and p.get("sub") == "window_panel":
                out_.append(p); continue
            c = np.asarray(p["center"]); su, sv, sz = p["size"]; z0p, z1p = c[2] - sz / 2, c[2] + sz / 2
            front = c[:2] - F["n"] * sv / 2
            us = np.linspace(-su / 2 + 0.05, su / 2 - 0.05, max(2, int(su / 0.15) + 1)); vs = np.arange(0.05, sv, 0.15)
            if len(vs) == 0:
                out_.append(p); continue
            G_ = np.array([front + F["u"] * a_ + F["n"] * b_ for b_ in vs for a_ in us]); hitv = np.full(len(G_), False)
            lo_, hi_ = G_.min(0), G_.max(0); who = set()
            pq = np.array([front + F["u"] * (-su / 2), front + F["u"] * (su / 2), front + F["u"] * (su / 2) + F["n"] * sv, front + F["u"] * (-su / 2) + F["n"] * sv])
            crw = []
            for q, z0, z1, oid in CROWNS:
                if z1 <= z0p + 0.05 or z0 >= z1p - 0.05 or (q.min(0) > hi_).any() or (q.max(0) < lo_).any():
                    continue
                gg = np.stack(np.meshgrid(np.linspace(0.05, 0.95, 8), np.linspace(0.05, 0.95, 8)), -1).reshape(-1, 2)
                X_ = q[0] + np.outer(gg[:, 0], q[1] - q[0]) + np.outer(gg[:, 1], q[3] - q[0])
                zf = max(0.0, min(z1, z1p) - max(z0, z0p)) / max(1e-6, z1 - z0)
                if GS.pip(pq, X_).mean() * zf >= (0.5 if obsv else CROWN_SHARE):
                    crw.append((-1, q, z0, z1, oid))
            OL = ([x for x in OBS if OBSCAT.get(x[4].split(":")[0], "") in OBS_CATS or x[4].endswith(":trunk")] + crw) if obsv else (OBS + DONE + crw)
            for ow, q, z0, z1, oid in OL:
                if ow == own or z1 <= z0p + 0.05 or z0 >= z1p - 0.05:
                    continue
                if (q.min(0) > hi_).any() or (q.max(0) < lo_).any():
                    continue
                m = GS.pip(q, G_)
                if m.any():
                    hitv |= m; who.add(oid)
            if not obsv and ZONE is not None:
                fz = ZONE.sample(ZONE.forb, G_) > 0
                if fz.any():
                    hitv |= fz; who.add("street_zone")
            H2 = hitv.reshape(len(vs), len(us))
            dcol = np.where(H2.any(0), vs[np.argmax(H2, 0)] - 0.1, sv)
            ecol = np.where(H2.any(0), vs[len(vs) - 1 - np.argmax(H2[::-1], 0)] + 0.15, 0.0)

            for ow, q, z0, z1, oid in OL:
                if ow == own or z1 <= z0p + 0.05 or z0 >= z1p - 0.05 or (q.min(0) > hi_ + 0.3).any() or (q.max(0) < lo_ - 0.3).any():
                    continue
                Qp = np.vstack([q, q.mean(0)]); uv_ = np.c_[(Qp - front) @ F["u"], (Qp - front) @ F["n"]]
                k_ = (np.abs(uv_[:, 0]) <= su / 2) & (uv_[:, 1] >= 0) & (uv_[:, 1] <= sv)
                if k_.any():
                    ulo, uhi = uv_[:, 0].min() - 0.15, uv_[:, 0].max() + 0.15; vv = float(uv_[k_, 1].min())
                    cm = (us >= ulo) & (us <= uhi)
                    if not cm.any():
                        cm[np.argmin(np.abs(us - uv_[k_, 0].mean()))] = True
                    dcol[cm] = np.minimum(dcol[cm], vv - 0.1); ecol[cm] = np.maximum(ecol[cm], float(uv_[k_, 1].max()) + 0.15); who.add(oid)
            dcol = np.maximum(dcol, 0.0)
            if (dcol >= sv - 1e-6).all():
                out_.append(p); continue

            runs = []; s0 = 0
            for i in range(1, len(us) + 1):
                if i == len(us) or abs(dcol[i] - dcol[s0:i].min()) > 1.0 or ((dcol[i] < 0.3) != (dcol[s0:i].min() < 0.3)):
                    runs.append([s0, i, float(dcol[s0:i].min())]); s0 = i
            du = us[1] - us[0] if len(us) > 1 else su
            ch = True
            while ch and len(runs) > 1:
                ch = False
                for j, r_ in enumerate(runs):
                    if (r_[1] - r_[0]) * du < 0.6:
                        nb_ = [x for x in (j - 1, j + 1) if 0 <= x < len(runs)]; x = min(nb_, key=lambda x: abs(runs[x][2] - r_[2]))
                        R_ = runs[x]; R_[0] = min(R_[0], r_[0]); R_[1] = max(R_[1], r_[1]); R_[2] = min(R_[2], r_[2]); runs.pop(j); ch = True; break
            log_.append(dict(part=p["name"], depth_from=round(sv, 2), runs=[[round(float(us[a_] - du / 2 + su / 2), 2), round(float(min(su, us[b_ - 1] + du / 2 + su / 2)), 2), round(d_, 2)] for a_, b_, d_ in runs], by=sorted(who)[:6]))
            k = 0
            if obsv:
                keepw = sum((b_ - a_) * du for a_, b_, d_ in runs if d_ >= min(0.3, 0.8 * sv))
                if keepw < 0.5 * su:
                    out_.append(p); continue

                for a_, b_, d_ in runs:
                    ua = -su / 2 if a_ == 0 else float(us[a_] - du / 2); ub = su / 2 if b_ == len(us) else float(us[b_ - 1] + du / 2)
                    e_ = float(np.max(ecol[a_:b_])); full = d_ >= sv - 1e-6
                    segs = [(0.0, sv)] if full else ([(0.0, d_)] if d_ >= min(0.3, 0.8 * sv) else []) + ([(e_, sv)] if sv - e_ >= 1.0 else [])
                    for v0_, v1_ in segs:
                        c2 = c.copy(); c2[:2] = front + F["u"] * ((ua + ub) / 2) + F["n"] * (v0_ + v1_) / 2
                        q_ = dict(p, center=c2.tolist(), size=[float(ub - ua), float(v1_ - v0_), sz], name=p["name"] if k == 0 else f"{p['name']}_n{k}")
                        q_["evidence"] = dict(p["evidence"], trimmed_by=sorted(who)[:6], notched=True); out_.append(q_); k += 1
                continue
            for a_, b_, d_ in runs:
                if d_ < min(0.3, 0.8 * sv):
                    continue
                ua = -su / 2 if a_ == 0 else float(us[a_] - du / 2); ub = su / 2 if b_ == len(us) else float(us[b_ - 1] + du / 2)
                c2 = c.copy(); c2[:2] = front + F["u"] * ((ua + ub) / 2) + F["n"] * d_ / 2
                q_ = dict(p, center=c2.tolist(), size=[float(ub - ua), float(d_), sz], name=p["name"] if k == 0 else f"{p['name']}_n{k}")
                q_["evidence"] = dict(p["evidence"], trimmed_by=sorted(who)[:6], notched=len(runs) > 1); out_.append(q_); k += 1
        return out_, log_
    DONE = []

    G = {}
    for r, gi in groups.items():
        ms = [mem[i] for i in gi]; F = group_frame(S, ms)

        G[r] = dict(r=r, ms=ms, F=F)

    def profile(g):
        F = g["F"]; ms = g["ms"]; L = F["L"]; nb = max(1, int(math.ceil(L / UB)))
        front = np.full(nb, np.nan); back = np.full(nb, np.nan); top = np.full(nb, np.nan); zb = np.full(nb, np.nan); par = np.zeros(nb, bool)
        side = []
        for m in ms:
            uv = to_uv(F, m.xy); u0, u1 = uv[:, 0].min(), uv[:, 0].max(); v0, v1 = uv[:, 1].min(), uv[:, 1].max()
            isp = ang(m.u, F["u"]) <= 20
            b0 = int(np.clip(math.floor(u0 / UB), 0, nb - 1)); b1 = int(np.clip(math.ceil(u1 / UB), b0 + 1, nb))
            if not isp:
                side.append((m, float(v1 - max(0.0, v0)), float(v0))); continue
            for b in range(b0, b1):
                if not par[b]:
                    front[b] = v0; par[b] = True; top[b] = m.top; back[b] = v1; zb[b] = m.zb
                else:
                    front[b] = min(front[b], v0); top[b] = max(top[b], m.top); back[b] = max(back[b], v1); zb[b] = min(zb[b], m.zb)

        cov = ~np.isnan(front)
        if not cov.any():
            return None
        idx = np.arange(nb); ci = idx[cov]; nn = ci[np.argmin(np.abs(idx[:, None] - ci[None, :]), axis=1)]
        for arr in (front, back, top, zb):
            arr[~cov] = arr[nn[~cov]]
        top_raw = top.copy()
        if nb >= 3:
            for b0_, b1_, _ in GS.segments(top, UB, minlen=3.0, tol=TOP_TOL):
                top[b0_:b1_] = float(np.median(top_raw[b0_:b1_]))
        g.update(nb=nb, front=front, back_mem=back, top=top, zb=zb, cov=cov, side=side, top_raw=top_raw)
        return g

    def march(g, claim_self):

        F = g["F"]; nb = g["nb"]; Dobs = np.full(nb, np.nan); Dcap = np.full(nb, VMAX); why = [""] * nb; nobs = np.zeros(nb, int); nbr = {}
        h_ = float(np.median(g["top"] - g["zb"]))
        for b in range(nb):
            uc = (b + 0.5) * UB; f0 = g["front"][b]; z0b = g["zb"][b]; tp = g["top"][b]
            zf0 = z0b + (max(0.8, min(4.5, 0.35 * h_)) if h_ > 6.0 else 0.8); zf1 = min(tp - 0.3, z0b + 20.0)
            if zf1 <= zf0 + 0.5:
                zf1 = zf0 + 0.6
            run = 0; last = 0.0; vmem = g["back_mem"][b] - f0
            run_need = max(3, int(math.ceil(0.3 * min(15.0, max(FB_MIN, FB_K * h_)) / STEP)))
            for v in np.arange(STEP, VMAX + 1e-6, STEP):
                p = to_xy(F, [[uc, f0 + v]])[0]; stop = None
                if v > vmem + 0.05:
                    ci, cj = S.ij2(p); inb = 0 <= ci < S.n[0] and 0 <= cj < S.n[1]
                    if not inb:
                        stop = "free"
                    elif (S.claim[ci, cj] >= 0 and S.claim[ci, cj] != claim_self) or (S.orig[ci, cj] >= 0 and S.orig[ci, cj] != claim_self):
                        stop = "neighbour"; who = int(S.claim[ci, cj]) if S.claim[ci, cj] >= 0 and S.claim[ci, cj] != claim_self else int(S.orig[ci, cj])
                        nbr[who] = nbr.get(who, 0) + 1
                    elif S.road[ci, cj]:
                        stop = "road"
                    elif MARCH_OBST and S.obst[ci, cj]:
                        stop = "people/object"
                    elif USE_FREE:
                        th, hit, nf = S.column3(p, zf0, zf1)
                        far = float(np.min(np.linalg.norm(S.cam[:, :2] - p, axis=1))) > 40.0
                        if th >= FREE_N and hit <= 0.2 * th and (not far or nf >= 3):
                            run += 1
                            if run >= run_need:
                                stop = "free"
                        else:
                            run = 0
                if stop:
                    Dcap[b] = max(0.0, v - (STEP * run_need if stop == "free" else STEP)); why[b] = stop
                    if stop == "free":
                        if Dcap[b] - vmem <= 1.0:
                            why[b] = "free_near"
                        else:
                            Dcap[b] = max(Dcap[b], vmem + 3.0)
                    break
                idx = S.bt.query_ball_point(p[:2], r=0.3)
                if idx:
                    zz = S.B[idx, 2]; k = int(((zz > z0b + 1.0) & (zz < tp + 3.0)).sum())
                    if k >= 2:
                        nobs[b] += k
                        if v - last <= 3.0:
                            last = v
            if last > 0:
                Dobs[b] = min(last, Dcap[b])
        return dict(Dobs=Dobs, Dcap=Dcap, why=why, nobs=nobs, nbr=nbr)

    for r, g in list(G.items()):
        if profile(g) is None:
            G.pop(r); continue
        bad = [k for k in ("front", "back_mem", "top", "zb") if not np.isfinite(g[k]).all()]
        if bad or not np.isfinite(g["F"]["o"]).all():
            print("DEBUG nonfinite", [m.id for m in g["ms"]], bad, g["F"]["o"], g["nb"], g["F"]["L"], flush=True); G.pop(r)

    for r, g in list(G.items()):
        piers = []
        for (m, dl, v0) in g["side"]:
            uv = to_uv(g["F"], m.xy); b = int(np.clip(float(uv[:, 0].mean()) / UB, 0, g["nb"] - 1))
            if uv[:, 1].min() < g["front"][b] - 1.0 and uv[:, 1].max() <= g["front"][b] + 0.5:
                piers.append(m)
        if piers:
            pid = {m.id for m in piers}
            for j, ob in enumerate(OBS):
                if ob[4] in pid:
                    OBS[j] = (-1,) + tuple(ob[1:])
            g["side"] = [x for x in g["side"] if x[0] not in piers]; g["ms"] = [m for m in g["ms"] if m not in piers]
            g.setdefault("split_piers", []).extend(m.id for m in piers)
            for m in piers:
                G[("pier", m.i)] = dict(r=("pier", m.i), ms=[m], F=g["F"], keep=True, pier_of=g["ms"][0].id)
                S.paint(S.claim, m.xy, r)

    for r, g in G.items():
        if g.get("pier_of"):
            continue
        ms = g["ms"]; g["keep"] = len(ms) == 1 and (not ms[0].thin) and (ms[0].W >= KEEP_VOL_W or ms[0].W >= 10.0 or g["F"]["dcam"] >= 80)
        if g["keep"]:
            S.paint(S.claim, ms[0].xy, r)
    obs = {}
    for r, g in G.items():
        if g["keep"]:
            continue
        pr = march(g, r); g["pr0"] = pr; ok = ~np.isnan(pr["Dobs"])
        d_obs = None; rear = False
        if ok.sum() >= max(2, 0.2 * g["nb"]) and pr["nobs"].sum() >= 30:
            d_obs = float(np.percentile(pr["Dobs"][ok], 90))
            rr = [(w in ("free", "free_near") and dc - do <= 2.0) for w, dc, do in zip(np.array(pr["why"])[ok], pr["Dcap"][ok], pr["Dobs"][ok])]
            rear = bool(np.mean(rr) >= 0.5)

        d_side = 0.0
        for m, _, _ in g["side"]:
            uv = to_uv(g["F"], m.xy); uc = float(uv[:, 0].mean()); b = int(np.clip(uc / UB, 0, g["nb"] - 1)); fr = g["front"][b]
            if uv[:, 1].min() >= fr - 1.0:
                d_side = max(d_side, float(uv[:, 1].max() - fr))
        cues = []
        if d_obs is not None and (rear or d_obs >= 6.0) and d_obs >= 2.0:
            cues.append((d_obs, "observed", f"building LiDAR returns (side walls / roof) reach {d_obs:.1f} m behind the facade" + ("; free space right behind = rear wall" if rear else "")))
        if d_side >= 2.0:
            cues.append((d_side, "depth_from_side_wall", f"perpendicular facade slab (side wall) {d_side:.1f} m long touches the facade"))
        g["cues"] = cues; g["d_obs_raw"] = d_obs
        if cues:
            obs[r] = max(c[0] for c in cues)

    order = sorted([r for r in G if not G[r]["keep"]], key=lambda r: (-(r in obs), -int(G[r]["pr0"]["nobs"].sum())))
    newobj = {}; done_parts = {}; RECAT = {}; ABSORB = []
    for r in order:
        g = G[r]; F = g["F"]; ms = g["ms"]
        H = float(np.median(g["top"] - g["zb"]))
        _fm = to_xy(F, [[F["L"] / 2, float(np.median(g["front"]))]])[0]
        _dz = float(ZONE.dist[tuple(np.clip(ZONE.ij(_fm), 0, ZONE.n - 1))]) if ZONE is not None else 1e9
        _thin = all(m.thin and m.W < 1.0 for m in ms)
        if _thin and _dz <= E_NEAR and not any(c_[1] == "observed" for c_ in g["cues"]):
            d = float(min(15.0, max(6.0, 0.5 * H))); kind = "street_facade_E"
            basis = f"variant E: thin slab {_dz:.1f} m from the road / sidewalk zone = street building facade -> max(6 m, 0.5 x H {H:.1f} m), cap 15 m = {d:.1f} m (pushed away from the road)"
            E_LOG["street_depth"].append(dict(id=ms[0].id, dz=round(_dz, 1), d=round(d, 1)))
        elif g["cues"]:
            d, kind, basis = max(g["cues"], key=lambda c: c[0])
        else:

            st = []
            for r2, d2 in obs.items():
                if r2 == r:
                    continue
                F2 = G[r2]["F"]
                if ang(F2["u"], F["u"]) <= 12 and abs(float((F2["o"] + F2["n"] * np.median(G[r2]["front"]) - (F["o"] + F["n"] * np.median(g["front"]))) @ F["n"])) <= 4.0\
                        and np.linalg.norm(F2["c"] - F["c"]) <= 80:
                    st.append((d2, G[r2]["ms"][0].id))
            if st:
                d = float(np.median([x for x, _ in st])); kind = "depth_from_street"
                basis = f"median observed depth of {len(st)} merged buildings on the same street ({', '.join(x for _, x in st[:4])}) = {d:.1f} m"
            else:
                d = float(min(15.0, max(FB_MIN, FB_K * H))); kind = "min_plausible_depth_no_cue"
                basis = f"no cue: max({FB_MIN:g} m, {FB_K:g} x H {H:.1f} m), cap 15 m = {d:.1f} m"
        pr = march(g, r)
        vmem = g["back_mem"] - g["front"]
        D = np.maximum(np.minimum(d, pr["Dcap"]), vmem)
        backv = g["front"] + D
        segs = segments_back(backv)

        cap_back = g["front"] + np.maximum(pr["Dcap"], vmem)

        bk = np.zeros(g["nb"])
        for b0, b1, _ in segs:
            bk[b0:b1] = float(np.median(backv[b0:b1]))
        bk = np.minimum(bk, cap_back); bk = np.maximum(bk, g["back_mem"])

        cuts = [0]
        for b in range(1, g["nb"]):
            if abs(g["front"][b] - g["front"][b - 1]) > 0.05 or abs(bk[b] - bk[b - 1]) > 0.05 or abs(g["top"][b] - g["top"][b - 1]) > 0.05:
                cuts.append(b)
        cuts.append(g["nb"])
        parts = []; caps = sorted({w for w, dc in zip(pr["why"], pr["Dcap"]) if w and dc < d})
        Lr = F["L"]
        ints = []
        for k in range(len(cuts) - 1):
            b0, b1 = cuts[k], cuts[k + 1]; u0 = b0 * UB; u1 = min(b1 * UB, Lr)
            if u1 - u0 < 0.05:
                continue
            ints.append(dict(u0=u0, u1=u1, f=float(g["front"][b0]), bm=float(np.min(g["back_mem"][b0:b1])), bk=float(np.min(bk[b0:b1])),
                             top=float(g["top"][b0]), zb=float(np.min(g["zb"][b0:b1]))))

        changed = True
        while changed and len(ints) > 1:
            changed = False
            for k, it in enumerate(ints):
                if it["u1"] - it["u0"] < 0.45:
                    nb_ = [j for j in (k - 1, k + 1) if 0 <= j < len(ints)]
                    j = min(nb_, key=lambda j: abs(ints[j]["f"] - it["f"]))
                    J = ints[j]; J["u0"] = min(J["u0"], it["u0"]); J["u1"] = max(J["u1"], it["u1"]); J["f"] = min(J["f"], it["f"]); J["bm"] = max(J["bm"], it["bm"])
                    J["top"] = max(J["top"], it["top"]); J["zb"] = min(J["zb"], it["zb"]); ints.pop(k); changed = True; break
        st_all = []
        gid = max(ms, key=lambda m: m.L).id
        for k, it in enumerate(ints):
            f = it["f"]; bm = max(it["bm"], f + 0.05); bkv = max(it["bk"], bm)
            parts.append(box_part(F, it["u0"], it["u1"], f, bm, it["zb"], it["top"], f"{gid}_obs{k}", provenance="observed",
                                  evidence=dict(src="gold facade slab / gold volume (unchanged position and top)")))
            if bkv - bm >= 0.3:
                ip = it["u0"], it["u1"]

                dep = bkv - bm; hist = []
                for itn in range(6):
                    q = to_xy(F, [[ip[0], bm], [ip[1], bm], [ip[1], bm + dep], [ip[0], bm + dep]])
                    zg = S.ground_z(q); zbi = it["zb"] if zg is None else min(it["zb"], zg - 0.03)
                    qf = to_xy(F, [[ip[0], f], [ip[1], f], [ip[1], bm + dep], [ip[0], bm + dep]])
                    hit, thr, nfr, occ = S.vc.evidence(("prism", qf, zbi, it["top"])); n_ = hit + thr; st = thr / n_ if n_ else 0.0; hist.append(round(st, 2))
                    if n_ < 50 or st <= 0.40:
                        break
                    nd = dep * 0.7
                    if nd >= dep - 1e-6:
                        break
                    dep = nd
                st_all.append(hist)
                if dep >= 0.3:
                    parts.append(box_part(F, ip[0], ip[1], bm, bm + dep, zbi, it["top"], f"{gid}_inf{k}", provenance="inferred",
                                          evidence=dict(kind=kind, basis=basis, depth_m=round(float(bm + dep - f), 2), see_through=hist,
                                                        capped_by=caps)))
                    it["bk"] = bm + dep
                else:
                    it["bk"] = bm
            else:
                it["bk"] = bm
        for k, (m, dl, v0) in enumerate(g["side"]):
            uv = to_uv(F, m.xy)
            parts.append(box_part(F, uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max(), m.zb, m.top, f"{gid}_side{k}", provenance="observed",
                                  evidence=dict(src=f"gold facade slab {m.id} (side wall, unchanged)")))

        arcade = None
        piers = []
        for m, _, _ in g["side"]:
            uv = to_uv(F, m.xy); b = int(np.clip(float(uv[:, 0].mean()) / UB, 0, g["nb"] - 1))
            if uv[:, 1].min() < g["front"][b] - 1.0:
                piers.append((uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), m))
        if len(piers) >= 2:
            pu0 = min(p[0] for p in piers); pu1 = max(p[1] for p in piers); pv0 = float(np.median([p[2] for p in piers]))
            b0, b1 = int(np.clip(pu0 / UB, 0, g["nb"] - 1)), int(np.clip(math.ceil(pu1 / UB), 1, g["nb"]))
            frec = float(np.median(g["front"][b0:b1])); zbase = float(np.min(g["zb"][b0:b1])); ztop = float(np.min(g["top"][b0:b1]))
            ctr = to_xy(F, [[(pu0 + pu1) / 2, pv0]])[0]; idx = S.bt.query_ball_point(ctr, r=(pu1 - pu0) / 2 + 1.0)
            if idx and frec - pv0 >= 1.0:
                Q = S.B[idx]; uv = to_uv(F, Q[:, :2]); k = (uv[:, 0] >= pu0) & (uv[:, 0] <= pu1) & (uv[:, 1] >= pv0 - 0.3) & (uv[:, 1] <= pv0 + 0.7) & (Q[:, 2] > zbase + 0.5) & (Q[:, 2] < ztop + 1)
                for p in piers:
                    k &= ~((uv[:, 0] >= p[0] - 0.3) & (uv[:, 0] <= p[1] + 0.3))
                hz = np.histogram(Q[k, 2] - zbase, bins=np.arange(0, ztop - zbase + 1.0, 1.0))[0] if k.sum() else None
                if k.sum() >= 100:
                    za = float(np.percentile(Q[k, 2], 5))
                    if za > zbase + 2.2 and za < ztop - 2.0:
                        arcade = dict(u0=round(float(pu0), 3), u1=round(float(pu1), 3), v0=round(pv0, 3), v1=round(frec, 3), z_a=round(za, 2), top=round(ztop, 2), n_pts=int(k.sum()),
                                      piers=[p[3].id for p in piers])
                        parts.append(box_part(F, pu0, pu1, pv0, frec, za, ztop, f"{gid}_arcade_upper", provenance="observed",
                                              evidence=dict(src=f"building LiDAR returns on the pier-front plane above {za:.2f} m ({int(k.sum())} pts): upper floors over the arcade walkway",
                                                            piers=[p[3].id for p in piers])))
        parts, trim_log = trim(parts, r, F)

        env_hist = []
        for itn in range(8):
            env = envelope(parts); hit, thr, nfr, occ = S.vc.evidence(("box", np.array(env["center"], float), np.array(env["size"], float), np.array(env["R"], float)))
            n_ = hit + thr; st = thr / n_ if n_ else 0.0; env_hist.append(round(st, 2))
            if n_ < 50 or st <= 0.50 or not any(p["provenance"] == "inferred" for p in parts):
                break
            np_ = []
            for p in parts:
                if p["provenance"] == "inferred":
                    d0 = p["size"][1]; d1 = max(d0 * 0.7, min(d0, 3.0))
                    c = np.asarray(p["center"]); c[:2] -= F["n"] * (d0 - d1) / 2
                    p = dict(p, center=c.tolist(), size=[p["size"][0], d1, p["size"][2]])
                    p["evidence"] = dict(p["evidence"], depth_m=round(float(p["evidence"]["depth_m"] - (d0 - d1)), 2), shrunk_for_envelope_see_through=True)
                    if d1 < 1.0:
                        continue
                np_.append(p)
            parts = np_

        for k, it in enumerate(ints):
            ip = [p for p in parts if p["name"] == f"{gid}_inf{k}" or p["name"].startswith(f"{gid}_inf{k}_n")]
            it["bk"] = (max(it["bm"], it["f"] + 0.05) + max(q["size"][1] for q in ip)) if ip else max(it["bm"], it["f"] + 0.05)
        dmax_ = max(it["bk"] - it["f"] for it in ints)
        if False and env_hist and env_hist[-1] > 0.50:

            for m in ms:
                S.paint(S.claim, m.xy, r)
            rep["groups"].append(dict(id=gid, members=[m.id for m in ms], kind="kept_unchanged", basis=f"merged envelope see-through {env_hist} > 0.50 (AD card e) -> merge reverted, gold members kept",
                                      depth_max=None, H=round(H, 1), L=round(F["L"], 1), caps=caps))
            continue
        _wn = [w_ for w_ in pr["why"] if w_]
        if len(ms) == 1 and ms[0].thin and _wn and sum(w_ == "free_near" for w_ in _wn) >= 0.5 * len(_wn):

            S.paint(S.claim, ms[0].xy, r); RECAT[ms[0].i] = "wall"
            rep["groups"].append(dict(id=ms[0].id, members=[ms[0].id], kind="recat_wall_seethrough", basis="dense LiDAR see-through <= 1 m behind the slab on most bins: not a building",
                                      depth_max=round(ms[0].W, 2), H=round(ms[0].h, 1), L=round(ms[0].L, 1)))
            continue
        if len(ms) == 1 and ms[0].thin and ms[0].h <= 3.0:

            S.paint(S.claim, ms[0].xy, r); RECAT[ms[0].i] = "wall"
            rep["groups"].append(dict(id=ms[0].id, members=[ms[0].id], kind="recat_wall", basis=f"thin ({ms[0].W:.2f} m) and low ({ms[0].h:.1f} m <= 3 m): wall / fence, not a building",
                                      depth_max=round(ms[0].W, 2), H=round(ms[0].h, 1), L=round(ms[0].L, 1)))
            continue
        if len(ms) == 1 and (dmax_ < 1.5 or not any(p["provenance"] == "inferred" for p in parts)):

            S.paint(S.claim, ms[0].xy, r)
            wc = {}
            for w_ in pr["why"]:
                wc[w_ or "none"] = wc.get(w_ or "none", 0) + 1
            rep["groups"].append(dict(id=ms[0].id, members=[ms[0].id], kind="kept_unchanged", basis=f"{kind}: target {d:.1f} m but only {dmax_:.2f} m possible (caps {caps}, envelope see-through {env_hist}) -> gold slab kept",
                                      depth_max=round(ms[0].W, 2), H=round(ms[0].h, 1), L=round(ms[0].L, 1), caps=caps, why_bins=wc, dcap_p50=round(float(np.median(pr["Dcap"])), 2),
                                      stopped_by={mem[w].id if w in mem else str(w): c for w, c in pr["nbr"].items()}, trimmed=trim_log))
            if pr["nbr"] and ms[0].thin:
                ABSORB.append((r, g, pr, len(rep["groups"]) - 1))
            continue

        for it in ints:
            q = to_xy(F, [[it["u0"], it["f"]], [it["u1"], it["f"]], [it["u1"], it["bk"]], [it["u0"], it["bk"]]]); S.paint(S.claim, q, r)
        for p in parts:
            if p["provenance"] == "inferred":
                q, z0, z1 = _rect(np.asarray(p["center"], float), np.asarray(p["size"], float), np.asarray(p["R"], float)); DONE.append((r, q, z0, z1, gid))
        base = mem[max(g["ms"], key=lambda m: m.L).i].o
        no = {k: v for k, v in base.items() if k not in ("poly", "height", "thickness", "parts", "boxes")}
        no["id"] = gid; no["category"] = "building"; no["kind"] = "static"; no["parts"] = parts; no["boxes"] = [envelope(parts)]
        pv = base.get("provenance"); pv = dict(pv) if isinstance(pv, dict) else ({"facade": pv} if pv else {})
        dmax = max(it["bk"] - it["f"] for it in ints)
        pv["merge_v3"] = dict(members=[m.id for m in ms], n_members=len(ms), tool="gold_v2_bld v3_build.py",
                              member_records=[{k: v for k, v in m.o.items() if k in ("id", "category", "poly", "height", "thickness", "provenance", "source_ids", "source_label_ids", "label_instance_ids")} for m in ms])
        pv["shape_v3"] = dict(kind=kind, basis=basis, depth_target_m=round(d, 2), depth_max_m=round(float(dmax), 2), capped_by=caps, front_side=F["face"],
                              frame=dict(o=F["o"].tolist(), u=F["u"].tolist(), n_in=F["n"].tolist(), L=round(F["L"], 3)),
                              intervals=[{k: round(float(v), 3) for k, v in it.items()} for it in ints], see_through=st_all, arcade=arcade, envelope_see_through=env_hist, trimmed=trim_log,
                              rule="v2: observed > side wall > same street > max(6 m, 0.5 H) cap 15 m; caps neighbours / roads / people / objects / LiDAR free space (>40 m: >=3 frames)")
        no["provenance"] = pv

        chunks = [parts]
        if env_hist and env_hist[-1] > 0.50 and len(parts) > 1:
            import re as _re
            units = {}
            for p in parts:
                mm = _re.match(rf"^{_re.escape(gid)}_(obs|inf)(\d+)", p["name"])
                key_ = ("i", int(mm.group(2))) if mm else ("x", p["name"])
                units.setdefault(key_, []).append(p)
            ul = sorted(units.values(), key=lambda U: float(np.mean([to_uv(F, [q["center"][:2]])[0, 0] for q in U])))
            chunks = [list(ul[0])]
            for U in ul[1:]:
                env = envelope(chunks[-1] + U); hit, thr, nfr, occ = S.vc.evidence(("box", np.array(env["center"], float), np.array(env["size"], float), np.array(env["R"], float)))
                n_ = hit + thr
                if n_ < 50 or thr / n_ <= 0.50:
                    chunks[-1] = chunks[-1] + U
                else:
                    chunks.append(list(U))
        if len(chunks) == 1:
            newobj[r] = no
        else:
            lst = []
            for j, ch_ in enumerate(chunks):
                nj = json.loads(json.dumps(no, default=float)); nj["id"] = gid if j == 0 else f"{gid}_b{j}"; nj["parts"] = ch_; nj["boxes"] = [envelope(ch_)]
                nj["provenance"]["shape_v3"]["split_for_envelope"] = dict(n_chunks=len(chunks), chunk=j, merged_envelope_see_through=env_hist[-1],
                                                                         rule="merged envelope see-through > 0.50 (AD card e) -> split along the facade into consecutive chunks")
                lst.append(nj)
            newobj[r] = lst
        rep["groups"].append(dict(id=gid, members=[m.id for m in ms], kind=kind, basis=basis, target=round(d, 2), depth_max=round(float(dmax), 2), H=round(H, 1),
                                  L=round(F["L"], 1), caps=caps, n_obs_parts=sum(p["provenance"] == "observed" for p in parts),
                                  n_inf_parts=sum(p["provenance"] == "inferred" for p in parts), dcam=round(F["dcam"], 1),
                                  stopped_by={mem[w].id if w in mem else str(w): c for w, c in pr["nbr"].items()}))
    for r, g in G.items():
        if g.get("pier_of"):
            rep["groups"].append(dict(id=g["ms"][0].id, members=[g["ms"][0].id], kind="kept_pier", basis=f"pier in front of the recessed front of {g['pier_of']} (arcade element, not merged)",
                                      depth_max=round(g["ms"][0].W, 2), H=round(g["ms"][0].h, 1), L=round(g["ms"][0].L, 1)))
        elif g["keep"]:
            rep["groups"].append(dict(id=g["ms"][0].id, members=[g["ms"][0].id], kind="kept", basis=f"already a volume (W {g['ms'][0].W:.1f} m) or far (> 80 m)",
                                      depth_max=round(g["ms"][0].W, 2), H=round(g["ms"][0].h, 1), L=round(g["ms"][0].L, 1)))

    absorbed = set()
    for r, g, pr, gi_ in ABSORB:
        r2 = max(pr["nbr"], key=lambda w: pr["nbr"][w])
        tgt = newobj.get(r2)
        if tgt is None:
            rep["groups"][gi_]["absorb"] = "building behind is not a reshaped entity (kept gold volume) -> slab kept"; continue
        tl = tgt if isinstance(tgt, list) else [tgt]
        F = g["F"]; m0 = g["ms"][0]; nb_ = g["nb"]
        bins = [b for b in range(nb_) if pr["why"][b] == "neighbour"]
        if not bins:
            continue
        gap = float(np.median(pr["Dcap"][bins])); vm = float(np.median(g["back_mem"] - g["front"]))
        if gap > 3.0:
            rep["groups"][gi_]["absorb"] = f"building behind is {gap:.1f} m away (> 3 m) -> slab kept"; continue
        uv = to_uv(F, m0.xy); u0, u1 = float(uv[:, 0].min()), float(uv[:, 0].max()); f0, b0_ = float(uv[:, 1].min()), float(uv[:, 1].max())
        ub0, ub1 = max(u0, min(bins) * UB), min(u1, (max(bins) + 1) * UB)

        cxy = m0.c; tgt1 = min(tl, key=lambda e: float(np.linalg.norm(np.asarray(e["boxes"][0]["center"][:2]) - cxy)))
        gid2 = tgt1["id"]
        newp = [box_part(F, u0, u1, f0, b0_, m0.zb, m0.top, f"{gid2}_absorb_{m0.id}", provenance="observed", evidence=dict(src=f"gold facade slab {m0.id} (unchanged; absorbed: building {gid2} stands {gap:.2f} m behind it)"))]
        if gap >= 0.25 and ub1 - ub0 >= 0.5:
            fill = box_part(F, ub0, ub1, b0_, b0_ + gap + 0.1, m0.zb, m0.top, f"{gid2}_absorbfill_{m0.id}", provenance="inferred",
                            evidence=dict(kind="gap_to_building_behind", basis=f"{gap:.2f} m gap between facade slab {m0.id} and building {gid2} behind it", depth_m=round(gap + 0.1, 2)))
            fp, _ = trim([fill], r2, F); newp += fp
        tgt1["parts"] = tgt1["parts"] + newp; tgt1["boxes"] = [envelope(tgt1["parts"])]
        pv2 = tgt1.get("provenance") or {}; pv2.setdefault("absorbed_v3", []).append(dict(slab=m0.id, gap_m=round(gap, 2), member_record={k: v for k, v in m0.o.items() if k in ("id", "category", "poly", "height", "thickness", "provenance")}))
        tgt1["provenance"] = pv2; absorbed.add(m0.i)
        rep["groups"][gi_]["kind"] = "absorbed_into_neighbour"; rep["groups"][gi_]["absorb"] = f"into {gid2} (gap {gap:.2f} m)"

    drop = set(absorbed)
    for r, no in newobj.items():
        drop |= {m.i for m in G[r]["ms"]}
    out = json.loads(json.dumps(sc)); objs = []
    first = {min(m.i for m in G[r]["ms"]): r for r in newobj}
    for i, o in enumerate(out["objects"]):
        if i in RECAT:
            o["category"] = RECAT[i]; pv = o.get("provenance"); pv = dict(pv) if isinstance(pv, dict) else ({"facade": pv} if pv else {})
            pv["recat_v3"] = "building -> wall: thin (< 1.5 m) and <= 3 m tall (boundary wall / fence), geometry unchanged"; o["provenance"] = pv
        if i in first:
            nv = newobj[first[i]]
            objs.extend(nv if isinstance(nv, list) else [nv])
        if i in drop:
            continue
        objs.append(o)
    out["objects"] = objs
    json.dump(out, open(f"{a.out}/scene.json", "w"))
    rep["n_groups"] = len(G); rep["n_merged_groups"] = sum(1 for g in G.values() if len(g["ms"]) > 1)
    rep["n_buildings_out"] = sum(1 for o in objs if o.get("category") == "building")
    rep["secs"] = round(time.time() - t0, 1); rep["variant_e"] = E_LOG
    json.dump(rep, open(f"{a.out}/build_report.json", "w"), indent=1, default=float)
    print(a.key, "in", len(bl), "groups", len(G), "merged_groups", rep["n_merged_groups"], "out", rep["n_buildings_out"], "secs", rep["secs"], flush=True)

if __name__ == "__main__":
    main()

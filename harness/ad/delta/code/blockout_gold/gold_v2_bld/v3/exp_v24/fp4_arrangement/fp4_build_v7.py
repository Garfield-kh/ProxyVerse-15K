

import argparse, json, os, sys, time, math
F1 = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/fp1")
sys.path.insert(0, F1); sys.path.insert(0, f"{F1}/_pylib")
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/checks"))
import fp2_build_r10 as R
import fp3_build as F3
import numpy as np, cv2
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from shapely.geometry import Polygon, Point, LineString, MultiPolygon, box as sbox
from shapely.strtree import STRtree
from shapely.ops import unary_union, polygonize
from shapely.geometry.polygon import orient
EZ, GS = R.EZ, R.GS
F3.BITE_MAX = float(os.environ.get("FP4_BITE", 1.5))
P, GB, GSD = R.P, R.GB, R.GSD
E = lambda k, d: float(os.environ.get(k, d))
W_BASE, W_G2, W_R10, W_OSM, W_SH, W_FAC, W_FREE = E("FP4_BASE", -0.4), E("FP4_G2", 1.0), E("FP4_R10", 2.0), E("FP4_OSM", 0.6), E("FP4_SH", 0.5), E("FP4_FAC", 3.0), E("FP4_FREE", -1.0)
W_HARD, W_SOFTHARD = -1000.0, E("FP4_OBS", -20.0); W_FREEIN = E("FP4_FREEIN", 0.0)
LAM, MU = E("FP4_LAM", 0.5), E("FP4_MU", 2.5)
SNAP_DEG, MERGE_OFF = E("FP4_SNAP", 15.0), E("FP4_MOFF", 1.0)
HMERGE = E("FP4_HMERGE", 3.0); OSM_NEAR = E("FP4_OSMNEAR", 15.0); SUPD = E("FP4_SUPD", 6.0); THINW = E("FP4_THINW", 4.0); SIMP = E("FP4_SIMP", 0.8); SLABW = E("FP4_SLABW", 4.0); OPENR = E("FP4_OPENR", 0.4); FAC_NEAR = E("FP4_FACNEAR", 4.0); MINPART = E("FP4_MINPART", 20.0); SUPP = E("FP4_SUPP", 0.3)
SRCW = dict(road=100.0, lidar=4.0, osm=2.0, g2=1.5, r10=1.0, shadow=0.5, forb=100.0)

def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d

def ang(d):
    return math.degrees(math.atan2(d[1], d[0])) % 180.0

def segs_of_poly(pg, src, minlen=0.5):
    out = []
    for g in getattr(pg, "geoms", [pg]):
        if not hasattr(g, "exterior") or g.is_empty:
            continue
        for ring in [g.exterior] + list(g.interiors):
            q = np.asarray(ring.coords)[:, :2]
            for a, b in zip(q[:-1], q[1:]):
                if np.hypot(*(b - a)) >= minlen:
                    out.append(dict(p=a.copy(), q=b.copy(), src=src))
    return out

def lidar_facades(LD):

    m = LD.Vh >= 2.0; X = LD.V[m]
    if len(X) < 50:
        return []
    vk = np.floor(X[:, :2] / 0.2).astype(np.int64); _, ui, inv = np.unique(vk, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel(); zt = np.full(len(ui), -1e9); np.maximum.at(zt, inv, X[:, 2]); Y = X[ui, :2]; hgt = zt - LD.ground(Y)
    if len(Y) < 50:
        return []
    T = cKDTree(Y); dd, nb = T.query(Y, k=12)
    Q = Y[nb] - Y[nb].mean(1, keepdims=True); C = np.einsum("nki,nkj->nij", Q, Q) / 12.0; w, V = np.linalg.eigh(C)
    lin = (w[:, 0] / np.maximum(w[:, 1], 1e-9) < 0.15) & (dd[:, -1] < 2.5)
    t = V[:, :, 1]; th = np.degrees(np.arctan2(t[:, 1], t[:, 0])) % 180.0; nr = np.c_[-t[:, 1], t[:, 0]]

    from scipy.sparse.csgraph import connected_components
    ii = np.repeat(np.arange(len(Y)), nb.shape[1]); jj = nb.ravel(); dv = dd.ravel()
    ok = lin[ii] & lin[jj] & (dv <= 1.5) & (ii != jj)
    ii, jj = ii[ok], jj[ok]
    dth = np.abs((th[ii] - th[jj] + 90) % 180 - 90); off_ = np.abs(((Y[jj] - Y[ii]) * nr[ii]).sum(1))
    ok = (dth <= 8.0) & (off_ <= 0.25); ii, jj = ii[ok], jj[ok]
    G = csr_matrix((np.ones(len(ii)), (ii, jj)), shape=(len(Y), len(Y)))
    nc, cl = connected_components(G, directed=False)
    cnt = np.bincount(cl, minlength=nc); out = []
    for c_ in np.nonzero(cnt >= 20)[0]:
        sel = np.nonzero(cl == c_)[0]
        P_ = Y[sel]; c = P_.mean(0); ww, VV = np.linalg.eigh(np.cov((P_ - c).T)); tt = VV[:, 1]
        inl = np.abs((P_ - c) @ np.array([-tt[1], tt[0]])) <= 0.3
        if inl.mean() < 0.6:
            continue
        sel = sel[inl]; P_ = P_[inl]; c = P_.mean(0); ww, VV = np.linalg.eigh(np.cov((P_ - c).T)); tt = VV[:, 1]
        al = (P_ - c) @ tt; o = np.argsort(al); al = al[o]; hh = hgt[sel][o]
        brk = np.nonzero(np.diff(al) > 1.5)[0]; st = np.r_[0, brk + 1]; en = np.r_[brk + 1, len(al)]
        for s0, e0 in zip(st, en):
            if e0 - s0 < 20:
                continue
            a0, a1 = al[s0], al[e0 - 1]
            if a1 - a0 < 4.0:
                continue
            cov = len(np.unique(np.floor((al[s0:e0] - a0) / 0.5))) * 0.5 / max(a1 - a0, 0.5)
            top = float(np.percentile(hh[s0:e0], 95))
            if cov < 0.35 or top < 3.5:
                continue
            out.append(dict(p=c + tt * a0, q=c + tt * a1, src="lidar", top=top, npts=int(e0 - s0), cov=round(cov, 2)))
    return out

def outward(seg, cams):
    p, q = seg["p"], seg["q"]; m = (p + q) / 2; t = (q - p) / max(np.hypot(*(q - p)), 1e-9); nn = np.array([-t[1], t[0]])
    d = np.linalg.norm(cams[:, :2] - m, axis=1); near = cams[np.argsort(d)[:10], :2].mean(0)
    return nn if (near - m) @ nn > 0 else -nn

def regularise(segs, ref_segs):

    if not segs:
        return segs
    rm = np.array([(s["p"] + s["q"]) / 2 for s in ref_segs]) if ref_segs else np.zeros((0, 2))
    rl = np.array([np.hypot(*(s["q"] - s["p"])) for s in ref_segs]) if ref_segs else np.zeros(0)
    ra = np.radians([ang(s["q"] - s["p"]) for s in ref_segs]) if ref_segs else np.zeros(0)
    RT = cKDTree(rm) if len(rm) else None
    for s in segs:
        L = np.hypot(*(s["q"] - s["p"])); s["L"] = L
        if s["src"] in ("road", "forb") or RT is None or L < 1e-6:
            s["th"] = ang(s["q"] - s["p"]); continue
        m = (s["p"] + s["q"]) / 2; ii = RT.query_ball_point(m, r=40.0)
        th = ang(s["q"] - s["p"])
        if ii:
            w = rl[ii]; t4 = 4 * ra[ii]; dom = math.degrees(math.atan2((w * np.sin(t4)).sum(), (w * np.cos(t4)).sum()) / 4.0) % 90.0
            for cand in (dom, dom + 90.0):
                if R.angd(th, cand) <= SNAP_DEG:
                    t = np.array([math.cos(math.radians(cand)), math.sin(math.radians(cand))])
                    if t @ (s["q"] - s["p"]) < 0:
                        t = -t
                    s["p"], s["q"] = m - t * L / 2, m + t * L / 2; th = cand % 180.0; s["snapped"] = True; break
        s["th"] = th

    groups = {}
    for i, s in enumerate(segs):
        groups.setdefault(int(round(s["th"] * 2)) % 360, []).append(i)
    for g, ids in groups.items():
        th = math.radians(g / 2.0); t = np.array([math.cos(th), math.sin(th)]); nn = np.array([-t[1], t[0]])
        off = np.array([((segs[i]["p"] + segs[i]["q"]) / 2) @ nn for i in ids]); o = np.argsort(off)
        cl = [[ids[o[0]]]]; last = off[o[0]]
        for k in o[1:]:
            if off[k] - last <= MERGE_OFF:
                cl[-1].append(ids[k])
            else:
                cl.append([ids[k]])
            last = off[k]
        for c in cl:
            if len(c) < 2:
                continue
            w = np.array([SRCW.get(segs[i]["src"], 1.0) * max(segs[i]["L"], 0.5) for i in c])
            hard = [i for i in c if segs[i]["src"] in ("road", "forb")]
            if hard:
                continue
            oc = np.array([((segs[i]["p"] + segs[i]["q"]) / 2) @ nn for i in c]); tgt = float((w * oc).sum() / w.sum())
            for i, oi in zip(c, oc):
                segs[i]["p"] = segs[i]["p"] + nn * (tgt - oi); segs[i]["q"] = segs[i]["q"] + nn * (tgt - oi)
    return segs

def mincut(src_cap, snk_cap, ei, ej, ew, scale=100.0):

    n = len(src_cap); S, T = n, n + 1
    rows = np.r_[np.full(n, S), np.arange(n), ei, ej]; cols = np.r_[np.arange(n), np.full(n, T), ej, ei]
    cap = np.r_[src_cap, snk_cap, ew, ew]; cap = np.round(np.maximum(cap, 0) * scale).astype(np.int64)
    ok = cap > 0; rows, cols, cap = rows[ok], cols[ok], cap[ok]
    if cap.max(initial=0) > 2 ** 31 - 1:
        cap = np.minimum(cap, 2 ** 31 - 1)
    G = csr_matrix((cap.astype(np.int32), (rows, cols)), shape=(n + 2, n + 2))
    G.sum_duplicates(); G = G.astype(np.int32)
    fl = maximum_flow(G, S, T, method="dinic").flow
    res = (G - fl).tocsr(); res.data[res.data < 0] = 0; res.eliminate_zeros()
    reach = breadth_first_order(res, S, directed=True, return_predecessors=False)
    lab = np.zeros(n, bool); r_ = reach[reach < n]; lab[r_] = True
    return lab

def split_holes(g, HT, HARD, big_a=60.0):

    pieces = [g]
    for _ in range(8):
        nxt = []; changed = False
        for h in pieces:
            if h.geom_type != "Polygon" or not len(h.interiors):
                nxt.append(h); continue
            def must(ii):
                P_ = Polygon(ii)
                if P_.area >= big_a:
                    return True
                if HT is not None:
                    return any(HARD[j].intersects(P_) for j in HT.query(P_))
                return False
            big = [ii for ii in h.interiors if must(ii)]
            hh = Polygon(h.exterior, big) if big else Polygon(h.exterior)
            if not big:
                nxt.append(hh); continue
            changed = True
            c_ = Polygon(big[0]).centroid; Lo, Wo, u, v, cc = GS.obb(np.asarray(hh.exterior.coords)[:-1])
            bb = hh.bounds; Rr = 2 * math.hypot(bb[2] - bb[0], bb[3] - bb[1]); cpt = np.array([c_.x, c_.y])
            half1 = Polygon([cpt - u * Rr, cpt + u * Rr, cpt + u * Rr + v * Rr, cpt - u * Rr + v * Rr])
            for sub in (hh.intersection(half1), hh.difference(half1)):
                for s2 in getattr(sub, "geoms", [sub]):
                    if s2.geom_type == "Polygon" and s2.area >= 1:
                        nxt.append(s2)
        pieces = nxt
        if not changed:
            break
    return [p for p in pieces if p.geom_type == "Polygon" and not len(p.interiors)] + [Polygon(p.exterior) for p in pieces if p.geom_type == "Polygon" and len(p.interiors)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); K = a.key; tm = {}
    sc = jl(a.src); objs = sc["objects"]; VOTES = (jl(R.VOTEF, {}) or {}).get(K, {})
    LD = R.Lidar(K, sc); tm["lidar"] = round(time.time() - t0, 1)
    Gp = np.load(f"{GSD}/v2far/_adref/{K}/ground.npz")["G"][:, :3].astype(np.float64); GT_ = cKDTree(Gp[:, :2])
    bp = [q for o in objs if o.get("category") == "building" for q, _, _ in F3.rects_of(o)]
    G2P = []; g2src = ""
    try:
        pk_ = (jl(f"{GB}/v3/_pick/PICK.json", {}) or {}).get(K, {})
        g2src = pk_["bld"] if pk_.get("src") not in (None, "blocked") and pk_.get("bld") else (jl(f"{P}/blockout/lowcost_v21/ds_loop_v22/gold121.json", {}) or {}).get(K, {}).get("gold", "")
        for o in (jl(g2src, {}) or {}).get("objects", []):
            if str(o.get("category", "")).lower() in ("building", "house") and not any(w in F3.lab_of(o) for w in F3.SMALLKEEP) and VOTES.get(str(o.get("id"))) not in ("wall", "other"):
                rs = F3.rects_of(o); pg = F3.poly_of(rs)
                if not pg.is_empty:
                    G2P.append((pg, max([z1 for _, _, z1 in rs] or [0]), rs))
    except Exception as ex:
        g2src = "err " + repr(ex)[:80]

    Z0 = EZ.Zone(K); allq = np.concatenate([np.asarray(q)[:, :2] for q in bp] + [np.asarray(r_[0].exterior.coords)[:, :2] if r_[0].geom_type == "Polygon" else np.asarray(r_[0].convex_hull.exterior.coords) for r_ in G2P] + [Z0.lo[None], Z0.hi[None]])
    Z = EZ.Zone(K, bld_polys=bp, lo=np.minimum(Z0.lo, allq.min(0) - 30), hi=np.maximum(Z0.hi, allq.max(0) + 30)); res = Z.res; pa = res * res; del Z0
    def zfill(Rr, q, val=1):
        cv2.fillPoly(Rr, [Z.pix(np.asarray(q, float)[:, :2])], int(val), shift=3)
    def zfill_pg(Rr, pg, val=1):
        for g in getattr(pg, "geoms", [pg]):
            if hasattr(g, "exterior") and not g.is_empty:
                zfill(Rr, np.asarray(g.exterior.coords), val)
                for h_ in g.interiors:
                    zfill(Rr, np.asarray(h_.coords), 0)
    GCOV = np.zeros(Z.n, np.uint8); gij = np.floor((Gp[:, :2] - Z.lo) / res).astype(int)
    okg = (gij >= 0).all(1) & (gij[:, 0] < Z.n[0]) & (gij[:, 1] < Z.n[1]); GCOV[gij[okg, 0], gij[okg, 1]] = 1
    GCOV = cv2.dilate(GCOV, np.ones((41, 41), np.uint8))

    keep, units = [], []
    for o in objs:
        if o.get("category") != "building":
            keep.append(o); continue
        lab = F3.lab_of(o); vote = VOTES.get(str(o.get("id")))
        pv = o.get("provenance") if isinstance(o.get("provenance"), dict) else {}
        if vote == "other" or (any(w in lab for w in F3.SMALLKEEP) and not pv.get("fp1")):
            keep.append(o); continue
        units.append(o)

    FORB = ((Z.road > 0) | (Z.corr > 0)).astype(np.uint8)
    cams = np.array([np.asarray(fr["c2w"], float)[:3, 3] for fr in sc.get("frames") or []])
    hw = max(4.0, float(getattr(Z, "road_hw", 4.0) or 4.0))
    if len(cams) >= 4:
        for e0, e1 in ((cams[-4, :2], cams[-1, :2]), (cams[3, :2], cams[0, :2])):
            d = e1 - e0
            if np.linalg.norm(d) > 0.5:
                d = d / np.linalg.norm(d); nn = np.array([-d[1], d[0]])
                zfill(FORB, [e1 + nn * hw, e1 - nn * hw, e1 + d * 250 - nn * hw, e1 + d * 250 + nn * hw])

    cpz = np.asarray(getattr(Z, "cp", []), float)
    if len(cpz) >= 6:
        for e0, e1 in ((cpz[-6], cpz[-1]), (cpz[5], cpz[0])):
            d = e1 - e0
            if np.linalg.norm(d) > 0.5:
                d = d / np.linalg.norm(d); nn = np.array([-d[1], d[0]])
                zfill(FORB, [e1 + nn * hw, e1 - nn * hw, e1 + d * 250 - nn * hw, e1 + d * 250 + nn * hw])

    inp = jl(f"{GSD}/gold_new/rounds/pre121_b/{K}/inputs.json", {}) or {}
    obst = [("base", o) for o in keep] + [(lay, o) for lay in ("vt", "ot") for o in ((jl(inp.get(lay) or "", {}) or {}).get("objects", []))]
    OBS = np.zeros(Z.n, np.uint8); HARD = []; n_obst = 0; OBSRC = []
    for lay, o in obst:
        c = str(o.get("category", "")).lower()
        if c == "building" and lay != "base":
            continue
        if any(g_ in c for g_ in GS.GROUNDC) or c in ("marking",) or "tree" in c or "palm" in c:
            continue
        if o.get("kind") == "human" or c in ("person", "pedestrian"):
            for bx in (o.get("boxes") or []):
                try:
                    q = EZ.part_rect(bx)[0]; zfill(OBS, q); HARD.append(Polygon(q).buffer(0))
                except Exception:
                    pass
            n_obst += 1; continue
        if o.get("kind") == "dynamic" or c in ("rider",):
            continue
        for q, z0, z1 in F3.rects_of(o) if (o.get("parts") or "poly" in o) else [(EZ.part_rect(b)[0], 0, 0) for b in (o.get("boxes") or [])[:1]]:
            try:
                zfill(OBS, q); HARD.append(Polygon(q).buffer(0)); n_obst += 1; OBSRC.append((lay, str(o.get('id')), c, Polygon(q).buffer(0)))
            except Exception:
                pass
    TRS = {}
    for lay, o in obst:
        c = str(o.get("category", "")).lower()
        if "tree" in c or "palm" in c:
            TRS[str(o.get("id"))] = o
    for o in TRS.values():
        pts = [p for p in (o.get("parts") or []) if "center" in p]
        cyl = [p for p in pts if p.get("shape") == "cyl" and max(p["size"][0], p["size"][1]) <= 1.2]
        for p in cyl + ([] if cyl else (o.get("boxes") or [])[:1]):
            cc = np.asarray(p["center"], float); r_ = 0.8; pg = Point(cc[0], cc[1]).buffer(r_); HARD.append(pg); zfill(OBS, np.asarray(pg.exterior.coords))
    TRJ = np.zeros(Z.n, np.uint8); n_trj = 0
    try:
        import traj_replay_check as TRC
        boxes, _, _ = TRC.load_tracks(K)
        for (f, tid, cat, cls, mv, c, Rm, sz) in boxes:
            u = Rm[:2, 0] * sz[0] / 2; v = Rm[:2, 1] * sz[1] / 2; cc = c[:2]
            zfill(TRJ, [cc + u + v, cc - u + v, cc - u - v, cc + u - v]); n_trj += 1
    except Exception as ex:
        print("traj skipped", repr(ex)[:120])
    if TRJ.any():
        cs, _ = cv2.findContours(TRJ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cn in cs:
            if len(cn) >= 3:
                q = Z.lo + (cn[:, 0, ::-1].astype(float) + 0.5) * res; pg = Polygon(q).buffer(res / 2, join_style=2)
                if pg.is_valid and not pg.is_empty:
                    HARD.append(pg)
    HARD = [h for h in HARD if not h.is_empty and h.is_valid]; HT = STRtree(HARD) if HARD else None
    tm["hard"] = round(time.time() - t0, 1)

    R10T = [(F3.poly_of(F3.rects_of(o)), max([z1 for _, _, z1 in F3.rects_of(o)] or [0]), None) for o in units]; R10T = [t for t in R10T if not t[0].is_empty]
    R10P = [t[0] for t in R10T]
    OSM = []; rep_osm = None
    if K.startswith("nuscenes") and int(os.environ.get("FP4_USEOSM", 1)):
        try:
            import nusc_xf
            B_, _ = nusc_xf.load_osm(K, pad=120, refined=True)
            OSM = [Polygon(b).buffer(0) for b in B_ if len(b) >= 3]; OSM = [p for p in OSM if p.area > 4]
            rx = nusc_xf.refine(K); rep_osm = dict(n=len(OSM), accepted=rx.get("accepted"), mode=rx.get("mode"))
        except Exception as ex:
            print("OSM skipped", ex); OSM = []

    fac = lidar_facades(LD)
    ras = lambda: np.zeros(Z.n, np.uint8)
    RG2, RR10, ROSM, RSH, RFAC = ras(), ras(), ras(), ras(), ras()
    for pg, _, _ in G2P:
        zfill_pg(RG2, pg)
    for pg in R10P:
        zfill_pg(RR10, pg)
    vij = np.floor((LD.V[LD.Vh >= 2.0, :2] - Z.lo) / res).astype(int); okv = (vij >= 0).all(1) & (vij[:, 0] < Z.n[0]) & (vij[:, 1] < Z.n[1])
    VC = np.zeros(Z.n, np.int32); np.add.at(VC, (vij[okv, 0], vij[okv, 1]), 1); RFAC[VC >= 2] = 1
    seen = ((RG2 > 0) | (RR10 > 0)).astype(np.uint8)
    dseen = cv2.distanceTransform((1 - seen).astype(np.uint8), cv2.DIST_L2, 5) * res
    for pg in OSM:
        zfill_pg(ROSM, pg)
    ROSM &= ((dseen <= OSM_NEAR) & (GCOV > 0)).astype(np.uint8)

    dev_ = cv2.distanceTransform((1 - (seen | ROSM)).astype(np.uint8), cv2.DIST_L2, 5) * res
    def near_ev(p, q):
        ss = np.linspace(p, q, 5); ij = np.clip(Z.ij(ss), 0, np.array(Z.n) - 1); return float(np.median(dev_[ij[:, 0], ij[:, 1]])) <= FAC_NEAR
    fac = [s_ for s_ in fac if near_ev(s_['p'], s_['q'])]
    hs_ = [max(z1 for _, _, z1 in F3.rects_of(o)) - min(z0 for _, _, z0 in F3.rects_of(o)) for o in units if F3.rects_of(o)]
    hmed = float(np.median(hs_)) if hs_ else 0.0
    A_ = jl(f"{GSD}/v2far/_adref/{K}/adref.json", {}) or {}; ms = str(A_.get("map_source", "")).lower()
    ct = "singapore" if "singapore" in ms else ("downtown" if hmed >= 12.0 else "suburban")
    KD = R.KNNDepth()
    shadows = []
    def add_shadow(p, q, nout, H, src):
        L = float(np.hypot(*(q - p))); m = (p + q) / 2
        ij = Z.ij(m); droad = float(Z.dist[min(max(ij[0], 0), Z.n[0] - 1), min(max(ij[1], 0), Z.n[1] - 1)])
        d, info = KD.query(ct, H, L, droad)
        nin = -nout; poly = Polygon([p, q, q + nin * d, p + nin * d])
        if poly.is_valid and poly.area > 1:
            shadows.append(dict(poly=poly, p=p, q=q, nin=nin, d=d, src=src, H=H)); zfill_pg(RSH, poly)
    for s in fac:
        s["nout"] = outward(s, LD.cam if len(LD.cam) else cams)
        add_shadow(s["p"], s["q"], s["nout"], s["top"], "lidar")

    FT = cKDTree(np.concatenate([np.linspace(s["p"], s["q"], max(2, int(np.hypot(*(s["q"] - s["p"])) / 0.5))) for s in fac])) if fac else None
    for pg, top_, rs in G2P + R10T:
        for g in getattr(pg, "geoms", [pg]):
            if not hasattr(g, "exterior") or g.area < 1:
                continue
            Lo, Wo, u, v, c = GS.obb(np.asarray(g.exterior.coords)[:-1])
            if Wo >= 3.0 or Lo < 3.0:
                continue
            p = c - u * Lo / 2; q = c + u * Lo / 2
            if FT is not None and FT.query((p + q) / 2)[0] <= 1.5:
                continue
            seg = dict(p=p, q=q); nout = outward(seg, LD.cam if len(LD.cam) else cams)
            p, q = p + nout * Wo / 2, q + nout * Wo / 2
            H = top_ - float(LD.ground(c[None])[0])
            add_shadow(p, q, nout, max(H, 3.0), "slab")
    tm["evidence"] = round(time.time() - t0, 1)

    ev = [p for p, _, _ in G2P] + R10P + [s["poly"] for s in shadows]
    if ROSM.any():
        cs, _ = cv2.findContours(ROSM, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cn in cs:
            if len(cn) >= 3:
                q = Z.lo + (cn[:, 0, ::-1].astype(float) + 0.5) * res; pg = Polygon(q).buffer(0)
                if pg.area > 4:
                    ev.append(pg)
    ev = [p.buffer(0) for p in ev if p is not None and not p.is_empty]
    rep = dict(key=K, src=a.src, rule=__doc__, weights=dict(base=W_BASE, g2=W_G2, r10=W_R10, osm=W_OSM, shadow=W_SH, fac=W_FAC, free=W_FREE, obs=W_SOFTHARD, lam=LAM, mu=MU),
               osm=rep_osm, g2src=g2src, city_type=ct, n_fac=len(fac), n_shadow=len(shadows), n_obst=n_obst, n_traj_boxes=n_trj, n_units_in=len(units))
    out_objs = list(keep)
    if not ev:
        sc["objects"] = out_objs; json.dump(sc, open(f"{a.out}/scene.json", "w")); rep["result"] = "no building evidence"
        json.dump(rep, open(f"{a.out}/build_report.json", "w"), indent=1, default=float); print(K, "no evidence"); return
    D = unary_union([p.buffer(2.0, join_style=2) for p in ev]).buffer(0)
    segs = []
    for pg, _, _ in G2P:
        segs += segs_of_poly(pg, "g2")
    for pg in R10P:
        segs += segs_of_poly(pg, "r10")
    for pg in OSM:
        if pg.intersects(D):
            segs += segs_of_poly(pg.intersection(D.buffer(5)), "osm")
    for s in fac:
        t = (s["q"] - s["p"]) / max(np.hypot(*(s["q"] - s["p"])), 1e-9)
        segs.append(dict(p=s["p"] - t * 2.0, q=s["q"] + t * 2.0, src="lidar"))
    for s in shadows:
        p, q, nin, d = s["p"], s["q"], s["nin"], s["d"]
        segs += [dict(p=p + nin * d, q=q + nin * d, src="shadow"), dict(p=p, q=p + nin * d, src="shadow"), dict(p=q, q=q + nin * d, src="shadow")]
    Dp = D.buffer(5)
    for q in Z.roads + Z.side:
        pg = Polygon(q).buffer(0)
        if pg.intersects(Dp):
            segs += segs_of_poly(pg.intersection(Dp), "road")
    cs, _ = cv2.findContours(FORB, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cn in cs:
        if len(cn) >= 3:
            q = Z.lo + (cn[:, 0, ::-1].astype(float) + 0.5) * res; pg = Polygon(q).buffer(0).simplify(0.4)
            if pg.intersects(Dp):
                segs += segs_of_poly(pg.intersection(Dp), "forb", minlen=1.0)

    if TRJ.any():
        cs, _ = cv2.findContours(TRJ, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cn in cs:
            if len(cn) >= 3:
                q = Z.lo + (cn[:, 0, ::-1].astype(float) + 0.5) * res; pg = Polygon(q).buffer(0).simplify(0.5)
                if pg.area > 2 and pg.intersects(Dp):
                    segs += segs_of_poly(pg.intersection(Dp), "forb", minlen=1.0)
    nseg0 = len(segs)
    FORBP = None
    cs, hi_ = cv2.findContours(FORB, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    fps = []
    H_ = hi_[0] if hi_ is not None else []
    c2xy = lambda cn: Z.lo + (cn[:, 0, ::-1].astype(float) + 0.5) * res
    for ci, (cn, hh_) in enumerate(zip(cs, H_)):
        if len(cn) >= 3 and hh_[3] < 0:
            pg = Polygon(c2xy(cn)).buffer(res / 2, join_style=2)
            holes = [Polygon(c2xy(cs[j])).buffer(-res / 2, join_style=2) for j in range(len(cs)) if H_[j][3] == ci and len(cs[j]) >= 3]
            holes = [h for h in holes if h.is_valid and not h.is_empty]
            if holes:
                pg = F3._safe(lambda: pg.difference(unary_union(holes)), pg)
            if pg.is_valid and pg.intersects(Dp):
                fps.append(pg)
    for q in Z.roads:
        pg = Polygon(q).buffer(0)
        if pg.is_valid and pg.intersects(Dp):
            fps.append(pg)
    if fps:
        from shapely import make_valid
        FORBP = make_valid(unary_union([make_valid(f_) for f_ in fps]))
    if os.environ.get("FP4_DBGPT"):
        xq, yq = [float(v) for v in os.environ["FP4_DBGPT"].split(",")]; ij = Z.ij(np.array([xq, yq]))
        print("DBG FORB", FORB[ij[0], ij[1]], "corr", Z.corr[ij[0], ij[1]], "FORBP", None if FORBP is None else FORBP.contains(Point(xq, yq)), "Dp", Dp.contains(Point(xq, yq)), "nfps", len(fps))
    segs = regularise(segs, [s for s in segs if s["src"] in ("lidar", "road")])
    lines = []
    for s in segs:
        t = (s["q"] - s["p"]); L = np.hypot(*t)
        if L < 0.3:
            continue
        t = t / L; ext = 0.0 if s["src"] in ("road", "forb") else 0.8
        lines.append(LineString([s["p"] - t * ext, s["q"] + t * ext]))
    lines.append(D.boundary)
    noded = unary_union(lines)
    cells = [c for c in polygonize(noded) if c.area > 0.05]
    cells = [c for c in cells if D.contains(c.representative_point())]
    tm["arrangement"] = round(time.time() - t0, 1); rep["n_segments"] = nseg0; rep["n_cells"] = len(cells)

    lo_i = np.floor((np.array(D.bounds[:2]) - Z.lo) / res).astype(int) - 2; hi_i = np.ceil((np.array(D.bounds[2:]) - Z.lo) / res).astype(int) + 2
    lo_i = np.maximum(lo_i, 0); hi_i = np.minimum(hi_i, Z.n - 1)
    sl = (slice(lo_i[0], hi_i[0] + 1), slice(lo_i[1], hi_i[1] + 1))
    S = np.full(Z.n, W_BASE, np.float32)[sl].copy()
    S += W_G2 * (RG2[sl] > 0) + W_R10 * (RR10[sl] > 0) + W_OSM * (ROSM[sl] > 0) + W_SH * (RSH[sl] > 0) + W_FAC * (RFAC[sl] > 0)
    ii_, jj_ = np.meshgrid(np.arange(sl[0].start, sl[0].stop), np.arange(sl[1].start, sl[1].stop), indexing="ij")
    XYc = Z.lo + (np.stack([ii_, jj_], -1) + 0.5) * res
    DM = np.zeros(Z.n, np.uint8); zfill_pg(DM, D); dm = DM[sl] > 0
    fr = np.zeros(dm.shape, bool); xq = XYc[dm]; ijq = np.floor((xq - LD.lo) / R.RES).astype(int)
    inq = (ijq >= 0).all(1) & (ijq[:, 0] < LD.n[0]) & (ijq[:, 1] < LD.n[1]); fr[dm] = LD.is_free(xq, 8.0) & inq

    inev = (RG2[sl] > 0) | (RR10[sl] > 0)
    S += np.where(inev, W_FREEIN, W_FREE) * fr
    S[(OBS[sl] > 0) | (TRJ[sl] > 0)] += W_SOFTHARD
    S[FORB[sl] > 0] = W_HARD
    tm["score"] = round(time.time() - t0, 1)

    LABR = np.full(dm.shape, -1, np.int32)
    off = np.array([sl[0].start, sl[1].start])

    for k_ in np.argsort([-c.area for c in cells]):
        c = cells[k_]
        q = (np.asarray(c.exterior.coords)[:, :2] - Z.lo) / res - 0.5 - off; pts = np.round(q[:, ::-1] * 8).astype(np.int32)
        cv2.fillPoly(LABR, [pts], int(k_), shift=3)
    okl = LABR >= 0
    U = np.bincount(LABR[okl], weights=S[okl].astype(np.float64), minlength=len(cells)) * pa
    npx = np.bincount(LABR[okl], minlength=len(cells))
    ar = np.array([c.area for c in cells])
    for k_ in np.nonzero(npx == 0)[0]:
        rp = cells[k_].representative_point(); ij = np.floor((np.array([rp.x, rp.y]) - Z.lo) / res).astype(int) - off
        ij = np.clip(ij, 0, np.array(S.shape) - 1); U[k_] = float(S[ij[0], ij[1]]) * ar[k_]

    kd_ = int(round(SUPD / res)) * 2 + 1
    SUP = (cv2.dilate(((RG2 > 0) | (RR10 > 0)).astype(np.uint8)[sl], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd_, kd_))) > 0).astype(np.float64)
    usup = np.bincount(LABR[okl], weights=SUP[okl], minlength=len(cells)) * pa

    emap = {}
    def kq(x):
        return (round(x[0], 3), round(x[1], 3))
    for k_, c in enumerate(cells):
        for ring in [c.exterior] + list(c.interiors):
            q = np.asarray(ring.coords)[:, :2]
            for p0, p1 in zip(q[:-1], q[1:]):
                kk = (kq(p0), kq(p1)) if kq(p0) <= kq(p1) else (kq(p1), kq(p0))
                emap.setdefault(kk, []).append((k_, float(np.hypot(*(p1 - p0)))))
    pair = {}; ext_len = np.zeros(len(cells))
    for kk, l in emap.items():
        if len(l) == 1:
            ext_len[l[0][0]] += l[0][1]
        else:
            a_, b_ = l[0][0], l[1][0]
            if a_ != b_:
                pr = (min(a_, b_), max(a_, b_)); pair[pr] = pair.get(pr, 0.0) + l[0][1]
    ei = np.array([p_[0] for p_ in pair], int); ej = np.array([p_[1] for p_ in pair], int)
    ew = np.array([LAM * L + MU for L in pair.values()])
    has_ext = ext_len > 0
    snk = np.maximum(-U, 0) + LAM * ext_len + MU * has_ext
    src = np.maximum(U, 0)
    lab = mincut(src, snk, ei, ej, ew)
    tm["cut"] = round(time.time() - t0, 1)
    udiag = []
    for o, pg in zip(units, [F3.poly_of(F3.rects_of(o)) for o in units]):
        if pg.is_empty:
            continue
        M_ = np.zeros(dm.shape, np.uint8)
        for g in getattr(pg, "geoms", [pg]):
            q = (np.asarray(g.exterior.coords)[:, :2] - Z.lo) / res - 0.5 - off; cv2.fillPoly(M_, [np.round(q[:, ::-1] * 8).astype(np.int32)], 1, shift=3)
        mm_ = M_ > 0
        if mm_.sum():
            lb_ = LABR[mm_]; cov_ = float(np.mean(lab[lb_[lb_ >= 0]])) if (lb_ >= 0).any() else 0.0
            udiag.append(dict(id=str(o.get("id")), area=round(pg.area, 1), cov=round(cov_, 2), S=round(float(S[mm_].mean()), 2), free=round(float(fr[mm_].mean()), 2),
                              forb=round(float((FORB[sl][mm_] > 0).mean()), 2), sh=round(float((RSH[sl][mm_] > 0).mean()), 2), g2=round(float((RG2[sl][mm_] > 0).mean()), 2)))
    rep["unit_diag"] = udiag
    if int(os.environ.get("FP4_DEBUG", 0)):
        np.savez(f"{a.out}/dbg_cells.npz", U=U, ext=ext_len, lab=lab, area=ar, npx=npx, cx=np.array([c.centroid.x for c in cells]), cy=np.array([c.centroid.y for c in cells]),
                 ei=ei, ej=ej, ew=ew, src=src, snk=snk)
        import pickle; pickle.dump(dict(cells=cells, HARD=HARD, obsrc=OBSRC), open(f"{a.out}/dbg.pkl", "wb"))
    rep["n_cells_building"] = int(lab.sum()); rep["energy_unary_pos"] = round(float(U[lab].sum()), 1)

    TOPR = np.zeros(Z.n, np.float32)
    def paint_top(q, z1):
        q = np.asarray(q, float)[:, :2]; ij0 = np.floor((q.min(0) - Z.lo) / res).astype(int) - 1; ij1 = np.ceil((q.max(0) - Z.lo) / res).astype(int) + 1
        ij0 = np.maximum(ij0, 0); ij1 = np.minimum(ij1, Z.n - 1)
        if (ij1 <= ij0).any():
            return
        W_ = np.zeros((ij1[0] - ij0[0] + 1, ij1[1] - ij0[1] + 1), np.uint8)
        qq = (q - Z.lo) / res - 0.5 - ij0; cv2.fillPoly(W_, [np.round(qq[:, ::-1] * 8).astype(np.int32)], 1, shift=3)
        sub = TOPR[ij0[0]:ij1[0] + 1, ij0[1]:ij1[1] + 1]; sub[W_ > 0] = np.maximum(sub[W_ > 0], z1)
    for pg, top_, rs in G2P:
        for q, z0, z1 in rs:
            paint_top(q, z1)
    for o in units:
        for q, z0, z1 in F3.rects_of(o):
            paint_top(q, z1)

    lin = LABR.ravel(); tv = TOPR[sl].ravel(); m_ = (lin >= 0) & (tv > 0); l2 = lin[m_]; t2 = tv[m_]
    o_ = np.lexsort((t2, l2)); l2, t2 = l2[o_], t2[o_]; starts = np.searchsorted(l2, np.arange(len(cells))); ends = np.searchsorted(l2, np.arange(len(cells)), side="right")
    REF = np.full(len(cells), np.nan)
    for k_ in np.nonzero(lab)[0]:
        if ends[k_] > starts[k_]:
            REF[k_] = t2[starts[k_] + int(0.7 * (ends[k_] - starts[k_] - 1))]

    from shapely import contains_xy
    Vx = LD.V; cij = np.floor((Vx[:, :2] - Z.lo) / 0.5).astype(np.int64); okc = (cij >= 0).all(1)
    ck = cij[okc, 0] * 100000 + cij[okc, 1]; zv = Vx[okc, 2]
    o_ = np.lexsort((zv, ck)); ck_s, zv_s = ck[o_], zv[o_]; last = np.r_[ck_s[1:] != ck_s[:-1], True]
    cnt = np.diff(np.r_[0, np.nonzero(last)[0] + 1])
    CT_xy = np.c_[(ck_s[last] // 100000 + 0.5) * 0.5, (ck_s[last] % 100000 + 0.5) * 0.5] + Z.lo; CT_z = zv_s[last]
    CT_xy, CT_z = CT_xy[cnt >= 3], CT_z[cnt >= 3]; CTT = cKDTree(CT_xy) if len(CT_xy) else None
    bid = np.nonzero(lab)[0]
    cinfo = {}
    for k_ in bid:
        c = cells[k_]; zz = np.zeros(0)
        if CTT is not None:
            cb = c.buffer(1.0); bx = cb.bounds
            idx = CTT.query_ball_point([(bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2], r=0.5 * math.hypot(bx[2] - bx[0], bx[3] - bx[1]) + 0.5)
            if idx:
                idx = np.array(idx); inn = contains_xy(cb, CT_xy[idx, 0], CT_xy[idx, 1]); zz = CT_z[idx[inn]]
        cinfo[k_] = dict(ref=(None if np.isnan(REF[k_]) else float(REF[k_])), zs=zz, area=c.area)
    zgr = float(np.median(LD.ground(np.array([[cells[k_].centroid.x, cells[k_].centroid.y] for k_ in bid])))) if len(bid) else 0.0

    adj = {k_: set() for k_ in bid}; bset = set(bid.tolist())
    plen = {}
    for (a_, b_), L in pair.items():
        if a_ in bset and b_ in bset:
            adj[a_].add(b_); adj[b_].add(a_); plen[(a_, b_)] = L

    par = {k_: k_ for k_ in bid}
    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    part = {k_: dict(cells=[k_], zs=cinfo[k_]["zs"], ref_aw=(cinfo[k_]["ref"] or 0) * cinfo[k_]["area"], ref_a=(cinfo[k_]["area"] if cinfo[k_]["ref"] else 0.0), area=cinfo[k_]["area"]) for k_ in bid}
    def h_of(pp):
        rf = pp["ref_aw"] / pp["ref_a"] if pp["ref_a"] > 0 else None
        if len(pp["zs"]) >= 12:
            lz = float(np.percentile(pp["zs"], 70))
            if rf is None:
                return lz, "lidar"

            return (lz, "lidar") if lz >= rf - 0.3 * max(rf - zgr, 1.0) else (rf, "ref (LiDAR truncated)")
        return (rf, "ref") if rf is not None else (None, "none")

    padj = {k_: {} for k_ in bid}
    for (a_, b_), L in plen.items():
        padj[a_][b_] = padj[a_].get(b_, 0) + L; padj[b_][a_] = padj[b_].get(a_, 0) + L
    hc = {r: h_of(part[r])[0] for r in part}
    def join(t_, r, absorb=False):
        par[r] = t_; P_ = part[t_]; Q_ = part.pop(r)
        P_["cells"] += Q_["cells"]; P_["area"] += Q_["area"]
        if not absorb:
            P_["zs"] = np.r_[P_["zs"], Q_["zs"]]; P_["ref_aw"] += Q_["ref_aw"]; P_["ref_a"] += Q_["ref_a"]
        for x, L in padj.pop(r).items():
            if x == t_:
                continue
            padj[t_][x] = padj[t_].get(x, 0) + L; padj[x].pop(r, None); padj[x][t_] = padj[x].get(t_, 0) + L
        padj[t_].pop(r, None); hc.pop(r, None); hc[t_] = h_of(P_)[0]

    changed = True
    while changed:
        changed = False
        for r in [r for r in part if hc.get(r) is None]:
            if r in part and padj[r]:
                t_ = max(padj[r].items(), key=lambda kv: kv[1])[0]; join(t_, r); changed = True

    import heapq
    hp = [(abs(hc[r] - hc[x]), r, x) for r in part for x in padj[r] if r < x and hc.get(r) is not None and hc.get(x) is not None]
    heapq.heapify(hp)
    while hp:
        dh, r, x = heapq.heappop(hp)
        if dh >= HMERGE:
            break
        if r not in part or x not in part or hc.get(r) is None or hc.get(x) is None or abs(abs(hc[r] - hc[x]) - dh) > 1e-6:
            continue
        t_, q_ = (r, x) if part[r]["area"] >= part[x]["area"] else (x, r)
        join(t_, q_)
        for y in padj[t_]:
            if hc.get(y) is not None and hc[t_] is not None:
                heapq.heappush(hp, (abs(hc[t_] - hc[y]), min(t_, y), max(t_, y)))

    from shapely.ops import polylabel
    def inscribed_w(pp):
        g = unary_union([cells[k_] for k_ in pp["cells"]]).buffer(0)
        g = max(getattr(g, "geoms", [g]), key=lambda x: x.area) if not g.is_empty else g
        if g.is_empty or g.geom_type != "Polygon":
            return 0.0
        try:
            c_ = polylabel(g, tolerance=0.1); return 2.0 * g.exterior.distance(c_) if g.contains(c_) else 0.0
        except Exception:
            return 0.0
    n_slab = 0; wcache = {}; skip = set(); n_slab_kept = 0
    for _ in range(300):
        cand = []
        for r in list(part):
            if not padj[r] or hc.get(r) is None or r in skip:
                continue
            if r not in wcache:
                wcache[r] = inscribed_w(part[r])
            w_ = wcache[r]; H_ = hc[r] - zgr
            if w_ < SLABW or (H_ > 6.0 and H_ / max(w_, 0.1) > 4.0):
                cand.append((part[r]["area"], r))
        if not cand:
            break
        _, r = min(cand)

        per_ = unary_union([cells[k_] for k_ in part[r]["cells"]]).length
        nbv = [(abs((hc.get(x) or 1e9) - hc[r]), x) for x, L in padj[r].items() if L >= 0.15 * per_ and hc.get(x) is not None]
        if not nbv:
            skip.add(r); n_slab_kept += 1; continue
        t_ = min(nbv)[1]; join(t_, r, absorb=True); n_slab += 1; wcache.pop(t_, None); wcache.pop(r, None)
    rep["slab_parts_merged"] = n_slab; rep["slab_parts_kept"] = n_slab_kept
    tm["heights"] = round(time.time() - t0, 1)

    reg_of = {}
    lbl = {}
    for k_ in bid:
        lbl[k_] = None
    rid = 0
    for k_ in bid:
        if lbl[k_] is not None:
            continue
        st = [k_]; lbl[k_] = rid
        while st:
            x = st.pop()
            for y in adj[x]:
                if lbl[y] is None:
                    lbl[y] = rid; st.append(y)
        rid += 1
    rsup = np.zeros(rid); rarea = np.zeros(rid)
    for k_ in bid:
        rsup[lbl[k_]] += usup[k_]; rarea[lbl[k_]] += ar[k_]
    bad_reg = set(np.nonzero(rsup < SUPP * rarea)[0].tolist())
    rep["regions"] = int(rid); rep["regions_dropped_no_support"] = [round(float(rarea[r]), 1) for r in sorted(bad_reg)]

    parts_out = []
    for r, pp in part.items():
        if lbl[pp["cells"][0]] in bad_reg:
            continue
        h, hsrc = h_of(pp)
        pg = unary_union([cells[k_] for k_ in pp["cells"]]).buffer(0)
        parts_out.append(dict(pg=pg, top=h, hsrc=hsrc, ncells=len(pp["cells"]), reg=lbl[pp["cells"][0]]))

    final = []; dropped = []; carves = 0
    for pt in parts_out:
        pg = pt["pg"]
        if HT is not None and not pg.is_empty:
            hs = [HARD[j] for j in HT.query(pg)]
            hs = [h for h in hs if h.intersects(pg)]
            if hs:
                gs_ = []
                for g in getattr(pg, "geoms", [pg]):
                    g2_, n2_ = F3.poly_retreat(g, hs) if g.geom_type == "Polygon" else (g, 0); gs_.append(g2_); carves += n2_
                pg = unary_union(gs_)
                pg = F3._safe(lambda: pg.difference(unary_union(hs).buffer(0.15, join_style=2)), pg)
        pg = F3._safe(lambda: pg.buffer(-0.5, join_style=2).buffer(0.5, join_style=2), pg)
        for g in getattr(pg, "geoms", [pg]):
            if g.geom_type != "Polygon" or g.is_empty:
                continue
            g = g.simplify(0.15)
            if g.area < MINPART:
                dropped.append(round(g.area, 1)); continue
            pieces = split_holes(g, HT, HARD)
            for h in pieces:
                if h.area >= MINPART:
                    final.append(dict(pt, pg=orient(h, 1.0)))
                else:
                    dropped.append(round(h.area, 1))

    thin_merged = 0; thin_wall = []; thin_kept = []
    def obbw(g):
        return GS.obb(np.asarray(g.exterior.coords)[:-1])[1]
    changed = True
    while changed:
        changed = False
        for i, f in enumerate(final):
            if f.get("dead") or obbw(f["pg"]) >= THINW:
                continue
            nb = [(f["pg"].distance(g["pg"]), j) for j, g in enumerate(final) if j != i and not g.get("dead") and f["pg"].distance(g["pg"]) <= 1.0]
            if nb:
                _, j = min(nb); u_ = unary_union([final[j]["pg"], f["pg"].buffer(0.5, join_style=2)]).buffer(-0.5, join_style=2).buffer(0, join_style=2)
                u_ = unary_union([final[j]["pg"], f["pg"]]).buffer(0.3, join_style=2).buffer(-0.3, join_style=2)
                if u_.geom_type == "Polygon":
                    final[j]["pg"] = orient(u_.simplify(0.15), 1.0); f["dead"] = True; thin_merged += 1; changed = True
    out_parts = []
    for f in final:
        if f.get("dead"):
            continue
        if obbw(f["pg"]) < THINW:
            if (f["top"] or 0) - zgr <= 6.0:
                thin_wall.append(f); continue
            thin_kept.append(round(f["pg"].area, 1))
        out_parts.append(f)

    order = sorted(range(len(out_parts)), key=lambda i: -out_parts[i]["pg"].area); taken = None; keep_ = []
    for i in order:
        g = out_parts[i]["pg"].simplify(SIMP)
        g = g.buffer(-OPENR, join_style=2).buffer(OPENR, join_style=2).buffer(OPENR, join_style=2).buffer(-OPENR, join_style=2) if g.area > 0 else g
        if taken is not None:
            g = F3._safe(lambda: g.difference(taken).buffer(0), g)

        if FORBP is not None:
            try:
                from shapely import make_valid
                g = make_valid(g).difference(FORBP).buffer(0)
            except Exception as ex_:
                rep.setdefault("forb_clip_fail", []).append(repr(ex_)[:80])
        if HT is not None:
            hs = [HARD[j] for j in HT.query(g) if HARD[j].intersects(g)]
            if hs:

                if g.geom_type == "Polygon":
                    g, nrt_ = F3.poly_retreat(g, [h.buffer(0.1, join_style=2) for h in hs]); rep["final_face_retreats"] = rep.get("final_face_retreats", 0) + nrt_
                g = F3._safe(lambda: g.difference(unary_union(hs).buffer(0.1, join_style=2)).buffer(0), g)
        gs_ = []
        for g1 in getattr(g, "geoms", [g]):
            if g1.geom_type == "Polygon" and g1.area >= MINPART:
                gs_ += [p for p in split_holes(g1, HT, HARD) if p.area >= MINPART]
        if not gs_:
            continue
        for j_, g1 in enumerate(sorted(gs_, key=lambda x: -x.area)):
            g1 = orient(g1, 1.0); pp_ = dict(out_parts[i], pg=g1); keep_.append(pp_); taken = g1 if taken is None else taken.union(g1)
    out_parts = keep_

    for n_, f in enumerate(out_parts + thin_wall):
        pg = f["pg"]; ring = pg.buffer(4.0).difference(pg)
        bx = ring.bounds; idx = GT_.query_ball_point([(bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2], r=0.5 * math.hypot(bx[2] - bx[0], bx[3] - bx[1]))
        from shapely import contains_xy
        zr = None
        if idx:
            idx = np.array(idx); inn = contains_xy(ring, Gp[idx, 0], Gp[idx, 1])
            if inn.sum() >= 5:
                zr = float(np.percentile(Gp[idx[inn], 2], 5))

        pg = orient(pg.buffer(0.01, join_style=2).buffer(-0.01, join_style=2).simplify(0.05), 1.0) if pg.is_valid else pg
        if pg.geom_type == "MultiPolygon":
            pg = max(pg.geoms, key=lambda x: x.area)
        xy = np.asarray(pg.exterior.coords)[:-1]
        keep_v = [0]
        for i_ in range(1, len(xy)):
            if np.hypot(*(xy[i_] - xy[keep_v[-1]])) >= 0.05:
                keep_v.append(i_)
        if len(keep_v) > 3 and np.hypot(*(xy[keep_v[-1]] - xy[keep_v[0]])) < 0.05:
            keep_v.pop()
        xy = xy[keep_v]
        samp = np.concatenate([xy] + [np.asarray(pg.representative_point().coords)])
        bb = pg.bounds; gx, gy = np.meshgrid(np.arange(bb[0], bb[2], 1.0), np.arange(bb[1], bb[3], 1.0)); gq = np.c_[gx.ravel(), gy.ravel()]
        if len(gq):
            gq = gq[contains_xy(pg, gq[:, 0], gq[:, 1])]; samp = np.concatenate([samp, gq])
        dmin = float(LD.ground(samp).min())
        zb = min(zr, dmin) - 0.2 if zr is not None else dmin - 0.2
        top = f["top"] if f["top"] is not None else zb + 6.0
        top = max(top, zb + 2.5)
        is_wall = f in thin_wall
        ent = dict(id=f"fp4_{'w' if is_wall else 'b'}{n_}", category="wall" if is_wall else "building", kind="static",
                   poly=[[float(x), float(y), zb] for x, y in xy], height=float(top - zb),
                   provenance=dict(fp4=dict(tool="fp4_build.py (arrangement + min-cut LoD1)", height=f["hsrc"], n_cells=f["ncells"], region=int(f["reg"]),
                                            ground="min(p5 4 m ring, DTM min) - 0.2", inferred=True)))
        out_objs.append(ent)
    rep.update(n_parts=len(out_parts), n_thin_wall=len(thin_wall), thin_merged=thin_merged, thin_kept_m2=thin_kept, dropped_small_m2=dropped[:50], n_dropped_small=len(dropped),
               carve_face_retreats=carves, area_m2=round(sum(f["pg"].area for f in out_parts), 1), hsrc={k: sum(1 for f in out_parts if f["hsrc"] == k) for k in set(f["hsrc"] for f in out_parts)})
    sc["objects"] = out_objs
    tm["total"] = round(time.time() - t0, 1); rep["secs"] = tm
    json.dump(sc, open(f"{a.out}/scene.json", "w"))
    json.dump(rep, open(f"{a.out}/build_report.json", "w"), indent=1, default=float)

    json.dump(dict(cells_bld=[np.asarray(cells[k_].exterior.coords).round(2).tolist() for k_ in bid],
                   fac=[[s["p"].round(2).tolist(), s["q"].round(2).tolist()] for s in fac],
                   parts=[np.asarray(f["pg"].exterior.coords).round(2).tolist() for f in out_parts]), open(f"{a.out}/debug_geom.json", "w"))
    print(K, "cells", len(cells), "bld_cells", int(lab.sum()), "parts", len(out_parts), "walls", len(thin_wall), "secs", tm, flush=True)

if __name__ == "__main__":
    main()

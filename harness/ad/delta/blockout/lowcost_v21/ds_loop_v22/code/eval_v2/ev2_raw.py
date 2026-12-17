

import argparse, hashlib, json, math, os, sys, time, re
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
D = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22")
V2 = (__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far")
sys.path.insert(0, f"{D}/code")
import cmp3d as C3
import obj_cmp as OC
GR, torch, cv2 = C3.GR, C3.torch, C3.cv2
from scipy.spatial import cKDTree
from scipy import ndimage
VER = "eval_v2.0"
torch.set_num_threads(int(os.environ.get("EV2_THREADS", "6")))
BEV = 0.25
GROUND, BLD, VEG, POLE_C = (1, 2, 3), 4, 5, 6
POLE_RGB = np.array(GR.POLE)
UBOX = C3.UBOX
LAMP_RE = re.compile(r"lamp|traffic.?light|signal|sign(?!al)|luminaire", re.I)
HEADLIKE_RE = re.compile(r"lamp|light|signal|sign|luminaire|fixture|head|arm|beam|bracket", re.I)
WHITE_RE = re.compile(r"head|bridge|overpass|skyway", re.I)
TREE_RE = re.compile(r"(?<!s)tree|vegetation|palm", re.I)
STACK_SKIP = re.compile(r"marking|crosswalk|ped_crossing|curb|stop_line|line", re.I)

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]

def obb_of(mesh, M):
    lo, hi = UBOX.get(mesh, ([-1, -1, -.5], [1, 1, .5]))
    lo, hi = np.array(lo, float), np.array(hi, float); M = np.asarray(M, float)
    A = M[:3, :3] * ((hi - lo) / 2)[None, :]; c = M[:3, :3] @ ((lo + hi) / 2) + M[:3, 3]
    try:
        U, s, Vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None
    e = np.abs(U.T @ A).sum(1)
    return c, U, e

def prims_of(S, grid):

    P = []
    for mesh, (Ms, oid, col) in S.inst.items():
        for M, i, cc in zip(Ms, oid, col):
            i = int(i); k = int(S.cls[i])
            if k == BLD and np.abs(np.asarray(cc, float) - POLE_RGB).max() < 1e-4:
                continue
            r = obb_of(mesh, M)
            if r is None or not np.isfinite(r[0]).all():
                continue
            P.append(dict(c=r[0], R=r[1], e=np.maximum(r[2], 1e-3), oid=i, cls=k, mesh=str(mesh)))
    for i, kk, o in S.objs:
        if kk != "surf" or C3.is_flat(o) or len(o["poly"]) < 3:
            continue
        p = np.array(o["poly"], float)
        (cx, cy), (w, h), ang = cv2.minAreaRect(p[:, :2].astype(np.float32))
        z0 = p[:, 2].min() - float(o.get("thickness", 0.0) or 0.0); z1 = p[:, 2].max() + float(o.get("height", 0.0) or 0.0)
        a = math.radians(ang); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        P.append(dict(c=np.array([cx, cy, (z0 + z1) / 2]), R=R, e=np.maximum(np.array([w / 2, h / 2, (z1 - z0) / 2]), 1e-3), oid=int(i), cls=int(S.cls[i]), mesh="poly"))
    if P:
        d = grid.d(np.array([p["c"][:2] for p in P]))
        hd = np.array([np.linalg.norm((np.abs(p["R"]) @ p["e"])[:2]) for p in P])
        P = [p for p, dd, h in zip(P, d, hd) if dd - h <= 110.0]
    return P

def sat_overlap(c1, R1, e1, c2, R2, e2):

    Rm = np.einsum("nji,njk->nik", R1, R2); t = np.einsum("nji,nj->ni", R1, c2 - c1); AR = np.abs(Rm) + 1e-9
    ok = np.ones(len(c1), bool)
    for i in range(3):
        ok &= np.abs(t[:, i]) <= e1[:, i] + (AR[:, i, :] * e2).sum(1)
    for j in range(3):
        ok &= np.abs((t * Rm[:, :, j]).sum(1)) <= (AR[:, :, j] * e1).sum(1) + e2[:, j]
    for i in range(3):
        for j in range(3):
            i1, i2 = (i + 1) % 3, (i + 2) % 3; j1, j2 = (j + 1) % 3, (j + 2) % 3
            lhs = np.abs(t[:, i2] * Rm[:, i1, j] - t[:, i1] * Rm[:, i2, j])
            rhs = e1[:, i1] * AR[:, i2, j] + e1[:, i2] * AR[:, i1, j] + e2[:, j1] * AR[:, i, j2] + e2[:, j2] * AR[:, i, j1]
            ok &= lhs <= rhs
    return ok

def components(P, tol=0.15):

    n = len(P); par = np.arange(n)
    if n == 0:
        return par
    C = np.array([p["c"] for p in P]); R = np.array([p["R"] for p in P]); E = np.array([p["e"] for p in P]) + tol / 2
    H = np.einsum("nij,nj->ni", np.abs(R), E); lo, hi = C - H, C + H
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    o = np.argsort(lo[:, 0]); los = lo[o, 0]
    I, J = [], []
    for a in range(n):
        i = o[a]; b = np.searchsorted(los, hi[i, 0], side="right")
        js = o[a + 1:b]
        if len(js) == 0:
            continue
        m = (lo[js, 1] <= hi[i, 1]) & (hi[js, 1] >= lo[i, 1]) & (lo[js, 2] <= hi[i, 2]) & (hi[js, 2] >= lo[i, 2])
        js = js[m]; I += [i] * len(js); J += js.tolist()
    if I:
        I, J = np.array(I), np.array(J)
        for s in range(0, len(I), 200000):
            a, b = I[s:s + 200000], J[s:s + 200000]
            ok = sat_overlap(C[a], R[a], E[a], C[b], R[b], E[b])
            for x, y in zip(a[ok], b[ok]):
                rx, ry = f(int(x)), f(int(y))
                if rx != ry:
                    par[rx] = ry
    return np.array([f(i) for i in range(n)])

def ortho(raster, tri, oid, grid, from_below=False):
    W, H = grid.W, grid.H; zg = grid.zg
    if len(tri) == 0:
        return np.zeros((H, W), bool), np.zeros((H, W), np.float32), np.full((H, W), -1, np.int64)
    s, Hc = 0.01, 1000.0
    t = tri.clone(); t[..., 2] = zg + (t[..., 2] - zg) * s
    cx_w, cy_w = grid.lo + np.array([W, H]) * BEV / 2
    c2w = np.eye(4)
    if not from_below:
        cz = zg + Hc; c2w[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float).T
    else:
        cz = zg - Hc; c2w[:3, :3] = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], float).T
    c2w[:3, 3] = [cx_w, cy_w, cz]; fx = Hc / BEV; w2c = np.linalg.inv(c2w)
    Rr = torch.tensor(w2c[:3, :3], dtype=torch.float64); tt = torch.tensor(w2c[:3, 3], dtype=torch.float64)
    z = (t @ Rr.T + tt)[..., 2]; keep = ((z > 1.0).any(1) & (z < Hc + 500).any(1)).nonzero()[:, 0]
    d, tri_of, hit = raster.render(t, oid, w2c, fx, fx, W / 2, H / 2, W, H, near=1.0, far=Hc + 500)
    o = torch.where(hit, oid[keep[tri_of]], torch.full_like(tri_of, -1))
    if not from_below:
        h = torch.where(hit, zg + ((cz - d) - zg) / s, torch.zeros_like(d))
        flip = lambda x: torch.flip(x, [0])
    else:
        h = torch.where(hit, zg + ((cz + d) - zg) / s, torch.zeros_like(d))
        flip = lambda x: x
    return flip(hit).numpy(), flip(h).float().numpy(), flip(o).numpy()

def poly_rasters(sc, cls, grid, rmax=60.0):
    W, H = grid.W, grid.H
    cnt = np.zeros((H, W), np.int16); zmn = np.full((H, W), np.inf, np.float32); zmx = np.full((H, W), -np.inf, np.float32)
    pieces = []
    for i, o in enumerate(sc["objects"]):
        if "poly" not in o or not C3.is_flat(o) or cls[i] not in GROUND or len(o["poly"]) < 3:
            continue
        p = np.array(o["poly"], float)
        if not np.isfinite(p).all():
            continue
        dmin = float(grid.d(p[:, :2]).min())
        if dmin > rmax + 5:
            continue
        pieces.append((i, p))
        if STACK_SKIP.search(str(o.get("category", ""))):
            continue
        uv = (p[:, :2] - grid.lo) / BEV; YY, XX, ZZ = [], [], []
        for a, b, c in GR._earclip(p[:, :2]):
            T = uv[[a, b, c]]; Z = p[[a, b, c], 2]
            x0, y0 = np.floor(T.min(0)).astype(int); x1, y1 = np.ceil(T.max(0)).astype(int)
            x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, W - 1), min(y1, H - 1)
            if x1 < x0 or y1 < y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            den = (T[1, 1] - T[2, 1]) * (T[0, 0] - T[2, 0]) + (T[2, 0] - T[1, 0]) * (T[0, 1] - T[2, 1])
            if abs(den) < 1e-12:
                continue
            l0 = ((T[1, 1] - T[2, 1]) * (gx - T[2, 0]) + (T[2, 0] - T[1, 0]) * (gy - T[2, 1])) / den
            l1 = ((T[2, 1] - T[0, 1]) * (gx - T[2, 0]) + (T[0, 0] - T[2, 0]) * (gy - T[2, 1])) / den
            l2 = 1 - l0 - l1; m = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
            if m.any():
                ZZ.append((l0 * Z[0] + l1 * Z[1] + l2 * Z[2])[m]); YY.append((gy[m] - 0.5).astype(int)); XX.append((gx[m] - 0.5).astype(int))
        if not ZZ:
            continue
        yy, xx, zz = np.concatenate(YY), np.concatenate(XX), np.concatenate(ZZ).astype(np.float32)
        _, ui = np.unique(yy * W + xx, return_index=True)
        cnt[yy[ui], xx[ui]] += 1
        np.minimum.at(zmn, (yy, xx), zz); np.maximum.at(zmx, (yy, xx), zz)
    return cnt, zmn, zmx, pieces

def seg_dist(P, Q):

    a, b = P, np.roll(P, -1, 0); c, d = Q, np.roll(Q, -1, 0)
    def pt_seg(x, s0, s1):
        v = s1 - s0; w = x[:, None, :] - s0[None]; L = (v * v).sum(1); t = np.clip((w * v[None]).sum(2) / np.maximum(L, 1e-12)[None], 0, 1)
        return np.linalg.norm(w - t[..., None] * v[None], axis=2).min()
    dd = min(pt_seg(P, c, d), pt_seg(Q, a, b))
    if dd > 0 and (OC.inpoly(P[:1], Q).any() or OC.inpoly(Q[:1], P).any()):
        return 0.0
    return dd

def gfrag(pieces, grid, rmax=60.0):
    if not pieces:
        return 0, []
    polys = [p[:, :2] for _, p in pieces]
    lo = np.array([q.min(0) for q in polys]); hi = np.array([q.max(0) for q in polys])
    out = []
    for k, (i, p) in enumerate(pieces):
        q = polys[k]; area = abs(0.5 * float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])))
        (_, _), (w, h), _ = cv2.minAreaRect(q.astype(np.float32)); asp = max(w, h) / max(min(w, h), 1e-3)
        if not (area < 0.5 or asp > 20):
            continue
        if float(grid.d(q.mean(0)[None])[0]) > rmax:
            continue
        nb = np.nonzero((lo[:, 0] <= hi[k, 0] + 0.1) & (hi[:, 0] >= lo[k, 0] - 0.1) & (lo[:, 1] <= hi[k, 1] + 0.1) & (hi[:, 1] >= lo[k, 1] - 0.1))[0]
        conn = any(seg_dist(q, polys[j]) <= 0.1 for j in nb if j != k)
        if not conn:
            out.append(dict(oid=int(i), area=round(area, 3), aspect=round(asp, 1), xy=[round(float(x), 1) for x in q.mean(0)]))
    return len(out), out

def look_at(C, T):
    f = T - C; f /= np.linalg.norm(f); up = np.array([0, 0, 1.0])
    x = np.cross(f, up); x /= np.linalg.norm(x); y = np.cross(f, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, f, C; return M

def page_cams(ref):
    mpu = float(ref.get("metres_per_unit") or 1.0)
    cams = np.array([np.asarray(f["c2w"])[:3, 3] for f in ref["frames"]]); gz = float(np.median(cams[:, 2])) - 1.5 / mpu
    W, H = 768, 432; fx = 0.5 * W / math.tan(math.radians(30)); K = [[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]]
    lo, hi = cams.min(0), cams.max(0); ctr = (lo + hi) / 2; ctr[2] = gz
    rad = 0.5 * np.linalg.norm(hi[:2] - lo[:2]) + 25.0 / mpu; dist = rad / math.tan(math.radians(30)) * 1.25; el = math.radians(50.0)
    orb = []
    for i in range(0, 120, 10):
        az = 2 * math.pi * i / 120
        C = ctr + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        orb.append(dict(frame=i, t=float(i), K=K, c2w=look_at(C, ctr).tolist()))
    n0 = len(cams); hgt = 0.5 * 70.0 / mpu / math.tan(math.radians(30)); top = []
    for i in range(0, 80, 10):
        j = int(round(i * (n0 - 1) / 79)); p = cams[j].copy()
        a, b = cams[max(0, j - 5)], cams[min(n0 - 1, j + 5)]; h = b[:2] - a[:2]
        h = h / np.linalg.norm(h) if np.linalg.norm(h) > 1e-6 else np.array([1.0, 0.0])
        f = np.array([0, 0, -1.0]); y = -np.array([h[0], h[1], 0.0]); x = np.cross(y, f)
        M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, f, np.array([p[0], p[1], gz + hgt])
        top.append(dict(frame=i, t=float(i), K=K, c2w=M.tolist()))
    return orb, top, W, H

def ground_map(key, grid, g2_gnd_hit, g2_gnd_h):
    W, H = grid.W, grid.H; Z = np.full((H, W), np.nan, np.float32); src = "g2_bev"
    fn = f"{V2}/_adref/{key}/ground.npz"
    if os.path.exists(fn):
        G = np.asarray(np.load(fn)["G"], float)[:, :3]
        ij = np.floor((G[:, :2] - grid.lo) / 1.0).astype(int)
        Wc, Hc = int(np.ceil(W * BEV)), int(np.ceil(H * BEV)); ok = (ij[:, 0] >= 0) & (ij[:, 0] < Wc) & (ij[:, 1] >= 0) & (ij[:, 1] < Hc)
        ij, z = ij[ok], G[ok, 2]; lin = ij[:, 1] * Wc + ij[:, 0]; o = np.argsort(lin); lin, z = lin[o], z[o]
        u, st = np.unique(lin, return_index=True); med = np.array([np.median(z[a:b]) for a, b in zip(st, list(st[1:]) + [len(z)])]) if len(u) else np.zeros(0)
        Zc = np.full(Hc * Wc, np.nan, np.float32); Zc[u] = med; Zc = Zc.reshape(Hc, Wc)
        Z = cv2.resize(Zc, (W, H), interpolation=cv2.INTER_NEAREST); src = "lidar_ground+g2_bev"
    m = np.isnan(Z) & g2_gnd_hit; Z[m] = g2_gnd_h[m]
    if np.isnan(Z).all():
        Z[:] = grid.zg
    else:
        idx = ndimage.distance_transform_edt(np.isnan(Z), return_distances=False, return_indices=True)
        Z = Z[tuple(idx)]
    return Z, src

def gh_at(Z, grid, xy):
    ij = np.floor((np.atleast_2d(xy) - grid.lo) / BEV).astype(int)
    ij[:, 0] = np.clip(ij[:, 0], 0, grid.W - 1); ij[:, 1] = np.clip(ij[:, 1], 0, grid.H - 1)
    return Z[ij[:, 1], ij[:, 0]]

def geom_defects(S, P, comp, Z, grid, lidar_kd, lidar_P):
    sc = S.sc; objs = sc["objects"]; res = {}
    byobj = {}
    for k, p in enumerate(P):
        byobj.setdefault(p["oid"], []).append(k)
    H = np.array([np.abs(p["R"]) @ p["e"] for p in P]) if P else np.zeros((0, 3)); C = np.array([p["c"] for p in P]) if P else np.zeros((0, 3))

    shaft = {}
    for oi, ks in byobj.items():
        if S.cls[oi] != POLE_C:
            continue
        best = None
        for k in ks:
            if 2 * H[k, 2] >= 2.0 and 2 * max(H[k, 0], H[k, 1]) <= 1.0 and (best is None or H[k, 2] > H[best, 2]):
                best = k
        if best is not None:
            shaft[oi] = best
    sk = np.array(list(shaft.values()), int)
    poles = []
    for oi, k in shaft.items():
        if float(grid.d(C[k][None, :2])[0]) > 50:
            continue
        mem = [j for j in np.nonzero(comp == comp[k])[0] if P[j]["cls"] == POLE_C and np.linalg.norm(C[j, :2] - C[k, :2]) < 15]
        reach = 0.0
        for j in mem:
            cor = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float) * P[j]["e"]
            w = cor @ P[j]["R"].T + C[j]; reach = max(reach, float(np.linalg.norm(w[:, :2] - C[k, :2], axis=1).max()))
        poles.append([round(float(C[k, 0]), 2), round(float(C[k, 1]), 2), round(reach, 2), str(objs[oi].get("id"))])
    res["poles"] = poles

    lc = []
    for oi, ks in byobj.items():
        cat = str(objs[oi].get("category", ""))
        if S.cls[oi] != POLE_C:
            continue
        if oi in shaft and LAMP_RE.search(cat):
            bad = [k for k in ks if comp[k] != comp[shaft[oi]] and np.prod(2 * P[k]["e"]) > 1e-4]
            if bad:
                lc.append(dict(id=objs[oi].get("id"), cat=cat, rule="own_shaft", n_bad=len(bad), at=[round(float(x), 2) for x in C[bad[0]]]))
        elif oi not in shaft and HEADLIKE_RE.search(cat) and len(sk):
            cxy = C[ks, :2].mean(0); dd = np.linalg.norm(C[sk, :2] - cxy, axis=1); j = int(np.argmin(dd))
            if dd[j] < 3.0 and not any(comp[k] == comp[sk[j]] for k in ks):
                lc.append(dict(id=objs[oi].get("id"), cat=cat, rule="near_shaft_unconnected", d=round(float(dd[j]), 2), at=[round(float(x), 2) for x in C[ks[0]]]))
    res["lampconn"] = dict(n=len(lc), items=lc[:30])

    fl = []
    if len(P):
        zmin = C[:, 2] - H[:, 2]; vol = np.array([8 * np.prod(p["e"]) for p in P])
        for r in np.unique(comp):
            ks = np.nonzero(comp == r)[0]
            if float(grid.d(C[ks, :2]).min()) > 100:
                continue
            cats = {str(objs[P[k]["oid"]].get("category", "")) for k in ks}
            if all(WHITE_RE.search(c) for c in cats):
                continue
            k0 = ks[np.argmin(zmin[ks])]
            cx, cy = C[k0, :2]; hx, hy = H[k0, :2]
            g = float(np.max(gh_at(Z, grid, np.array([[cx, cy], [cx - hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy], [cx + hx, cy - hy]]))))
            lift = float(zmin[k0] - g); v = float(vol[ks].sum())
            if lift > 0.5 and v > 0.05:
                fl.append(dict(lift=round(lift, 2), vol=round(v, 3), cats=sorted(cats)[:4], ids=sorted({str(objs[P[k]["oid"]].get("id")) for k in ks})[:4],
                               at=[round(float(x), 2) for x in C[k0]]))
    res["float"] = dict(n=len(fl), items=sorted(fl, key=lambda x: -x["vol"])[:30])

    un = []
    for oi, ks in byobj.items():
        cat = str(objs[oi].get("category", ""))
        if not TREE_RE.search(cat) or objs[oi].get("obj_tmpl") or float(grid.d(C[ks, :2]).min()) > 100:
            continue
        if any(P[k]["mesh"] == "sph" and 2 * P[k]["e"].max() > 3.0 for k in ks):
            un.append(dict(id=objs[oi].get("id"), at=[round(float(x), 1) for x in C[ks[0]]]))
    env = []
    cams = np.array([np.array(f["c2w"], float)[:3, 3] for f in sc["frames"]]); items = []
    for o in objs:
        cat = str(o.get("category", "")); kind = o.get("kind")
        if kind == "dynamic" or OC.SKIP_RE.search(cat):
            continue
        pp = OC.obj_pts(o)
        if pp is None:
            continue
        items.append(dict(id=o.get("id"), cat=cat, kind=kind, parent=o.get("parent_id") or o.get("parent"), pts=pp, lo=pp.min(0), hi=pp.max(0),
                          poly=o.get("poly"), height=o.get("height")))
    for t in OC.near(OC.trees(items), cams):
        if lidar_kd is None:
            break
        r = t["crown"] / 2 + 1.0; idx = lidar_kd.query_ball_point(t["xy"], r)
        if len(idx) < 30:
            continue
        z = lidar_P[idx, 2]; g = float(gh_at(Z, grid, t["xy"][None])[0]); hi_ = z[z > g + 2.0]
        if len(hi_) < 30:
            continue
        e97 = float(np.percentile(z, 97)); pts = lidar_P[idx][z > g + 2.0, :2]
        lw = float(max(np.percentile(pts[:, 0], 97) - np.percentile(pts[:, 0], 3), np.percentile(pts[:, 1], 97) - np.percentile(pts[:, 1], 3)))
        over_top = t["top"] > e97 + max(3.0, 0.5 * max(e97 - g, 0.0)); over_w = t["crown"] > 2 * max(lw, 0.5)
        if over_top or over_w:
            env.append(dict(xy=[round(float(x), 1) for x in t["xy"]], top=round(t["top"], 1), env97=round(e97, 1), crown=round(t["crown"], 1), lw=round(lw, 1),
                            over_top=bool(over_top), over_w=bool(over_w)))
    res["veg"] = dict(n_untmpl=len(un), n_env=len(env), untmpl=un[:30], env=env[:30])

    E = []; BAND = []
    for i, o in enumerate(objs):
        if S.cls[i] != BLD:
            continue
        if o.get("parts") and "poly" not in o:
            for p in o["parts"]:
                if p.get("role") not in (None, "body"):
                    continue
                R = np.array(p.get("R") or np.eye(3), float); s = np.array(p["size"], float)
                vz = int(np.argmax(np.abs(R[2, :]))); hz = [a for a in range(3) if a != vz]
                ia = hz[int(np.argmax(s[hz]))]; ib = hz[int(np.argmin(s[hz]))]
                th = math.atan2(R[1, ia], R[0, ia]); E.append((s[ia], s[ib], s[vz], th, np.array(p["center"], float), float(p["center"][2] - s[vz] / 2), i))
                if p.get("bands") and s[vz] > 6:
                    BAND.append(len(E) - 1)
        elif "poly" in o and float(o.get("height", 0) or 0) >= 0.3 and len(o["poly"]) >= 3:
            p = np.array(o["poly"], float); (cx, cy), (w, h), ang = cv2.minAreaRect(p[:, :2].astype(np.float32))
            a, b = max(w, h), min(w, h); th = math.radians(ang) + (0 if w >= h else math.pi / 2)
            z0 = float(p[:, 2].min() - float(o.get("thickness", 0) or 0)); hh = float(o["height"])
            E.append((a, b, hh, th, np.array([cx, cy, z0 + hh / 2]), z0, i))
            if o.get("category") == "building" and hh > 6:
                BAND.append(len(E) - 1)
        elif o.get("boxes") and o["boxes"][0].get("frame", -1) in (-1, None) and "poly" not in o:
            bx = o["boxes"][0]; R = np.array(bx.get("R") or np.eye(3), float); s = np.array(bx["size"], float)
            vz = int(np.argmax(np.abs(R[2, :]))); hz = [a for a in range(3) if a != vz]; ia = hz[int(np.argmax(s[hz]))]; ib = hz[int(np.argmin(s[hz]))]
            E.append((s[ia], s[ib], s[vz], math.atan2(R[1, ia], R[0, ia]), np.array(bx["center"], float), float(bx["center"][2] - s[vz] / 2), i))
            if "building" in str(o.get("category", "")).lower().replace(" ", "") and s[vz] >= 5:
                BAND.append(len(E) - 1)
    inr = [float(grid.d(e[4][None, :2])[0]) <= 100 for e in E]
    nband = sum(1 for k in BAND if inr[k]); band_at = [[round(float(x), 1) for x in E[k][4]] for k in BAND if inr[k]][:20]
    E = [e for e, ok in zip(E, inr) if ok]
    vs, hs = [], []
    for k, (a, b, h, th, c, z0, i) in enumerate(E):
        if a < 0.6 and h > 2:
            vs.append(k)
        if h < 0.6 and a > 2 and z0 - float(gh_at(Z, grid, c[None, :2])[0]) > 0.5:
            hs.append(k)
    def facades(ks, gap=5.0):
        n = len(ks); par = list(range(n))
        def f(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        for x in range(n):
            a = E[ks[x]]; u = np.array([math.cos(a[3]), math.sin(a[3])])
            for y in range(x + 1, n):
                b = E[ks[y]]; dth = abs(((a[3] - b[3]) + math.pi / 2) % math.pi - math.pi / 2)
                if dth > math.radians(10):
                    continue
                v = b[4][:2] - a[4][:2]; along = abs(v @ u); perp = abs(v[0] * u[1] - v[1] * u[0])
                if perp < 2.0 and along < gap + (a[0] + b[0]) / 2:
                    par[f(x)] = f(y)
        G = {}
        for x in range(n):
            G.setdefault(f(x), []).append(ks[x])
        return list(G.values())
    combs = [g for g in facades(vs) if len(g) >= 5]
    stairs = []
    for g in facades([k for k in range(len(E)) if E[k][0] < 3.0]):
        if len(g) < 5:
            continue
        u = np.array([math.cos(E[g[0]][3]), math.sin(E[g[0]][3])]); g = sorted(g, key=lambda k: float(E[k][4][:2] @ u))
        tops = [E[k][5] + E[k][2] for k in g]; run = 1; hit = False
        for x in range(1, len(g)):
            run = run + 1 if abs(tops[x] - tops[x - 1]) > 1.0 else 1
            if run >= 5:
                hit = True; break
        if hit:
            stairs.append(g)
    res["bldstrip"] = dict(n_vstrip=len(vs), n_hstrip=len(hs), n_hband=nband, n_comb=len(combs), n_stair=len(stairs), n_elem=len(E), band_at=band_at,
                           score=round(0.05 * (len(vs) + len(hs) + nband) + 0.25 * (len(combs) + len(stairs)), 4),
                           vstrip_at=[[round(float(x), 1) for x in E[k][4]] for k in vs[:20]], hstrip_at=[[round(float(x), 1) for x in E[k][4]] for k in hs[:20]],
                           comb_at=[[round(float(x), 1) for x in E[g[0]][4]] for g in combs[:10]], stair_at=[[round(float(x), 1) for x in E[g[0]][4]] for g in stairs[:10]])
    return res

def ccomp(mask, min_px):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int(sum(1 for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_px))

def frame_cls(raster, S, sc_cam, f, scale):
    d, i, _ = GR._render_frame(raster, sc_cam, f, *S.st, scale, False)
    lab = np.r_[0, S.cls][i.astype(np.int64)] * (i > 0)
    return d, lab

def iou_acc(acc, la, lg, pre=""):
    for name, cs in (("ground", GROUND), ("road", (1,)), ("veg", (VEG,))):
        a, g = np.isin(la, cs), np.isin(lg, cs)
        acc[pre + name + "_I"] = acc.get(pre + name + "_I", 0) + int((a & g).sum()); acc[pre + name + "_U"] = acc.get(pre + name + "_U", 0) + int((a | g).sum())

def stations(grid, frames, ext=80.0):
    C = np.array([np.array(f["c2w"], float)[:3, 3] for f in frames])[:, :2]
    seg = np.linalg.norm(np.diff(C, axis=0), axis=1); keep = np.r_[True, seg > 1e-3]; C = C[keep]
    if len(C) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    d0 = C[min(5, len(C) - 1)] - C[0]; d0 /= max(np.linalg.norm(d0), 1e-9); d1 = C[-1] - C[max(0, len(C) - 6)]; d1 /= max(np.linalg.norm(d1), 1e-9)
    pre = C[0] - d0[None] * np.arange(ext, 0, -1.0)[:, None]; post = C[-1] + d1[None] * np.arange(1.0, ext + 1)[:, None]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; s = np.arange(0, L[-1], 1.0)
    mid = np.c_[np.interp(s, L, C[:, 0]), np.interp(s, L, C[:, 1])]
    pts = np.r_[pre, mid, post]
    tan = np.gradient(pts, axis=0); tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    return pts, np.c_[-tan[:, 1], tan[:, 0]]

def band_frac(mask, grid, pts, nrm):
    u = np.arange(-2.0, 2.0001, 0.25)
    q = pts[:, None, :] + u[None, :, None] * nrm[:, None, :]
    ij = np.floor((q - grid.lo) / BEV).astype(int); ok = (ij[..., 0] >= 0) & (ij[..., 0] < grid.W) & (ij[..., 1] >= 0) & (ij[..., 1] < grid.H)
    v = np.zeros(ok.shape, bool); v[ok] = mask[ij[..., 1][ok], ij[..., 0][ok]]
    return v.mean(1)

def runs(miss, valid, minlen=2):
    n = 0; r = 0; out = []
    for k, (m, v) in enumerate(zip(miss, valid)):
        if v and m:
            r += 1
        else:
            if r >= minlen:
                n += 1; out.append((k - r, r))
            r = 0
    if r >= minlen:
        n += 1; out.append((len(miss) - r, r))
    return n, out

def arm_cmp(PG, PA):

    G = [dict(xy=np.array(p[:2]), arm=p[2], id=p[3]) for p in PG]; A = [dict(xy=np.array(p[:2]), arm=p[2], id=p[3]) for p in PA]
    M = OC.match(G, A, 2.0); mj = {i: j for i, j, _ in M}
    miss = [dict(id=G[i]["id"], xy=[round(float(x), 1) for x in G[i]["xy"]], arm=G[i]["arm"], ds_arm=(A[mj[i]]["arm"] if i in mj else None))
            for i in range(len(G)) if G[i]["arm"] >= 1.0 and (i not in mj or A[mj[i]]["arm"] < 1.0)]
    return dict(n_gold_arm=sum(g["arm"] >= 1.0 for g in G), n_ds_arm=sum(x["arm"] >= 1.0 for x in A), n_missing=len(miss), missing=miss[:12])

def measure_side(S, raster, grid, key, Z, lkd, lP):
    P = prims_of(S, grid); comp = components(P)
    geo = geom_defects(S, P, comp, Z, grid, lkd, lP)
    cnt, zmn, zmx, pieces = poly_rasters(S.sc, S.cls, grid)
    m60 = grid.dist <= 60
    st = (cnt >= 2) & ((zmx - zmn) > 0.15) & m60
    geo["gstack"] = dict(area_m2=round(float(st.sum()) * BEV * BEV, 2), n=ccomp(st, int(2.0 / BEV / BEV)))
    n, it = gfrag(pieces, grid); geo["gfrag"] = dict(n=n, items=it[:30])
    geo["n_prims"] = len(P); geo["n_comp"] = int(len(np.unique(comp))) if len(P) else 0
    return geo

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--named", default=""); ap.add_argument("--force", action="store_true"); ap.add_argument("--fstep", type=int, default=4)
    a = ap.parse_args(); key = a.key; t0 = time.time()
    g2p = json.load(open(f"{D}/gold121_g2.json"))[key]["gold"]
    code_sha = sha(os.path.abspath(__file__))
    raster = GR.Raster("cpu")
    scG = json.load(open(g2p)); frames = scG["frames"]; n = len(frames)
    G = C3.Scene(scG, frames, raster); grid = C3.Grid(frames)

    gst = G.st
    gmask = torch.tensor(np.isin(G.cls, GROUND) & np.array([C3.is_flat(o) for o in G.sc["objects"]]))
    def subsets(S):
        tri, oid, _ = S.st
        flat = torch.tensor(np.array([C3.is_flat(o) for o in S.sc["objects"]], bool)); isg = torch.tensor(np.isin(S.cls, GROUND))
        gsel = (flat & isg)[oid]; ssel = ~flat[oid]
        return (tri[gsel], oid[gsel]), (tri[ssel], oid[ssel]), (tri, oid)
    def bev_maps(S):
        (tg, og), (ts, os_), (ta, oa) = subsets(S)
        gh, gz, _ = ortho(raster, tg, og, grid); th, tz, to = ortho(raster, ta, oa, grid); bh, bz, _ = ortho(raster, ts, os_, grid, from_below=True)
        tc = np.where(to >= 0, np.r_[S.cls, 0][np.where(to >= 0, to, len(S.cls))], 0)
        return dict(gnd=gh, gz=gz, top=th, tz=tz, tcls=tc, sol_lo_hit=bh, sol_lo=bz)
    BG = bev_maps(G)
    Z, zsrc = ground_map(key, grid, BG["gnd"], BG["gz"])
    lP = None; lkd = None
    fl = f"{V2}/_adref/{key}/lidar_rays.npz"
    if os.path.exists(fl):
        lP = np.asarray(np.load(fl)["P"], float)
        if len(lP) > 1500000:
            lP = lP[np.random.default_rng(0).choice(len(lP), 1500000, replace=False)]
        lkd = cKDTree(lP[:, :2])
    named = [int(x) for x in a.named.split(",") if x != ""]
    fi = sorted(set(list(range(0, n, a.fstep)) + [0, n - 1] + [x for x in named if 0 <= x < n]))
    scale = 512.0 / float(scG["width"])
    orb, top, PW, PH = page_cams(scG)
    def cam_sc(sc, fr):
        return dict(sc, frames=fr, width=PW, height=PH)
    t1 = time.time()
    RG_ = {f: frame_cls(raster, G, G.sc, f, scale) for f in fi}
    RO = [frame_cls(raster, G, cam_sc(G.sc, orb), f, 512.0 / PW) for f in range(len(orb))]
    RT = [frame_cls(raster, G, cam_sc(G.sc, top), f, 512.0 / PW) for f in range(len(top))]
    t_g2r = round(time.time() - t1, 1)
    t1 = time.time(); geoG = measure_side(G, raster, grid, key, Z, lkd, lP); t_g2g = round(time.time() - t1, 1)
    os.makedirs(f"{D}/eval_v2/raw/{key}", exist_ok=True)
    pst, pnr = stations(grid, frames)
    vG = band_frac(BG["gnd"], grid, pst, pnr) >= 0.5
    for spec in a.arm:
        arm, rest = spec.split("=", 1); ns = "_g2"
        if "@" in rest:
            rest, ns = rest.split("@", 1)
        out = f"{D}/eval_v2/raw/{key}/{arm}.json"
        dsp = g2p if rest == "G2" else rest
        if not os.path.exists(dsp):
            print(key, arm, "MISSING", dsp, flush=True); continue
        stamp = dict(eval_version=VER, code_sha=code_sha, g2=g2p, g2_mtime=os.path.getmtime(g2p), ds=dsp, ds_mtime=os.path.getmtime(dsp), ns=ns)
        if os.path.exists(out) and not a.force:
            try:
                o = json.load(open(out))
                if all(o.get(k) == v for k, v in stamp.items()) and set(named) <= set(o.get("named", [])):
                    print(key, arm, "cached", flush=True); continue
            except Exception:
                pass
        ta = time.time()
        gfs = None
        for cand in (os.path.join(os.path.dirname(dsp), "gf", "GF_STATUS"), os.path.join(os.path.dirname(dsp), "GF_STATUS")):
            if os.path.exists(cand):
                gfs = open(cand).read().strip(); break
        scA = json.load(open(dsp)); A = C3.Scene(scA, frames, raster)
        r = dict(key=key, arm=arm, **stamp, gf_status=gfs, identical_scene=open(dsp, "rb").read() == open(g2p, "rb").read(), named=named,
                 ground_src=zsrc, n_frames_cov=len(fi))

        per = {}
        for f in fi:
            dg, lg = RG_[f]; da, la = frame_cls(raster, A, A.sc, f, scale)
            gg = np.isin(lg, GROUND); leak = gg & ((la == 0) | (da > 1.3 * dg + 2.0))
            Hh = leak.shape[0]; low = np.zeros_like(leak); low[Hh // 2:] = True
            per[f] = round(float((leak & low).sum()) / float(low.sum()), 5)
        v = np.array(list(per.values()))
        r["gcov"] = dict(mean=round(float(v.mean()), 5), p95=round(float(np.percentile(v, 95)), 5), n_bad10=int((v > 0.10).sum()), per_frame=per)

        BA = bev_maps(A)
        cover = BA["sol_lo_hit"] & (BA["sol_lo"] <= Z + 1.0)
        hole = BG["gnd"] & ~BA["gnd"] & ~cover
        r["ghole"] = dict(area20_m2=round(float((hole & (grid.dist <= 20)).sum()) * BEV * BEV, 2), area60_m2=round(float((hole & (grid.dist <= 60)).sum()) * BEV * BEV, 2),
                          n20=ccomp(hole & (grid.dist <= 20), int(2.0 / BEV / BEV)))

        r["geo"] = geoG if rest == "G2" else measure_side(A, raster, grid, key, Z, lkd, lP)

        acc = {}
        for k in range(len(orb)):
            _, la = frame_cls(raster, A, cam_sc(A.sc, orb), k, 512.0 / PW); iou_acc(acc, la, RO[k][1])
        for k in range(len(top)):
            _, la = frame_cls(raster, A, cam_sc(A.sc, top), k, 512.0 / PW); iou_acc(acc, la, RT[k][1])
        r["top_iou"] = {c: (round(acc[c + "_I"] / acc[c + "_U"], 4) if acc[c + "_U"] else None) for c in ("ground", "road", "veg")}
        m100 = grid.dist <= 100
        nb = BG["top"] & (BG["tcls"] != BLD) & m100
        nb = nb & BA["top"]
        dh = np.where(BA["top"], np.abs(BA["tz"] - BG["tz"]), np.inf)
        r["top_dh"] = dict(frac_gt1=round(float((dh[nb] > 1.0).mean()) if nb.any() else 0.0, 5), n_px=int(nb.sum()))
        bm = BG["top"] & (BG["tcls"] == BLD) & m100
        gb, ab = (BG["tcls"] == BLD) & m100, (BA["tcls"] == BLD) & m100
        r["top_bld_report"] = dict(bld_iou=round(float((gb & ab).sum()) / max(1, int((gb | ab).sum())), 4), bld_dh_gt1=round(float((dh[bm] > 1.0).mean()) if bm.any() else 0.0, 4))
        vA = band_frac(BA["gnd"], grid, pst, pnr) >= 0.5
        nbk, rr = runs(~vA, vG)
        r["road_break"] = dict(n=nbk, runs=[[int(s0), int(L)] for s0, L in rr][:20], n_station=int(vG.sum()))

        r["geo_g2"] = geoG; r["arm"] = arm_cmp(geoG["poles"], r["geo"]["poles"])
        r["t_sec"] = round(time.time() - ta, 1); r["t_g2"] = [t_g2r, t_g2g]
        json.dump(r, open(out + ".tmp", "w"), indent=1, default=float); os.replace(out + ".tmp", out)
        print(key, arm, "gcov", r["gcov"]["mean"], r["gcov"]["p95"], "hole", r["ghole"]["area20_m2"], "lamp", r["geo"]["lampconn"]["n"], "float", r["geo"]["float"]["n"],
              "veg", r["geo"]["veg"]["n_untmpl"], r["geo"]["veg"]["n_env"], "bld", r["geo"]["bldstrip"]["score"], "iou", r["top_iou"], "dh", r["top_dh"]["frac_gt1"],
              "brk", r["road_break"]["n"], "arm", r["arm"]["n_missing"], r["t_sec"], "s", flush=True)
    print("done", key, round(time.time() - t0, 1), "s", flush=True)

if __name__ == "__main__":
    main()

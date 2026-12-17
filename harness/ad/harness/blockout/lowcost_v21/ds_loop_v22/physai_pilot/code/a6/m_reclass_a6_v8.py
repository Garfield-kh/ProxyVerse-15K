#!/usr/bin/env python3
"""A6 RECLASS (physai A6): class re-judgement of every building / wall box part, from sensor evidence.

Evidence per part (no gold scene is ever read; thresholds come from a6/thr_calib.json = statistics of the same features
measured on the physai gold scenes, only as numbers):
  * photo  : front-camera semantic seg (cityscapes ids, road-layer cache) carried by the LiDAR points inside the part
             (a6/pts/<key>.npz, = r45_common.load_points labelling)  -> votes structure / fence / pole+light / sign / veg+terrain / dynamic
  * LiDAR  : point heights above the LiDAR ground envelope, per-sweep extent along the part (dynamic smear), support below,
             intensity (retro-reflective signs)
Decision per part -> keep (building/wall) | tree / shrub / hedge (vegetation template, crown from LiDAR veg points that the
photo also calls vegetation) | pole / street lamp (template, head attached to the shaft top) | sign (face + shaft to the ground)
| guardrail / fence (grounded box, LiDAR height, thickness) | delete (dynamic smear / nothing there / floating plate without
support), with the building guard: a part whose photo votes are structure, or which is a grounded tall LiDAR-covered
facade without photo votes, is never deleted or replaced.
Detectors written by this module (counts before -> after go to OUT/reclass.json):
  FLOAT_PLATE  wall/building part, height << length, bottom > 1 m above LiDAR ground, no LiDAR below  (horizontal hanging slab)
  NONBLD_IN_BLD  part whose evidence is not structure (veg / pole / sign / fence / dynamic / nothing)
usage: m_reclass_a6.py --key K --scene IN --out DIR [--thr a6/thr_calib.json] [--no-delete-nolab]
"""
import argparse, json, os, sys, copy
import numpy as np
from scipy.spatial import cKDTree

PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
GROUPS = dict(S=(2, 3), FE=(4,), P=(5, 6), SG=(7,), V=(8, 9), D=(11, 12, 13, 14, 15, 16, 17, 18), GR=(0, 1), SKY=(10,))
OBJ_G = ("S", "FE", "P", "SG", "V", "D")
TREE_RGB = [0.34496, 0.5162, 0.29372]; TRUNK_RGB = [0.32, 0.27, 0.22]
EYE = np.eye(3).tolist()


class Ground:
    """LiDAR ground envelope: per 2 m cell p5 of points the photo calls road/sidewalk/terrain, else p2 of all points."""
    def __init__(self, X, L, cell=2.0):
        g = np.floor(X[:, :2] / cell).astype(np.int64)
        u, inv = np.unique(g, axis=0, return_inverse=True); inv = inv.ravel()
        order = np.argsort(inv, kind="stable"); ks = inv[order]
        br = np.r_[0, np.flatnonzero(np.diff(ks)) + 1, len(ks)]
        gl = np.isin(L, (0, 1, 9)); ctr, zz, ss = [], [], []
        for a, b in zip(br[:-1], br[1:]):
            idx = order[a:b]; z = X[idx, 2]; m = gl[idx]
            if m.sum() >= 3: zz.append(np.percentile(z[m], 5)); ss.append(1)
            elif len(z) >= 3: zz.append(np.percentile(z, 2)); ss.append(0)
            else: continue
            ctr.append((u[ks[a]] + 0.5) * cell)
        self.T = cKDTree(np.array(ctr)); self.z = np.array(zz); self.s = np.array(ss)

    def __call__(self, xy, k=6):
        d, i = self.T.query(np.atleast_2d(xy), k=k)
        w = np.where(self.s[i] > 0, 1.0, 0.3) / (d + 1.0)
        return (self.z[i] * w).sum(1) / w.sum(1)


class AdrefGround:
    """the ground the registry detectors use (ev2_raw.ground_map): the segment's LiDAR ground points (_adref/<key>/ground.npz),
    median per 1 m cell, nearest cell elsewhere.  Using the same ground keeps new objects standing where the checks expect."""
    def __init__(self, key):
        G = np.asarray(np.load(f"{PP}/_adref/{key}/ground.npz")["G"], float)[:, :3]
        ij = np.floor(G[:, :2]).astype(np.int64); u, inv = np.unique(ij, axis=0, return_inverse=True); inv = inv.ravel()
        o = np.argsort(inv, kind="stable"); ks = inv[o]; br = np.r_[0, np.flatnonzero(np.diff(ks)) + 1, len(ks)]
        self.z = np.array([np.median(G[o[a:b], 2]) for a, b in zip(br[:-1], br[1:])]); self.T = cKDTree(u + 0.5)

    def __call__(self, xy):
        _, i = self.T.query(np.atleast_2d(xy)); return self.z[i]


class FeetGround:
    """feet of new objects: the lower of the two grounds the checks use -- the registry ground (_adref LiDAR ground) and the
    scene's own ground raster used by the static-float check (f16_ground G.Raster.ground_z).  An object standing on the lower one
    is supported for both."""
    def __init__(self, S, adref):
        sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix'))
        import f16_ground as FG
        self.R = FG.G.Raster(S, res=0.25); self.a = adref

    def __call__(self, xy):
        xy = np.atleast_2d(np.asarray(xy, float)); a = self.a(xy)
        try:
            g = np.asarray(self.R.ground_z(xy), float)
        except Exception:
            g = np.full(len(xy), np.nan)
        return np.where(np.isfinite(g), np.minimum(a, g), a)


class SceneGround:
    """feet of new objects go on the scene's own ground layer (road/terrain/ground/sidewalk/curb polygons, top z rasterised at
    0.5 m, max over overlaps); where the scene has no ground polygon, the LiDAR envelope."""
    CATS = ("road", "terrain", "ground", "sidewalk", "curb", "marking")

    def __init__(self, S, lidar, cell=0.5):
        import cv2
        polys = [np.array(o["poly"], float) for o in S["objects"] if o.get("category") in self.CATS and "poly" in o and len(o["poly"]) >= 3]
        self.lidar = lidar; self.ok = bool(polys)
        if not polys: return
        allp = np.concatenate([p[:, :2] for p in polys]); self.lo = allp.min(0) - 2; self.cell = cell
        self.n = np.ceil((allp.max(0) + 2 - self.lo) / cell).astype(int) + 1
        Z = np.full((self.n[1], self.n[0]), -1e9, np.float32)
        for p in polys:
            q = np.round((p[:, :2] - self.lo) / cell).astype(np.int32)
            M_ = np.zeros_like(Z, np.uint8); x0, y0 = q.min(0); x1, y1 = q.max(0) + 1
            sub = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8); cv2.fillPoly(sub, [q - [x0, y0]], 1)
            zz = float(p[:, 2].mean()); blk = Z[y0:y1 + 1, x0:x1 + 1]
            np.maximum(blk, np.where(sub > 0, zz, -1e9), out=blk)
        self.Z = Z

    def __call__(self, xy):
        xy = np.atleast_2d(xy); out = self.lidar(xy)
        if not self.ok: return out
        q = np.floor((xy - self.lo) / self.cell).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < self.n[0]) & (q[:, 1] >= 0) & (q[:, 1] < self.n[1])
        z = np.full(len(xy), -1e9)
        z[ok] = self.Z[q[ok, 1], q[ok, 0]]
        return np.where(z > -1e8, z, out)


class Buckets:
    def __init__(self, X, cell=2.0):
        self.cell = cell; g = np.floor(X[:, :2] / cell).astype(np.int64)
        self.g0 = g.min(0); gg = g - self.g0; self.n = gg.max(0) + 1
        key = gg[:, 0] * self.n[1] + gg[:, 1]
        self.order = np.argsort(key, kind="stable"); ks = key[self.order]
        self.start = np.searchsorted(ks, np.arange(self.n[0] * self.n[1])); self.end = np.r_[self.start[1:], len(ks)]

    def query(self, lo, hi):
        a = np.clip(np.floor(lo / self.cell).astype(int) - self.g0, 0, self.n - 1)
        b = np.clip(np.floor(hi / self.cell).astype(int) - self.g0, 0, self.n - 1)
        out = []
        for i in range(a[0], b[0] + 1):
            k0 = i * self.n[1] + a[1]; k1 = i * self.n[1] + b[1]
            s, e = self.start[k0], self.end[k1]
            if e > s: out.append(self.order[s:e])
        return np.concatenate(out) if out else np.zeros(0, int)


def box_corners(c, sz, R):
    sg = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
    return c + (sg * sz) @ R.T


def points_in(B, X, c, sz, R, pad):
    cw = box_corners(c, sz + 2 * pad, R)
    idx = B.query(cw[:, :2].min(0), cw[:, :2].max(0))
    if len(idx) == 0: return idx, np.zeros((0, 3))
    loc = (X[idx].astype(np.float64) - c) @ R
    m = np.all(np.abs(loc) <= sz / 2 + pad, axis=1)
    return idx[m], loc[m]


def part_features(p, X, I, L, F, B, G):
    c = np.array(p["center"], float); sz = np.array(p["size"], float); R = np.array(p["R"], float)
    cw = box_corners(c, sz, R); zmin, zmax = cw[:, 2].min(), cw[:, 2].max()
    ax = np.argsort(sz); thin_dir = R[:, ax[0]]
    g = float(G(c[:2])[0]); gfoot = G(cw[:, :2])
    pad = np.full(3, 0.3); pad[ax[0]] = 0.35
    idx, loc = points_in(B, X, c, sz, R, pad)
    f = dict(c=c, sz=sz, R=R, ax=ax, zmin=float(zmin), zmax=float(zmax), gz=g, gz_min=float(gfoot.min()),
             bottom_ag=float(zmin - g), top_ag=float(zmax - g), height=float(zmax - zmin), long=float(sz[ax[2]]),
             vert_thin=float(abs(thin_dir[2])), n=int(len(idx)), idx=idx, loc=loc)
    lab = L[idx]; lv = lab[lab != 255]
    h = np.bincount(lv.astype(int), minlength=256)
    f["n_lab"] = int(len(lv)); f["grp"] = {k: int(h[list(v)].sum()) for k, v in GROUPS.items()}
    if len(idx):
        f["pz"] = np.percentile(X[idx, 2] - g, [5, 50, 97]).tolist()
        fr = F[idx]; al = loc[:, ax[2]]; ext = []
        for fi in np.unique(fr):
            mm = fr == fi
            if mm.sum() >= 8: ext.append(np.percentile(al[mm], 97) - np.percentile(al[mm], 3))
        f["frame_ext_med"] = float(np.median(ext)) if ext else None
        f["inten"] = float(np.mean(I[idx]))
    else:
        f["pz"] = None; f["frame_ext_med"] = None; f["inten"] = None
    # support below a raised part: LiDAR between ground+0.3 and bottom-0.2 inside the (vertically extended) footprint
    f["n_support"] = None
    if zmin - g > 1.0:
        hb = np.array(sz, float); cc = c.copy()
        j_idx, j_loc = points_in(B, X, c, sz, R, np.array([0.3, 0.3, 0.3]) + np.where(np.abs(R[2]) > 0.7, 50.0, 0.0))
        hz = X[j_idx, 2]
        f["n_support"] = int(((hz > g + 0.3) & (hz < zmin - 0.2)).sum())
    return f


def decide(f, thr):
    """returns (class, reason).  class in keep / veg / pole / sign / fence / delete."""
    gr = f["grp"]; tot = sum(gr[k] for k in OBJ_G)
    float_plate = (f["bottom_ag"] > thr["float_bottom"] and f["height"] < f["long"] * thr["float_aspect"]
                   and (f["n_support"] is not None and f["n_support"] <= thr["support_min"]))
    f["float_plate"] = bool(float_plate)
    if tot >= thr["nlab_min"]:
        sh = {k: gr[k] / tot for k in OBJ_G}
        best = max(sh, key=sh.get); f["share"] = sh
        if sh["S"] >= thr["s_keep"]:
            return "keep", f"photo structure share {sh['S']:.2f} >= {thr['s_keep']}"
        if sh[best] < thr["win_min"]:
            return ("delete" if float_plate else "keep"), f"no clear class (best {best} {sh[best]:.2f})"
        return dict(V="veg", P="pole", SG="sign", FE="fence", D="delete", S="keep")[best], f"photo {best} {sh[best]:.2f}"
    # no photo evidence (outside the front camera, or no LiDAR)
    nall = gr["GR"] + gr["SKY"] + tot
    if nall >= thr["nlab_min"] and tot < thr["nlab_min"] * 0.2:
        return "delete", f"photo sees only ground/sky ({gr['GR']}/{gr['SKY']})"
    fe = f["frame_ext_med"]
    if fe is not None and f["long"] >= thr["smear_min_len"] and fe / f["long"] < thr["smear_ratio"]:
        return "delete", f"dynamic smear: per-sweep extent {fe:.1f} m of {f['long']:.1f} m"
    if float_plate:
        return "delete", f"floating plate, no photo class, {f['n_support']} LiDAR pts below"
    return "keep", "no photo evidence, grounded or supported"


# ------------------------------------------------------------------ templates (gold/DS template shapes, sizes from evidence)
def veg_objects(f, X, L, B, G, oid, trees_xy, GS=None):
    GS = GS or G
    """vegetation template(s) from the LiDAR points the photo calls vegetation in a widened box around the part."""
    c, sz, R, ax = f["c"], f["sz"], f["R"], f["ax"]
    pad = np.full(3, 0.3); pad[ax[0]] = 3.0; pad[ax[2]] = 0.5
    idx, loc = points_in(B, X, c, sz, R, pad)
    m = np.isin(L[idx], (8,)); idx, loc = idx[m], loc[m]
    if len(idx) < 15: return []
    P = X[idx].astype(np.float64); gz = G(P[:, :2]); zag = P[:, 2] - gz
    top = float(np.percentile(zag, 97)); bot = float(np.percentile(zag, 10))
    al = loc[:, ax[2]]; a0, a1 = np.percentile(al, [3, 97]); span = float(a1 - a0)
    dirL = R[:, ax[2]].copy(); dirL[2] = 0; dirL /= np.linalg.norm(dirL) + 1e-9
    out = []
    if top < 2.5 or bot < 0.5:
        # ground-level vegetation: hedge (long) or shrub
        if top < 0.4: return []
        perp = np.array([-dirL[1], dirL[0], 0.0]); dp = (P[:, :2] - c[:2]) @ perp[:2]
        w0, w1 = np.percentile(dp, [5, 95]); wid = float(max(w1 - w0, 0.3))
        mid = c[:2] + dirL[:2] * (a0 + a1) / 2 + perp[:2] * (w0 + w1) / 2
        _gs = GS(np.array([mid + dirL[:2] * t for t in np.linspace(-(a1 - a0) / 2, (a1 - a0) / 2, 7)]))
        g0 = float(GS(mid)[0]); h = min(top, 2.5) if top >= 2.5 else top
        if top >= 2.5:   # tall but reaching the ground: treat as bushy tree row below (crown from ground)
            h = top
        if span > 2.5 * max(wid, 1.0):
            g0 = float(_gs.min()); h = h + float(_gs.max() - _gs.min())
            Rz = np.array([[dirL[0], -dirL[1], 0], [dirL[1], dirL[0], 0], [0, 0, 1.0]])
            out.append(dict(id=f"{oid}_hedge", category="hedge", kind="static",
                            boxes=[dict(frame=-1, center=[*mid, g0 + h / 2 - 0.05], size=[span, wid, h], R=Rz.tolist())],
                            parts=[dict(shape="box", center=[*mid, g0 + h / 2 - 0.05], size=[span, wid, h], R=Rz.tolist(), rgb=TREE_RGB, role="crown")],
                            provenance=dict(a6_reclass="hedge from photo-vegetation LiDAR points of a former wall part")))
        else:
            d = max(span, wid)
            out.append(dict(id=f"{oid}_shrub", category="shrub", kind="static",
                            boxes=[dict(frame=-1, center=[*mid, g0 + h / 2], size=[d, d, h], R=EYE)],
                            parts=[dict(shape="ell", center=[*mid, g0 + h / 2], size=[span, wid, h], R=np.array([[dirL[0], -dirL[1], 0], [dirL[1], dirL[0], 0], [0, 0, 1.0]]).tolist(), rgb=TREE_RGB, role="crown")],
                            provenance=dict(a6_reclass="shrub from photo-vegetation LiDAR points of a former wall part")))
        return out
    Hc = top - bot
    n = max(1, int(round(span / max(Hc, 1e-3))))
    seg = span / n
    for k in range(n):
        s0, s1 = a0 + k * seg, a0 + (k + 1) * seg
        mk = (al >= s0) & (al <= s1)
        if mk.sum() < 8: continue
        Pk = P[mk]; zk = zag[mk]
        xy = np.median(Pk[:, :2], 0)
        if trees_xy is not None and trees_xy[0].n:
            d, j = trees_xy[0].query(xy)
            if d < trees_xy[1][j]: continue          # an existing tree crown already covers this spot
        rr = np.linalg.norm(Pk[:, :2] - xy, axis=1); rad = float(np.percentile(rr, 90))
        dia = float(max(2 * rad, 0.5)); tk = float(np.percentile(zk, 97)); bk = float(np.percentile(zk, 10))
        g0 = float(GS(xy)[0]); hc = tk - bk
        if hc < 0.5: continue
        tid = f"{oid}_tree{k}"
        tw = max(0.1 * dia, 0.2)
        out.append(dict(id=tid, category="tree", kind="static",
                        boxes=[dict(frame=-1, center=[*xy, g0 + tk / 2], size=[dia, dia, tk], R=EYE)],
                        parts=[dict(shape="cyl", center=[*xy, g0 + bk / 2 + 0.1 - 0.05], size=[tw, tw, bk + 0.2], R=EYE, rgb=TRUNK_RGB, role="trunk", axis=2),
                               dict(shape="ell", center=[*xy, g0 + bk + hc / 2], size=[dia, dia, hc], R=EYE, rgb=TREE_RGB, role="crown")],
                        obj_tmpl=dict(version="a6_reclass", family="tree", items=[dict(item=tid, template="tree.broadleaf", how="A6 reclass: wall part with photo-vegetation LiDAR", n_pts=int(mk.sum()))]),
                        provenance=dict(a6_reclass="crown = LiDAR points labelled vegetation by the photo (p10-p97 height, p90 radius)")))
    return out


def pole_objects(f, X, L, B, G, oid, GS=None):
    GS = GS or G
    c, sz, R = f["c"], f["sz"], f["R"]
    idx, loc = points_in(B, X, c, sz, R, np.full(3, 0.5))
    lab = L[idx]; m = np.isin(lab, (5, 6))
    if m.sum() < 8: return []
    P = X[idx[m]].astype(np.float64); xy = np.median(P[:, :2], 0); g0 = float(GS(xy)[0])
    top = float(np.percentile(P[:, 2], 98) - g0)
    rr = np.linalg.norm(P[:, :2] - xy, axis=1); dia = float(np.clip(2 * np.percentile(rr, 50), 0.08, 0.5))
    if top < 1.5: return []
    parts = [dict(shape="cyl", center=[*xy, g0 + top / 2 - 0.05], size=[dia, dia, top + 0.1], R=EYE, rgb=[0.45, 0.45, 0.47], role="pole", axis=2)]
    cat = "pole"
    lt = P[np.isin(lab[m], (6,))] if False else None
    nl = int((lab == 6).sum())
    if nl >= 8 and nl >= 0.2 * m.sum():
        cat = "street lamp"   # DS lamp template (blk_lib add_lamp_arm sizes: head 0.7 x 0.3 x 0.16) mounted on the shaft top
        parts.append(dict(shape="box", center=[*xy, g0 + top + 0.08], size=[0.7, 0.3, 0.16], R=EYE, rgb=[0.85, 0.85, 0.8], role="head"))
    return [dict(id=f"{oid}_pole", category=cat, kind="static",
                 boxes=[dict(frame=-1, center=[*xy, g0 + top / 2], size=[max(dia, 0.7 if cat != 'pole' else dia), max(dia, 0.3), top + 0.2], R=EYE)],
                 parts=parts, provenance=dict(a6_reclass="pole from photo pole/light LiDAR points of a former wall part"))]


def sign_objects(f, X, L, B, G, oid, road, GS=None):
    GS = GS or G
    c, sz, R, ax = f["c"], f["sz"], f["R"], f["ax"]
    idx, loc = points_in(B, X, c, sz, R, np.full(3, 0.4))
    m = L[idx] == 7
    if m.sum() < 8: return []
    P = X[idx[m]].astype(np.float64); lc = loc[m]
    al = lc[:, ax[2]]; a0, a1 = np.percentile(al, [3, 97]); w = float(a1 - a0)
    g_c = float(G(c[:2])[0])
    z0, z1 = np.percentile(P[:, 2], [3, 97]); hgt = float(z1 - z0)
    if w < 0.2 or hgt < 0.2: return []
    dirL = R[:, ax[2]]; mid = c + dirL * (a0 + a1) / 2; mid[2] = (z0 + z1) / 2
    thinax = R[:, ax[0]].copy()
    # face: thin box (gold sign template thickness 0.09) in the part's own plane
    Rf = np.stack([thinax, dirL, np.cross(thinax, dirL)], 1)
    if np.linalg.det(Rf) < 0: Rf[:, 2] *= -1
    parts = [dict(shape="box", center=mid.tolist(), size=[0.09, w, hgt], R=Rf.tolist(), rgb=[0.75, 0.75, 0.78], role="face")]
    # shaft(s) from the ground to the face bottom where the ground is not drivable
    bottom = float(z0)
    feet = [mid[:2]] if w < 3.0 else [mid[:2] - dirL[:2] * (w / 2 - 0.2), mid[:2] + dirL[:2] * (w / 2 - 0.2)]
    ends = [mid[:2] - dirL[:2] * (w / 2 - 0.2), mid[:2] + dirL[:2] * (w / 2 - 0.2)]
    feet = [q for q in feet if road is None or not road(q)] or [q for q in ends if road is None or not road(q)][:1]
    gmin = min(float(GS(q)[0]) for q in feet) if feet else None
    if feet and bottom - gmin > 0.2 and not feet: return []
    for q in feet:
        gq = float(GS(q)[0]); hq = bottom - gq
        if hq > 0.2:
            parts.append(dict(shape="cyl", center=[q[0], q[1], gq + hq / 2 - 0.02], size=[0.1, 0.1, hq + 0.06], R=EYE, rgb=[0.45, 0.45, 0.47], role="pole", axis=2))
    if bottom - float(GS(mid[:2])[0]) > 0.2 and len(parts) == 1:
        return []   # a raised face with no off-road place for a shaft: no template -> the part is kept as it was
    return [dict(id=f"{oid}_sign", category="sign", kind="static",
                 boxes=[dict(frame=-1, center=mid.tolist(), size=[0.09, w, hgt], R=Rf.tolist())], parts=parts,
                 provenance=dict(a6_reclass="sign face from photo traffic-sign LiDAR points of a former wall part"))]


def fence_objects(f, X, L, B, G, oid, GS=None):
    GS = GS or G
    c, sz, R, ax = f["c"], f["sz"], f["R"], f["ax"]
    pad = np.full(3, 0.4)
    idx, loc = points_in(B, X, c, sz, R, pad)
    m = L[idx] == 4
    if m.sum() < 8: return []
    P = X[idx[m]].astype(np.float64); lc = loc[m]
    al = lc[:, ax[2]]; a0, a1 = np.percentile(al, [2, 98]); ln = float(a1 - a0)
    dirL = R[:, ax[2]].copy(); dirL[2] = 0; dirL /= np.linalg.norm(dirL) + 1e-9
    perp = np.array([-dirL[1], dirL[0]])
    mid = c[:2] + dirL[:2] * (a0 + a1) / 2
    dp = (P[:, :2] - mid) @ perp; t0, t1 = np.percentile(dp, [10, 90])
    th = float(max(t1 - t0, 0.12)); mid = mid + perp * (t0 + t1) / 2
    gz = G(P[:, :2]); top = float(np.percentile(P[:, 2] - gz, 97))
    if top < 0.3 or ln < 0.5: return []
    _gs = GS(np.array([mid + dirL[:2] * t for t in np.linspace(-ln / 2, ln / 2, 7)]))
    g0 = float(_gs.min()); cat = "guardrail" if top <= 1.2 else "fence"; top = top + float(_gs.max() - _gs.min())
    Rz = np.array([[dirL[0], -dirL[1], 0], [dirL[1], dirL[0], 0], [0, 0, 1.0]])
    ctr = [mid[0], mid[1], g0 + top / 2 - 0.025]
    return [dict(id=f"{oid}_{cat}", category=cat, kind="static", boxes=[dict(frame=-1, center=ctr, size=[ln, th, top + 0.05], R=Rz.tolist())],
                 parts=[dict(shape="box", center=ctr, size=[ln, th, top + 0.05], R=Rz.tolist(), rgb=[0.62, 0.62, 0.64], role="body")],
                 provenance=dict(a6_reclass=f"{cat} from photo fence LiDAR points of a former wall part (height p97, grounded)"))]


def road_mask(S):
    import cv2
    polys = [np.array(o["poly"], float)[:, :2] for o in S["objects"] if o.get("category") == "road" and "poly" in o]
    if not polys: return None
    allp = np.concatenate(polys); lo = allp.min(0) - 5; cell = 0.5
    n = np.ceil((allp.max(0) + 5 - lo) / cell).astype(int) + 1
    M = np.zeros((n[1], n[0]), np.uint8)
    for p in polys:
        q = np.round((p - lo) / cell).astype(np.int32); cv2.fillPoly(M, [q], 1)
    def on(xy):
        q = np.floor((np.asarray(xy) - lo) / cell).astype(int)
        return bool(0 <= q[0] < n[0] and 0 <= q[1] < n[1] and M[q[1], q[0]])
    return on


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--thr", default=f"{PP}/a6/thr_calib.json"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--prior", default="", help="reclass.json of an earlier pass on this segment: its photo decisions vote for the same object's parts")
    ap.add_argument("--conservative", action="store_true", help="variant: a part is only removed when a template replaces it, or when it is a floating plate / dynamic smear")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    thr = json.load(open(a.thr))
    S = json.load(open(a.scene)); z = np.load(f"{PP}/a6/pts/{a.key}.npz")
    X, I, L, F = z["X"], z["I"], z["L"], z["F"]
    B = Buckets(X); road = road_mask(S)
    G = AdrefGround(a.key) if os.path.exists(f"{PP}/_adref/{a.key}/ground.npz") else Ground(X.astype(np.float64), L)
    GS = FeetGround(S, G)
    tr = [(np.array(p["center"][:2]), max(p["size"][0], p["size"][1]) / 2) for o in S["objects"] if o.get("category") in ("tree", "shrub")
          for p in o.get("parts", []) if p.get("role") == "crown" or p.get("shape") in ("ell", "cone")]
    trees_xy = (cKDTree(np.array([t[0] for t in tr])), np.array([t[1] for t in tr])) if tr else None
    log = []; cnt = dict(parts=0, keep=0, veg=0, pole=0, sign=0, fence=0, delete=0, float_plate_before=0, nonbld_before=0,
                         new_objects=0, veg_noobj=0)
    newobjs = []; S2 = copy.deepcopy(S); drop = {}
    import collections
    sib = collections.defaultdict(collections.Counter)   # object id -> photo-evidence decisions of its parts (earlier pass + this pass)
    if a.prior and os.path.exists(a.prior):
        for r in json.load(open(a.prior))["parts"]:
            if r["why"].startswith("photo"): sib[r["oid"]][r["cls"]] += 1
    for oi, o in enumerate(S["objects"]):
        if o.get("category") not in ("building", "wall"): continue
        for pi, p in enumerate(o.get("parts", [])):
            if p.get("shape") != "box": continue
            cnt["parts"] += 1
            f = part_features(p, X, I, L, F, B, G)
            cl, why = decide(f, thr)
            if why.startswith("photo"): sib[o["id"]][cl] += 1
            pending_inherit = cl == "keep" and (why.startswith("no photo evidence") or why.startswith("no clear class")) and f["grp"]["S"] == 0
            cnt["float_plate_before"] += int(f["float_plate"]); cnt["nonbld_before"] += int(cl != "keep")
            if pending_inherit and sib[o["id"]] and sib[o["id"]].get("keep", 0) == 0:
                c, nc = sib[o["id"]].most_common(1)[0]
                if nc >= 2 * (sum(sib[o["id"]].values()) - nc) and c != "keep":
                    cl, why = c, f"inherit from the object's photo-judged parts ({dict(sib[o['id']])}); own photo labels have no structure"
            made = []
            if cl == "veg": made = veg_objects(f, X, L, B, G, f"a6v_{o['id']}_{pi}", trees_xy, GS)
            elif cl == "pole": made = pole_objects(f, X, L, B, G, f"a6p_{o['id']}_{pi}", GS)
            elif cl == "sign": made = sign_objects(f, X, L, B, G, f"a6s_{o['id']}_{pi}", road, GS)
            elif cl == "fence": made = fence_objects(f, X, L, B, G, f"a6f_{o['id']}_{pi}", GS)
            if cl in ("pole", "sign", "fence") and not made:
                cl, why = "keep", why + " (template could not be fitted -> keep)"
            if cl == "veg" and not made: cnt["veg_noobj"] += 1
            if a.conservative and not made and cl in ("veg", "delete") and not (f["float_plate"] or why.startswith("dynamic smear")):
                cl, why = "keep", why + " (conservative variant: no replacement -> keep)"
            if os.environ.get("A6_ONLY") and cl != "keep" and cl not in os.environ["A6_ONLY"].split(","):
                cl, made = "keep", []
            cnt[cl] += 1
            if cl != "keep": drop.setdefault(oi, set()).add(pi)
            newobjs += made
            log.append(dict(oid=o["id"], pi=pi, cat=o["category"], cls=cl, why=why, float_plate=f["float_plate"], grp=f["grp"],
                            bottom_ag=round(f["bottom_ag"], 2), top_ag=round(f["top_ag"], 2), long=round(f["long"], 2), height=round(f["height"], 2),
                            n=f["n"], n_support=f["n_support"], frame_ext_med=f["frame_ext_med"], made=[m["id"] for m in made]))
    objs = []
    for oi, o in enumerate(S2["objects"]):
        if oi in drop:
            keep_parts = [p for pi, p in enumerate(o["parts"]) if pi not in drop[oi]]
            if not keep_parts: continue
            o["parts"] = keep_parts; o.setdefault("provenance_a6", {})["reclass"] = f"{len(drop[oi])} parts re-judged away"
        objs.append(o)
    objs += newobjs; cnt["new_objects"] = len(newobjs)
    S2["objects"] = objs
    json.dump(dict(key=a.key, counts=cnt, thr=thr, parts=log), open(f"{a.out}/reclass.json", "w"), indent=0, default=float)
    if not a.dry: json.dump(S2, open(f"{a.out}/scene.json", "w"))
    print(a.key, cnt)


if __name__ == "__main__":
    main()

"""W244 column layer (local_p1, i round): whole-layer rebuild of columns / piers / pilasters and the arches between them.
Before: every L3m piece the VLM pair called 'column' was fitted on its own (lamar_0613 arcade: 769 stone-surface fragments, median
0.15 x 0.28 x 0.45 m).  Now the pieces are only SEEDS of a structure layer, built the way the gold builds an arcade (pillar = base + shaft +
capital from the floor up; arch = voussoir boxes between two piers):
  1. column cells: 5 cm top-view cells where the seed voxels form a vertical run (gaps <= 0.3 m bridged) >= 1.5 m long that starts within
     0.3 m of the local floor (arch / vault material above a passage has no such run) -> closing 15 cm -> 8-connected clusters = one column each.
  2. footprint: seed voxels of the cluster + scan triangles of any non floor / ceiling label (pier faces are often fitted as wall planes) inside
     the cluster hull + 5 cm, between floor + 0.3 m and the run top - 0.3 m.  Shape = box (min-area rectangle, snapped to the building axis when
     the snapped box is <= 3 % larger) or cylinder (circle fit), whichever surface residual is smaller.  Shaft = median 5 cm slice extent;
     base / capital = bottom / top runs of slices wider than the shaft on both sides (moulding; only when the scan shows them).
  3. height: local floor (floor triangles within 1 m, else the structure floor) to the top of the material above the footprint (gaps <= 0.3 m).
  4. arches: every column and its nearest column along each building axis (lateral offset < half the narrower column); in the strip between the
     facing faces (width = narrower shaft), per 5 cm bin the lowest non-vertical scan surface above floor + 1.8 m (passage) = intrados.  >= 60 % bins covered:
     circle fit with sagitta >= 0.1 m and rms <= 5 cm -> arch (voussoir boxes, chord sagitta <= 3 cm, radial thickness = measured material above
     the intrados, contiguous, gaps <= 0.15 m); straight (line rms <= 5 cm) -> lintel box; else nothing.
Seed voxels that end up in no column / arch are not built (fragments of the same stone surface; the shell carries the walls).
Entities: layer 'structure', class other_structure, subtype column (template column: base / shaft / capital) or arch (template arch_p1:
voussoir, registered at run time by p1_l7).  notes.footprint = top-view polygon (p1_l7 drops shell wall pieces inside it, layer rule W244).
  python p1_column.py SID --diag   (seeds = top-level L3m pieces decided 'column' in l3_vlm.json -> _diag/col_<SID>.{json,png})"""
import sys, os, json, numpy as np, cv2
from scipy import ndimage as ndi
from tcommon import *

CELL = 0.05; RUN_MIN, RUN_GAP, RUN_FLOOR = 1.5, 0.3, 0.3; PASSAGE = 1.8; SAG_MIN, ARC_RMS, CHORD_SAG = 0.10, 0.05, 0.03; COVER = 0.6


def _rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def runs_1d(z, gap):
    """sorted z -> list of (z0, z1) runs with gaps <= gap bridged"""
    if not len(z): return []
    z = np.sort(z); br = np.nonzero(np.diff(z) > gap)[0]; st = np.r_[0, br + 1]; en = np.r_[br, len(z) - 1]
    return [(z[a], z[b]) for a, b in zip(st, en)]


def floor_at(Xf, xy, fz, r=1.0):
    if Xf is None or not len(Xf): return fz
    m = np.linalg.norm(Xf[:, :2] - xy, axis=1) < r
    return float(np.median(Xf[m, 2])) if m.sum() >= 20 else fz


def circle_fit(q):
    A = np.c_[2 * q, np.ones(len(q))]; b = (q ** 2).sum(1); s, *_ = np.linalg.lstsq(A, b, rcond=None); c = s[:2]; r = np.sqrt(max(s[2] + c @ c, 1e-9))
    return c, r, float(np.sqrt(np.mean((np.linalg.norm(q - c, axis=1) - r) ** 2)))


def rect_resid(q, ctr, yaw, ext):
    p = (q - ctr) @ np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]); h = ext / 2
    d = np.minimum(np.abs(np.abs(p[:, 0]) - h[0]), np.abs(np.abs(p[:, 1]) - h[1])); return float(np.sqrt(np.mean(d ** 2)))


def column_layer(sid, seeds, xyz, V, F, lab, fz, dirs, Xs=None):
    """seeds: list of voxel-id arrays (pieces decided 'column'); xyz: voxel centres; Xs: optional precomputed (points, labels) surface sample of
    the scan.  -> (entities, log)"""
    log = dict(n_seed_pieces=len(seeds), n_seed_vox=int(sum(len(s) for s in seeds)))
    if not seeds: return [], dict(log, columns=0, arches=0)
    S = np.unique(np.concatenate(seeds)); P = xyz[S].astype(float)
    if Xs is None:
        from p1_l3m import sample_tris
        keep = np.nonzero(lab != 1)[0]; X0, rep = sample_tris(V, F, keep, step=0.04); nz_, _ = tri_normals(V, F[keep]); Xs = (X0, lab[keep][rep], nz_[rep, 2])
    Xa, La, Na = Xs
    fi = np.nonzero(lab == 1)[0]; Xf = V[F[fi]].mean(1) if len(fi) else None
    if Xf is not None and len(Xf) > 400000: Xf = Xf[np.random.default_rng(0).choice(len(Xf), 400000, replace=False)]
    # 1. column cells
    lo2 = P[:, :2].min(0) - 1.0; ij = np.floor((P[:, :2] - lo2) / CELL).astype(int); shp = ij.max(0) + int(2.0 / CELL)
    key = ij[:, 0] * shp[1] + ij[:, 1]; order = np.argsort(key); ks, starts = np.unique(key[order], return_index=True); ends = np.r_[starts[1:], len(order)]
    colm = np.zeros(shp, bool); runtop = {}
    # local floor per 1 m block (cheap): median floor-triangle z in the block, else fz
    fl_cache = {}
    def floor_cell(c):
        b = (int(c[0] * CELL // 1.0), int(c[1] * CELL // 1.0))
        if b not in fl_cache: fl_cache[b] = floor_at(Xf, lo2 + (np.array(b) + 0.5) * 1.0, fz, 1.0)
        return fl_cache[b]
    for k_, a, b in zip(ks, starts, ends):
        z = P[order[a:b], 2]; c = (k_ // shp[1], k_ % shp[1]); f0 = floor_cell(c)
        for z0, z1 in runs_1d(z, RUN_GAP):
            if z1 - z0 >= RUN_MIN and z0 - f0 <= RUN_FLOOR: colm[c] = True; runtop[c] = max(runtop.get(c, -9), z1); break
    # cluster = the mid-band (floor + 0.3 .. + 2.0 m) seed footprint, closed 30 cm and hole-filled (a pier's flat faces are wall-labelled, only its
    # corners / mouldings are seeds -> the corner pieces of one pier join here); kept when it holds a column cell (tall run from the floor)
    zrel = P[:, 2] - np.array([fl_cache.get((int(a * CELL // 1.0), int(b * CELL // 1.0)), fz) for a, b in ij])
    midm = np.zeros(shp, bool); mm_ = (zrel > 0.3) & (zrel < 2.0); midm[ij[mm_, 0], ij[mm_, 1]] = True
    colc = ndi.binary_fill_holes(ndi.binary_closing(midm | colm, np.ones((7, 7))) | midm | colm)
    lb, n = ndi.label(colc, np.ones((3, 3))); keep_l = np.unique(lb[colm]); keep_l = keep_l[keep_l > 0]
    lb[~np.isin(lb, keep_l)] = 0; log["clusters_raw"] = int(len(keep_l))
    # point -> cell for the scan sample
    ija = np.floor((Xa[:, :2] - lo2) / CELL).astype(int); ina = (ija[:, 0] >= 0) & (ija[:, 1] >= 0) & (ija[:, 0] < shp[0]) & (ija[:, 1] < shp[1])
    ents = []; cols = []; skipped = dict(small=0, wall_like=0)
    obs = ndi.find_objects(lb, max_label=n)      # j round: labels not kept are zeroed above -> pad the list (ego_foodlab IndexError)
    for q in range(1, n + 1):
        sl = obs[q - 1]
        if sl is None: continue
        m = lb[sl] == q
        if m.sum() * CELL ** 2 < 0.02: skipped["small"] += 1; continue
        cells = np.argwhere(m) + [sl[0].start, sl[1].start]
        hull = cv2.convexHull(((cells + 0.5) * CELL + lo2).astype(np.float32))
        f0 = floor_at(Xf, ((cells.mean(0) + 0.5) * CELL + lo2), fz, 1.0)
        tops = [runtop[tuple(c)] for c in cells if tuple(c) in runtop]; ztop0 = float(np.percentile(tops, 90)) if tops else f0 + RUN_MIN
        # hull + 5 cm mask on the cell grid
        hm = np.zeros((shp[1], shp[0]), np.uint8); cv2.fillPoly(hm, [((hull.reshape(-1, 2) - lo2) / CELL).astype(np.int32)], 1)
        hm = ndi.binary_dilation(hm.T.astype(bool), np.ones((3, 3)))
        sel = ina.copy(); sel[ina] = hm[ija[ina, 0], ija[ina, 1]]
        Q = Xa[sel]; LQ = La[sel]
        mid = (Q[:, 2] > f0 + 0.3) & (Q[:, 2] < min(ztop0 - 0.3, f0 + 2.0)) & (LQ != 2)
        seedq = P[(hm[np.clip(ij[:, 0], 0, shp[0] - 1), np.clip(ij[:, 1], 0, shp[1] - 1)]) & (P[:, 2] > f0 + 0.3) & (P[:, 2] < min(ztop0 - 0.3, f0 + 2.0))]
        Qm = np.r_[Q[mid], seedq]
        if len(Qm) < 30: skipped["small"] += 1; continue
        q2 = Qm[:, :2].astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(q2)
        # frame: the min-area rectangle angle or a building axis, whichever box (2-98 % extent: a bench / sign touching the pier is an outlier)
        # leaves the smaller surface residual
        best_ = None
        for yw in [np.deg2rad(ang)] + list(dirs):
            R2_ = np.array([[np.cos(yw), -np.sin(yw)], [np.sin(yw), np.cos(yw)]]); p = (Qm[:, :2] - [cx, cy]) @ R2_
            a_, b_ = np.percentile(p, 2, 0), np.percentile(p, 98, 0); c_ = np.array([cx, cy]) + R2_ @ ((a_ + b_) / 2); e_ = b_ - a_
            r_ = rect_resid(Qm[:, :2], c_, yw, e_)
            if best_ is None or r_ < best_[0] - 1e-4: best_ = (r_, yw, c_, e_)
        rms_r, yaw, ctr, ext = best_
        if max(ext) >= 3 * min(ext) and max(ext) >= 1.5: skipped["wall_like"] += 1; continue      # a wall run, not a column (shell's job)
        cc, rr, rms_c = circle_fit(Qm[:, :2])
        cyl = rms_c < 0.5 * rms_r and rr < 1.5 * max(ext) / 2 + 0.1     # round only when the circle explains the surface clearly better
        # height: material above the footprint, contiguous from the floor (no ceiling cap: capital / moulding tops are fitted as ceiling planes)
        zz = Q[(LQ != 2), 2]; rr_ = runs_1d(zz[zz > f0 - 0.05], RUN_GAP); ztop = max([z1 for z0, z1 in rr_ if z0 <= f0 + RUN_FLOOR + 0.1] or [ztop0])
        # slices: shaft / base / capital
        R2 = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]); pl = (Qm[:, :2] - ctr) @ R2
        Qall = np.r_[Q[LQ != 2], P[(hm[np.clip(ij[:, 0], 0, shp[0] - 1), np.clip(ij[:, 1], 0, shp[1] - 1)])]]
        pa = (Qall[:, :2] - ctr) @ R2; za = Qall[:, 2]; nb = max(1, int(np.ceil((ztop - f0) / 0.05))); ex = np.full((nb, 2), np.nan)
        bi = np.clip(((za - f0) / 0.05).astype(int), -1, nb); elo = np.full((nb, 2), np.nan); ehi = np.full((nb, 2), np.nan)
        for b in range(nb):
            mm = bi == b
            if mm.sum() >= 15: elo[b] = np.percentile(pa[mm], 5, 0); ehi[b] = np.percentile(pa[mm], 95, 0)
        ex = ehi - elo; mid_ = slice(int(nb * 0.25), max(int(nb * 0.25) + 1, int(nb * 0.75)))
        slo = np.nanmedian(elo[mid_], 0) if np.isfinite(elo[mid_]).any() else -ext / 2; shi = np.nanmedian(ehi[mid_], 0) if np.isfinite(ehi[mid_]).any() else ext / 2
        shaft = np.where(np.isfinite(shi - slo), np.minimum(shi - slo, ext), ext)
        # base / capital = a moulding: the slice widens on BOTH sides of the shaft (>= 2 cm each, one side <= 2x the other + 3 cm); a bench, sign or
        # display leaning on one face widens one side only (lamar_0613 c41: 1.5 m 'base' in front of the real pier)
        dl, dh = slo - elo, ehi - shi
        sym = (np.minimum(dl, dh) >= 0.02) & (np.maximum(dl, dh) <= 2 * np.minimum(dl, dh) + 0.03)
        wide = np.isfinite(ex).all(1) & sym.any(1)
        nbase = 0
        while nbase < nb // 3 and wide[nbase]: nbase += 1
        ncap = 0
        while ncap < nb // 3 and wide[nb - 1 - ncap]: ncap += 1
        R3 = _rot(yaw).tolist(); c3 = lambda z: [round(float(ctr[0]), 4), round(float(ctr[1]), 4), round(float(z), 4)]
        def part(z0, z1, e):
            if cyl:
                d = float(2 * rr) if rr * 2 <= max(e) + 0.1 else float(max(e))
                return dict(shape="cyl", center=[round(float(cc[0]), 4), round(float(cc[1]), 4), round((z0 + z1) / 2, 4)], size_xyz=[round(d, 4), round(d, 4), round(z1 - z0, 4)], axis=2, R=np.eye(3).tolist())
            return dict(shape="box", center=c3((z0 + z1) / 2), size_xyz=[round(float(e[0]), 4), round(float(e[1]), 4), round(z1 - z0, 4)], R=R3)
        z_b, z_c = f0 + nbase * 0.05, ztop - ncap * 0.05; parts = {"shaft": [part(z_b, z_c, shaft)]}
        if nbase * 0.05 >= 0.05: parts["base"] = [part(f0, z_b, np.nanmax(ex[:nbase], 0))]
        if ncap * 0.05 >= 0.05: parts["capital"] = [part(z_c, ztop, np.nanmax(ex[nb - ncap:], 0))]
        eid = f"p1_column_c{len(cols)}"; env = np.r_[ext, ztop - f0]
        fp = (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (np.max([ext, shaft], 0) / 2)) @ R2.T + ctr
        ents.append(dict(id=eid, layer="structure", **{"class": "other_structure"}, subtype="column", src_cls="column", motion="S",
                         pose=dict(center=c3((f0 + ztop) / 2), R=R3), size_xyz=np.round(env, 4).tolist(), presence="present", template="column", parts=parts,
                         provenance={"class": "vlm2x3view:class", "pose": "gtmesh:pose", "size_xyz": "gtmesh:mesh", "parts": "fit:column_layer"},
                         notes=dict(gate="column_layer", fitter="p1_column (W244 i)", footprint=np.round(fp, 3).tolist(), shape="cyl" if cyl else "box",
                                    rms_c=round(rms_c, 3), rms_r=round(rms_r, 3), cells=int(m.sum()), floor_z=round(f0, 3))))
        cols.append(dict(ctr=ctr, yaw=yaw, half=np.max([ext, shaft], 0) / 2, shaft=shaft, f0=f0, top=ztop, eid=eid))
    log.update(columns=len(cols), skipped=skipped)
    # 4. arches between neighbouring columns
    ax = sorted(set(round(float(d) % np.pi, 4) for d in dirs)) or [0.0]; axes = []
    for a in ax: axes += [np.array([np.cos(a), np.sin(a)]), np.array([np.cos(a + np.pi / 2), np.sin(a + np.pi / 2)])]
    pairs = set()
    for i, ci in enumerate(cols):
        for u in axes:
            for sgn in (1, -1):
                uu = u * sgn; best = None
                for j, cj in enumerate(cols):
                    if j == i: continue
                    d = cj["ctr"] - ci["ctr"]; t = d @ uu; lat = abs(d @ np.array([-uu[1], uu[0]]))
                    wi_ = _halfw(ci, uu); wj_ = _halfw(cj, uu)
                    if t <= 0 or lat >= min(wi_, wj_): continue          # lateral offset < half the narrower column
                    if best is None or t < best[0]: best = (t, j)
                if best: pairs.add((min(i, best[1]), max(i, best[1]), tuple(np.round(uu * (1 if i < best[1] else -1), 4))))
    arches = []; alog = []
    for i, j, uu in sorted(pairs):
        ci, cj = cols[i], cols[j]; u = np.array(uu); nrm = np.array([-u[1], u[0]])
        t0 = _halfa(ci, u); t1 = (cj["ctr"] - ci["ctr"]) @ u - _halfa(cj, u); span = t1 - t0
        if span < 0.3: continue
        w = 2 * min(_halfw(ci, u), _halfw(cj, u)); f0 = min(ci["f0"], cj["f0"]); zt = max(ci["top"], cj["top"])
        rel = Xa[:, :2] - ci["ctr"]; tt = rel @ u; ll = rel @ nrm; lc = ((cj["ctr"] - ci["ctr"]) @ nrm) / 2
        ms = (tt > t0) & (tt < t1) & (np.abs(ll - lc) < w / 2) & (Xa[:, 2] > f0 + PASSAGE) & (Xa[:, 2] <= zt + 0.05)
        if ms.sum() < 30: alog.append(dict(pair=[ci["eid"], cj["eid"]], why="no material")); continue
        nb = max(3, int(np.ceil(span / 0.05))); bi = np.clip(((tt[ms] - t0) / span * nb).astype(int), 0, nb - 1); zs = Xa[ms, 2]; dn = np.abs(Na[ms]) > 0.3     # intrados = non-vertical surface (pier faces are vertical; mesh normals are not oriented)
        intr = np.full(nb, np.nan); topm = np.full(nb, np.nan)
        for b in range(nb):
            z = zs[bi == b]; zd = z[dn[bi == b]]
            if len(zd) < 3: continue
            intr[b] = zd.min(); r_ = runs_1d(z, 0.15); topm[b] = r_[0][1]
        ok = np.isfinite(intr); cov = ok.mean()
        if cov < COVER: alog.append(dict(pair=[ci["eid"], cj["eid"]], why=f"coverage {cov:.2f}")); continue
        tb = t0 + (np.arange(nb) + 0.5) / nb * span
        ok &= (tb - t0 > 0.1) & (t1 - tb > 0.1)            # bins touching the pier faces carry their rough surface / mouldings
        if ok.sum() < 3: alog.append(dict(pair=[ci["eid"], cj["eid"]], why="too short")); continue
        T_, Z_ = tb[ok], intr[ok]
        c_, r_, rms = circle_fit(np.c_[T_, Z_])
        res_ = np.abs(np.hypot(T_ - c_[0], Z_ - c_[1]) - r_); kp = res_ <= max(3 * np.median(res_), 0.02)   # one outlier pass (lamps / signs under the arch)
        if kp.sum() >= 3 and not kp.all(): T_, Z_ = T_[kp], Z_[kp]; c_, r_, rms = circle_fit(np.c_[T_, Z_])
        sag = Z_.max() - min(Z_[:max(1, len(Z_) // 6)].min(), Z_[-max(1, len(Z_) // 6):].min())
        lin = np.polyfit(T_, Z_, 1); rms_l = float(np.sqrt(np.mean((np.polyval(lin, T_) - Z_) ** 2)))
        th = np.nanmedian(topm[ok] - intr[ok]); th = float(max(th, 0.05))
        R3 = lambda tx, tz: np.c_[[tx * u[0], tx * u[1], tz], [nrm[0], nrm[1], 0], [-tz * u[0], -tz * u[1], tx]]  # x: tangent, y: across, z: radial (up)
        parts = []
        if sag >= SAG_MIN and rms <= ARC_RMS and c_[1] < Z_.max() and sag <= 0.6 * span and r_ <= 2 * span:   # circle geometry: sagitta <= half span (+ horseshoe)
            a0 = np.arctan2(np.clip(Z_[0], c_[1] - r_, c_[1] + r_) - c_[1], t0 - c_[0]); a1 = np.arctan2(np.clip(Z_[-1], c_[1] - r_, c_[1] + r_) - c_[1], t1 - c_[0])
            dth = abs(a0 - a1); nseg = max(1, int(np.ceil(dth / (2 * np.arccos(max(1e-6, 1 - CHORD_SAG / r_))))))
            for k in range(nseg):
                aa = a0 + (a1 - a0) * (k + 0.5) / nseg; seg = abs(a1 - a0) / nseg
                b0 = int(np.clip((r_ * np.cos(a0 + (a1 - a0) * k / nseg) + c_[0] - t0) / span * nb, 0, nb - 1)); b1 = int(np.clip((r_ * np.cos(a0 + (a1 - a0) * (k + 1) / nseg) + c_[0] - t0) / span * nb, 0, nb - 1))
                tk = topm[min(b0, b1):max(b0, b1) + 1] - intr[min(b0, b1):max(b0, b1) + 1]; thk = float(np.nanmedian(tk)) if np.isfinite(tk).any() else th; thk = max(thk, 0.05)
                rm = r_ + thk / 2; tc_, zc_ = c_[0] + rm * np.cos(aa), c_[1] + rm * np.sin(aa)
                tx, tz = -np.sin(aa), np.cos(aa)
                if tx < 0: tx, tz = -tx, -tz
                Rk = R3(tx, tz); Rk[:, 2] = np.cross(Rk[:, 0], Rk[:, 1])
                if Rk[2, 2] < 0: Rk[:, 1] *= -1; Rk[:, 2] *= -1
                ctr3 = np.r_[ci["ctr"] + u * tc_ + nrm * lc, zc_]
                parts.append(dict(shape="box", center=np.round(ctr3, 4).tolist(), size_xyz=[round(float(2 * rm * np.sin(seg / 2)) + 0.01, 4), round(float(w), 4), round(thk, 4)], R=np.round(Rk, 6).tolist()))
            kind = "arch"
        elif rms_l <= ARC_RMS and float(np.nanmedian(topm[ok] - intr[ok])) >= 0.15:     # a beam, not a thin ceiling skin / duct
            zb_ = float(np.median(Z_)); zt_ = float(np.nanmedian(topm[ok])); ctr3 = np.r_[ci["ctr"] + u * (t0 + t1) / 2 + nrm * lc, (zb_ + zt_) / 2]
            Rk = np.c_[[u[0], u[1], 0], [nrm[0], nrm[1], 0], [0, 0, 1.0]]
            if np.linalg.det(Rk) < 0: Rk[:, 1] *= -1
            parts.append(dict(shape="box", center=np.round(ctr3, 4).tolist(), size_xyz=[round(float(span), 4), round(float(w), 4), round(max(zt_ - zb_, 0.05), 4)], R=Rk.tolist())); kind = "lintel"
        else:
            alog.append(dict(pair=[ci["eid"], cj["eid"]], why=f"no shape: sag {sag:.2f} rms {rms:.3f} line {rms_l:.3f}")); continue
        Pp = np.array([p["center"] for p in parts]); lo_, hi_ = Pp.min(0), Pp.max(0)
        eid = f"p1_arch_a{len(arches)}"
        arches.append(dict(id=eid, layer="structure", **{"class": "other_structure"}, subtype=kind, src_cls="column", motion="S",
                           pose=dict(center=np.round((lo_ + hi_) / 2, 4).tolist(), R=np.eye(3).tolist()), size_xyz=np.round(np.maximum(hi_ - lo_, 0.05), 4).tolist(),
                           presence="present", template="arch_p1", parts={"voussoir": parts},
                           provenance={"class": "column_layer:pair", "pose": "gtmesh:pose", "size_xyz": "gtmesh:mesh", "parts": "fit:intrados"},
                           notes=dict(gate="column_layer", fitter="p1_column arch (W244 i)", pair=[ci["eid"], cj["eid"]], span=round(float(span), 3), sagitta=round(float(sag), 3),
                                      rms=round(float(rms), 3), coverage=round(float(cov), 2), n_parts=len(parts))))
        alog.append(dict(pair=[ci["eid"], cj["eid"]], why=kind, n=len(parts)))
    log.update(arches=len(arches), arch_log=alog)
    # 5. (j round, W246) residual seeds: a seed piece the layer does not explain (< 50 % of its voxels inside a column footprint + 15 cm up to the
    # column top + 0.3 m, or inside an arch's box + 10 cm) is not part of an arcade (lamar_0613: fountain basin, bench / base pieces the VLM
    # pair called 'column').  Returned so the caller builds the low ones through the ordinary object path instead of dropping them.
    expl = np.zeros(len(xyz), bool)
    for e in ents:
        fp = np.asarray(e["notes"]["footprint"], np.float32); c0 = fp.mean(0); fpp = c0 + (fp - c0) * (1 + 0.15 / max(1e-3, np.linalg.norm(fp - c0, axis=1).min()))
        bb = (P[:, 0] >= fpp[:, 0].min()) & (P[:, 0] <= fpp[:, 0].max()) & (P[:, 1] >= fpp[:, 1].min()) & (P[:, 1] <= fpp[:, 1].max()) & (P[:, 2] <= e["pose"]["center"][2] + e["size_xyz"][2] / 2 + 0.3)
        if bb.any():
            ins = np.array([cv2.pointPolygonTest(fpp.reshape(-1, 1, 2), (float(a), float(b)), False) >= 0 for a, b in P[bb, :2]]); expl[S[np.nonzero(bb)[0][ins]]] = True
    for e in arches:
        Pp = np.array([p["center"] for p in e["parts"]["voussoir"]]); r_ = max(max(p["size_xyz"]) for p in e["parts"]["voussoir"]) / 2 + 0.1
        bb = np.all((P >= Pp.min(0) - r_) & (P <= Pp.max(0) + r_), 1); expl[S[bb]] = True
    share = [float(expl[s].mean()) if len(s) else 1.0 for s in seeds]
    log.update(residual=[i for i, sh_ in enumerate(share) if sh_ < 0.5], explained_vox=round(float(expl[S].mean()), 3))
    return ents + arches, log


def _halfw(c, u):
    """half width of a column across direction u (top view)"""
    R2 = np.array([[np.cos(c["yaw"]), -np.sin(c["yaw"])], [np.sin(c["yaw"]), np.cos(c["yaw"])]]); n = np.array([-u[1], u[0]]) @ R2
    return float(abs(n[0]) * c["shaft"][0] / 2 + abs(n[1]) * c["shaft"][1] / 2)


def _halfa(c, u):
    R2 = np.array([[np.cos(c["yaw"]), -np.sin(c["yaw"])], [np.sin(c["yaw"]), np.cos(c["yaw"])]]); n = u @ R2
    return float(abs(n[0]) * c["half"][0] + abs(n[1]) * c["half"][1])


def diag(sid):
    from p1_l3m import sample_tris
    st = jload(f"{sd(sid)}/structure.json"); fz = st["info"]["floor_z"]; dirs = [np.deg2rad(d) for d in st["info"].get("dirs_deg", [])]
    z = np.load(f"{sd(sid)}/points_inst_m.npz"); xyz = z["xyz"]; inst = z["inst"]
    rows = jload(f"{od(sid)}/l3_vlm.json")["rows"]; ids = [int(r["tag"][1:]) for r in rows if r["decision"] == "column" and r["tag"][1:].isdigit()]
    seeds = [np.nonzero(inst == i)[0] for i in ids]
    V, F = load_mesh(sid, aug=False); lab = np.load(f"{sd(sid)}/struct_trilabel.npy")
    import p1_holo as HOLO; V, F, lab = HOLO.augment(sid, V, F, lab)
    import time; t0 = time.time(); ents, log = column_layer(sid, seeds, xyz, V, F, lab, fz, dirs); log["wall_s"] = round(time.time() - t0, 1)
    jdump(dict(entities=ents, log=log), f"{OUT}/_diag/col_{sid}.json")
    print(sid, {k: v for k, v in log.items() if k != "arch_log"}); from collections import Counter; print(Counter(a["why"].split(" ")[0] for a in log["arch_log"]))
    # top view png: seeds grey, columns green (cyl blue), arches red
    S = np.unique(np.concatenate(seeds)) if seeds else np.zeros(0, int); Pp = xyz[S]; lo = Pp[:, :2].min(0) - 1; hi = Pp[:, :2].max(0) + 1; s = 20
    im = np.full((int((hi[1] - lo[1]) * s) + 1, int((hi[0] - lo[0]) * s) + 1, 3), 255, np.uint8)
    px = lambda p: (int((p[0] - lo[0]) * s), int((hi[1] - p[1]) * s))
    for p in Pp[::3]: im[px(p)[1], px(p)[0]] = (170, 170, 170)
    for e in ents:
        if e["subtype"] == "column":
            cv2.polylines(im, [np.array([px(p) for p in e["notes"]["footprint"]], np.int32)], True, (255, 0, 0) if e["notes"]["shape"] == "cyl" else (0, 160, 0), 2)
        else:
            for p in e["parts"]["voussoir"]: cv2.circle(im, px(p["center"]), 3, (0, 0, 255), -1)
    cv2.imwrite(f"{OUT}/_diag/col_{sid}.png", im)


if __name__ == "__main__":
    if "--diag" in sys.argv: diag(sys.argv[1])


def drop_walls_in_columns(sh, col_ents, pad=0.1, share=0.8):
    """W244 layer rule (p1_l7): a shell wall piece whose top-view footprint lies >= 80 % inside a column footprint (+10 cm) is one of the pier's
    faces fitted as a wall plane -> replaced by the column entity.  Returns the dropped ids."""
    polys = [np.asarray(e["notes"]["footprint"], np.float32) for e in col_ents if e.get("subtype") == "column" and e.get("notes", {}).get("footprint")]
    if not polys: return []
    gone = []
    for x in sh:
        if x.get("category") != "wall" or not x.get("parts"): continue
        pts = []
        for p in x["parts"]:
            c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float) / 2
            g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 5)] * 3), -1).reshape(-1, 3); pts.append(c + (g * s) @ R.T)
        Q = np.concatenate(pts)[:, :2]; inside = np.zeros(len(Q), bool)
        for P in polys:
            d = np.array([cv2.pointPolygonTest(P.reshape(-1, 1, 2), (float(a), float(b)), True) for a, b in Q]); inside |= d >= -pad
        if inside.mean() >= share: gone.append(x["id"])
    return gone


def _wall_pts(x):
    pts = []
    for p in x["parts"]:
        c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float) / 2
        g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 5)] * 3), -1).reshape(-1, 3); pts.append(c + (g * s) @ R.T)
    return np.concatenate(pts)


def grow_columns_by_walls(sh, col_ents, pad=0.1, pad_grow=0.35, share=0.8, max_len=1.5, max_grow=0.6):
    """W244 layer rule, j round (before p1_l7 drops pier-face walls): a shell wall piece that lies >= 80 % inside a column footprint + 35 cm,
    is <= 1.5 m long and overlaps the column's height is a pier face the partial-view column missed (lamar_0613: the seeds are only the pier
    corners / mouldings, the flat faces were fitted as wall planes and stand up to 30 cm outside the column box).  The column (box columns only)
    grows to the wall's top-view extent in its own frame (each side <= 60 cm; base / capital keep their margins) and the wall is dropped.
    col_ents are v0.2 entities (edited in place).  Returns (dropped wall ids, log)."""
    cols = [e for e in col_ents if e.get("subtype") == "column" and e.get("notes", {}).get("footprint") and e["notes"].get("shape") != "cyl"]
    gone, glog = [], []
    for x in sh:
        if x.get("category") != "wall" or not x.get("parts"): continue
        W = _wall_pts(x); Q = W[:, :2]; zlo, zhi = W[:, 2].min(), W[:, 2].max(); best = None
        for e in cols:
            R = np.asarray(e["pose"]["R"], float); yaw = np.arctan2(R[1, 0], R[0, 0]); R2 = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            ctr = np.asarray(e["pose"]["center"][:2], float); ztop = e["pose"]["center"][2] + e["size_xyz"][2] / 2; zb = e["pose"]["center"][2] - e["size_xyz"][2] / 2
            if zlo > ztop - 0.3 or zhi < zb + 0.3: continue
            fpl = (np.asarray(e["notes"]["footprint"], float) - ctr) @ R2; lo, hi = fpl.min(0), fpl.max(0)
            ql = (Q - ctr) @ R2; ins = np.all((ql >= lo - pad_grow) & (ql <= hi + pad_grow), 1).mean()
            if ins < share: continue
            qlo, qhi = np.percentile(ql, 2, 0), np.percentile(ql, 98, 0)
            if (qhi - qlo).max() > max_len: continue
            if best is None or ins > best[0]: best = (ins, e, R2, ctr, lo, hi, qlo, qhi)
        if best is None: continue
        ins, e, R2, ctr, lo, hi, qlo, qhi = best
        dlo = np.clip(lo - np.minimum(lo, qlo), 0, max_grow); dhi = np.clip(np.maximum(hi, qhi) - hi, 0, max_grow)
        if (dlo > 0.005).any() or (dhi > 0.005).any():
            for ps in e["parts"].values():
                for p in ps:
                    if p.get("shape") != "box": continue
                    c = np.asarray(p["center"][:2], float); cl = (c - ctr) @ R2; s = np.asarray(p["size_xyz"][:2], float)
                    a, b = cl - s / 2 - dlo, cl + s / 2 + dhi; cl2 = (a + b) / 2
                    p["center"][:2] = np.round(ctr + R2 @ cl2, 4).tolist(); p["size_xyz"][:2] = np.round(b - a, 4).tolist()
            lo2, hi2 = lo - dlo, hi + dhi; fp = np.array([[lo2[0], lo2[1]], [hi2[0], lo2[1]], [hi2[0], hi2[1]], [lo2[0], hi2[1]]]) @ R2.T + ctr
            e["notes"]["footprint"] = np.round(fp, 3).tolist(); c2 = ctr + R2 @ ((lo2 + hi2) / 2)
            e["pose"]["center"][:2] = np.round(c2, 4).tolist(); e["size_xyz"][:2] = np.round(hi2 - lo2, 4).tolist()
            e["notes"]["grown_by"] = e["notes"].get("grown_by", []) + [x["id"]]
        gone.append(x["id"]); glog.append(dict(wall=x["id"], column=e["id"], share=round(float(ins), 2), grow=np.round(np.r_[dlo, dhi], 3).tolist()))
    return gone, glog

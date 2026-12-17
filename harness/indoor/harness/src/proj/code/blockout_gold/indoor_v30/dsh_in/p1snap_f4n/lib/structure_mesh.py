"""② structure layer (pure geometry, CPU, no semantics): cropped LiDAR / twin mesh -> floor, ceiling, wall (with door openings), built as whole blocks per the v0.2 template.
approach (following the ScanNet++ structure layer scannetpp.py: plane -> in-plane occupancy grid -> outer contour / holes; replace "semantics" with normal + height criteria):
  1. floor / ceiling: triangles with normal nz > 0.9 / < -0.9; main peak of the area-weighted z histogram below / above camera height = plane height;
     Floor polygon = floor surface union top-down footprint of all room geometry (under furniture counts as floor), 5 cm grid closing -> outer contour + holes >=0.5 m^2; keep only the component connected under the camera.
  2. Walls: faces with |nz|<0.15; dominant normal azimuth (area-weighted, may be non-Manhattan) -> histogram peak of offsets along the normal per direction = candidate plane (+-4 cm);
     In-plane (t, z) 5 cm occupancy grid; a column is a "wall column" = occupancy >=25 % of storey height; wall segment = consecutive wall columns (a gap <=1.2 m is merged in as a door opening if there is a lintel at the top);
     Keep segments: length >=0.6 m, top of >=50 % of columns within 0.35 m below the ceiling (furniture cannot reach the ceiling; this rejects cabinet side panels).
     Double-sided wall: two faces with the same direction, 5-40 cm apart, t overlap >=50 % -> merge into one segment, thickness = spacing (measured); otherwise thickness unknown (render 10 cm).
     Door opening: within a segment, empty from the floor to >=1.8 m, width 0.6-2.0 m, lintel above, and geometry 0.3 m beyond the other side of the plane (a passage, not blocked by furniture).
  3. Label each triangle with a structure label (1 floor, 2 ceiling, 3 wall) for object-layer rejection.
Stairs / columns: not done in this pass (noted in the report).
Usage: python structure_mesh.py <sid>"""
import sys, time, numpy as np, cv2
from scipy import ndimage as ndi
from tcommon import *
RES = 0.05


def zpeak(z, w, lo, hi, bw=0.02):
    m = (z >= lo) & (z <= hi)
    if w[m].sum() < 0.5:
        return None, 0.0
    b = np.arange(lo, hi + bw, bw); h, _ = np.histogram(z[m], b, weights=w[m]); h = ndi.uniform_filter1d(h, 3)
    k = int(np.argmax(h)); zz = (b[k] + b[k + 1]) / 2
    sel = m & (np.abs(z - zz) < 0.04)
    return float(np.average(z[sel], weights=w[sel])), float(w[sel].sum())


def sample_pts(V, F, sel, dens=400):
    """Sample points by area on the selected triangles (dens per m^2, >=1 per face); return points and their faces."""
    _, A = tri_normals(V, F[sel]); n = np.maximum(1, np.round(A * dens).astype(int)); n = np.minimum(n, 200)
    fid = np.repeat(np.nonzero(sel)[0], n)
    r1 = np.sqrt(np.random.default_rng(0).random(len(fid))); r2 = np.random.default_rng(1).random(len(fid))
    T = V[F[fid]]
    X = (1 - r1)[:, None] * T[:, 0] + (r1 * (1 - r2))[:, None] * T[:, 1] + (r1 * r2)[:, None] * T[:, 2]
    return X, fid


def polys(mask, lo, min_hole=0.5):
    cs, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    if hier is None:
        return out
    for i, c in enumerate(cs):
        if hier[0][i][3] != -1:
            continue
        c = cv2.approxPolyDP(c, 1.5, True)[:, 0]
        if len(c) < 3:
            continue
        holes = []
        j = hier[0][i][2]
        while j != -1:
            h = cv2.approxPolyDP(cs[j], 1.5, True)[:, 0]
            if len(h) >= 3 and cv2.contourArea(h.astype(np.float32)) * RES * RES >= min_hole:
                holes.append(h)
            j = hier[0][j][0]
        tf = lambda p: (p[:, ::1].astype(float) * RES + lo[None]).round(4)
        out.append((tf(c), [tf(h) for h in holes], cv2.contourArea(c.astype(np.float32)) * RES * RES))
    return out


def main(sid):
    t0 = time.time()
    V, F = load_mesh(sid, aug=False); cm = cams(sid)
    C = np.array([f["c2w"] for f in cm["frames"]]); pos = C[:, :3, 3]; zc = float(np.median(pos[:, 2]))
    N, A = tri_normals(V, F); cen = V[F].mean(1)
    lab = np.zeros(len(F), np.uint8)
    # ---- 1 floor / ceiling
    fz, fa = zpeak(cen[:, 2], A * (N[:, 2] > 0.9), zc - 2.2, zc - 0.4)
    cz, ca = zpeak(cen[:, 2], A * (N[:, 2] < -0.9), zc + 0.5, zc + 3.5)
    if cz is not None and ca < 2.0:
        cz = None
    H = (cz - fz) if cz is not None else 2.6
    lab[(N[:, 2] > 0.85) & (np.abs(cen[:, 2] - fz) < 0.06)] = 1
    if cz is not None:
        lab[(N[:, 2] < -0.85) & (np.abs(cen[:, 2] - cz) < 0.06)] = 2
    lo = cen[:, :2].min(0) - 0.2; hi = cen[:, :2].max(0) + 0.2; shp = tuple((np.ceil((hi - lo) / RES) + 1).astype(int))
    def raster(X):
        g = np.zeros(shp, bool); ij = np.clip(np.floor((X[:, :2] - lo) / RES).astype(int), 0, np.array(shp) - 1)   # clip (big triangles reach past the centroid box)
        g[ij[:, 0], ij[:, 1]] = True; return g
    Xf, _ = sample_pts(V, F, lab == 1, 300)
    inner = (cen[:, 2] > fz + 0.02) & (cen[:, 2] < (cz if cz else fz + 2.6) - 0.05)
    Xi, _ = sample_pts(V, F, inner, 100)
    gfl = raster(Xf); gin = raster(Xi)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    # Floor = floor surface union top-down footprint of all room geometry (including wall bases), 0.3 m closing + hole filling (unseen floor under furniture / at wall bases counts as floor; no extrapolation outside walls)
    k6 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    g = cv2.morphologyEx((gfl | gin).astype(np.uint8), cv2.MORPH_CLOSE, k6) > 0
    g = ndi.binary_fill_holes(g); g = ndi.binary_opening(g, iterations=2)
    labc, n = ndi.label(g)
    camij = np.floor((pos[:, :2] - lo) / RES).astype(int); camij = np.clip(camij, 0, np.array(shp) - 1)
    ids = set(labc[camij[:, 0], camij[:, 1]].tolist()) - {0}
    # When the camera falls in a hole: take the component nearest the camera
    if not ids:
        d = ndi.distance_transform_edt(labc == 0, return_indices=True)[1]
        ids = {int(labc[d[0][i, j], d[1][i, j]]) for i, j in camij}
    gsel = np.isin(labc, list(ids))
    ents = []; info = dict(floor_z=fz, floor_area_hist=fa, ceil_z=cz, ceil_area_hist=ca, cam_z=zc, room_h=H)
    def slab(kind, z, mask):
        out = []
        for j, (o, hs, ar) in enumerate(polys(mask, lo)):
            if ar < 1.0:
                continue
            if kind == "floor":
                frame = dict(origin=[0.0, 0.0, z], u=[1.0, 0, 0], v=[0, 1.0, 0], w=[0, 0, 1.0]); s = 1
            else:
                frame = dict(origin=[0.0, 0.0, z], u=[1.0, 0, 0], v=[0, -1.0, 0], w=[0, 0, -1.0]); s = -1
            geom = dict(type="extruded_polygon", frame=frame, outer_uv=(o * [1, s]).tolist(), holes_uv=[(h * [1, s]).tolist() for h in hs],
                        extrude="-w", thickness=None, render_thickness=dict(value=0.05, source="prior"))
            out.append(dict(id=f"{kind}_{j}", layer="structure", **{"class": kind}, template=f"{kind}_slab", motion="S", geom=geom,
                            provenance={"class": "rule:geom_class", "geom": "fit:mesh_struct", "geom.thickness": "prior:slab"},
                            presence="present", extent=dict(scope="partial"), notes=dict(area_m2=round(ar, 2), n_holes=len(hs))))
        return out
    ents += slab("floor", fz, gsel)
    # Local ceiling height map: downward faces above camera height +0.6 m, take the lowest per cell; accept only same-height patches connected over >=2 m^2 (lights / cabinet bottoms are not ceiling), wall height follows the containing patch (storey heights differ across rooms; unobserved cells take the nearest cell)
    dsel = (N[:, 2] < -0.85) & (cen[:, 2] > zc + 0.6)
    zmap = np.full(shp, np.nan)
    if dsel.any():
        Xd, fd = sample_pts(V, F, dsel, 200); ij = np.clip(np.floor((Xd[:, :2] - lo) / RES).astype(int), 0, np.array(shp) - 1)
        order = np.argsort(-Xd[:, 2]); zmap[ij[order, 0], ij[order, 1]] = Xd[order, 2]      # lower points written later -> minimum per cell
    have = ~np.isnan(zmap)
    zacc = np.full(shp, np.nan)
    info["ceil_heights"] = []
    if have.any():
        zz = zmap[have]; b = np.arange(zz.min() - 0.05, zz.max() + 0.1, 0.05); h, _ = np.histogram(zz, b); h = ndi.uniform_filter1d(h.astype(float), 3)
        used_c = np.zeros(shp, bool); kc = 0
        for kk in np.argsort(-h):
            if h[kk] * RES * RES < 2.0 / 3 or kc >= 4:
                break
            z0 = (b[kk] + b[kk + 1]) / 2
            m = have & (np.abs(zmap - z0) < 0.08) & ~used_c
            if m.sum() * RES * RES < 2.0:
                continue
            z0 = float(np.median(zmap[m])); used_c |= have & (np.abs(zmap - z0) < 0.15)
            lbm, nm_ = ndi.label(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k6) > 0)
            big = np.isin(lbm, [q for q in range(1, nm_ + 1) if (lbm == q).sum() * RES * RES >= 2.0])
            if not big.any():
                continue
            gc = ndi.binary_fill_holes(big); gc = ndi.binary_opening(gc, iterations=2) & gsel
            zacc[gc & np.isnan(zacc)] = z0
            for e in slab("ceiling", z0, gc):
                e["id"] = f"ceiling_{kc}_{e['id'].split('_')[-1]}"; ents.append(e)
            lab[(N[:, 2] < -0.85) & (np.abs(cen[:, 2] - z0) < 0.08)] = 2
            info["ceil_heights"].append(round(z0, 3)); kc += 1
    # ---- 2 walls
    hz = ~np.isnan(zacc)
    zfill = zacc[tuple(ndi.distance_transform_edt(~hz, return_distances=False, return_indices=True))] if hz.any() else None
    ztop = max([cz] + info['ceil_heights']) if cz is not None else (max(info['ceil_heights']) if info['ceil_heights'] else fz + 2.6)
    wsel = (np.abs(N[:, 2]) < 0.15) & (cen[:, 2] > fz + 0.1) & (cen[:, 2] < ztop - 0.1)
    az = np.degrees(np.arctan2(N[:, 1], N[:, 0])) % 180
    hb, _ = np.histogram(az[wsel], np.arange(0, 181, 2), weights=A[wsel]); hb = ndi.uniform_filter1d(np.r_[hb[-3:], hb, hb[:3]], 5)[3:-3]
    dirs = []
    for k_ in np.argsort(-hb):
        if hb[k_] < max(0.02 * hb.sum(), 3 * np.median(hb)) or len(dirs) >= 6:
            break
        a = k_ * 2 + 1
        if all(min(abs(a - d), 180 - abs(a - d)) > 10 for d in dirs):
            dirs.append(a)
    planes = []
    for a in dirs:
        d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0.0])
        m = wsel & (np.abs(N @ d) > np.cos(np.radians(12)))
        X, fid = sample_pts(V, F, m, 400)
        s = X @ d; sgn = np.sign(N[fid] @ d)
        b = np.arange(s.min() - 0.02, s.max() + 0.04, 0.02); h, _ = np.histogram(s, b); h = ndi.uniform_filter1d(h.astype(float), 3)
        used = np.zeros(len(s), bool)
        for kk in np.argsort(-h):
            if h[kk] < 0.6 * 400 / 3:            # peak approx >=0.6 m^2 / 3 bins
                break
            s0 = (b[kk] + b[kk + 1]) / 2; pm = (np.abs(s - s0) < 0.04) & ~used
            if pm.sum() < 0.6 * 400:
                continue
            used |= np.abs(s - s0) < 0.08
            tdir = np.array([-d[1], d[0], 0.0]); tt = X[pm] @ tdir; zz = X[pm, 2]
            t0_ = tt.min(); nt = int((tt.max() - t0_) / RES) + 1; nz = int((ztop - fz) / RES) + 1
            occ = np.zeros((nt, nz), bool)
            occ[np.clip(((tt - t0_) / RES).astype(int), 0, nt - 1), np.clip(((zz - fz) / RES).astype(int), 0, nz - 1)] = True
            occ = ndi.binary_closing(occ, structure=np.ones((3, 3)))
            cov = occ.mean(1); top = np.array([np.nonzero(c)[0].max() * RES if c.any() else 0 for c in occ])
            planes.append(dict(d=d, s0=float(s0), tdir=tdir, t0=float(t0_), occ=occ, cov=cov, top=top, side=float(np.sign(np.mean(sgn[pm]))),
                               fids=np.unique(fid[pm])))
    walls = []; wid = 0
    for pl in planes:
        cov, top, occ = pl["cov"], pl["top"], pl["occ"]; nz = occ.shape[1]
        wallcol = cov >= 0.25
        # runs with lintel gaps
        runs = []; cur = None; gap = 0
        for i in range(len(cov)):
            if wallcol[i]:
                if cur is None: cur = [i, i]
                elif i - cur[1] - 1 <= int(1.2 / RES) and occ[cur[1] + 1:i, int(min(2.0, (ztop - fz) * 0.8) / RES):].any(1).all():
                    cur[1] = i
                elif i - cur[1] - 1 <= int(0.3 / RES):
                    cur[1] = i
                else:
                    runs.append(cur); cur = [i, i]
        if cur: runs.append(cur)
        for r0, r1 in runs:
            L_ = (r1 - r0 + 1) * RES
            if L_ < 0.6:
                continue
            tt_ = pl["t0"] + (np.arange(r0, r1 + 1) + 0.5) * RES
            xy_ = (pl["d"] * pl["s0"])[None, :2] + tt_[:, None] * pl["tdir"][None, :2]
            if zfill is not None:
                ij_ = np.clip(np.floor((xy_ - lo) / RES).astype(int), 0, np.array(shp) - 1); lc = zfill[ij_[:, 0], ij_[:, 1]] - fz
            else:
                lc = np.full(len(tt_), ztop - fz)
            lc = np.minimum(lc, ztop - fz)
            if np.mean(top[r0:r1 + 1] >= lc - 0.35) < 0.5 or np.median(lc) < 1.8 or np.mean(cov[r0:r1 + 1]) < 0.5:   # mean coverage <50 %: pipes / clutter bundle, not a wall
                continue
            w_h = float(np.median(lc))
            walls.append(dict(pl=pl, r0=r0, r1=r1, L=L_, h=w_h))
    # Merge double-sided walls
    used = set(); merged = []
    for i, w in enumerate(walls):
        if i in used: continue
        th = None
        for j, v in enumerate(walls):
            if j <= i or j in used: continue
            if abs(abs(w["pl"]["d"] @ v["pl"]["d"]) - 1) > 1e-3: continue
            sep = abs(w["pl"]["s0"] - v["pl"]["s0"] * (w["pl"]["d"] @ v["pl"]["d"]))
            if not (0.05 <= sep <= 0.40) or w["pl"]["side"] * v["pl"]["side"] * (w["pl"]["d"] @ v["pl"]["d"]) > 0:
                continue
            a0, a1 = w["pl"]["t0"] + w["r0"] * RES, w["pl"]["t0"] + (w["r1"] + 1) * RES
            tv = (v["pl"]["tdir"] @ w["pl"]["tdir"]); b0, b1 = sorted([tv * (v["pl"]["t0"] + v["r0"] * RES), tv * (v["pl"]["t0"] + (v["r1"] + 1) * RES)])
            ov = max(0, min(a1, b1) - max(a0, b0))
            if ov >= 0.5 * min(a1 - a0, b1 - b0):
                # Keep the face closer to the camera (observed face), thickness = spacing
                dw = np.min(np.abs(pos @ w["pl"]["d"] - w["pl"]["s0"])); dv = np.min(np.abs(pos @ v["pl"]["d"] - v["pl"]["s0"]))
                if dv < dw:
                    used.add(i); w, i = v, j
                used.add(j); th = sep; break
        used.add(i); merged.append((w, th))
    tri_c = cen
    for w, th in merged:
        pl = w["pl"]; d, tdir = pl["d"], pl["tdir"]
        ta, tb = pl["t0"] + w["r0"] * RES, pl["t0"] + (w["r1"] + 1) * RES
        base = d * pl["s0"]
        a = base + tdir * ta; b = base + tdir * tb; a[2] = b[2] = fz
        u = (b - a) / np.linalg.norm(b - a); wl = np.array([-u[1], u[0], 0])
        nobs = d * pl["side"]
        side = "left" if wl @ nobs > 0 else "right"
        # openings: door = column empty to >=1.8 m, lintel above, width 0.6-2 m, geometry 0.3 m beyond the wall
        occ = pl["occ"][w["r0"]:w["r1"] + 1]; ops = []
        low_empty = ~occ[:, :int(1.8 / RES)].any(1); lint = occ[:, int(1.8 / RES):].any(1)
        cand = low_empty & lint
        lab_, n_ = ndi.label(cand)
        for q in range(1, n_ + 1):
            cols = np.nonzero(lab_ == q)[0]; wd = len(cols) * RES
            if not (0.6 <= wd <= 2.0):
                continue
            u0 = cols[0] * RES; tt0 = ta + u0
            behind = ((tri_c @ d - pl["s0"]) * (-pl["side"]) > 0.3) & (np.abs(tri_c @ tdir - (tt0 + wd / 2)) < wd / 2) & (tri_c[:, 2] > fz + 0.2) & (tri_c[:, 2] < fz + 1.8)
            if behind.sum() < 30:
                continue
            hgt = min(np.nonzero(occ[c])[0][np.nonzero(occ[c])[0] * RES >= 1.8].min() * RES for c in cols)
            ops.append(dict(u0=round(float(u0), 3), z0=round(fz, 3), width=round(wd, 3), height=round(float(hgt), 3), kind="passage"))
        geom = dict(type="wall", a=np.round(a, 4).tolist(), b=np.round(b, 4).tolist(), z0=round(fz, 4), height=round(w["h"], 4),
                    thickness=(round(th, 3) if th else None), render_thickness=(None if th else dict(value=0.1, source="prior")),
                    normal_side=side, openings=ops)
        e = dict(id=f"wall_{wid}", layer="structure", **{"class": "wall"}, template="wall", motion="S", geom=geom,
                 provenance={"class": "rule:geom_class", "geom": "fit:mesh_struct", "geom.thickness": ("fit:mesh_struct" if th else "prior:wall_thk")},
                 presence="present", extent=dict(scope="partial"), notes=dict(length_m=round(w["L"], 2), n_doors=len(ops), double_sided=bool(th)))
        if not th:
            e["missing"] = {"geom.thickness": "not_observed"}
        ents.append(e); wid += 1
        lab[pl["fids"]] = 3
    # Also label as wall other vertical faces within +/-5 cm of the wall plane (for rejection)
    for w, th in merged:
        pl = w["pl"]; m = (np.abs(N[:, 2]) < 0.2) & (np.abs(cen @ pl["d"] - pl["s0"]) < 0.05)
        lab[m & (lab == 0)] = 3
    np.save(f"{sd(sid)}/struct_trilabel.npy", lab)
    info.update(n_dirs=len(dirs), dirs_deg=dirs, n_planes=len(planes), n_walls=wid, n_doors=sum(len(e["geom"].get("openings", [])) for e in ents if e["class"] == "wall"),
                n_floor=sum(e["class"] == "floor" for e in ents), n_ceiling=sum(e["class"] == "ceiling" for e in ents),
                tri_frac=dict(floor=float(A[lab == 1].sum() / A.sum()), ceiling=float(A[lab == 2].sum() / A.sum()), wall=float(A[lab == 3].sum() / A.sum())),
                wall_s=round(time.time() - t0, 1))
    jdump(dict(entities=ents, info=info), f"{sd(sid)}/structure.json")
    print(sid, info, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

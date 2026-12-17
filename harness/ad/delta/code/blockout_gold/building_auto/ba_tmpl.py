

import argparse, copy, json, math, os, sys, time
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ba_type as BT

CAP = dict(T1=300, T2=400, T3=800, T4=1500, T5=450, T6=300, T7=200, T8=600, T10=300, T11=200, T12=400, T13=600)
TRI = dict(box=12, cyl=80, cone=32, ell=128)
PRIOR_SLOPE = dict(T1=0.58, T8=1.0, T6=0.18)
TYPE_RGB = dict(T0=(0.62, 0.62, 0.62), T1=(0.93, 0.62, 0.33), T2=(0.85, 0.33, 0.33), T3=(0.33, 0.55, 0.85), T4=(0.45, 0.30, 0.75),
                T5=(0.35, 0.75, 0.45), T6=(0.62, 0.50, 0.35), T7=(0.95, 0.85, 0.30), T8=(0.80, 0.40, 0.65), T10=(0.30, 0.75, 0.80),
                T11=(0.55, 0.80, 0.25), T12=(0.95, 0.55, 0.20), T13=(0.20, 0.45, 0.45))
PINK = [0.96, 0.55, 0.78]; GREY = [0.78, 0.78, 0.78]; BLUE = [0.25, 0.45, 0.95]

def Rz(t):
    t = np.asarray(t, float); t = t / np.linalg.norm(t)
    return np.array([[t[0], -t[1], 0.0], [t[1], t[0], 0.0], [0.0, 0.0, 1.0]])

def part(center, size, R, role, name, shape="box", **kw):
    p = dict(center=[float(x) for x in center], size=[float(abs(x)) for x in size], R=np.asarray(R, float).tolist(), shape=shape, role=role, name=name)
    p.update(kw); return p

def tris(p):
    return TRI.get(p.get("shape", "box"), 12)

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

def in_box(p, xy):

    c = np.asarray(p["center"], float); R = np.asarray(p["R"], float); s = np.abs(np.asarray(p["size"], float))
    d = np.asarray(xy, float) - c[:2]; a = R[:2, 0] @ d; b = R[:2, 1] @ d
    return abs(a) <= s[0] / 2 + 1e-6 and abs(b) <= s[1] / 2 + 1e-6

def ok_size(p):
    return min(p["size"]) >= 0.05 and float(np.prod(p["size"])) >= 0.001

def u_extent(p, o, u):
    F = BT.part_foot(p); a = (F - o) @ u
    return float(a.min()), float(a.max())

def cut_box(p, o, u, ub):

    R = np.asarray(p["R"], float); ax = None
    for i in (0, 1):
        if abs(abs(R[:2, i] @ u) - 1) < 1e-3:
            ax = i
    if ax is None:
        return None
    s = np.asarray(p["size"], float); c = np.asarray(p["center"], float); cu = float((c[:2] - o) @ u)
    sgn = 1.0 if R[:2, ax] @ u > 0 else -1.0; u0, u1 = cu - s[ax] / 2, cu + s[ax] / 2
    if not (u0 + 0.05 < ub < u1 - 0.05):
        return None
    out = []
    for a, b in ((u0, ub), (ub, u1)):
        q = copy.deepcopy(p); sz = s.copy(); sz[ax] = b - a; cc = c.copy(); cc[:2] = c[:2] + u * ((a + b) / 2 - cu)
        q["size"] = sz.tolist(); q["center"] = cc.tolist(); out.append(q)
    return out

def split_t2(o, fr):

    o_ = np.array(fr["o"]); u = np.array(fr["u"]); L = fr["L"]; bins = np.arange(0, L, 0.5); top = np.full(len(bins), np.nan)
    for p in BT.body_parts(o):
        a, b = u_extent(p, o_, u); z0, z1 = BT.part_z(p)
        k = (bins + 0.25 >= a) & (bins + 0.25 <= b)
        top[k] = np.fmax(top[k], z1)
    if np.isnan(top).all():
        return None
    segs = []; s0 = 0
    for i in range(1, len(bins)):
        if np.isfinite(top[i]) and np.isfinite(top[i - 1]) and abs(top[i] - top[i - 1]) >= 0.5:
            segs.append((s0, i)); s0 = i
    segs.append((s0, len(bins)))

    changed = True
    while changed and len(segs) > 1:
        changed = False
        for j, (a, b) in enumerate(segs):
            if (b - a) * 0.5 < 3.0:
                tj = np.nanmedian(top[a:b])
                cand = []
                if j > 0:
                    cand.append((abs(np.nanmedian(top[segs[j - 1][0]:segs[j - 1][1]]) - tj), j - 1))
                if j < len(segs) - 1:
                    cand.append((abs(np.nanmedian(top[segs[j + 1][0]:segs[j + 1][1]]) - tj), j + 1))
                _, k = min(cand); lo, hi = min(segs[k][0], a), max(segs[k][1], b)
                segs = [s for i_, s in enumerate(segs) if i_ not in (j, k)] + [(lo, hi)]; segs.sort(); changed = True; break
    if len(segs) < 2:
        return None
    return [(float(bins[a]), float(min(L, bins[b - 1] + 0.5)), float(np.nanmedian(top[a:b]))) for a, b in segs]

def gable_parts(c, ex, rw, half, eave, k, name, prov, ev, th=0.25):

    ey = np.array([-ex[1], ex[0]]); ridge = eave + k * half; ang = math.atan(k); slope_len = half / math.cos(ang); out = []
    for sgn in (1, -1):
        mid = c + ey * sgn * half / 2; zc = (eave + ridge) / 2
        nrm = np.array([0.0, 0.0, 1.0]) * math.cos(ang) + np.r_[ey * sgn, 0.0] * math.sin(ang)
        ctr = np.r_[mid, zc] - nrm * th / 2; ax = np.r_[ex, 0.0]; ay = np.cross(nrm, ax); R = np.stack([ax, ay, nrm], 1)
        out.append(part(ctr, [rw, slope_len, th], R, "roof", f"{name}_roof_slope_{'a' if sgn > 0 else 'b'}", sub="gable", provenance=prov, evidence=ev))
    for j, f_ in enumerate((0.75, 0.5, 0.25)):
        wy = 2 * half * f_; z1 = ridge - k * (wy / 2) - th * 0.6; z0 = eave - 0.05
        if z1 - z0 > 0.1 and wy > 0.2:
            out.append(part(np.r_[c, (z0 + z1) / 2], [rw - 0.02, wy, z1 - z0], Rz(ex), "roof", f"{name}_roof_infill_{j}", sub="gable", provenance=prov, evidence=ev))
    return out, ridge

def shed_parts(c, ex, rw, depth, eave, gv, name, prov, ev, th=0.25):

    ey = np.array([-ex[1], ex[0]]); k = abs(gv); hi = eave + k * depth; ang = math.atan(k); out = []
    nrm = np.array([0.0, 0.0, 1.0]) * math.cos(ang) - np.r_[ey, 0.0] * math.sin(ang)
    ctr = np.r_[c, (eave + hi) / 2] - nrm * th / 2; ax = np.r_[ex, 0.0]; ay = np.cross(nrm, ax)
    out.append(part(ctr, [rw, depth / math.cos(ang), th], np.stack([ax, ay, nrm], 1), "roof", f"{name}_roof_shed", sub="shed", provenance=prov, evidence=ev))
    for j, f_ in enumerate((0.75, 0.5, 0.25)):
        w = depth * f_; z1 = eave + k * (depth - w) - th * 0.6 if False else hi - k * w - th * 0.6
        if z1 - eave > 0.1:
            cc = c + ey * (depth / 2 - w / 2)
            out.append(part(np.r_[cc, (eave - 0.05 + z1) / 2], [rw - 0.02, w, z1 - eave + 0.05], Rz(ex), "roof", f"{name}_roof_infill_{j}", sub="shed", provenance=prov, evidence=ev))
    return out, hi

def arch_parts(c, ex, rw, half, eave, rise, name, prov, ev, nseg=6, th=0.2):

    ey = np.array([-ex[1], ex[0]]); R = (half ** 2 + rise ** 2) / (2 * rise); zc = eave + rise - R; a0 = math.asin(min(1.0, half / R)); out = []
    angs = np.linspace(-a0, a0, nseg + 1)
    for i in range(nseg):
        p0 = np.array([R * math.sin(angs[i]), zc + R * math.cos(angs[i])]); p1 = np.array([R * math.sin(angs[i + 1]), zc + R * math.cos(angs[i + 1])])
        d = p1 - p0; ln = float(np.linalg.norm(d)); m = (p0 + p1) / 2; t2 = d / ln; n2 = np.array([-t2[1], t2[0]])
        if n2[1] < 0:
            n2 = -n2
        ay = np.r_[ey * t2[0], t2[1]]; nrm = np.r_[ey * n2[0], n2[1]]; ax = np.r_[ex, 0.0]
        if np.linalg.det(np.stack([ax, ay, nrm], 1)) < 0:
            ay = -ay
        ctr = np.r_[c + ey * m[0], m[1]] - nrm * th / 2
        out.append(part(ctr, [rw, ln, th], np.stack([ax, ay, nrm], 1), "roof", f"{name}_vault_{i}", sub="arch", provenance=prov, evidence=ev))
    for j, f_ in enumerate((0.8, 0.55, 0.3)):
        w = 2 * half * f_; zt = zc + math.sqrt(max(0.0, R * R - (w / 2) ** 2)) - th * 0.8
        if zt - eave > 0.1:
            out.append(part(np.r_[c, (eave - 0.05 + zt) / 2], [rw - 0.02, w, zt - eave + 0.05], Rz(ex), "roof", f"{name}_vault_infill_{j}", sub="arch", provenance=prov, evidence=ev))
    return out

def free_frac(Sc, F, roof_h, eave):

    if Sc is None or not hasattr(Sc, "T"):
        return None, 0
    X, _ = F.cell_xy(); X = X[:: max(1, len(X) // 300)]; fr = []
    for x in X:
        h = roof_h(x)
        if h - eave < 0.4:
            continue
        th, hi = Sc.column(x, eave + 0.3, h)
        if th >= 4:
            fr.append(hi <= 0.2 * th)
    return (float(np.mean(fr)) if len(fr) >= 10 else None), len(fr)

def fill_windows(o, eid, PH, cams, rep):
    pan = [p for p in o.get("parts") or [] if p.get("sub") == "window_panel" and (p.get("evidence") or {}).get("face") is not None]
    bodies = BT.body_parts(o); new = []; log = dict(cells=0, filled=0, clear=0, undecided=0, no_wall=0, examples=[])
    faces = {}
    for p in pan:
        faces.setdefault(p["evidence"]["face"], []).append(p)
    for face, ps in faces.items():
        R = np.asarray(ps[0]["R"], float); t = R[:2, 0]; n = R[:2, 1]; c0 = np.asarray(ps[0]["center"], float)
        U = lambda p: float((np.asarray(p["center"])[:2] - c0[:2]) @ t)
        rows, cols = {}, {}
        for p in ps:
            if abs(abs(np.asarray(p["R"])[:2, 0] @ t) - 1) > 1e-3:
                continue
            rows.setdefault(p["evidence"].get("row"), []).append(p); cols.setdefault(p["evidence"].get("col"), []).append(p)
        rows = {r: v for r, v in rows.items() if r is not None and len(v) >= 2}; cols = {c: v for c, v in cols.items() if c is not None and len(v) >= 2}
        have = {(p["evidence"].get("row"), p["evidence"].get("col")) for p in ps}

        side = 0
        for sg in (1, -1):
            q = c0[:2] - n * sg * 0.4
            if any(in_box(b, q) for b in bodies):
                side = sg
        n_out = n * (side if side else 1)
        for r, rv in rows.items():
            zr = float(np.median([p["center"][2] for p in rv])); hr = float(np.median([p["size"][2] for p in rv]))
            for cc, cv in cols.items():
                if (r, cc) in have:
                    continue
                uc = float(np.median([U(p) for p in cv])); wc = float(np.median([p["size"][0] for p in cv])); log["cells"] += 1
                if any(abs(U(p) - uc) < (p["size"][0] + wc) / 2 - 0.05 and abs(p["center"][2] - zr) < (p["size"][2] + hr) / 2 - 0.05 for p in ps):
                    continue
                X = np.r_[c0[:2] + t * uc, zr]

                wall = False
                for b in bodies:
                    if in_box(b, X[:2] - n_out * 0.3):
                        z0, z1 = BT.part_z(b)
                        if z0 <= zr - hr / 2 and z1 >= zr + hr / 2 + 0.1:
                            wall = True; break
                if not wall:
                    log["no_wall"] += 1; continue
                Xo = np.r_[X[:2] + n_out * 0.1, zr]; occ = clr = use = 0; occ_f = []; clr_f = []
                for cam in cams:
                    D = PH.depth(cam["f"]) if PH else None
                    if D is None:
                        continue
                    C = cam["c2w"][:3, 3]; dv = C - Xo; dist = float(np.linalg.norm(dv))
                    if dist > 80 or (dv[:2] @ n_out) < math.cos(math.radians(75)) * np.linalg.norm(dv[:2]):
                        continue
                    uv, zc = BT.project(cam, Xo[None]); zc = float(zc[0])
                    if zc < 0.5:
                        continue
                    sc = D.shape[1] / PH.W; x, y = int(uv[0, 0] * sc), int(uv[0, 1] * sc)
                    if not (2 <= x < D.shape[1] - 2 and 2 <= y < D.shape[0] - 2):
                        continue
                    w = D[y - 2:y + 3, x - 2:x + 3].ravel(); w = w[np.isfinite(w)]
                    if len(w) < 8:
                        continue
                    use += 1
                    if np.mean(w < zc - max(1.0, 0.08 * zc)) >= 0.5:
                        occ += 1; occ_f.append(cam["f"])
                    elif np.mean(np.abs(w - zc) <= max(0.6, 0.05 * zc)) >= 0.5:
                        clr += 1; clr_f.append(cam["f"])
                if clr <= 1 and occ >= 2 and occ >= 0.6 * use:
                    tp = rv[0]; q = copy.deepcopy(tp); cc3 = np.asarray(tp["center"], float).copy()
                    cc3[:2] = c0[:2] + t * uc + n * float((np.asarray(tp["center"])[:2] - c0[:2]) @ n); cc3[2] = zr
                    q.update(center=cc3.tolist(), size=[wc, tp["size"][1], hr], name=f"{eid}_{face}_fill_r{r}c{cc}", provenance="inferred",
                             evidence=dict(basis="occluded_grid_cell", face=face, row=r, col=cc, occluded_frames=occ_f[:30], n_occluded=occ, n_clear=clr, n_usable=use,
                                           rule="spec 0.4.3: occluder in >= 2 frames and >= 60 % of usable frames, clearly seen in <= 1"))
                    new.append(q); log["filled"] += 1
                    if len(log["examples"]) < 4:
                        log["examples"].append(dict(face=face, row=r, col=cc, occ=occ, clear=clr, use=use))
                elif clr >= 2:
                    log["clear"] += 1
                else:
                    log["undecided"] += 1
    return new, log

def m1_parts(o, eid, feat, fr, Sc, objs_xy, typ):
    ph = feat.get("photo") or {}
    if not ph or ph.get("h_ground_rel") is None or not ph.get("glazed"):
        return [], dict(built=False, why="no ground glazing evidence" if not ph or not ph.get("glazed") else "h_ground unknown")
    hg = ph["h_ground_rel"]
    if not (2.4 <= hg <= 5.0):
        return [], dict(built=False, why=f"h_ground {hg} m outside 2.4-5.0")
    ub = np.array(ph["ub"]); g = np.array(ph["glazed"], bool); aw = np.array(ph["awning"]) >= 2
    o_ = np.array(fr["o"]); u = np.array(fr["u"]); n_in = np.array(fr["n_in"]); zb = feat["zb"]

    gg = g.copy()
    for i in range(1, len(g) - 1):
        if not g[i] and g[i - 1] and g[i + 1]:
            gg[i] = True
    runs = []; i = 0
    while i < len(gg):
        if gg[i]:
            j = i
            while j < len(gg) and gg[j]:
                j += 1
            if (j - i) * 0.5 >= 2.0:
                runs.append((float(ub[i] - 0.25), float(ub[j - 1] + 0.25), i, j))
            i = j
        else:
            i += 1
    if not runs:
        return [], dict(built=False, why="no glazed run >= 2 m")
    z0, z1 = zb + 0.3, zb + hg - 0.2
    if z1 - z0 < 1.5:
        return [], dict(built=False, why="shopfront band < 1.5 m")

    pan = []
    for p in o.get("parts") or []:
        if p.get("role") == "opening":
            c = np.asarray(p["center"]); Rp = np.asarray(p["R"])
            if abs(abs(Rp[:2, 0] @ u) - 1) < 1e-2 and abs(float((c[:2] - o_) @ n_in)) < 1.0:
                cu = float((c[:2] - o_) @ u); pan.append((cu - p["size"][0] / 2, cu + p["size"][0] / 2, c[2] - p["size"][2] / 2, c[2] + p["size"][2] / 2))

    def front_v(uc):
        best = None
        for p in BT.body_parts(o):
            F = BT.part_foot(p); a = (F - o_) @ u; v = (F - o_) @ n_in
            if a.min() - 1e-3 <= uc <= a.max() + 1e-3:
                z0p, z1p = BT.part_z(p)
                if z0p <= zb + 0.5 and z1p >= zb + hg:
                    best = v.min() if best is None else min(best, v.min())
        return best
    parts = []; info = dict(built=False, runs=[], h_ground=round(hg, 2), canopies=[], src="SAM3 window+door coverage of the ground band, >= 2 frames")
    for (a, b, i0, i1) in runs:
        cuts = [(a, b)]
        for (p0, p1, q0, q1) in pan:
            if q1 <= z0 or q0 >= z1:
                continue
            nxt = []
            for (s0, s1) in cuts:
                if p1 <= s0 or p0 >= s1:
                    nxt.append((s0, s1))
                else:
                    if p0 - 0.1 - s0 >= 1.0:
                        nxt.append((s0, p0 - 0.1))
                    if s1 - (p1 + 0.1) >= 1.0:
                        nxt.append((p1 + 0.1, s1))
            cuts = nxt
        for (s0, s1) in cuts:
            if s1 - s0 < 1.0:
                continue
            fv = front_v((s0 + s1) / 2)
            if fv is None:
                continue
            c = o_ + u * (s0 + s1) / 2 + n_in * (fv - 0.025)
            parts.append(part([c[0], c[1], (z0 + z1) / 2], [s1 - s0, 0.05, z1 - z0], Rz(u), "opening", f"{eid}_m1_shopfront_{len(parts)}", sub="shopfront", kind="shopfront",
                              provenance="observed", evidence=dict(src=info["src"], u=[round(s0, 2), round(s1, 2)], frames_glazed=int(max(ph["glaze"][i0:i1])), h_ground=hg)))
            info["runs"].append([round(s0, 2), round(s1, 2)])

        if aw[i0:i1].sum() >= 2 and Sc is not None:
            fv = front_v((a + b) / 2)
            if fv is not None:
                idx = Sc.xt.query_ball_point(o_ + u * (a + b) / 2, r=(b - a) / 2 + 4)
                if idx:
                    Xp = Sc.X[idx]; rel = Xp[:, :2] - o_; uu = rel @ u; vv = rel @ n_in - fv
                    m = (uu >= a) & (uu <= b) & (vv <= -0.3) & (vv >= -3.0) & (Xp[:, 2] >= zb + 2.2) & (Xp[:, 2] <= zb + 5.0)
                    if m.sum() >= 30:
                        proj = float(np.percentile(-vv[m], 90)); zc = float(np.median(Xp[m, 2]))
                        c = o_ + u * (a + b) / 2 + n_in * (fv - proj / 2)
                        box = part([c[0], c[1], zc], [b - a, proj, 0.15], Rz(u), "canopy", f"{eid}_m1_awning_{len(info['canopies'])}", provenance="observed",
                                   evidence=dict(src="SAM3 awning masks (>= 2 frames) + LiDAR returns in front of the facade", n_pts=int(m.sum()), projection_m=round(proj, 2)))
                        hit = [k for k, (xy, rad) in objs_xy.items() if np.linalg.norm(xy - c) < rad + max(b - a, proj) / 2 + 1.0]
                        if hit:
                            info["canopies"].append(dict(existing_entity=hit[0], u=[round(a, 2), round(b, 2)]))
                        else:
                            parts.append(box); info["canopies"].append(dict(built=True, u=[round(a, 2), round(b, 2)], projection=round(proj, 2)))
    info["built"] = bool(parts)
    if not parts:
        info["why"] = "runs fully covered by existing windows / no front wall"
    return parts, info

def merge_boxes(parts):

    keep = [p for p in parts if not (p.get("role", "body") == "body" and p.get("shape", "box") == "box" and p.get("sub") is None)]
    cand = [p for p in parts if p not in keep]
    groups = {}
    for p in cand:
        R = np.asarray(p["R"], float); s = np.asarray(p["size"]); c = np.asarray(p["center"])
        key = (tuple(np.round(R.ravel(), 4)), p.get("provenance"), round(s[1], 3), round(s[2], 3), round(c[2], 3), round(float(c @ R[:, 1]), 3))
        groups.setdefault(key, []).append(p)
    out = []
    for key, ps in groups.items():
        R = np.asarray(ps[0]["R"], float); ax = R[:, 0]
        ps.sort(key=lambda p: float(np.asarray(p["center"]) @ ax)); cur = None
        for p in ps:
            if cur is None:
                cur = copy.deepcopy(p); cur.setdefault("merged_parts", 1); continue
            e0 = float(np.asarray(cur["center"]) @ ax) + cur["size"][0] / 2; s1 = float(np.asarray(p["center"]) @ ax) - p["size"][0] / 2
            if abs(s1 - e0) <= 0.01:
                a0 = float(np.asarray(cur["center"]) @ ax) - cur["size"][0] / 2; b1 = float(np.asarray(p["center"]) @ ax) + p["size"][0] / 2
                c = np.asarray(cur["center"], float); c = c + ax * ((a0 + b1) / 2 - float(c @ ax))
                cur["center"] = c.tolist(); cur["size"][0] = b1 - a0; cur["merged_parts"] += 1
            else:
                out.append(cur); cur = copy.deepcopy(p); cur.setdefault("merged_parts", 1)
        out.append(cur)
    for p in out:
        if p.get("merged_parts", 1) == 1:
            p.pop("merged_parts", None)
    return keep + out

def band_windows(parts, cap, eid):
    def total():
        return sum(tris(p) for p in parts)
    if total() <= cap:
        return parts, 0
    nb = 0
    for whole in (False, True):
        if total() <= cap:
            break
        pan = [p for p in parts if p.get("sub") == "window_panel" and (p.get("evidence") or {}).get("face") is not None]
        rest = [p for p in parts if p not in pan]; rows = {}
        for p in pan:
            R = np.asarray(p["R"]); key = (p["evidence"]["face"], p["evidence"].get("row", p["evidence"].get("band_row")), round(p["center"][2], 1) if p["evidence"].get("row") is None else 0)
            rows.setdefault(key, []).append(p)
        newp = []
        for key, ps in rows.items():
            R = np.asarray(ps[0]["R"], float); ax = R[:, 0]; ps.sort(key=lambda p: float(np.asarray(p["center"]) @ ax)); groups = [[ps[0]]]
            for p in ps[1:]:
                q = groups[-1][-1]; gap = float(np.asarray(p["center"]) @ ax) - p["size"][0] / 2 - (float(np.asarray(q["center"]) @ ax) + q["size"][0] / 2)
                if whole or gap < 1.0:
                    groups[-1].append(p)
                else:
                    groups.append([p])
            for g in groups:
                if len(g) == 1:
                    newp.append(g[0]); continue
                a0 = min(float(np.asarray(p["center"]) @ ax) - p["size"][0] / 2 for p in g); b1 = max(float(np.asarray(p["center"]) @ ax) + p["size"][0] / 2 for p in g)
                z0 = min(p["center"][2] - p["size"][2] / 2 for p in g); z1 = max(p["center"][2] + p["size"][2] / 2 for p in g)
                c = np.asarray(g[0]["center"], float); c = c + ax * ((a0 + b1) / 2 - float(c @ ax)); c[2] = (z0 + z1) / 2
                q = copy.deepcopy(g[0]); q["center"] = c.tolist(); q["size"] = [b1 - a0, g[0]["size"][1], z1 - z0]
                ninf = sum(1 for p in g if p.get("provenance") == "inferred")
                q["name"] = f"{eid}_{key[0]}_band_r{key[1]}_{nb}"; q["provenance"] = "observed" if ninf < len(g) else "inferred"
                q["evidence"] = dict(src="window band (spec 0.4.4): row windows merged to stay under the type face cap", face=key[0], band_row=key[1], merged_from=len(g), inferred_members=ninf,
                                     member_frames=g[0].get("evidence", {}).get("frames"))
                newp.append(q); nb += 1
        parts = rest + newp
    return parts, nb

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--types", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--no_lidar", action="store_true")
    ap.add_argument("--min_conf", default="low", choices=["low", "mid", "high"],
                    help="only buildings with conf >= min_conf get the type template (roof / split / M1 / face merge); the rest stay the input v3 geometry")
    a = ap.parse_args(); t0 = time.time(); key = a.key
    S = BT.jl(a.scene); TR = BT.jl(a.types); cams = BT.cams_of(S); PH = BT.Photo(key, S)
    Sc = None
    if not a.no_lidar and any(BT.is_bld(o) and BT.geom_of(o) for o in S["objects"]):
        import gv2_shape as GV
        Sc = GV.Scene(key, a.scene)
        bl = [o for o in S["objects"] if BT.is_bld(o) and BT.geom_of(o)]
        allxy = np.concatenate([np.concatenate([f for f, _, _ in BT.geom_of(o)]) for o in bl]); zs = [z for o in bl for _, z0, z1 in BT.geom_of(o) for z in (z0, z1)]
        Sc.build_free(allxy.min(0) - 5, allxy.max(0) + 5, min(zs) - 1.0, max(zs) + 25.0)

    objs_xy = {}
    for o in S["objects"]:
        if BT.is_bld(o) or not o.get("boxes"):
            continue
        cat = str(o.get("category", "")).lower()
        if any(w in cat for w in ("canopy", "awning", "shelter")):
            b = o["boxes"][0]; objs_xy[str(o["id"])] = (np.asarray(b["center"], float)[:2], float(max(b["size"][:2])) / 2)

    CR = dict(low=0, mid=1, high=2); gate = CR[a.min_conf]
    obs_slope = {}
    for k, b in TR["buildings"].items():
        if CR.get(b["conf"], 0) < gate:
            continue
        rf = b["features"].get("roof_fit") or {}
        if rf.get("type", "").startswith("gable") or rf.get("type") == "hip":
            obs_slope.setdefault(b["type"], []).append(rf["params"]["slope"])
    upstream_fill = any(p.get("sub") == "window_panel" and p.get("provenance") == "inferred" and "grid cell filled" in str((p.get("evidence") or {}).get("src", ""))
                        for o in S["objects"] if BT.is_bld(o) for p in o.get("parts") or [])
    newobjs = []; rep = dict(upstream_window_fill=upstream_fill, key=key, scene_in=a.scene, types=a.types, tool="ba_tmpl.py", buildings={})
    for o in S["objects"]:
        eid = str(o.get("id"))
        if not BT.is_bld(o) or eid not in TR["buildings"]:
            newobjs.append(o); continue
        tb = TR["buildings"][eid]; typ = tb["type"]; f = tb["features"]; fr = f["front"]
        tris0 = sum(tris(p) for p in o.get("parts") or []) if o.get("parts") else 12
        if CR.get(tb["conf"], 0) < gate:

            q = copy.deepcopy(o); q["building_type"] = dict(type=typ, conf=tb["conf"], cands=tb["cands"], by=tb["by"], vlm=tb.get("vlm_votes"),
                                                            applied=False, why=f"conf {tb['conf']} < gate {a.min_conf}: v3 geometry kept")
            newobjs.append(q)
            rep["buildings"][eid] = dict(type=typ, conf=tb["conf"], gated=True, tris_before=tris0, tris_after=tris0, cap=CAP.get(typ), over_cap=False,
                                         roof=None, windows=None, m1=None, bands=0, inferred=[], n_parts=len(o.get("parts") or []),
                                         n_window_panels=sum(1 for p in o.get("parts") or [] if p.get("sub") == "window_panel"))
            continue
        R = dict(type=typ, conf=tb["conf"], tris_before=tris0, inferred=[], roof=None, m1=None, windows=None, split=None)
        if not o.get("parts"):

            q = copy.deepcopy(o); q["building_type"] = dict(type=typ, conf=tb["conf"], cands=tb["cands"], by=tb["by"], composite=tb.get("composite"), vlm=tb.get("vlm_votes"))
            q["type_params"] = dict(H=dict(value=f["H"], src="fitted", by="gold volume height"), L=dict(value=f["L"], src="fitted", by="footprint obb"),
                                    W=dict(value=f["W"], src="fitted", by="footprint obb"))
            q["inferred_items"] = []; newobjs.append(q); R["note"] = "poly volume: label only"; R["tris_after"] = 12; rep["buildings"][eid] = R; continue
        segs = split_t2(o, fr) if typ == "T2" else None
        pieces = []
        if segs:
            o_ = np.array(fr["o"]); u = np.array(fr["u"]); cuts = [s[1] for s in segs[:-1]]; plist = []
            for p in o["parts"]:
                cur = [p]
                for ub in cuts:
                    nxt = []
                    for q in cur:
                        cb = cut_box(q, o_, u, ub) if q.get("role", "body") in ("body", None) and not BT.is_win(q) else None
                        nxt += cb if cb else [q]
                    cur = nxt
                plist += cur
            for i, (s0, s1, tp) in enumerate(segs):
                mine = [p for p in plist if s0 - 1e-6 <= float((np.asarray(p["center"])[:2] - o_) @ u) < s1 + (1e-6 if i == len(segs) - 1 else -1e-6)]
                if any(BT.body_parts(dict(parts=mine))):
                    pieces.append((f"{eid}__seg{i}", mine, dict(u=[round(s0, 2), round(s1, 2)], top=round(tp, 2))))
            if len(pieces) < 2:
                pieces = []
            else:
                R["split"] = [dict(id=pid, **sg) for pid, _, sg in pieces]; R["inferred"].append(dict(what="T2 segments", n=len(pieces), basis="roofline step >= 0.5 m (u bins 0.5 m), segments >= 3 m"))
        if not pieces:
            pieces = [(eid, copy.deepcopy(o["parts"]), None)]
        for pid, parts, sg in pieces:
            q = copy.deepcopy(o); q["id"] = pid; parts = copy.deepcopy(parts); inf_items = []; tp_ = {}
            sol = [(BT.part_foot(p), *BT.part_z(p)) for p in BT.body_parts(dict(parts=parts))]
            F = BT.Foot(sol); zb = min(s[1] for s in sol); top = max(s[2] for s in sol); topv = F.top[F.M > 0]
            tp_["H"] = dict(value=round(top - zb, 2), src="fitted", by="v3 body top (gold facade top) - LiDAR ground")
            tp_["L"] = dict(value=round(F.L, 2), src="fitted", by="footprint obb of the body parts"); tp_["W"] = dict(value=round(F.W, 2), src="fitted", by="footprint obb of the body parts")
            tp_["footprint_rect"] = dict(value=round(F.rect, 3), src="fitted", by="area / obb")
            if f.get("h_storey"):
                tp_["h_storey"] = dict(value=f["h_storey"], src="fitted", by="window_grid_v3 row spacing")
                tp_["n_storey"] = dict(value=int(round((top - zb) / f["h_storey"])), src="fitted", by="H / h_storey (metadata only)")
            else:
                tp_["h_storey"] = dict(value=None, src="unknown", by="< 2 window rows")
            if sg:
                tp_["segment"] = dict(value=sg["u"], src="fitted", by=f"roofline step >= 0.5 m, segment top {sg['top']} m")

            rf = f.get("roof_fit") or {}; rtype = rf.get("type", "none"); special_done = False
            if typ == "T11" and f.get("circle"):
                ci = f["circle"]; body = BT.body_parts(dict(parts=parts)); keep = [p for p in parts if p not in body and not BT.is_win(p)]
                cyl = part([ci["c"][0], ci["c"][1], (zb + top) / 2], [2 * ci["R"], 2 * ci["R"], top - zb], np.eye(3), "body", f"{pid}_silo", shape="cyl", axis=2,
                           provenance="fitted", evidence=dict(src="LiDAR plan circle fit", R=ci["R"], resid=ci["resid"], cover_deg=ci["cover_deg"]))
                parts = keep + [cyl]; special_done = True; tp_["silo"] = dict(value=dict(c=ci["c"], R=ci["R"]), src="fitted", by="LiDAR plan circle")

            has_roof = any(p.get("role") == "roof" for p in parts)
            rect_ok = F.rect >= 0.85 and float(np.ptp(topv)) <= 0.5
            roof_info = dict(type=rtype, built=False)
            if has_roof:
                roof_info["why"] = "entity already has roof parts"
            elif not rect_ok and typ in ("T1", "T6", "T8", "T10", "T12"):
                roof_info["why"] = f"footprint not rectangular (rect {F.rect:.2f}) or eave not uniform (spread {np.ptp(topv):.2f} m)"
            if not has_roof and rect_ok and not special_done:
                c = F.c; ex = F.u; rw = F.L; half = F.W / 2; prov = None; built = []
                if rtype in ("gable_long", "gable_short", "hip"):
                    pr = rf["params"]; k = float(pr["slope"]); axis = pr.get("axis", "long")
                    if axis == "short":
                        ex = np.array([-F.u[1], F.u[0]]); rw, half = F.W, F.L / 2
                    k = float(np.clip(k, 0.1, 1.5)); prov = "fitted"
                    ev = dict(src="LiDAR returns above the eave", fit=rtype, n=rf.get("n"), coverage=rf.get("coverage"), resid=(rf.get("resid") or {}).get(rtype), slope=round(k, 3),
                              note="hip approximated by a gable along the long axis" if rtype == "hip" else None)
                    built, ridge = gable_parts(c, ex, rw, half, top, k, pid, prov, ev); roof_info.update(built=True, ridge=round(ridge, 2), slope=round(k, 3), src="fitted")
                elif rtype == "shed":
                    pr = rf["params"]; gv = pr["gv"]; gu = pr["gu"]
                    if abs(gu) > abs(gv):
                        ex = np.array([-F.u[1], F.u[0]]) * (1 if gu < 0 else -1); depth = F.L; rw = F.W
                    else:
                        ex = F.u * (1 if gv > 0 else -1); depth = F.W
                    prov = "fitted"; ev = dict(src="LiDAR returns above the eave", fit="shed", n=rf.get("n"), resid=(rf.get("resid") or {}).get("shed"))
                    built, hi = shed_parts(c, ex, rw, depth, top, max(abs(gu), abs(gv)), pid, prov, ev); roof_info.update(built=True, high=round(hi, 2), src="fitted")
                elif rtype == "arch" and typ == "T10":
                    pr = rf["params"]; prov = "fitted"; ev = dict(src="LiDAR returns above the eave", fit="arch", n=rf.get("n"), resid=(rf.get("resid") or {}).get("arch"), rise=pr["rise"])
                    built = arch_parts(c, ex, rw, half, top, float(pr["rise"]), pid, prov, ev); roof_info.update(built=True, rise=round(pr["rise"], 2), src="fitted")
                    tp_["vault"] = dict(value=dict(span=round(2 * half, 2), rise=round(pr["rise"], 2), length=round(rw, 2)), src="fitted", by="LiDAR roof profile arc")
                elif rtype == "dome" and typ == "T12":
                    pr = rf["params"]; prov = "fitted"; rad = min(F.L, F.W) / 2
                    built = [part(np.r_[c, top], [2 * rad, 2 * rad, 2 * float(pr["rise"])], np.eye(3), "roof", f"{pid}_dome", shape="ell", sub="dome", provenance="fitted",
                                  evidence=dict(src="LiDAR returns above the eave", fit="dome", n=rf.get("n"), rise=pr["rise"]))]
                    roof_info.update(built=True, rise=round(pr["rise"], 2), src="fitted"); tp_["dome"] = dict(value=dict(radius=round(rad, 2), rise=round(pr["rise"], 2)), src="fitted", by="LiDAR roof profile")
                elif rtype == "none" and typ in PRIOR_SLOPE:
                    sl = obs_slope.get(typ); k = float(np.median(sl)) if sl else PRIOR_SLOPE[typ]; basis = f"same-scene observed {typ} slopes (n={len(sl)})" if sl else f"type_prior:{typ} slope {PRIOR_SLOPE[typ]}"
                    k = min(k, 1.2)
                    roof_h = lambda x, k=k: top + k * max(0.0, half - abs(float((x - c) @ np.array([-ex[1], ex[0]]))))
                    ff, nf = free_frac(Sc, F, roof_h, top)
                    if ff is not None and ff > 0.25:
                        roof_info.update(why=f"type roof rejected: LiDAR sees the roof volume free in {ff:.0%} of {nf} columns", rejected="lidar_free_space")
                    else:
                        prov = "inferred"; ev = dict(basis=basis, rule="user answer 4: no roof evidence -> pitched roof by type", lidar_free_frac=ff, lidar_columns=nf, ridge_axis="long")
                        built, ridge = gable_parts(c, ex, rw, half, top, k, pid, prov, ev); roof_info.update(built=True, ridge=round(ridge, 2), slope=round(k, 3), src="inferred", basis=basis)
                        inf_items.append(dict(what="pitched roof", basis=basis, ridge=round(ridge, 2)))
                elif rtype == "none":
                    roof_info["why"] = f"no roof evidence; type {typ} keeps the flat top"
                else:
                    roof_info["why"] = f"roof fit {rtype}: flat top kept"
                parts += built
            tp_["roof"] = dict(value=roof_info.get("type") if not roof_info.get("built") or roof_info.get("src") != "inferred" else "gable (type)", src=roof_info.get("src", "observed" if rtype not in ("none",) else "unknown"),
                               by=roof_info.get("basis") or roof_info.get("why") or f"LiDAR fit {rtype}")

            qq = dict(parts=parts, provenance=o.get("provenance"))
            if upstream_fill:
                nw, wl = [], dict(skipped="upstream v3 already fills occluded grid cells (rule 1, its own evidence); not filled twice", upstream_filled=sum(
                    1 for p in parts if p.get("sub") == "window_panel" and p.get("provenance") == "inferred"))
            else:
                nw, wl = fill_windows(qq, pid, PH, cams, R)
            parts += nw
            if nw:
                inf_items.append(dict(what="window", n=len(nw), basis="occluded_grid_cell"))
            tp_["window_grid"] = dict(value=dict(panels=sum(1 for p in parts if p.get("sub") == "window_panel"), filled=len(nw), max_rows=f.get("max_rows")), src="observed",
                                      by="window_grid_v3 + spec 0.4.3 occluded-cell fill")

            m1 = None
            if typ in ("T2", "T3", "T4", "T5") and not sg:
                mp, m1 = m1_parts(qq, pid, f, fr, Sc, objs_xy, typ); parts += mp
            elif typ in ("T2", "T3", "T4", "T5") and sg:
                f2 = copy.deepcopy(f); ph = f2.get("photo") or {}
                if ph.get("ub"):
                    k_ = [i for i, x in enumerate(ph["ub"]) if not (sg["u"][0] <= x < sg["u"][1])]
                    ph["glazed"] = [0 if i in k_ else g for i, g in enumerate(ph["glazed"])]; ph["awning"] = [0 if i in k_ else g for i, g in enumerate(ph["awning"])]
                mp, m1 = m1_parts(qq, pid, f2, fr, Sc, objs_xy, typ); parts += mp
            if m1 is not None:
                tp_["m1"] = dict(value=dict(runs=m1.get("runs"), h_ground=m1.get("h_ground"), canopies=m1.get("canopies")) if m1.get("built") else None,
                                 src="observed" if m1.get("built") else "unknown", by=m1.get("src") if m1.get("built") else m1.get("why"))

            parts = merge_boxes(parts); cap = CAP.get(typ)
            nband = 0
            if cap:
                parts, nband = band_windows(parts, cap, pid)
            parts = [p for p in parts if ok_size(p)]
            for p in parts:
                p.pop("rgb", None)
            q["parts"] = parts; q["boxes"] = [envelope(parts)]
            q["building_type"] = dict(type=typ, conf=tb["conf"], cands=tb["cands"], by=tb["by"], composite=tb.get("composite"), vlm=tb.get("vlm_votes"),
                                      t0_reason=tb.get("t0_reason"))
            q["type_params"] = tp_; q["inferred_items"] = inf_items
            if sg:
                q["split_from"] = eid; q["row_group"] = eid
            newobjs.append(q)
            tr = sum(tris(p) for p in parts)
            rep["buildings"][pid] = dict(type=typ, conf=tb["conf"], split_from=eid if sg else None, tris_before=tris0 if not sg else None, tris_after=tr, cap=cap,
                                         over_cap=bool(cap and tr > cap), roof=roof_info, windows=wl, m1=m1, bands=nband, inferred=inf_items,
                                         n_parts=len(parts), n_window_panels=sum(1 for p in parts if p.get("sub") == "window_panel"))
    S2 = copy.deepcopy(S); S2["objects"] = newobjs
    S2.setdefault("building_templates", {})["version"] = "building templates v0.2 (ba_type + ba_tmpl)"
    os.makedirs(a.out, exist_ok=True); BT.jd(S2, f"{a.out}/scene.json")

    St = copy.deepcopy(S2); Sp = copy.deepcopy(S2)
    for VV, mode in ((St, "type"), (Sp, "pink")):
        for o in VV["objects"]:
            if not BT.is_bld(o):
                continue
            t = (o.get("building_type") or {}).get("type", "T0")
            if not o.get("parts") and "poly" in o:
                Q = np.asarray(o["poly"], float); xy = Q[:, :2]; z0 = float(Q[:, 2].min()); z1 = z0 + float(o.get("height") or 0)
                L, W, u, v, c = BT.obb(xy); Rm = Rz(u)
                for k_ in ("poly", "height", "thickness"):
                    o.pop(k_, None)
                o["kind"] = "static"; o["parts"] = [part([c[0], c[1], (z0 + z1) / 2], [L, W, z1 - z0], Rm, "body", "vol")]; o["boxes"] = [envelope(o["parts"])]
            for p in o.get("parts") or []:
                if mode == "type" and (o.get("building_type") or {}).get("applied") is False:
                    p["rgb"] = [0.90, 0.90, 0.88] if p.get("role") != "opening" else [0.55, 0.55, 0.6]
                elif mode == "type":
                    p["rgb"] = list(TYPE_RGB.get(t, TYPE_RGB["T0"])) if p.get("role") != "opening" else [0.15, 0.15, 0.2]
                else:
                    p["rgb"] = PINK if p.get("provenance") == "inferred" else (BLUE if p.get("role") == "opening" else GREY)
                p["_role_rgb"] = list(p["rgb"])
    json.dump(St, open(f"{a.out}/scene_types.json", "w")); json.dump(Sp, open(f"{a.out}/scene_pink.json", "w"))
    from collections import Counter
    bl = [b for b in rep["buildings"].values()]
    rep["summary"] = dict(n_in=len(TR["buildings"]), n_out=len(bl), distribution=dict(Counter(b["type"] for b in bl)), over_cap=sum(1 for b in bl if b.get("over_cap")),
                          tris=sum(b.get("tris_after", 0) for b in bl), filled_windows=sum((b.get("windows") or {}).get("filled", 0) for b in bl),
                          upstream_filled_windows=sum((b.get("windows") or {}).get("upstream_filled", 0) for b in bl),
                          type_roofs=sum(1 for b in bl if (b.get("roof") or {}).get("src") == "inferred"), fitted_roofs=sum(1 for b in bl if (b.get("roof") or {}).get("src") == "fitted"),
                          roofs_rejected=sum(1 for b in bl if (b.get("roof") or {}).get("rejected")), m1=sum(1 for b in bl if (b.get("m1") or {}).get("built")),
                          splits=sum(1 for b in bl if b.get("split_from")), gated_low=sum(1 for b in bl if b.get("gated")), min_conf=a.min_conf,
                          prior_slope=PRIOR_SLOPE, obs_slope={k: [round(x, 3) for x in v] for k, v in obs_slope.items()}, secs=round(time.time() - t0, 1))
    BT.jd(rep, f"{a.out}/tmpl_report.json")
    print("tmpl", key, rep["summary"], flush=True)

if __name__ == "__main__":
    main()

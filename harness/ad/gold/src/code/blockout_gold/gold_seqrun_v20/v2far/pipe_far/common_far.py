















import os
import numpy as np
import cv2
from scipy.spatial import ConvexHull

K_REL = 0.04
COVER_ABS, COVER_REL, COVER_FRAC = 1.5, 0.04, 0.5
CLASSES = ("building", "wall")
THICK = 0.10                                                                                                                           
                                                                                                                                   
MIN_W, MIN_H = 1.5, 1.0                                                                              


def enabled():
    return os.environ.get("V2B_FAR", "1") != "0"


def cls_of(o):
    return o.get("cls_v02") or o.get("src_cls")


def far_candidates(objects):
    return [o for o in objects if o.get("box_src") != "gt" and cls_of(o) in CLASSES and o.get("kind", "static_inst") == "static_inst"
            and o.get("static", True)]


def collect(read_png, cams, width, height, scale_of_clip, cand, stride):

    want = {}
    for o in cand:
        want.setdefault(o["clip"], {})[int(o["id"])] = o["uid"]
    acc = {}
    for c in cams:
        f = c["frame"]
        if f % stride or c["clip"] not in want:
            continue
        dep = read_png(f"labels/depth/{f:05d}.png"); conf = read_png(f"labels/depth_conf/{f:05d}.png"); ins = read_png(f"labels/inst/{f:05d}.png")
        if dep is None or conf is None or ins is None:
            continue
        h, w = dep.shape[:2]
        if ins.shape[:2] != (h, w):
            ins = cv2.resize(ins, (w, h), interpolation=cv2.INTER_NEAREST)
        if conf.shape[:2] != (h, w):
            conf = cv2.resize(conf, (w, h), interpolation=cv2.INTER_NEAREST)
        K = np.array(c["K"], float); K[0] *= w / width; K[1] *= h / height; T = np.array(c["c2w"], float); sc = scale_of_clip(c["clip"])
        W = want[c["clip"]]
        for oid in np.unique(ins):
            uid = W.get(int(oid))
            if uid is None:
                continue
            m = (ins == oid).astype(np.uint8); m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
            m &= dep > 0
            y, x = np.where(m)
            if not len(y):
                continue
            z = dep[y, x].astype(float) * sc; cf = conf[y, x]
            k1 = cf >= 1
            if k1.sum():
                med = np.median(z[k1]); k1 &= np.abs(z - med) <= 0.25 * med
            a = acc.setdefault(uid, dict(P3=[], R3=[], F3=[], P1=[], R1=[], cams=[]))
            a["cams"].append(T[:3, 3])
            for key_, sel in (("1", k1), ("3", k1 & (cf >= 3))):
                ii = np.flatnonzero(sel)
                if not len(ii):
                    continue
                ii = ii[::max(1, len(ii) // 400)]
                zz = z[ii]; Xc = np.stack([(x[ii] - K[0, 2]) / K[0, 0] * zz, (y[ii] - K[1, 2]) / K[1, 1] * zz, zz], 1)
                a["P" + key_].append(Xc @ T[:3, :3].T + T[:3, 3]); a["R" + key_].append(np.linalg.norm(Xc, axis=1))
                if key_ == "3":
                    a["F3"].append(np.full(len(ii), f))
    out = {}
    for uid, a in acc.items():
        cat = lambda L, d: np.concatenate(L) if L else np.zeros(d)
        out[uid] = dict(P3=cat(a["P3"], (0, 3)), R3=cat(a["R3"], (0,)), F3=cat(a["F3"], (0,)).astype(int), P1=cat(a["P1"], (0, 3)), R1=cat(a["R1"], (0,)),
                        cam=np.mean(a["cams"], 0))
    return out


def frame_of(origin_xy, u_xy):
    u = np.array([u_xy[0], u_xy[1], 0.0]); u /= np.linalg.norm(u); v = np.array([0, 0, 1.0]); w = np.cross(u, v)
    return dict(origin=[float(origin_xy[0]), float(origin_xy[1]), 0.0], u=u.tolist(), v=v.tolist(), w=w.tolist())


def geom_of(fr, outer_uv, thickness):
    return dict(type="extruded_polygon", frame=fr, outer_uv=[[float(a), float(b)] for a, b in outer_uv], holes_uv=[], extrude="-w", thickness=None,
                render_thickness=dict(value=thickness, source="display_default"))


def fit_plane_far(p, r, rng):

    if len(p) < 40:
        return None
    step = max(1, len(p) // 5000); q = p[::step]; rq = r[::step]; xy = q[:, :2]; thr = np.maximum(0.18, K_REL * rq); best = None
    for _ in range(120):
        i, j = rng.choice(len(q), 2, replace=False); v = xy[j] - xy[i]; nv = np.linalg.norm(v)
        if nv < 1:
            continue
        n = np.array([-v[1], v[0]]) / nv; mask = np.abs((xy - xy[i]) @ n) < thr; s = int(mask.sum())
        if best is None or s > best[0]:
            best = (s, mask)
    if best is None or best[0] < 40 or best[0] / len(q) < .35:
        return None
    fq = q[best[1]]; c = fq[:, :2].mean(0); n = np.linalg.eigh(np.cov(fq[:, :2].T))[1][:, 0]
    keep = np.abs((p[:, :2] - c) @ n) < np.maximum(0.22, K_REL * r * 0.22 / 0.18); p = p[keep]; r = r[keep]
    fr = frame_of(c, [-n[1], n[0]]); u = np.array(fr["u"]); v = np.array(fr["v"]); w = np.array(fr["w"]); org = np.array(fr["origin"])
    uv = (p - org) @ np.array([u, v]).T; lo, hi = np.quantile(uv, [.01, .99], axis=0)
    if hi[0] - lo[0] < 1.5 or hi[1] - lo[1] < 1:
        return None
    ok = (uv[:, 0] >= lo[0]) & (uv[:, 0] <= hi[0]) & (uv[:, 1] >= lo[1]) & (uv[:, 1] <= hi[1]); uv = uv[ok]
    hull = ConvexHull(uv); poly = cv2.approxPolyDP(uv[hull.vertices].astype(np.float32), .12, True)[:, 0, :]
    if len(poly) < 3:
        return None
    resid = np.abs((p - org) @ w)
    return fr, poly.tolist(), dict(n_points=int(len(p)), inlier_fraction=round(best[0] / len(q), 4), residual_p90_m=float(np.quantile(resid, .9)),
                                   range_median_m=float(np.median(r)), inlier_band_m="max(0.18, %.2f*range)" % K_REL, observed_range=np.ptp(p, axis=0).tolist())


def facade_from_farbld(F):
    fa = F["facade"]; fr = frame_of(fa["origin"][:2], fa["u"][:2])
    u0, u1 = fa["u_range"]; z0, z1 = fa["z_range"]
    if u1 - u0 < 1e-3 or z1 - z0 < 1e-3:
        return None
    return fr, [[u0, z0], [u1, z0], [u1, z1], [u0, z1]], dict(width_m=fa.get("width_m"), height_m=fa.get("height_m"), depth_spread_m=fa.get("depth_spread_m"),
                                                              frames_tier=F.get("frames_tier"), n_fit_pts=F.get("n_fit_pts"))


def facade_from_box(b, cam):
    c = np.array(b["center"], float); s = np.array(b["size"], float); R = np.array(b["R"], float)
    d = np.asarray(cam, float)[:2] - c[:2]; d = d / max(np.linalg.norm(d), 1e-9); best = None
    for ax, other in ((0, 1), (1, 0)):
        a = R[:2, ax] / max(np.linalg.norm(R[:2, ax]), 1e-9)
        for sg in (1, -1):
            sc = float(sg * a @ d)
            if best is None or sc > best[0]:
                best = (sc, sg * a, s[ax] / 2, R[:2, other], s[other])
    _, n, half, uax, width = best
    o = c[:2] + n * half; fr = frame_of(o, uax); z0, z1 = c[2] - s[2] / 2, c[2] + s[2] / 2
    return fr, [[-width / 2, z0], [width / 2, z0], [width / 2, z1], [-width / 2, z1]], dict(box_size=s.tolist(), facing_score=round(best[0], 3))


def _poly_dist2(xy, q):
    x, y = xy[:, 0], xy[:, 1]; ins = np.zeros(len(xy), bool); d = np.full(len(xy), np.inf); n = len(q)
    for i in range(n):
        x1, y1 = q[i]; x2, y2 = q[(i + 1) % n]
        ins ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1)
        a = np.array([x1, y1]); ab = np.array([x2 - x1, y2 - y1]); L = ab @ ab
        t = np.clip(((xy - a) @ ab) / (L + 1e-12), 0, 1); d = np.minimum(d, np.linalg.norm(xy - (a + t[:, None] * ab), axis=1))
    return np.where(ins, 0.0, d)


def facade_dist(X, g):
    fr = g["frame"]; O = np.array(fr["origin"], float); A = np.array([fr["u"], fr["v"]], float); w = np.array(fr["w"], float)
    q = np.array(g["outer_uv"], float)
    return np.hypot(_poly_dist2((X - O) @ A.T, q), np.abs((X - O) @ w))


def covered(X, r, geoms):
    if not len(X) or not geoms:
        return 0.0
    dm = np.min([facade_dist(X, g) for g in geoms], axis=0)
    return float((dm <= COVER_ABS + COVER_REL * r).mean())


def far_facades(cand, pts, farbld, existing_geoms, rng, thickness):

    ref = list(existing_geoms); out = []; status = {}
    order = sorted(cand, key=lambda o: (-len(pts.get(o["uid"], {}).get("P1", ())), o["uid"]))
    for o in order:
        uid = o["uid"]; d = pts.get(uid); F = farbld.get(int(o["id"])) if farbld else None
        X1 = d["P1"] if d else np.zeros((0, 3)); R1 = d["R1"] if d else np.zeros(0)
        cov = covered(X1, R1, ref)
        if len(X1) and cov >= COVER_FRAC:
            status[uid] = dict(status="has_facade", coverage=round(cov, 3)); continue
        res = None; src = None
        if d is not None and len(d["P3"]) >= 35 and len(np.unique(d["F3"])) >= 2:
            res = fit_plane_far(d["P3"], d["R3"], rng); src = "pseudo_conf3" if res else None
        if res is None and F is not None and F.get("fit_status") == "ok" and F.get("facade"):
            res = facade_from_farbld(F); src = "far_facade_fit" if res else None
        if res is None and o.get("box_src") == "fit" and o.get("track"):
            cam = d["cam"] if d is not None else None
            if cam is not None:
                res = facade_from_box(o["track"][0], cam); src = "fit_box_face"
        if res is None:
            status[uid] = dict(status="no_source", coverage=round(cov, 3), n_conf3=int(len(d["P3"])) if d else 0); continue
        fr, uv, qual = res; g = geom_of(fr, uv, THICK if thickness is None else thickness)
        ext = np.ptp(np.array(uv, float), axis=0)
        if ext[0] < MIN_W or ext[1] < MIN_H:
            status[uid] = dict(status="too_small", source=src, extent_m=[round(float(x), 2) for x in ext], coverage=round(cov, 3)); continue
        if not len(X1) and covered(np.array([np.array(fr["origin"]) + np.mean(uv, 0)[0] * np.array(fr["u"]) + np.array([0, 0, np.mean(uv, 0)[1]])]),
                                   np.array([0.0]), ref) >= 1.0:
            status[uid] = dict(status="has_facade_box_centre"); continue
        ref.append(g); out.append((o, g, src, qual, round(cov, 3))); status[uid] = dict(status="emitted", source=src, coverage_before=round(cov, 3))
    return out, status


def load_farbld(js):
    if not js:
        return {}
    return {int(F["id"]): F for F in (js.get("objects") if isinstance(js, dict) else js)}

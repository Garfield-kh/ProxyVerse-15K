#!/usr/bin/env python
"""SceneEvolve-style relation layer for v2b scene.json (sceneevolve_ab).

Positions of template objects are expressed as semantic relations backed by image evidence; a deterministic solver turns them
into poses / sizes and writes them back into scene.json (scene.json stays the only authority; relations.json is a side file).

  python rel.py anchors scene.json [ID ...]           # per-object anchors: bottom/top z, ground under it, support surfaces, front, yaw, points
  python rel.py solve scene.json relations.json [--out scene.json] [--points materials/points.npz] [--dry]
                                                       # writes scene (unless --dry) + rel_report.json next to --out

relations.json = {"relations": [ {...}, ... ]}.  EVERY relation needs "evidence": which frames / what is seen (photos or points).
No evidence -> rejected.  Units = scene units (SpatialVID / DL3DV relative units: use scale_ref.metres_per_unit).
  support    {"type":"support","obj":ID|[IDs],"on":"ground"|ID, "part":k(optional, index of the target part whose top face is used)}
             -> object's lowest point sits on the ground under it (ground stuff objects: road/sidewalk/ground/terrain/floor/...,
                else low percentile of nearby points) or on the target's top face (highest part top under the object's xy).
  against    {"type":"against","obj":ID,"target":ID,"gap":0,"orient":"parallel"|"keep"}
             -> translate horizontally along the normal of the target's nearest vertical face (box face or poly edge) until the
                object's extent touches it (+gap); "parallel" also snaps the object's yaw so its sides are parallel to that face.
  facing     {"type":"facing","obj":ID|[IDs],"toward":ID|[x,y,z] | "dir":[dx,dy] | "along":ID, "front":"long"|"+x"|"-x"|"+y"|"-y",
              "sign":"any"|"fixed"}
             -> yaw about z so the front axis points to the target / along the direction.  "along": direction of the target's
                nearest edge (road / curb poly or box long axis); sign "any" (default for dir/along) keeps the end nearest the
                current heading (use when the photos do not show which end is the front).  front "long" = the longest
                horizontal box axis (= the car template's forward axis).
  align      {"type":"align","objs":[IDs],"orient":"along"|"across"|"common"|"keep","size":"shared"|"keep","offset":"line"|"keep"}
             -> fit a line through the xy centres; "line" snaps centres onto it; yaws parallel / perpendicular to the line or a
                common yaw; "shared" sets all to the median size (parts scaled with the envelope).
  distribute {"type":"distribute","objs":[IDs]} -> equal spacing along the fitted line between the two end objects.
Optional on every relation: "force": true (skip the large-move / point checks), "max_move": number (scene units).

Solve order (deterministic): size -> facing / orientation -> align / distribute positions -> against -> support.
Checks (point-cloud verification, reported in rel_report.json, offending relation reverted unless "force"):
  large move (> max_move, default max(1.5 * object diagonal, 3 m)); points inside the object envelope drop below half (when the
  envelope had >= 30 points before); camera centre inside the moved envelope; new overlap > 25% of the smaller box volume with
  another non-stuff object (warning only).
"""
import json, math, sys, os, copy, argparse
import numpy as np

GROUND = {"road", "sidewalk", "ground", "terrain", "crosswalk", "floor", "grass", "parking", "lawn", "pavement", "plaza", "dirt",
          "sand", "field", "gravel", "rug", "carpet", "driveway", "path", "bike_lane", "lane", "curb", "platform", "stage", "court"}
SKIP_KIND = {"human", "dynamic"}


def R_of(b):
    return np.array(b.get("R", np.eye(3)), float)


def corners(b):
    c = np.array(b["center"], float); s = np.array(b["size"], float) / 2; R = R_of(b)
    o = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * s
    return c + o @ R.T


def obj_boxes(o):
    return o.get("parts") or o.get("boxes", [])[:1]


def obj_pts(o):
    if o.get("poly"):
        P = np.array(o["poly"], float)
        lo = P.copy(); lo[:, 2] -= o.get("thickness", 0); hi = P.copy(); hi[:, 2] += o.get("height", 0)
        return np.vstack([lo, hi])
    return np.vstack([corners(b) for b in obj_boxes(o)])


def env(o):
    return o["boxes"][0] if o.get("boxes") else None


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def all_boxes(o):
    return [b for b in o.get("boxes", [])[:1]] + list(o.get("parts", []))


def translate(o, d):
    d = np.asarray(d, float)
    for b in all_boxes(o):
        b["center"] = (np.array(b["center"], float) + d).tolist()
    if o.get("poly"):
        o["poly"] = (np.array(o["poly"], float) + d).tolist()


def rotate_z(o, ang, pivot):
    M = Rz(ang); p = np.asarray(pivot, float)
    for b in all_boxes(o):
        b["center"] = (M @ (np.array(b["center"], float) - p) + p).tolist()
        b["R"] = (M @ R_of(b)).tolist()


def scale_about(o, f, pivot):
    """per-axis scale in the envelope frame (f = 3-vector), parts follow."""
    e = env(o); Re = R_of(e); p = np.asarray(pivot, float); f = np.asarray(f, float)
    for b in all_boxes(o):
        loc = Re.T @ (np.array(b["center"], float) - p); b["center"] = (Re @ (loc * f) + p).tolist()
        Rb = R_of(b); M = np.abs(Rb.T @ Re)          # part-axis vs envelope-axis
        b["size"] = (np.array(b["size"], float) * (M @ f) / np.maximum(M.sum(1), 1e-9)).tolist()


def front_vec(o, front):
    e = env(o); R = R_of(e); s = np.array(e["size"], float)
    up = max(range(3), key=lambda i: abs(R[2, i])); hz = [i for i in range(3) if i != up]
    if front in (None, "long"):
        i = max(hz, key=lambda k: s[k]); v = R[:, i]
    else:
        sg = -1 if front[0] == "-" else 1; i = "xyz".index(front[-1]); v = sg * R[:, i]
    v = np.array([v[0], v[1], 0.0]); n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0, 0, 0])


def ang_wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def pip(x, y, poly):
    inside = False; n = len(poly)
    for i in range(n):
        x1, y1 = poly[i][:2]; x2, y2 = poly[(i + 1) % n][:2]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


class Scene:
    def __init__(self, s, points=None):
        self.s = s; self.ids = {o["id"]: o for o in s["objects"]}
        mpu = (s.get("scale_ref") or {}).get("metres_per_unit") or 1.0
        self.m = 1.0 / float(mpu)            # 1 metre in scene units
        self.P = points
        self.cams = []
        for f in s.get("frames", []):
            if "c2w" in f:
                self.cams.append(np.array(f["c2w"], float)[:3, 3])
        self.cams = np.array(self.cams) if self.cams else np.zeros((0, 3))

    def ground_z(self, x, y, below=None):
        best = None
        for o in self.s["objects"]:
            if o.get("kind") != "stuff" or o.get("category", "").lower() not in GROUND:
                continue
            if o.get("poly"):
                if pip(x, y, o["poly"]):
                    P = np.array(o["poly"], float); w = 1 / (np.hypot(P[:, 0] - x, P[:, 1] - y) + 1e-3)
                    z = float((P[:, 2] * w).sum() / w.sum())
                    if below is None or z <= below:
                        best = z if best is None else max(best, z)
            for b in o.get("parts", []) or o.get("boxes", [])[:1]:
                c = corners(b)
                if c[:, 0].min() <= x <= c[:, 0].max() and c[:, 1].min() <= y <= c[:, 1].max():
                    z = float(c[:, 2].max())
                    if below is None or z <= below:
                        best = z if best is None else max(best, z)
        if best is None and self.P is not None and len(self.P):
            r = 1.5 * self.m; d = np.hypot(self.P[:, 0] - x, self.P[:, 1] - y); sel = self.P[d < r]
            if len(sel) < 30:
                sel = self.P[np.argsort(d)[:200]]
            best = float(np.percentile(sel[:, 2], 5)); self.last_src = "points_p5"
        else:
            self.last_src = "ground_stuff"
        return best

    def top_surface(self, tgt, x, y, part=None, below=None):
        boxes = obj_boxes(tgt) if part is None else [obj_boxes(tgt)[part]]
        best = None
        for b in boxes:
            c = corners(b)
            if c[:, 0].min() <= x <= c[:, 0].max() and c[:, 1].min() <= y <= c[:, 1].max():
                z = float(c[:, 2].max())
                if below is None or z <= below:
                    best = z if best is None else max(best, z)
        if best is None and tgt.get("poly"):
            P = np.array(tgt["poly"], float); best = float(P[:, 2].max() + tgt.get("height", 0))
        if best is None:
            best = float(np.vstack([corners(b) for b in boxes])[:, 2].max())
        return best

    def npts(self, o, infl=1.1):
        if self.P is None or not o.get("boxes"):
            return None
        e = env(o); c = np.array(e["center"]); R = R_of(e); h = np.array(e["size"]) / 2 * infl
        rad = np.linalg.norm(h); sel = self.P[np.linalg.norm(self.P - c, axis=1) < rad]
        loc = (sel - c) @ R
        return int((np.abs(loc) <= h).all(1).sum())

    def cam_inside(self, o):
        if not len(self.cams) or not o.get("boxes"):
            return False
        for b in obj_boxes(o):
            c = np.array(b["center"]); R = R_of(b); h = np.array(b["size"]) / 2
            if ((np.abs((self.cams - c) @ R) <= h).all(1)).any():
                return True
        return False


def nearest_face(tgt, p):
    """vertical face of target nearest to xy point p -> (point on face, outward unit normal (xy), face direction)."""
    cands = []
    if tgt.get("poly"):
        P = np.array(tgt["poly"], float)[:, :2]
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]; d = b - a; L = np.linalg.norm(d)
            if L < 1e-9:
                continue
            t = np.clip(np.dot(p[:2] - a, d) / L ** 2, 0, 1); q = a + t * d; n = np.array([-d[1], d[0]]) / L
            if np.dot(p[:2] - q, n) < 0:
                n = -n
            cands.append((np.linalg.norm(p[:2] - q), q, n, d / L))
    for b in obj_boxes(tgt):
        c = np.array(b["center"]); R = R_of(b); h = np.array(b["size"]) / 2
        for i in range(3):
            ax = R[:, i]
            if abs(ax[2]) > 0.5:
                continue
            for sg in (-1, 1):
                n = sg * ax[:2] / (np.linalg.norm(ax[:2]) + 1e-12); q = c[:2] + n * h[i]
                j = [k for k in range(3) if k != i and abs(R[2, k]) <= 0.5][0]
                u = R[:2, j] / (np.linalg.norm(R[:2, j]) + 1e-12)
                t = np.clip(np.dot(p[:2] - q, u), -h[j], h[j]); qq = q + t * u
                cands.append((float(np.linalg.norm(p[:2] - qq)) + (0 if np.dot(p[:2] - q, n) >= 0 else 1e6), qq, n, u))
    cands.sort(key=lambda z: z[0])
    return cands[0][1:] if cands else None


def extent_along(o, n):
    pts = obj_pts(o)[:, :2]; c = np.array(env(o)["center"])[:2]
    return float(((pts - c) @ n).min()), float(((pts - c) @ n).max())


def anchors(sc, ids=None):
    out = []
    for o in sc.s["objects"]:
        if ids and o["id"] not in ids:
            continue
        if not ids and (o.get("kind") in SKIP_KIND or o.get("kind") == "stuff"):
            continue
        if not o.get("boxes"):
            continue
        e = env(o); c = np.array(e["center"]); pts = obj_pts(o); bz = float(pts[:, 2].min())
        gz = sc.ground_z(c[0], c[1], below=bz + 0.5 * sc.m)
        sup = []
        for k, b in enumerate(o.get("parts", [])):
            cc = corners(b); top = cc[:, 2].max(); area = (cc[:, 0].max() - cc[:, 0].min()) * (cc[:, 1].max() - cc[:, 1].min())
            if area > 0.04 * sc.m ** 2:
                sup.append(dict(part=k, top_z=round(float(top), 4), area=round(float(area), 4)))
        sup = sorted(sup, key=lambda z: -z["top_z"])[:4]
        fv = front_vec(o, "long")
        out.append(dict(id=o["id"], category=o["category"], kind=o["kind"], center=[round(float(v), 4) for v in c],
                        size=[round(float(v), 4) for v in e["size"]], bottom_z=round(bz, 4), top_z=round(float(pts[:, 2].max()), 4),
                        ground_z_under=None if gz is None else round(gz, 4), ground_src=getattr(sc, "last_src", None),
                        gap_to_ground=None if gz is None else round(bz - gz, 4), yaw_deg=round(math.degrees(yaw_of(R_of(e))), 1),
                        long_axis_dir=[round(float(fv[0]), 3), round(float(fv[1]), 3)], support_surfaces=sup, n_points=sc.npts(o)))
    return out


def solve(sc, rels, max_move_m=3.0):
    rep = []
    order = {"size": 0, "facing": 1, "align": 2, "distribute": 3, "against": 4, "support": 5}
    items = []
    for i, r in enumerate(rels):
        t = r.get("type")
        if t not in order:
            rep.append(dict(i=i, type=t, status="rejected", why="unknown type")); continue
        if not str(r.get("evidence", "")).strip():
            rep.append(dict(i=i, type=t, status="rejected", why="no evidence (relations must come from the photos / points)")); continue
        if t == "align" and r.get("size") == "shared":
            items.append((order["size"], i, dict(r, type="size")))
        if t == "align" and r.get("orient", "along") != "keep":
            items.append((order["facing"], i, dict(r, type="align_orient")))
        items.append((order[t], i, r))
    items.sort(key=lambda z: (z[0], z[1]))
    for _, i, r in items:
        t = r["type"]; ids = r.get("objs") or (r["obj"] if isinstance(r.get("obj"), list) else [r.get("obj")])
        miss = [x for x in ids if x not in sc.ids]
        if miss:
            rep.append(dict(i=i, type=t, status="rejected", why=f"unknown ids {miss}")); continue
        objs = [sc.ids[x] for x in ids]
        if any(not o.get("boxes") for o in objs):
            rep.append(dict(i=i, type=t, status="rejected", why="poly-only object (relations act on box objects)")); continue
        before = {o["id"]: copy.deepcopy(o) for o in objs}; n0 = {o["id"]: sc.npts(o) for o in objs}
        try:
            info = apply_one(sc, t, r, objs)
        except Exception as ex:
            rep.append(dict(i=i, type=t, status="error", why=repr(ex)[:300])); continue
        # checks
        bad = []
        for o in objs:
            c0 = np.array(env(before[o["id"]])["center"]); c1 = np.array(env(o)["center"])
            mv = float(np.linalg.norm(c1 - c0)); diag = float(np.linalg.norm(env(o)["size"]))
            lim = r.get("max_move", max(1.5 * diag, max_move_m * sc.m))
            if not r.get("force") and mv > lim:
                bad.append(f"{o['id']}: move {mv:.3g} > {lim:.3g}")
            n1 = sc.npts(o)
            if not r.get("force") and n0[o["id"]] is not None and n0[o["id"]] >= 30 and n1 < 0.5 * n0[o["id"]]:
                bad.append(f"{o['id']}: points in envelope {n0[o['id']]} -> {n1}")
            if sc.cam_inside(o) and not sc.cam_inside(before[o["id"]]):
                bad.append(f"{o['id']}: a camera centre is inside the moved object")
        if bad:
            for o in objs:
                oid = o["id"]; o.clear(); o.update(before[oid])
            rep.append(dict(i=i, type=t, objs=ids, status="reverted", why=bad)); continue
        moves = {o["id"]: dict(dxyz=[round(float(v), 4) for v in np.array(env(o)["center"]) - np.array(env(before[o["id"]])["center"])],
                               dyaw_deg=round(math.degrees(ang_wrap(yaw_of(R_of(env(o))) - yaw_of(R_of(env(before[o["id"]]))))), 1),
                               points=[n0[o["id"]], sc.npts(o)]) for o in objs}
        rep.append(dict(i=i, type=t, objs=ids, status="ok", moves=moves, **(info or {})))
    # overlap warnings (OBB as AABB of corners, cheap)
    warn = []
    moved = {x for e in rep if e.get("status") == "ok" for x in e.get("objs", [])}
    others = [o for o in sc.s["objects"] if o.get("boxes") and o.get("kind") not in ("stuff",) and o.get("kind") not in SKIP_KIND]
    for x in moved:
        a = obj_pts(sc.ids[x]); alo, ahi = a.min(0), a.max(0); va = np.prod(ahi - alo)
        for o in others:
            if o["id"] == x:
                continue
            b = obj_pts(o); blo, bhi = b.min(0), b.max(0); inter = np.clip(np.minimum(ahi, bhi) - np.maximum(alo, blo), 0, None).prod()
            if inter > 0.25 * min(va, np.prod(bhi - blo)) and inter > 0:
                warn.append(f"{x} overlaps {o['id']} ({inter / min(va, np.prod(bhi - blo)):.0%} of smaller AABB)")
    return rep, warn


def apply_one(sc, t, r, objs):
    if t == "size":
        S = np.median([env(o)["size"] for o in objs], axis=0)
        for o in objs:
            e = env(o); bz = obj_pts(o)[:, 2].min(); f = S / np.maximum(np.array(e["size"], float), 1e-9)
            scale_about(o, f, e["center"]); translate(o, [0, 0, bz - obj_pts(o)[:, 2].min()])
        return dict(shared_size=[round(float(v), 4) for v in S])
    if t in ("align_orient", "align", "distribute"):
        C = np.array([env(o)["center"][:2] for o in objs], float); mu = C.mean(0)
        if len(objs) >= 2:
            _, _, Vt = np.linalg.svd(C - mu); u = Vt[0]
        else:
            u = front_vec(objs[0], "long")[:2]
        u = u / np.linalg.norm(u); s_ = (C - mu) @ u
        if t == "align_orient":
            mode = r.get("orient", "along")
            if mode == "common":
                fv = np.array([front_vec(o, r.get("front", "long"))[:2] for o in objs])
                ref = fv[0]; fv = np.array([v if np.dot(v, ref) >= 0 else -v for v in fv]); d = fv.mean(0)
            else:
                d = u if mode == "along" else np.array([-u[1], u[0]])
            for o in objs:
                fv = front_vec(o, r.get("front", "long"))[:2]; tgt = d if np.dot(d, fv) >= 0 else -d
                rotate_z(o, ang_wrap(math.atan2(tgt[1], tgt[0]) - math.atan2(fv[1], fv[0])), env(o)["center"])
            return dict(line_dir=[round(float(u[0]), 3), round(float(u[1]), 3)])
        if t == "align":
            if r.get("offset", "line") == "line":
                for o, sv in zip(objs, s_):
                    c = np.array(env(o)["center"], float); q = mu + sv * u; translate(o, [q[0] - c[0], q[1] - c[1], 0])
            return dict(line_dir=[round(float(u[0]), 3), round(float(u[1]), 3)])
        order_ = np.argsort(s_); lo, hi = s_[order_[0]], s_[order_[-1]]; n = len(objs)
        for k, j in enumerate(order_):
            o = objs[j]; c = np.array(env(o)["center"], float); sv = lo + (hi - lo) * k / max(n - 1, 1)
            perp = (c[:2] - mu) - ((c[:2] - mu) @ u) * u; q = mu + sv * u + perp; translate(o, [q[0] - c[0], q[1] - c[1], 0])
        return dict(spacing=round(float((hi - lo) / max(n - 1, 1)), 4))
    if t == "facing":
        for o in objs:
            c = np.array(env(o)["center"], float); fv = front_vec(o, r.get("front", "long"))[:2]; sign_any = r.get("sign")
            if "dir" in r:
                d = np.array(r["dir"][:2], float); sign_any = sign_any or "fixed"
            elif "along" in r:
                tg = sc.ids[r["along"]]; nf = nearest_face(tg, c)
                d = nf[2] if nf is not None else front_vec(tg, "long")[:2]; sign_any = sign_any or "any"
            else:
                tw = r["toward"]; p = np.array(env(sc.ids[tw])["center"], float) if isinstance(tw, str) else np.array(tw, float)
                d = p[:2] - c[:2]; sign_any = sign_any or "fixed"
            d = d / (np.linalg.norm(d) + 1e-12)
            if sign_any == "any" and np.dot(d, fv) < 0:
                d = -d
            rotate_z(o, ang_wrap(math.atan2(d[1], d[0]) - math.atan2(fv[1], fv[0])), c)
        return None
    if t == "against":
        o = objs[0]; tg = sc.ids[r["target"]]; c = np.array(env(o)["center"], float); nf = nearest_face(tg, c)
        if nf is None:
            raise ValueError("target has no vertical face")
        q, n, u = nf
        if r.get("orient", "keep") == "parallel":
            R = R_of(env(o)); best = None
            for i in range(3):
                if abs(R[2, i]) > 0.5:
                    continue
                a = R[:2, i]; a = a / np.linalg.norm(a)
                for v in (n, -n, u, -u):
                    ang = ang_wrap(math.atan2(v[1], v[0]) - math.atan2(a[1], a[0]))
                    if best is None or abs(ang) < abs(best):
                        best = ang
            rotate_z(o, best, c)
        lo, hi = extent_along(o, n); gap = float(r.get("gap", 0)) * 1.0
        cur = float(np.dot(c[:2] - q, n)) + lo       # signed distance of the object's back side from the face
        translate(o, [*(n * (gap - cur)), 0])
        return dict(face_normal=[round(float(n[0]), 3), round(float(n[1]), 3)])
    if t == "support":
        res = {}
        for o in objs:
            pts = obj_pts(o); bz = float(pts[:, 2].min()); c = np.array(env(o)["center"], float)
            if r.get("on", "ground") == "ground":
                z = sc.ground_z(c[0], c[1], below=bz + 1.0 * sc.m); src = getattr(sc, "last_src", None)
            else:
                z = sc.top_surface(sc.ids[r["on"]], c[0], c[1], part=r.get("part"), below=None); src = r["on"]
            if z is None:
                raise ValueError("no support surface under the object")
            if src == "points_p5" and abs(z - bz) > 0.5 * sc.m and not r.get("force"):
                raise ValueError(f"ground under {o['id']} is not modelled (points-only estimate moves it {z - bz:.3g}); build the ground stuff there first")
            translate(o, [0, 0, z - bz]); res[o["id"]] = dict(surface_z=round(z, 4), src=src)
        return dict(support=res)
    raise ValueError(t)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["anchors", "solve"]); ap.add_argument("scene")
    ap.add_argument("rest", nargs="*"); ap.add_argument("--out"); ap.add_argument("--points"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); s = json.load(open(a.scene))
    pp = a.points or os.path.join(os.path.dirname(os.path.abspath(a.scene)), "points.npz")
    if not os.path.exists(pp):
        pp = os.path.join(os.path.dirname(os.path.abspath(a.scene)), "materials", "points.npz")
    P = np.load(pp)["P"].astype(np.float32) if os.path.exists(pp) else None
    sc = Scene(s, P)
    if a.cmd == "anchors":
        print(json.dumps(anchors(sc, a.rest or None), ensure_ascii=False)); return
    rels = json.load(open(a.rest[0])); rels = rels.get("relations", rels) if isinstance(rels, dict) else rels
    rep, warn = solve(sc, rels)
    out = a.out or a.scene
    if not a.dry:
        json.dump(s, open(out, "w"))
    rp = os.path.join(os.path.dirname(os.path.abspath(out)), "rel_report.json")
    json.dump(dict(n=len(rels), ok=sum(e["status"] == "ok" for e in rep), report=rep, overlap_warnings=warn, dry=a.dry), open(rp, "w"), indent=1)
    st = {}
    for e in rep:
        st[e["status"]] = st.get(e["status"], 0) + 1
    print(json.dumps(dict(status=st, overlap_warnings=warn[:20], report=rp, written=None if a.dry else out), ensure_ascii=False))
    for e in rep:
        if e["status"] != "ok":
            print("  ", e["i"], e["type"], e["status"], e.get("why"))


if __name__ == "__main__":
    main()

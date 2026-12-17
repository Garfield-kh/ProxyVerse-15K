

import json, math, os, sys, time, argparse
import numpy as np
MOD = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, MOD)
import w2lib as W
import w7lib as L7
from w2lib import G
from shapely.geometry import Polygon, LineString, Point, MultiPoint
from shapely.ops import unary_union

FAR_KEEP = 50.0
CAM_CLEAR = L7.CAM_BUF
ROAD_BUF = L7.ROAD_BUF
NPTS_MIN = 30
TILT_DEG, TILT_EXT = 5.0, 2.0
LIFT = 0.5
WALL_MASS_H = 6.0
BLD = ("building", "house", "facade", "wall", "fence")

def cat(o):
    return str(o.get("category", "")).lower()

def is_bldlike(o):
    c = cat(o)
    return any(t in c for t in BLD) and "poly" not in o and (o.get("parts") or o.get("boxes"))

def rz(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]

class Ground:

    def __init__(self, S, Ld):
        self.items = []
        for o in S["objects"]:
            if G.is_flat_poly(o) and "poly" in o:
                P = np.asarray(o["poly"], float)
                if P.ndim == 2 and len(P) >= 3 and P.shape[1] >= 3:
                    g = Polygon(P[:, :2]).buffer(0)
                    if not g.is_empty:
                        self.items.append((g, float(P[:, 2].mean()) + float(o.get("height") or 0.0)))
        from shapely.strtree import STRtree
        self.tree = STRtree([g for g, _ in self.items]) if self.items else None
        self.Ld = Ld

    def z_under(self, F):
        zs = []
        if self.tree is not None:
            for j in self.tree.query(F):
                g, z = self.items[int(j)]
                if g.intersects(F):
                    zs.append(z)
        if zs:
            return min(zs), "scene_ground"
        z = self.Ld.ground_z(np.asarray(F.centroid.coords[0]))
        return (z, "lidar_ground") if z is not None else (None, None)

def targets(S, SC, Gr):

    out = {}
    for i, o in enumerate(S["objects"]):
        if not is_bldlike(o):
            continue
        body = L7.body_prims(o)
        if not body:
            continue
        zr = [G.prim_zrange(p) for p in body]; zb = min(z[0] for z in zr); zt = max(z[1] for z in zr)
        wall = not any(t in cat(o) for t in ("building", "house", "facade"))
        why = set()
        if not wall or zt - zb > WALL_MASS_H:
            cs, _ = L7.components(o)
            if any(L7.gate_kind(c) for c in cs):
                why.add("thin")
        for p in body:
            if p.get("shape", "box") == "box" and max(p["s"]) >= TILT_EXT:
                vz = int(np.argmax(np.abs(p["R"][2, :])))
                t = math.degrees(math.acos(min(1.0, abs(p["R"][2, vz]) / max(np.linalg.norm(p["R"][:, vz]), 1e-9))))
                if t > TILT_DEG:
                    why.add("tilted"); break
        fps = [G.footprint(p).buffer(0) for p in body]
        F = unary_union(fps).buffer(0)
        if F.is_empty:
            continue

        for p, fp in zip(body, fps):
            if fp.is_empty:
                continue
            z0 = G.prim_zrange(p)[0]; g, _ = Gr.z_under(fp)
            if g is None or z0 - g <= LIFT:
                continue
            if not any(q is not p and G.prim_zrange(q)[1] < z0 - 0.02 and G.prim_zrange(q)[1] > z0 - 0.5 and f2.intersection(fp).area > 0.3 * max(fp.area, 1e-6)
                       for q, f2 in zip(body, fps)):
                why.add("float"); break
        if why:
            out[i] = dict(why=sorted(why), F=F, zb=zb, zt=zt, wall=wall, body=body)
    return out

def detect(S, key):
    Ld = W.Lidar(key); SC = None; Gr = Ground(S, Ld)
    T = targets(S, SC, Gr)
    return [dict(id=str(S["objects"][i].get("id")), why=t["why"]) for i, t in T.items()]

def _vertical_R(R):

    R = np.asarray(R, float); j = int(np.argmax(np.abs(R[2]))); i = (j + 1) % 3; k = (j + 2) % 3
    R2 = np.zeros((3, 3)); R2[:, j] = [0.0, 0.0, 1.0 if R[2, j] >= 0 else -1.0]
    a = R[:, i].copy(); a[2] = 0.0
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(R2[:, j], R[:, k]); a[2] = 0.0
    a /= max(np.linalg.norm(a), 1e-9); R2[:, i] = a; R2[:, k] = np.cross(R2[:, j], R2[:, i]) if (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else np.cross(R2[:, i], R2[:, j])
    if np.linalg.det(R2) < 0:
        R2[:, k] *= -1
    return R2

def _zr(p):
    return G.prim_zrange(dict(shape="box", c=np.asarray(p["center"], float), s=np.abs(np.asarray(p["size"], float)), R=np.asarray(p.get("R", np.eye(3)), float)))

def _fp(p):
    return G.footprint(dict(shape="box", c=np.asarray(p["center"], float), s=np.abs(np.asarray(p["size"], float)), R=np.asarray(p.get("R", np.eye(3)), float))).buffer(0)

def _land_parts(o, Gr, hard, log_rec):

    parts = [p for p in (o.get("parts") or []) if "center" in p and "size" in p]
    info = []
    for p in parts:
        R = np.asarray(p.get("R", np.eye(3)), float); j = int(np.argmax(np.abs(R[2])))
        info.append(dict(p=p, j=j, az=abs(R[2, j]), fp=_fp(p), z=_zr(p)))
    n = 0; blocked = 0
    for q in sorted(info, key=lambda q: q["z"][0]):
        if q["az"] < 0.98 or q["fp"].is_empty:
            continue
        if q["fp"].intersection(hard).area > 0.01:
            blocked += 1; continue
        A = q["fp"].area
        sup = [r["z"][1] for r in info if r is not q and r["z"][1] < q["z"][0] - 0.02 and A > 0 and r["fp"].intersection(q["fp"]).area > 0.3 * A]
        g, _ = Gr.z_under(q["fp"].buffer(0.05))
        tgt = max(sup) if sup else g
        if sup and g is not None and max(sup) < g:
            tgt = g
        if tgt is None:
            continue
        drop = q["z"][0] - tgt
        if drop <= 0.05:
            continue
        p = q["p"]; s = list(map(float, p["size"])); c = list(map(float, p["center"]))
        s[q["j"]] = abs(s[q["j"]]) + drop / q["az"]; c[2] -= drop / 2.0
        p["size"] = s; p["center"] = c; q["z"] = (tgt, q["z"][1]); n += 1
    log_rec.update(landed_parts=n, land_blocked_parts=blocked)
    return n

def fix(S, key):
    S = json.loads(json.dumps(S)); t0 = time.time()
    Ld = W.Lidar(key); Gr = Ground(S, Ld); SC = L7.Scene(S, key)
    cams = W.cams_xy(S); path = LineString(cams[:, :2]) if len(cams) >= 2 else Point(cams[0, :2])
    hard = unary_union([SC.road, path.buffer(CAM_CLEAR)])
    T = targets(S, SC, Gr)
    import m_slab_thin as _MS
    log = dict(lidar_ok=Ld.ok, n_struct=int(len(Ld.Xs)) if Ld.ok else 0, n_targets=len(T), solid=0, vertical_land=0, skip={}, items=[])
    tgt = set(T)
    placed = []
    def forbidden(C, own):
        env = C.buffer(80.0)
        ps = [SC.road.intersection(env), SC.camz.intersection(env), SC.dyn.intersection(env), SC.zone.intersection(env)]
        if SC._tree is not None:
            for j in SC._tree.query(env):
                k, g = SC._items[int(j)]
                if k != own and k not in tgt:
                    ps.append(g)
        ps += [g for g in placed if g.intersects(env)]
        return unary_union([p for p in ps if not p.is_empty])
    order = sorted(T, key=lambda i: float(T[i]["F"].distance(path)))
    measured = []
    for i in order:
        t = T[i]
        o = S["objects"][i]; oid = str(o.get("id")); rec = dict(id=oid, cat=cat(o), why=t["why"])
        def skip(r, **kw):
            rec.update(action="skip", reason=r, **kw); log["skip"][r] = log["skip"].get(r, 0) + 1; log["items"].append(rec)
        F = t["F"]; dpath = float(F.distance(path)); rec["d_path"] = round(dpath, 1)
        if dpath > FAR_KEEP:
            skip("far_keep"); continue
        parts = [p for p in (o.get("parts") or []) if "center" in p and "size" in p]
        if not parts:
            skip("no_box_parts"); continue
        bak = json.dumps(o)

        nv = 0
        for p in parts:
            R = np.asarray(p.get("R", np.eye(3)), float)
            vz = int(np.argmax(np.abs(R[2]))); tl = math.degrees(math.acos(min(1.0, abs(R[2, vz]))))
            if tl > 0.5:
                p["R"] = _vertical_R(R).tolist(); nv += 1
        rec["verticalised"] = nv
        Fv = unary_union([_fp(p) for p in parts]).buffer(0)
        zt = max(_zr(p)[1] for p in parts); zb = min(_zr(p)[0] for p in parts)
        u, n_, ur, nr = L7.axes(Fv)
        d_obs = nr[1] - nr[0]; C = L7.rect(u, n_, ur, nr)
        is_mass = not t["wall"] or (zt - zb) > WALL_MASS_H

        src, d_new, side = None, d_obs, None
        if is_mass and "thin" in t["why"] and Ld.ok and Ld.ks is not None:
            away = L7.away_side(SC, C, n_)
            others = unary_union([g for j, g in SC.ent_fp.items() if j != i and g.distance(C) < 62]) if SC.ent_fp else None
            cands = [c for c in L7.ev_lidar(Ld, C, u, n_, ur, nr, zb, zt, d_obs, others) if c["side"] == away]
            forb = forbidden(C, i)
            gd = _MS._ground_density(Ld, C); tried = []
            for cd in sorted(cands, key=lambda x: -x["d"]):
                dc, why = L7.free_space_depth(Ld, C, u, n_, ur, nr, cd["side"], cd["d"], d_obs, gd)
                dfit, _ = L7.fit_depth(C, u, n_, ur, nr, cd["side"], min(dc, cd["d"]), forb, d_obs)
                tried.append(dict(d_ev=round(cd["d"], 2), pts=cd["detail"]["pts"], d_free=round(dc, 2), free=why, d_fit=None if dfit is None else round(dfit, 2)))
                if dfit is not None and dfit >= max(L7.THIN_W, d_obs + 0.5):
                    src, d_new, side = "lidar_behind", dfit, cd["side"]; break
            rec["tried"] = tried; rec["away"] = away
        if src is None and GOLDD and "thin" in t["why"] and (zt - zb) > GOLDD["wall_h_p90"]:

            away = L7.away_side(SC, C, n_); forb = forbidden(C, i); dg = GOLDD["bld_depth_p50"]
            if Ld.ok and Ld.ks is not None:
                gd = _MS._ground_density(Ld, C)
                dc, why = L7.free_space_depth(Ld, C, u, n_, ur, nr, away, dg, d_obs, gd); dg = min(dg, dc)
            dfit, _ = L7.fit_depth(C, u, n_, ur, nr, away, dg, forb, d_obs)
            rec["gold_depth"] = dict(d_gold=GOLDD["bld_depth_p50"], d_try=round(dg, 2), d_fit=None if dfit is None else round(dfit, 2))
            if dfit is not None and dfit >= max(L7.THIN_W, d_obs + 0.5):
                src, d_new, side = "gold_depth", dfit, away
        if src is not None:

            nr2 = (nr[0], nr[0] + d_new) if side > 0 else (nr[1] - d_new, nr[1])
            Fn = L7.rect(u, n_, ur, nr2)
            if Fn.intersection(hard).area > 0.01:
                o.clear(); o.update(json.loads(bak)); skip("in_forbidden"); continue
            g, gsrc = Gr.z_under(Fn)
            if g is None:
                o.clear(); o.update(json.loads(bak)); skip("no_ground"); continue
            c2 = u * (0.5 * (ur[0] + ur[1])) + n_ * (0.5 * (nr2[0] + nr2[1]))
            part = dict(shape="box", center=[float(c2[0]), float(c2[1]), 0.5 * (g + zt)], size=[float(ur[1] - ur[0]), float(d_new), float(zt - g)],
                        R=rz(math.atan2(u[1], u[0])), role="body")
            o["parts"] = [part]; o["boxes"] = [dict(frame=-1, center=list(part["center"]), size=list(part["size"]), R=part["R"])]
            placed.append(Fn); mode = "solid"
            if GOLDD and cat(o) == "wall" and (zt - g) > GOLDD["wall_h_p90"]:
                o["category"] = "building"; rec["recat"] = "wall->building (gold has no wall taller than wall_h_p90)"
            measured.append(dict(id=oid, u=u.copy(), d=float(d_new), C=Fn))
            rec.update(L=round(part["size"][0], 2), d_obs=round(d_obs, 2), d=round(d_new, 2), top=round(zt, 2), base=round(g, 2), base_src=gsrc, old_parts=len(parts))
            msg = f"solid({src}): one closed block, depth {d_new:.1f} m (obs {d_obs:.2f}), top = own wall top {zt:.1f}, base {gsrc} {g:.2f}"
        else:
            if not ({"tilted", "float"} & set(t["why"])):
                o.clear(); o.update(json.loads(bak)); skip("no_depth_evidence", d_obs=round(d_obs, 2)); continue
            nl = _land_parts(o, Gr, hard, rec)
            if nl == 0 and nv == 0:
                o.clear(); o.update(json.loads(bak)); skip("nothing_to_do" if not rec.get("land_blocked_parts") else "in_forbidden"); continue
            if len(o.get("parts") or []) == 1 and o.get("boxes"):
                p0 = o["parts"][0]; o["boxes"] = [dict(frame=-1, center=list(p0["center"]), size=list(p0["size"]), R=p0.get("R"))]
            mode = "vertical_land"
            msg = f"vertical_land: {nv} tilted parts set vertical, {nl} parts landed on support / ground (no depth evidence: observed depth {d_obs:.2f} kept)"
        prov = o.get("provenance") if isinstance(o.get("provenance"), dict) else ({"src": o["provenance"]} if o.get("provenance") else {})
        prov["m_facade_solid_v1"] = msg; o["provenance"] = prov
        rec["action"] = mode; log[mode] += 1; log["items"].append(rec)
    if NEIGHBOUR:
        _neighbour_pass(S, T, log, measured, Ld, Gr, SC, forbidden, placed, hard)
    log["secs"] = round(time.time() - t0, 1)
    return S, log

NEIGHBOUR = os.environ.get("FACADE_NEIGHBOUR", "0") == "1"
GOLDD = json.load(open(os.environ["FACADE_GOLDD"])) if os.environ.get("FACADE_GOLDD") else None
NB_R, NB_ANG, NB_MIN = 80.0, 15.0, 3

def _neighbour_pass(S, T, log, measured, Ld, Gr, SC, forbidden, placed, hard):

    import m_slab_thin as _MS
    log["neighbour"] = 0
    for rec in log["items"]:
        if "thin" not in rec["why"] or rec.get("action") == "solid" or rec.get("reason") in ("far_keep", "in_forbidden", "no_box_parts"):
            continue
        i = next((j for j, o in enumerate(S["objects"]) if str(o.get("id")) == rec["id"]), None)
        if i is None:
            continue
        o = S["objects"][i]; t = T[i]
        parts = [p for p in (o.get("parts") or []) if "center" in p and "size" in p]
        if not parts:
            continue
        Fv = unary_union([_fp(p) for p in parts]).buffer(0)
        zt = max(_zr(p)[1] for p in parts); zb = min(_zr(p)[0] for p in parts)
        if t["wall"] and zt - zb <= WALL_MASS_H:
            continue
        u, n_, ur, nr = L7.axes(Fv); d_obs = nr[1] - nr[0]; C = L7.rect(u, n_, ur, nr)
        ds = []
        for m in measured:
            if m["id"] == rec["id"] or m["C"].distance(C) > NB_R:
                continue
            a = abs(math.degrees(math.atan2(m["u"][0] * u[1] - m["u"][1] * u[0], float(m["u"] @ u)))); a = min(a, 180 - a)
            if a <= NB_ANG:
                ds.append(m["d"])
        if len(ds) < NB_MIN:
            rec["nb"] = f"measured neighbours {len(ds)} < {NB_MIN}"; continue
        d_ev = float(np.median(ds)); side = L7.away_side(SC, C, n_)
        gd = _MS._ground_density(Ld, C)
        dc, why = L7.free_space_depth(Ld, C, u, n_, ur, nr, side, d_ev, d_obs, gd)
        dfit, _ = L7.fit_depth(C, u, n_, ur, nr, side, min(dc, d_ev), forbidden(C, i), d_obs)
        rec["nb"] = dict(n=len(ds), d_ev=round(d_ev, 2), d_free=round(dc, 2), free=why, d_fit=None if dfit is None else round(dfit, 2))
        if dfit is None or dfit < max(L7.THIN_W, d_obs + 0.5):
            continue
        nr2 = (nr[0], nr[0] + dfit) if side > 0 else (nr[1] - dfit, nr[1]); Fn = L7.rect(u, n_, ur, nr2)
        if Fn.intersection(hard).area > 0.01:
            continue
        g, gsrc = Gr.z_under(Fn)
        if g is None:
            continue
        c2 = u * (0.5 * (ur[0] + ur[1])) + n_ * (0.5 * (nr2[0] + nr2[1]))
        part = dict(shape="box", center=[float(c2[0]), float(c2[1]), 0.5 * (g + zt)], size=[float(ur[1] - ur[0]), float(dfit), float(zt - g)],
                    R=rz(math.atan2(u[1], u[0])), role="body")
        o["parts"] = [part]; o["boxes"] = [dict(frame=-1, center=list(part["center"]), size=list(part["size"]), R=part["R"])]
        placed.append(Fn)
        prov = o.get("provenance") if isinstance(o.get("provenance"), dict) else {}
        prov["m_facade_solid_v1"] = (f"solid(neighbour_measured): depth {dfit:.1f} m = median of {len(ds)} LiDAR-measured blocks within 80 m (gold W7 tier 3), "
                                     f"free-space {why}, top = own wall top {zt:.1f}, base {gsrc} {g:.2f}")
        o["provenance"] = prov
        if rec.get("action") == "skip":
            log["skip"][rec["reason"]] -= 1
        elif rec.get("action") == "vertical_land":
            log["vertical_land"] -= 1
        rec.update(action="solid", depth_src="neighbour_measured", d=round(dfit, 2), top=round(zt, 2), base=round(g, 2)); log["solid"] += 1; log["neighbour"] += 1

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--detect-only", action="store_true")
    a = ap.parse_args(); S = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True)
    out_scene = os.path.join(a.out, "scene.json")
    h0 = detect(S, a.key); L = dict(module="m_facade_solid_v1", key=a.key, inp=a.inp, targets_before=len(h0), hits_before=h0)
    if not a.detect_only:
        if os.path.exists(out_scene):
            sys.exit(f"refuse: {out_scene} exists")
        S2, fl = fix(S, a.key); h1 = detect(S2, a.key)
        L.update(fix=fl, targets_after=len(h1), hits_after=h1)
        json.dump(S2, open(out_scene + ".tmp", "w")); os.replace(out_scene + ".tmp", out_scene)
    json.dump(L, open(os.path.join(a.out, "m_facade_solid_v1_log.json"), "w"), indent=1, default=float)
    f = L.get("fix", {})
    print(json.dumps(dict(key=a.key, targets_before=L["targets_before"], targets_after=L.get("targets_after"), solid=f.get("solid"),
                          vertical_land=f.get("vertical_land"), skip=f.get("skip"), secs=f.get("secs"))))

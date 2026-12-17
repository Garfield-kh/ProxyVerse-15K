#!/usr/bin/env python
"""m_lamp_attach (W3, FINAL121_v2): floating mounted objects -> attach to the nearest physical support or land.
Gap closed vs lightfix scan (lightfix_v24/scan.py): its target set is only traffic lights / lamps, so floating SIGNS, sign boards,
barriers, cones, bollards were never checked (5614 horizontal sign + barrier).  This module re-uses the lightfix analysis (same
connectivity / ground / structure-supported rules) with the target set widened to every mounted static object.
detect: entity whose drawn geometry is in a component with no grounded member and not resting on a structure.
fix (per entity, whole-entity rigid moves, template kept):
  A  SupportedBy: a grounded pole / support or a structure lies within SNAP m horizontally of the entity (z overlapping)
     -> translate the entity until it touches (solve_layout B rule: <=1 m translation); rejected when it moves the entity further
     over road / crosswalk / marking (then B / C apply).
  B  standing object (barrier/cone/bollard) or any entity whose gap <= LAND_MAX (0.35 m, contact error) -> drop by its gap (lands on ground).
  C  elevated sign/board, no support within SNAP, gap > LAND_MAX -> post(s) (lightfix pole style) at the nearest foot OFF the
     carriageway (not road/crosswalk/marking) searched outward along the board's long axis (<= POST_REACH m), free of solids;
     a horizontal arm joins post and board when the foot is beyond the board end; boards > 3 m get a post at each end (gantry).
     No foot found -> unresolved (logged).
  D  a grounded solid directly below (same column <= 0.6 m, e.g. rail-signal cabinet) -> one mast per column from the ground to the
     highest floating member (6324 rail_signal_1: crossbuck / heads / crossarm hung over the cabinet with no mast).
  E  part of an entity hangs detached from the entity's own grounded member (sign face off its own pole, gap > TOL) -> one bracket
     (thin box, lightfix pole colour) between the closest points, if <= SNAP.
  F  (first, whole scene) box-only support entity lying horizontal (horizontal extent >= 3x height) that its category template draws
     standing (> 1 m taller than its box), or draws < half of a >= 1 m box (5614: 14 m signal arm drawn as a 0.2 m stub) -> explicit own-box part, so the analysis and the render use the measured box.
  Order per entity: E, D, A, B, C; up to 3 passes (re-analysed after each).
  python m_lamp_attach.py --in IN/scene.json --out OUTDIR --key K [--detect-only] [--frozen]"""
import argparse, copy, json, math, os, sys, collections
import numpy as np
LF = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/object_tmpl/lightfix_v24')
sys.path.insert(0, LF)
import lightlib as L
import fix_lights as FL
NAME = "m_lamp_attach"; SNAP = 1.0; LAND_MAX = 0.35; POST_R = 0.05; POST_REACH = 6.0; COL = 0.6; COL_GAP = 4.0; RMIS = 1.0
MOUNT = ("sign", "board", "barrier", "cone", "bollard", "trafficlight", "signal", "lamp", "streetlight", "light", "pole", "gantry", "housing", "beam", "gate", "crossarm")
STAND = ("barrier", "cone", "bollard", "barrel", "pylon")
CARRIER = ("column", "pillar", "post", "mast", "frame", "cabinet", "pylon")   # grounded members that can carry a mounted object
_orig_target = L.is_target


def wide_target(o):
    if _orig_target(o):
        return True
    if not L.is_static(o) or o.get("kind") == "stuff":
        return False
    c = L.cnorm(o)
    return any(k in c for k in MOUNT) and "pole" not in c


_orig_support = L.is_support


def install():
    L.is_target = wide_target
    L.is_support = lambda o: _orig_support(o) or wide_target(o) or (L.is_static(o) and o.get("kind") != "stuff" and any(k in L.cnorm(o) for k in CARRIER))


def analyze(scene):
    install()
    try:
        return FL.analyze_s(scene)
    finally:
        L.is_target = _orig_target; L.is_support = _orig_support


def detect(scene, ctx=None):
    a = analyze(scene)
    out = []
    for v in a["viol"]:
        if v["kind"].startswith("floating"):
            out.append(dict(id=v["id"], cat=v["cat"], kind=v["kind"], at=v["at"], gap=v.get("gap"), new_target=not _orig_target(next(o for o in scene["objects"] if o["id"] == v["id"]))))
    return out, a


def ent_pts(a, oid):
    P = [p["pts"] for p in a["prims"] if p["oid"] == oid]
    return np.concatenate(P) if P else None


def shift(o, d):
    d = np.asarray(d, float)
    for b in o.get("boxes") or []:
        b["center"] = [float(x) for x in np.asarray(b["center"], float) + d]
    for p in o.get("parts") or []:
        p["center"] = [float(x) for x in np.asarray(p["center"], float) + d]


def seg_box(p0, p1, w, role):
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); v = p1 - p0; L_ = float(np.linalg.norm(v))
    x = v / max(L_, 1e-9); t = np.array([0, 0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0, 0])
    y = np.cross(t, x); y /= np.linalg.norm(y); z = np.cross(x, y)
    return dict(shape="box", center=[float(c) for c in (p0 + p1) / 2], size=[max(L_, 0.05), w, w], R=[[float(x[i]), float(y[i]), float(z[i])] for i in range(3)],
                rgb=FL.POLE_RGB, role=role)


def render_mismatch(sc):
    """F: box-only support entity (pole / arm / sign ...) whose category template draws something else than its own box (a horizontal
    14 m arm box drawn as a 14 m vertical pole, 5614).  Returns ids; fix = explicit own-box part (lightfix fix_render, generalised)."""
    install()
    try:
        out = []; cache = {}
        for o in sc["objects"]:
            if not L.is_support(o) or o.get("parts") or o.get("lparts"):
                continue
            try:
                dr = L.drawn(o, cache)
            except Exception:
                continue
            if not dr:
                continue
            P = np.concatenate([L.prim_points(m, np.asarray(M, float)) for m, M in dr])
            b = o["boxes"][0]; C = np.asarray(b["center"], float) + (np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)]) * np.asarray(b["size"], float)) @ np.asarray(b["R"], float).T
            bz = np.ptp(C[:, 2]); bh = max(np.ptp(C[:, 0]), np.ptp(C[:, 1])); dz = np.ptp(P[:, 2])
            # only the orientation bug: a lying member (horizontal extent >= 3x its height) drawn standing (> 1 m taller than the box)
            ext_b = np.ptp(C, 0).max(); ext_d = np.ptp(P, 0).max()
            # or the member all but vanishes (14 m arm drawn as a 0.2 m stub): drawn extent < half of a >= 1 m box
            if (bh >= 3 * bz and dz > bz + RMIS) or (ext_b >= 1.0 and ext_d < 0.5 * ext_b):
                out.append(o["id"])
        return out
    finally:
        L.is_target = _orig_target; L.is_support = _orig_support


def fix(scene, ctx=None, passes=3):
    sc = copy.deepcopy(scene); logs = []
    rm = render_mismatch(sc); om = {o["id"]: o for o in sc["objects"]}
    for i in rm:
        FL.to_parts(om[i]); om[i]["parts"] = [dict(p, role="own_box (m_lamp_attach F)") for p in om[i]["parts"]]; om[i].setdefault(NAME, []).append("F_own_box")
    for it in range(passes):
        sc, lg = fix_pass(sc, ctx)
        logs.append(lg)
        if not lg["actions"] or lg["after"] == 0:
            break
    log = dict(module=NAME, before=logs[0]["before"], after=logs[-1]["after"], after_ids=logs[-1].get("after_ids", []), render_fixed=rm,
               actions=[dict(id=i, how="F_own_box") for i in rm] + [x for lg in logs for x in lg["actions"]], unresolved=logs[-1]["unresolved"], passes=len(logs))
    return sc, log


def fix_pass(scene, ctx=None):
    ctx = ctx or {}
    sc = scene; om = {o["id"]: o for o in sc["objects"]}
    hits, a = detect(sc)
    log = dict(module=NAME, before=len(hits), actions=[], unresolved=[])
    if not hits:
        log["after"] = 0; log["after_ids"] = []; return sc, log
    G = a["ground"]
    flo_roots = {p["root"] for p in a["prims"] if not a["comp_g"][p["root"]]}
    sup = [p for p in a["prims"] if a["comp_g"][p["root"]]]
    # structure points (buildings / walls) for SupportedBy
    st = []
    for o in sc["objects"]:
        c = L.cnorm(o)
        if any(s in c for s in ("building", "wall", "gantry", "bridge", "shelter")) and L.is_static(o) and not L.is_support(o):
            for p in L.box_members(o):
                st.append((np.asarray(p["center"], float), np.asarray(p["R"], float), np.asarray(p["size"], float)))
    F = FL.Fixer(sc, dict(objects=[]), set(), ctx.get("key", ""))
    from scipy.spatial import cKDTree
    if sup:
        SUPP = np.concatenate([p["pts"] for p in sup]); SUPO = np.concatenate([np.array([p["oid"]] * len(p["pts"]), dtype=object) for p in sup])
        SUPK = cKDTree(SUPP)
    else:
        SUPP = SUPO = SUPK = None
    colsup = [(p["pts"][:, :2].mean(0), float(p["pts"][:, 2].max()), p["oid"]) for p in sup]
    for o in sc["objects"]:                      # any grounded static solid (cabinet, housing box ...) can carry a mast
        c = L.cnorm(o)
        if not L.is_static(o) or o.get("kind") == "stuff" or L.is_support(o) or any(v in c for v in ("tree", "vegetation", "shrub", "bush", "palm", "hedge", "grass", "building", "wall")):
            continue
        for mp in L.box_members(o):
            mg = L.member_geom(mp); g0, _ = G.z(float(mg["C"][0]), float(mg["C"][1]))
            if g0 is not None and mg["zl"] - g0 <= LAND_MAX and max(mg["L"], mg["W"]) <= 2.0:
                colsup.append((mg["C"][:2], mg["zh"], o["id"]))
    ROADS = [np.asarray(o["poly"], float)[:, :2] for o in sc["objects"] if "poly" in o and L.cnorm(o) in ("road", "crosswalk", "marking", "roadmarking", "parking")]
    RB = [(V[:, :2].min(0), V[:, :2].max(0)) for V in ROADS]

    def on_road(x, y):
        for V, (lo, hi) in zip(ROADS, RB):
            if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and L._pip(V, x, y):
                return True
        return False
    done = set(); masts = set()
    for h in sorted(hits, key=lambda h: -h["at"][2]):
        oid = h["id"]
        if oid in done:
            continue
        done.add(oid); o = om[oid]; pts = ent_pts(a, oid)
        if pts is None:
            continue
        fpr = [p for p in a["prims"] if p["oid"] == oid and not a["comp_g"][p["root"]]]
        gpr = [p for p in a["prims"] if p["oid"] == oid and a["comp_g"][p["root"]]]
        if fpr and gpr:
            # E: part of the entity hangs detached from its own grounded member (sign face off its pole) -> bracket, <= SNAP
            F_ = np.concatenate([p["pts"] for p in fpr]); Gp = np.concatenate([p["pts"] for p in gpr] + ([SUPP] if SUPP is not None else []))
            d, j = cKDTree(Gp).query(F_, k=1, distance_upper_bound=SNAP)
            if np.isfinite(d).any():
                i = int(np.argmin(d)); FL.to_parts(o)
                o["parts"].append(seg_box(F_[i], Gp[j[i]], 0.06, "bracket (m_lamp_attach)")); o["boxes"] = [FL.envelope(o["parts"])]
                log["actions"].append(dict(id=oid, cat=o["category"], how="E_bracket", len_m=round(float(d[i]), 3))); continue
            log["unresolved"].append(dict(id=oid, cat=o["category"], why="detached part > SNAP from own member")); continue
        zl, zh = pts[:, 2].min(), pts[:, 2].max(); xy = pts[:, :2]; c0 = xy.mean(0)
        # A: nearest grounded support (pole / lamp / sign component that reaches the ground) or structure within SNAP in 3D
        best = None
        if len(pts) > 4000:
            pts_q = pts[np.random.default_rng(0).choice(len(pts), 4000, replace=False)]
        else:
            pts_q = pts
        if SUPK is not None:
            d, j = SUPK.query(pts_q, k=1, distance_upper_bound=SNAP)
            ok = np.isfinite(d) & (SUPO[np.minimum(j, len(SUPO) - 1)] != oid)
            if ok.any():
                i = int(np.argmin(np.where(ok, d, np.inf))); best = (float(d[i]), SUPP[j[i]] - pts_q[i], str(SUPO[j[i]]))
        for C, R, S in st:
            qq = (pts_q - C) @ R; ex = np.maximum(np.abs(qq) - S / 2, 0); dd = np.linalg.norm(ex, axis=1); i = int(np.argmin(dd))
            if dd[i] <= SNAP and (best is None or dd[i] < best[0]):
                w = R @ (-np.sign(qq[i]) * ex[i]); best = (float(dd[i]), w, "structure")
        cat = L.cnorm(o)
        # D: grounded member directly below (same column, xy <= COL m, e.g. a signal cabinet) -> one mast per column from the
        #    ground through it up to the highest floating member's top
        col = None
        for (cxy, top, sid) in colsup:
            if sid == oid:
                continue
            if top < zl - 0.05 and zl - top <= COL_GAP and np.linalg.norm(cxy - c0) <= COL and (col is None or top > col[0]):
                col = (float(top), sid)
        if col is not None:
            if col[1] in masts:                       # one mast per carrier column (put on the highest member)
                continue
            gzc, _ = G.z(float(c0[0]), float(c0[1]))
            if gzc is None:
                gzc = col[0]
            masts.add(col[1]); FL.to_parts(o)
            o["parts"].append(FL.cyl(c0[0], c0[1], gzc - 0.05, zh, POST_R + 0.02, "mast (m_lamp_attach)")); o["boxes"] = [FL.envelope(o["parts"])]
            log["actions"].append(dict(id=oid, cat=o["category"], how="D_mast_on", to=col[1], gap=round(zl - col[0], 2))); continue
        gz, _ = G.z(float(c0[0]), float(c0[1])); gap = None if gz is None else float(zl - gz)
        if best is not None and best[0] > 0.0:
            v = np.asarray(best[1], float); n = np.linalg.norm(v)
            mv = v / max(n, 1e-9) * max(n - 0.02, 0.0)
            sm = xy[:: max(1, len(xy) // 200)]
            r0 = np.mean([on_road(float(x), float(y)) for x, y in sm]); r1 = np.mean([on_road(float(x + mv[0]), float(y + mv[1])) for x, y in sm])
            if r1 > r0 + 0.02:                       # never push a mounted object further over the carriageway (13033 OOB_ROAD)
                best = None
        if best is not None and best[0] > 0.0:
            shift(o, mv); log["actions"].append(dict(id=oid, cat=o["category"], how="A_supported_by", to=best[2], move_m=round(float(np.linalg.norm(mv)), 3)))
            continue
        if gap is not None and (any(s in cat for s in STAND) or gap <= LAND_MAX):
            shift(o, [0, 0, -gap]); log["actions"].append(dict(id=oid, cat=o["category"], how="B_land", dz=round(-gap, 3)))
            continue
        if gap is not None and any(s in cat for s in ("sign", "board")):
            FL.to_parts(o)
            mg = L.member_geom(max(L.box_members(o), key=lambda p: float(np.prod(p["size"]))))
            ax = mg["ax"]; Lh = float(np.ptp(xy @ ax[:2]))
            # post foot: off the carriageway (a post is never put on road / crosswalk), searched outward along the board's long axis
            proj = xy @ ax[:2]; tmid = 0.5 * (proj.min() + proj.max()); base = c0 + ax[:2] * (tmid - c0 @ ax[:2])
            sides = []
            for sgn in (-1.0, 1.0):
                for t in np.arange(0.0 if Lh <= 3.0 else Lh / 2 - 0.2, Lh / 2 + POST_REACH, 0.25):
                    x, y = base + sgn * t * ax[:2]; g2, _ = G.z(float(x), float(y))
                    if g2 is None or on_road(float(x), float(y)) or not F.pole_free(float(x), float(y), g2, zl, POST_R):
                        continue
                    sides.append((t, sgn, float(x), float(y), g2)); break
            if not sides and Lh <= 3.0:
                for t in np.arange(0.25, POST_REACH, 0.25):
                    for th in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                        x, y = base + t * np.array([math.cos(th), math.sin(th)]); g2, _ = G.z(float(x), float(y))
                        if g2 is not None and not on_road(float(x), float(y)) and F.pole_free(float(x), float(y), g2, zl, POST_R):
                            sides.append((t, 1.0, float(x), float(y), g2)); break
                    if sides:
                        break
            sides.sort()
            use = sides[:2] if Lh > 3.0 else sides[:1]
            posts = []
            for t, sgn, x, y, g2 in use:
                posts.append(FL.cyl(x, y, g2 - 0.05, zh, POST_R, "post (m_lamp_attach)"))
                end = base + sgn * min(t, Lh / 2) * ax[:2] if abs(((np.array([x, y]) - base) @ ax[:2])) > 0.9 * np.linalg.norm(np.array([x, y]) - base) else base
                if np.linalg.norm(np.array([x, y]) - end) > 0.05:
                    posts.append(FL.hbar((x, y), end, 0.5 * (zl + zh), 0.08, 0.08, "post_arm (m_lamp_attach)"))
            if posts:
                o["parts"] += posts; o["boxes"] = [FL.envelope(o["parts"])]
                log["actions"].append(dict(id=oid, cat=o["category"], how="C_post", n=len(posts), gap=round(gap, 2)))
                continue
        log["unresolved"].append(dict(id=oid, cat=o["category"], gap=None if gap is None else round(gap, 2)))
    for x in log["actions"]:
        om[x["id"]].setdefault(NAME, []).append(x["how"])
    after, _ = detect(sc); log["after"] = len(after); log["after_ids"] = sorted({x["id"] for x in after})
    return sc, log


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--key", required=True)
    ap.add_argument("--detect-only", action="store_true"); ap.add_argument("--frozen", action="store_true"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); so = os.path.join(a.out, "scene.json")
    sc = json.load(open(a.inp))
    if a.detect_only:
        h, _ = detect(sc); json.dump(dict(module=NAME, key=a.key, hits=h), open(os.path.join(a.out, NAME + "_detect.json"), "w"), indent=1)
        print(json.dumps(dict(key=a.key, n=len(h)))); return
    if os.path.exists(so):
        sys.exit(f"refuse: {so} exists")
    out, log = fix(sc, dict(key=a.key, frozen=a.frozen)); log.update(key=a.key, src=a.inp, frozen=a.frozen)
    out.setdefault("converted_from", {})[NAME] = dict(src=a.inp, n_actions=len(log["actions"]))
    json.dump(out, open(so, "w")); json.dump(log, open(os.path.join(a.out, NAME + "_log.json"), "w"), indent=1)
    print(json.dumps(dict(key=a.key, before=log["before"], after=log["after"], actions=collections.Counter(x["how"] for x in log["actions"]), unresolved=len(log["unresolved"]))))


if __name__ == "__main__":
    main()

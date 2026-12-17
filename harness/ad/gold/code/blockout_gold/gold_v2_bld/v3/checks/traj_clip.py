#!/usr/bin/env python
"""traj_clip: generic post-fix of building candidates against the dataset GT trajectories (same family as road_clip).

Forbidden zone (hard):
  * ego + GT vehicles + cyclists: every per-frame box, grown by 0.3 m on every side (union over frames = swept volume).
  * pedestrians: only where the person is > 0.5 m deep inside a building part (depth = distance of the box sample point to the part's
    nearest vertical face); then that frame's box grown by 0.3 m is forbidden for that part.  Within 0.5 m of a facade -> recorded only.
    Entrance / arcade -> recorded only: the track starts or ends inside a building (person walks in / out of a door), or the hit part
    is tagged door / entrance / arcade / colonnade / portico / canopy / awning.
Cut (only INFERRED box parts of building / house entities; observed = LiDAR-measured parts are never moved, only listed, since the GT box
may be wrong there; poly prisms and cylinders are listed, not changed):
  per offending part the cheapest single whole-face retreat (0.25 m steps, no notches) that clears the zone of that part; if the depth
  left along the retreat axis is < 2 m (or nothing clears it) the part is removed.  Non-body parts (window panels etc.) of a changed
  entity that end up detached (centre > 0.5 m from the remaining body) are removed too.  Entities left without body parts are dropped.
After the cut the strict replay check (traj_replay_check rule) is rerun; thin3 (e_metrics rule) and fragments (an entity whose body
parts split into more 2-D connected groups than before) are flagged.
  python traj_clip.py --out DIR [--procs N] [--glob PATTERN]
     default inputs: gold_v2_bld/v3/final121/<key>/<tag>/ck2/scene_rc.json  ->  DIR/<key>/<tag>/scene_tc.json + traj_clip.json
"""
import argparse, copy, glob, json, math, os, sys, time, traceback
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import traj_replay_check as TR

GROW = 0.3; PED_DEPTH = 0.5; MIN_DEPTH = 2.0; STEP = 0.25; TOL_PTS = 0
ENTR = ("door", "entrance", "entry", "arcade", "colonnade", "portico", "canopy", "awning", "gate", "lobby")
F121 = f"{TR.BLD}/v3/final121"


def is_inferred(p):
    return p.get("provenance") == "inferred"


def is_body(p):
    return p.get("role", "body") == "body" and not p.get("sub")


def part_tag(p):
    return (" ".join(str(p.get(k, "")) for k in ("name", "sub", "role", "kind")) + " " + json.dumps(p.get("evidence", ""))).lower()


def box_points(c, R, sz, grow):
    s = sz + 2 * grow
    return c + (TR.grid() * s) @ R.T


def part_local(p, X):
    c = np.asarray(p["center"], float); R = np.asarray(p["R"], float); s = np.abs(np.asarray(p["size"], float))
    u = (X - c) @ R
    m = np.all(np.abs(u) <= s / 2, 1)
    return u[m], s


def retreat(p, U, s):
    """U: local coords of forbidden points inside the part. -> (new part | None, info)"""
    best = None
    for ax in (0, 1):
        for sg in (1, -1):
            # retreat face sg*ax by d so that all points with sg*u_ax > s/2 - d are cut: need d >= s/2 - min(sg*u_ax)
            d = s[ax] / 2 - float(np.min(sg * U[:, ax]))
            d = math.ceil(d / STEP - 1e-9) * STEP
            left = s[ax] - d
            if left < MIN_DEPTH:
                continue
            cost = d * s[1 - ax]
            if best is None or cost < best[0]:
                best = (cost, ax, sg, d)
    if best is None:
        return None, dict(action="removed")
    _, ax, sg, d = best
    R = np.asarray(p["R"], float); p2 = copy.deepcopy(p); s2 = list(np.abs(np.asarray(p["size"], float))); s2[ax] -= d
    p2["center"] = (np.asarray(p["center"], float) - sg * R[:, ax] * d / 2).tolist(); p2["size"] = s2
    ev_ = p2.get("evidence"); ev_ = ev_ if isinstance(ev_, dict) else ({"orig": ev_} if ev_ else {})
    p2["evidence"] = dict(ev_, traj_clip=dict(axis=ax, side=sg, d=d))
    p2["name"] = f"{p.get('name', 'p')}_tc"
    return p2, dict(action="retreat", axis=ax, side=sg, d=d, depth_left=round(s2[ax], 2))


def rect(p, grow=0.0):
    c = np.asarray(p["center"], float)[:2]; R = np.asarray(p["R"], float)[:2, :2]; s = np.abs(np.asarray(p["size"], float))[:2] + 2 * grow
    return c + (np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * s) @ R.T


def rects_touch(A, B):
    for P in (A, B):
        for i in range(4):
            e = P[(i + 1) % 4] - P[i]; n = np.array([-e[1], e[0]])
            a, b = A @ n, B @ n
            if a.max() < b.min() - 1e-9 or b.max() < a.min() - 1e-9:
                return False
    return True


def n_groups(parts):
    bp = [p for p in parts if is_body(p) and p.get("shape", "box") == "box" and "center" in p]
    if not bp:
        return 0
    Rs = [rect(p, 0.15) for p in bp]; par = list(range(len(bp)))
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(len(bp)):
        for j in range(i + 1, len(bp)):
            if f(i) != f(j) and rects_touch(Rs[i], Rs[j]):
                par[f(i)] = f(j)
    return len({f(i) for i in range(len(bp))})


def thin3_ids(sc):
    import cv2
    sys.path.insert(0, f"{TR.P}/code/blockout_gold/gold_v2_bld")
    import gv2_shape as GS
    out = set()
    for o in sc["objects"]:
        if o.get("category") != "building":
            continue
        if "poly" in o:
            xy = np.asarray(o["poly"], float)[:, :2]; h = float(o.get("height") or 0)
        else:
            bp = [p for p in o.get("parts") or [] if p.get("sub") != "window_panel" and p.get("role", "body") == "body" and "center" in p]
            if not bp:
                continue
            xy = np.concatenate([rect(p) for p in bp]); xy = cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2).astype(float)
            h = max(p["center"][2] + abs(p["size"][2]) / 2 for p in bp) - min(p["center"][2] - abs(p["size"][2]) / 2 for p in bp)
        L, W, u, v, c = GS.obb(xy)
        lab = (str(o.get("id", "")) + " " + str(o.get("label", ""))).lower()
        if h > 3 and W < 4.0 and not any(w in lab for w in ("noise", "barrier", "fence", "billboard", "retaining", "hoarding")):
            out.add(str(o["id"]))
    return out


def env(parts):
    R = np.asarray(parts[0]["R"], float); pts = []
    for p in parts:
        c = np.asarray(p["center"]); s = np.asarray(p["size"]); Rp = np.asarray(p["R"], float)
        pts += [c + Rp @ (s * np.array([i, j, k]) / 2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    loc = np.array(pts) @ R; lo, hi = loc.min(0), loc.max(0)
    return dict(frame=-1, center=(R @ ((lo + hi) / 2)).tolist(), size=(hi - lo).tolist(), R=R.tolist())


def strict_count(boxes, sc_path_or_obj):
    if isinstance(sc_path_or_obj, str):
        blds = TR.load_blds(sc_path_or_obj)
    else:
        tmp = sc_path_or_obj; blds = []
        for o in tmp["objects"]:
            if not TR.is_bld(o):
                continue
            S = TR.solids(o)
            if not S:
                continue
            bbs = [TR.s_aabb(s) for s in S]
            blds.append(dict(id=o["id"], S=S, sbb=bbs, lo=np.min([b[0] for b in bbs], 0), hi=np.max([b[1] for b in bbs], 0), sig="", inferred=False))
    ev = TR.check(boxes, blds)
    st = [e for e in ev if e[6] > max(TR.ABS_M3, TR.REL * e[7])]
    return dict(n_viol=len(st), viol_m3=round(sum(e[6] for e in st), 3), n_viol_nonped=sum(1 for e in st if e[2] != "pedestrian"),
                by_cat={c: sum(1 for e in st if e[2] == c) for c in ("ego", "vehicle", "cyclist", "pedestrian")}), st


def poly_inferred(o):
    pv = o.get("provenance")
    def walk(x):
        if isinstance(x, dict):
            if x.get("inferred") is True or x.get("provenance") == "inferred":
                return True
            return any(walk(v) for v in x.values())
        if isinstance(x, list):
            return any(walk(v) for v in x)
        return x == "inferred"
    return walk(pv)


def poly_area(V):
    return abs(0.5 * float(np.sum(V[:, 0] * np.roll(V[:, 1], -1) - np.roll(V[:, 0], -1) * V[:, 1])))


def clip_half(V, n, c):
    """keep n.x <= c (Sutherland-Hodgman, one half-plane)"""
    out = []
    for i in range(len(V)):
        a, b = V[i], V[(i + 1) % len(V)]; fa, fb = a @ n - c, b @ n - c
        if fa <= 0:
            out.append(a)
        if (fa <= 0) != (fb <= 0):
            t = fa / (fa - fb); out.append(a + t * (b - a))
    return np.array(out) if len(out) >= 3 else None


def poly_retreat(V, B):
    """whole-face retreat of a footprint polygon: for each edge, move a line parallel to it inward until every forbidden point B is
    outside; keep the cheapest (least area removed) that leaves >= MIN_DEPTH across that face; else None (remove)."""
    sgn = 1.0 if float(np.sum(V[:, 0] * np.roll(V[:, 1], -1) - np.roll(V[:, 0], -1) * V[:, 1])) > 0 else -1.0
    A0 = poly_area(V); best = None
    for i in range(len(V)):
        e = V[(i + 1) % len(V)] - V[i]; L = np.linalg.norm(e)
        if L < 0.5:
            continue
        n = sgn * np.array([e[1], -e[0]]) / L                     # outward normal
        c0 = float(np.max(V @ n))                                 # supporting line of the polygon along n
        c = float(np.min(B @ n)) - 0.01
        d = math.ceil((c0 - c) / STEP - 1e-9) * STEP; c = c0 - d
        V2 = clip_half(V, n, c)
        if V2 is None:
            continue
        w = float(np.max(V2 @ n) - np.min(V2 @ n))
        if w < MIN_DEPTH:
            continue
        cost = A0 - poly_area(V2)
        if best is None or cost < best[0]:
            best = (cost, V2, dict(action="retreat_poly", edge=i, d=round(d, 2), depth_left=round(w, 2)))
    if best is None:
        return None, dict(action="removed")
    return best[1], best[2]


def seg_dist(P, V):
    d = np.full(len(P), np.inf)
    for i in range(len(V)):
        a, b = V[i], V[(i + 1) % len(V)]; e = b - a; L2 = max(float(e @ e), 1e-12)
        t = np.clip(((P - a) @ e) / L2, 0, 1); q = a + t[:, None] * e; d = np.minimum(d, np.linalg.norm(P - q, axis=1))
    return d


def ped_depth(o, X):
    """max horizontal depth of points X inside building o (distance to the nearest vertical face)"""
    best = 0.0; ent = False
    if "poly" in o:
        for s in TR.solids(o):
            m = TR.inside(s, X)
            if m.any():
                best = max(best, float(seg_dist(X[m][:, :2], s[1]).max()))
        return best, ent
    for p in o.get("parts") or []:
        if "center" not in p:
            continue
        U, s = part_local(p, X)
        if len(U):
            best = max(best, float(np.max(np.minimum(s[0] / 2 - np.abs(U[:, 0]), s[1] / 2 - np.abs(U[:, 1])))))
            ent = ent or any(w in part_tag(p) for w in ENTR)
    if not (o.get("parts")) and o.get("boxes"):
        b = o["boxes"][0]; U, s = part_local(b, X)
        if len(U):
            best = max(best, float(np.max(np.minimum(s[0] / 2 - np.abs(U[:, 0]), s[1] / 2 - np.abs(U[:, 1])))))
    return best, ent


def effective(st, sc, boxes, ent_tracks):
    """strict events that the rule says must be fixed: all non-pedestrian ones + pedestrians > 0.5 m deep and not at an entrance"""
    O = {o["id"]: o for o in sc["objects"]}; B = {(b[0], b[1]): b for b in boxes}; eff = []; rec = 0
    for e in st:
        if e[2] != "pedestrian":
            eff.append(e); continue
        b = B[(e[0], e[1])]; d, ent = ped_depth(O[e[5]], box_points(b[5], b[6], b[7], 0.0))
        if d > PED_DEPTH and not ent and e[1] not in ent_tracks:
            eff.append(e)
        else:
            rec += 1
    return eff, rec


def grp_ids(parts):
    """connected groups (list of index lists) of body box parts"""
    idx = [i for i, p in enumerate(parts) if is_body(p) and p.get("shape", "box") == "box" and "center" in p]
    Rs = {i: rect(parts[i], 0.15) for i in idx}; par = {i: i for i in idx}
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for a in idx:
        for b in idx:
            if a < b and f(a) != f(b) and rects_touch(Rs[a], Rs[b]):
                par[f(a)] = f(b)
    G = {}
    for i in idx:
        G.setdefault(f(i), []).append(i)
    return list(G.values())


def cleanup(out, rep, g0, th0):
    """post-clip cleanup: inferred leftovers of clipped entities are removed whole when footprint < 8 m2, min depth
    < 2 m, detached from the main body, or the entity trips thin3 / fragment.  Observed parts never move."""
    touched = {c["id"] for c in rep["changed"] + rep["removed"]}
    rep["cleanup"] = []
    for o in out["objects"]:
        if o["id"] not in touched or o.get("_drop"):
            continue
        if "poly" in o and not o.get("parts"):
            V = np.asarray(o["poly"], float)[:, :2]
            sys.path.insert(0, f"{TR.P}/code/blockout_gold/gold_v2_bld"); import gv2_shape as GS
            L, W, *_ = GS.obb(V)
            if poly_inferred(o) and (poly_area(V) < 8 or W < MIN_DEPTH or (str(o["id"]) in thin3_ids(dict(objects=[o])) and str(o["id"]) not in th0)):
                o["_drop"] = True; rep["cleanup"].append(dict(id=o["id"], part="poly", why="poly small/thin")); rep["dropped_entities"].append(o["id"])
            continue
        for _ in range(10):
            P = o.get("parts") or []; drop = set()
            for i, p in enumerate(P):
                if not is_inferred(p) or not is_body(p) or "center" not in p:
                    continue
                sz = np.abs(np.asarray(p["size"], float))
                if sz[0] * sz[1] < 8 or min(sz[0], sz[1]) < MIN_DEPTH:
                    drop.add(i); rep["cleanup"].append(dict(id=o["id"], part=p.get("name"), why="area<8 or depth<2"))
            G = grp_ids(P)
            if len(G) > max(1, g0.get(o["id"], 1)):
                def score(g):
                    return (any(not is_inferred(P[i]) for i in g), sum(abs(P[i]["size"][0] * P[i]["size"][1]) for i in g))
                main = max(G, key=score)
                for g in G:
                    if g is main:
                        continue
                    for i in g:
                        if is_inferred(P[i]):
                            drop.add(i); rep["cleanup"].append(dict(id=o["id"], part=P[i].get("name"), why="detached"))
            if not drop and str(o["id"]) not in th0 and str(o["id"]) in thin3_ids(dict(objects=[o])):
                for i, p in enumerate(P):
                    if is_inferred(p) and is_body(p):
                        drop.add(i); rep["cleanup"].append(dict(id=o["id"], part=p.get("name"), why="thin3"))
            if not drop:
                break
            body_before = [P[i] for i in range(len(P)) if is_body(P[i]) and "center" in P[i]]
            P2 = [p for i, p in enumerate(P) if i not in drop]
            body = [p for p in P2 if is_body(p) and "center" in p]
            if not body:
                o["_drop"] = True; rep["dropped_entities"].append(o["id"]); break
            keep = []
            for p in P2:
                if is_body(p) or "center" not in p:
                    keep.append(p); continue
                c = np.asarray(p["center"], float)[None]
                ok = any(np.all(np.abs((c - np.asarray(q["center"], float)) @ np.asarray(q["R"], float)) <= np.abs(np.asarray(q["size"], float)) / 2 + 0.5) for q in body)
                if ok:
                    keep.append(p)
                else:
                    rep["orphan_removed"].append(dict(id=o["id"], part=p.get("name")))
            o["parts"] = keep; o["boxes"] = [env([x for x in keep if "center" in x])]
    out["objects"][:] = [o for o in out["objects"] if not o.get("_drop")]


def clip_one(job):
    key, tag, src, outdir = job
    t0 = time.time()
    try:
        boxes, nF, _ = TR.load_tracks(key)
        sc = json.load(open(src))
        before, ev0 = strict_count(boxes, sc)
        # pedestrian tracks that start / end inside or at a building -> entrance
        trk = {}
        for b in boxes:
            trk.setdefault(b[1], []).append(b)
        ent_tracks = set()
        allblds = [o for o in sc["objects"] if TR.is_bld(o)]
        SOL = [(o["id"], TR.solids(o)) for o in allblds]
        for tid, L in trk.items():
            if L[0][2] != "pedestrian":
                continue
            L.sort(key=lambda b: b[0])
            for b in (L[0], L[-1]):
                c = b[5]; X = c + np.array([[dx, dy, 0] for dx in (-1, 0, 1) for dy in (-1, 0, 1)], float)
                if any(TR.inside(s, X).any() for _, S in SOL for s in S):
                    ent_tracks.add(tid)
        # zone boxes
        hard = [b for b in boxes if b[2] in ("ego", "vehicle", "cyclist")]
        peds = [b for b in boxes if b[2] == "pedestrian"]
        def aabb(b, g):
            C = b[5] + (TR.CORN * (b[7] + 2 * g)) @ b[6].T; return C.min(0), C.max(0)
        HB = [(b, *aabb(b, GROW)) for b in hard]; PB = [(b, *aabb(b, GROW)) for b in peds]
        out = copy.deepcopy(sc); rep = dict(key=key, tag=tag, src=src, rule=__doc__, changed=[], removed=[], orphan_removed=[], dropped_entities=[],
                                           observed_hits=[], poly_or_cyl_hits=[], ped_recorded=[], cut_m3=0.0)
        th0 = thin3_ids(sc)
        g0 = {}
        for o in out["objects"]:
            if not TR.is_bld(o):
                continue
            if not o.get("parts"):
                S = TR.solids(o)
                if S:
                    lo = np.min([TR.s_aabb(s)[0] for s in S], 0); hi = np.max([TR.s_aabb(s)[1] for s in S], 0)
                    bad = []; trs = set(); cats = set()
                    for (b, blo, bhi) in HB:
                        if np.all(blo <= hi) and np.all(bhi >= lo):
                            X = box_points(b[5], b[6], b[7], GROW); m = np.zeros(len(X), bool)
                            for s_ in S:
                                m |= TR.inside(s_, X)
                            if m.any():
                                bad.append(X[m]); trs.add(b[1]); cats.add(b[2])
                    for (b, blo, bhi) in PB:
                        if np.all(blo <= hi) and np.all(bhi >= lo):
                            d_, ent_ = ped_depth(o, box_points(b[5], b[6], b[7], 0.0))
                            if d_ <= 0:
                                continue
                            if d_ <= PED_DEPTH or b[1] in ent_tracks:
                                rep["ped_recorded"].append(dict(id=o["id"], part="poly", track=b[1], frame=b[0], depth=round(d_, 2),
                                                                why="facade<=0.5m" if d_ <= PED_DEPTH else "entrance(track starts/ends at building)")); continue
                            X = box_points(b[5], b[6], b[7], GROW); m = np.zeros(len(X), bool)
                            for s_ in S:
                                m |= TR.inside(s_, X)
                            bad.append(X[m]); trs.add(b[1]); cats.add("pedestrian")
                    if bad:
                        info = dict(id=o["id"], part="poly" if "poly" in o else "box", n_pts=int(sum(len(x) for x in bad)), tracks=sorted(trs)[:8], cats=sorted(cats))
                        if "poly" in o and poly_inferred(o):
                            V = np.asarray(o["poly"], float); V2, a = poly_retreat(V[:, :2], np.concatenate(bad)[:, :2])
                            h = float(o.get("height") or 0); A0 = poly_area(V[:, :2])
                            if V2 is None:
                                rep["removed"].append(dict(info, **a, cut_m3=round(A0 * h, 1))); rep["cut_m3"] += A0 * h
                                o["_drop"] = True; rep["dropped_entities"].append(o["id"])
                            else:
                                z = V[0, 2] if V.shape[1] > 2 else None
                                o["poly"] = [[float(x), float(y)] + ([float(z)] if z is not None else []) for x, y in V2]
                                o.setdefault("evidence_traj_clip", a)
                                cut = (A0 - poly_area(V2)) * h; rep["cut_m3"] += cut
                                rep["changed"].append(dict(info, **a, cut_m3=round(cut, 1)))
                        else:
                            rep["poly_or_cyl_hits"].append(dict(info, kind="poly" if "poly" in o else "box", inferred=poly_inferred(o)))
                continue
            g0[o["id"]] = n_groups(o["parts"])
            new = []; changed = False; body_before = [p for p in o["parts"] if is_body(p) and "center" in p]
            for p in o["parts"]:
                if "center" not in p:
                    new.append(p); continue
                C = np.asarray(p["center"], float) + (TR.CORN * np.abs(np.asarray(p["size"], float))) @ np.asarray(p["R"], float).T
                plo, phi = C.min(0), C.max(0)
                Us = []; hit_tracks = set(); hit_cats = set()
                for (b, blo, bhi) in HB:
                    if np.any(blo > phi) or np.any(bhi < plo):
                        continue
                    U, s = part_local(p, box_points(b[5], b[6], b[7], GROW))
                    if len(U):
                        # only count it if the raw box (no growth) or the grown box really enters the part
                        Us.append(U); hit_tracks.add(b[1]); hit_cats.add(b[2])
                for (b, blo, bhi) in PB:
                    if np.any(blo > phi) or np.any(bhi < plo):
                        continue
                    U0, s = part_local(p, box_points(b[5], b[6], b[7], 0.0))
                    if not len(U0):
                        continue
                    depth = float(np.max(np.minimum(s[0] / 2 - np.abs(U0[:, 0]), s[1] / 2 - np.abs(U0[:, 1]))))
                    why = None
                    if depth <= PED_DEPTH:
                        why = "facade<=0.5m"
                    elif b[1] in ent_tracks:
                        why = "entrance(track starts/ends at building)"
                    elif any(w in part_tag(p) for w in ENTR):
                        why = "entrance/arcade part"
                    if why:
                        rep["ped_recorded"].append(dict(id=o["id"], part=p.get("name"), track=b[1], frame=b[0], depth=round(depth, 2), why=why)); continue
                    U, s = part_local(p, box_points(b[5], b[6], b[7], GROW))
                    Us.append(U); hit_tracks.add(b[1]); hit_cats.add("pedestrian")
                if not Us:
                    new.append(p); continue
                U = np.concatenate(Us); s = np.abs(np.asarray(p["size"], float))
                info = dict(id=o["id"], part=p.get("name"), n_pts=int(len(U)), tracks=sorted(hit_tracks)[:8], cats=sorted(hit_cats))
                if not is_inferred(p) or p.get("shape", "box") != "box":
                    (rep["observed_hits"] if not is_inferred(p) else rep["poly_or_cyl_hits"]).append(info); new.append(p); continue
                p2, a = retreat(p, U, s); changed = True; vol0 = float(np.prod(s))
                if p2 is None:
                    rep["removed"].append(dict(info, **a, cut_m3=round(vol0, 1))); rep["cut_m3"] += vol0
                else:
                    cut = vol0 - float(np.prod(p2["size"])); rep["cut_m3"] += cut
                    rep["changed"].append(dict(info, **a, cut_m3=round(cut, 1))); new.append(p2)
            if not changed:
                continue
            body_after = [p for p in new if is_body(p) and "center" in p]
            keep = []
            for p in new:
                if is_body(p) or "center" not in p:
                    keep.append(p); continue
                c = np.asarray(p["center"], float)[None]
                def near(bl):
                    for q in bl:
                        u = (c - np.asarray(q["center"], float)) @ np.asarray(q["R"], float)
                        if np.all(np.abs(u) <= np.abs(np.asarray(q["size"], float)) / 2 + 0.5):
                            return True
                    return False
                if near(body_before) and not near(body_after):
                    rep["orphan_removed"].append(dict(id=o["id"], part=p.get("name"))); continue
                keep.append(p)
            if body_after:
                o["parts"] = keep; o["boxes"] = [env([x for x in keep if "center" in x])]
            else:
                o["_drop"] = True; rep["dropped_entities"].append(o["id"])
        out["objects"] = [o for o in out["objects"] if not o.get("_drop")]
        cleanup(out, rep, g0, th0)
        frag = []
        for o in out["objects"]:
            if o["id"] in g0 and any(c["id"] == o["id"] for c in rep["changed"] + rep["removed"]):
                g1 = n_groups(o.get("parts") or [])
                if g1 > g0[o["id"]]:
                    frag.append(dict(id=o["id"], groups_before=g0[o["id"]], groups_after=g1))
        th1 = thin3_ids(out)
        after, ev1 = strict_count(boxes, out)
        eff0, rec0 = effective(ev0, sc, boxes, ent_tracks); eff1, rec1 = effective(ev1, out, boxes, ent_tracks)
        before.update(n_eff=len(eff0), eff_m3=round(sum(e[6] for e in eff0), 3), n_ped_ok=rec0)
        after.update(n_eff=len(eff1), eff_m3=round(sum(e[6] for e in eff1), 3), n_ped_ok=rec1)
        rep.update(before=before, after=after, cut_m3=round(rep["cut_m3"], 1), n_changed=len(rep["changed"]), n_removed=len(rep["removed"]),
                   thin3_before=len(th0), thin3_after=len(th1), thin3_new=sorted(th1 - th0), fragments_new=frag,
                   remaining_eff=[dict(frame=e[0], track=e[1], cat=e[2], bld=e[5], ov_m3=e[6]) for e in eff1][:300],
                   n_ped_recorded=len(rep["ped_recorded"]), ped_recorded=rep["ped_recorded"][:300], sec=round(time.time() - t0, 1))
        od = f"{outdir}/{key}/{tag}"; os.makedirs(od, exist_ok=True)
        json.dump(out, open(f"{od}/scene_tc.json", "w"))
        json.dump(rep, open(f"{od}/traj_clip.json", "w"), indent=1)
        return key, tag, None
    except Exception:
        return key, tag, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=100)
    ap.add_argument("--glob", default=f"{F121}/*/*/ck2/scene_rc.json"); ap.add_argument("--keys", default="")
    a = ap.parse_args()
    keys = set(json.load(open(f"{TR.SNAP}/PICK_snap.json")))
    if a.keys:
        keys = set(a.keys.split(","))
    jobs = []
    for f in sorted(glob.glob(a.glob)):
        parts = f.split("/"); key, tag = parts[-4], parts[-3]
        if key in keys:
            jobs.append((key, tag, f, a.out))
    os.makedirs(a.out, exist_ok=True); errs = {}
    # biggest scenes first
    jobs.sort(key=lambda j: -os.path.getsize(j[2]))
    with Pool(min(a.procs, len(jobs))) as pool:
        for k, t, e in pool.imap_unordered(clip_one, jobs):
            if e:
                errs[f"{k}/{t}"] = e; print("ERR", k, t, e.splitlines()[-1], flush=True)
            else:
                print("ok", k, t, flush=True)
    json.dump(errs, open(f"{a.out}/errors.json", "w"), indent=1)
    summarize(a.out)


def summarize(out):
    rows = {}
    for f in sorted(glob.glob(f"{out}/*/*/traj_clip.json")):
        r = json.load(open(f))
        rows.setdefault(r["key"], {})[r["tag"]] = dict(scene=f.replace("traj_clip.json", "scene_tc.json"), src=r["src"],
                                                       before=r["before"]["n_viol"], before_nonped=r["before"]["n_viol_nonped"], before_m3=r["before"]["viol_m3"],
                                                       eff_before=r["before"]["n_eff"], eff_after=r["after"]["n_eff"], eff_after_m3=r["after"]["eff_m3"],
                                                       after=r["after"]["n_viol"], after_nonped=r["after"]["n_viol_nonped"], after_m3=r["after"]["viol_m3"],
                                                       cut_m3=r["cut_m3"], n_changed=r["n_changed"], n_removed=r["n_removed"], dropped=len(r["dropped_entities"]),
                                                       observed_hits=len(r["observed_hits"]), poly_or_cyl_hits=len(r["poly_or_cyl_hits"]),
                                                       ped_recorded=r["n_ped_recorded"], thin3_before=r["thin3_before"], thin3_after=r["thin3_after"],
                                                       thin3_new=r["thin3_new"], fragments_new=len(r["fragments_new"]), cleanup=len(r.get("cleanup", [])),
                                                       ok=(r["after"]["n_eff"] == 0 and not r["thin3_new"] and not r["fragments_new"]))
    nz = {k: sorted(t for t in v if v[t]["ok"]) for k, v in rows.items()}
    resid = {}
    for k, v in rows.items():
        if not nz[k]:
            nf = [t for t in v if not v[t]["fragments_new"] and not v[t]["thin3_new"]] or list(v)
            b = min(nf, key=lambda t: (v[t]["eff_after"], v[t]["eff_after_m3"])); resid[k] = dict(fallback=b, eff_after=v[b]["eff_after"], label="trajectory-through-building residual")
    stuck = sorted(k for k in rows if not nz[k])
    S = dict(generated=(time.strftime("%m-%d %H:%M") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), n_keys=len(rows), n_files=sum(len(v) for v in rows.values()),
             keys_with_clean_cand_after=sum(1 for k in rows if nz[k]),
             keys_with_clean_cand_before=sum(1 for k, v in rows.items() if any(x["eff_before"] == 0 for x in v.values())),
             note="eff = violations the rule requires fixing: all ego/vehicle/cyclist strict events + pedestrian events > 0.5 m deep and not at an entrance (track starts/ends at a building, or door/arcade part). pick: eff_after == 0 first.",
             stuck_keys=stuck, clean_tags=nz, residual=resid, ok_rule="ok = eff_after == 0 and no new thin3 and no new fragment", per_key=rows)
    json.dump(S, open(f"{out}/SUMMARY.json", "w"), indent=1)
    tags = sorted({t for v in rows.values() for t in v})
    L = ["# traj_clip summary" + (f" ({S['generated']})" if S['generated'] else ""), "", f"{S['n_files']} candidate files / {S['n_keys']} scenes. Scenes with at least one candidate having 0 trajectory violations: before fix {S['keys_with_clean_cand_before']} -> after fix {S['keys_with_clean_cand_after']}.",
         "", "## Candidate types", "", "| tag | files | scenes with violations to fix before | scenes with violations to fix after | frames to fix before | frames to fix after | all frames after (incl. pedestrian-only records) | cut m³ | parts changed/removed | added thin3 scenes | added fragment scenes |", "|---|" + "---|" * 10]
    for t in tags:
        xs = [v[t] for v in rows.values() if t in v]
        L.append(f"| {t} | {len(xs)} | {sum(x['eff_before']>0 for x in xs)} | {sum(x['eff_after']>0 for x in xs)} | {sum(x['eff_before'] for x in xs)} | {sum(x['eff_after'] for x in xs)} | "
                 f"{sum(x['after'] for x in xs)} | {round(sum(x['cut_m3'] for x in xs))} | {sum(x['n_changed'] for x in xs)}/{sum(x['n_removed'] for x in xs)} | "
                 f"{sum(1 for x in xs if x['thin3_new'])} | {sum(1 for x in xs if x['fragments_new'])} |")
    L += ["", f"## scenes where no candidate meets 0 violations + 0 new thin3 + 0 new fragments: {len(stuck)} scenes", "", "| scene | per-candidate violations to fix before->after | reason hint |", "|---|---|---|"]
    for k in stuck:
        v = rows[k]; why = [f"fall back to {resid[k]['fallback']} (violations to fix {resid[k]['eff_after']}, trajectory-through-building residual)"]
        if any(x["observed_hits"] for x in v.values()): why.append("hits measured wall (not changed)")
        if any(x["poly_or_cyl_hits"] for x in v.values()): why.append("hits poly/cylinder building (not changed)")
        L.append(f"| {k} | " + "; ".join(f"{t}:{x['eff_before']}->{x['eff_after']}" for t, x in sorted(v.items())) + f" | {', '.join(why) or 'see details'} |")
    L += ["", "## per scene per candidate", "", "| scene | tag | to fix before | to fix after | all before->after | cut m³ | changed/removed | measured wall hits | pedestrians only recorded | thin3 before->after | new fragments |", "|---|" + "---|" * 10]
    for k in sorted(rows):
        for t, x in sorted(rows[k].items()):
            if x["before"] or x["n_changed"] or x["n_removed"] or x["eff_before"]:
                L.append(f"| {k} | {t} | {x['eff_before']} | {x['eff_after']} | {x['before']}→{x['after']} | {x['cut_m3']} | {x['n_changed']}/{x['n_removed']} | {x['observed_hits']} | {x['ped_recorded']} | {x['thin3_before']}→{x['thin3_after']} | {x['fragments_new']} |")
    open(f"{out}/SUMMARY.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

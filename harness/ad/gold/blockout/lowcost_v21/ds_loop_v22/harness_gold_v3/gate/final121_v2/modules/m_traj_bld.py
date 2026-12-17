#!/usr/bin/env python
"""m_traj_bld (W3, FINAL121_v2): GT trajectories driving through buildings that are NOT inferred (traj_clip / f16_traj only
cut inferred box parts; measured / 'fitted' facades and poly prisms were only logged as observed_hit -> 0405 seq:10122, 27 events).
detect: traj_replay_check events (same tracks = dataset GT + ego rig, same solids, same strict threshold) per building entity;
        fixes act on ego / vehicle / cyclist events only (pedestrian events are counted, never acted on: doors / arcades).
fix (per hit building element, frozen-16 scenes: log only):
  LiDAR test: own-class points (building / wall of points_static_sem) inside the element AND inside the corridor (union of the hitting
  boxes grown by GROW 0.3 m).  If <= LIDAR_MAX the element is not measured where the track drives -> it may yield:
   1 whole-face retreat: rigid horizontal shift of the whole element (poly prism, or the one box part) along its own axes, smallest
     d <= RETREAT_MAX (2 m, 0.1 m steps) that leaves no strict event of ANY track on it and keeps >= KEEP of its own LiDAR points inside;
   2 else poly prisms: footprint minus corridor (shapely), pieces < MIN_PIECE m2 dropped, every piece its own entity (f16_traj B rule);
     if < 50 % of the footprint would remain the element is removed whole (no remnant slivers);
  more own-class LiDAR inside the corridor -> logged (measured wall vs GT box: human look).
  python m_traj_bld.py --in IN/scene.json --out OUTDIR --key K [--detect-only] [--frozen]"""
import argparse, collections, copy, json, os, sys
import numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/checks'))
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix'))
import traj_replay_check as TR
import traj_clip as TC
import f16_traj as FT
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
NAME = "m_traj_bld"; GROW = 0.3; LIDAR_MAX = 5; RETREAT_MAX = 2.0; MIN_PIECE = 0.5; KEEP = 0.8
OWN = ("building", "wall")
HARD = ("ego", "vehicle", "cyclist")        # pedestrians may legitimately enter buildings (doors / arcades): counted, never acted on


def blds_of(S):
    out = []
    for o in S["objects"]:
        if not TR.is_bld(o):
            continue
        s = TR.solids(o)
        if not s:
            continue
        bbs = [TR.s_aabb(x) for x in s]
        out.append(dict(id=o["id"], S=s, sbb=bbs, lo=np.min([b[0] for b in bbs], 0), hi=np.max([b[1] for b in bbs], 0)))
    return out


def strict(ev):
    return [e for e in ev if e[6] > max(TR.ABS_M3, TR.REL * e[7])]


def detect(S, ctx):
    boxes = ctx.get("boxes")
    if boxes is None:
        boxes, _, _ = TR.load_tracks(ctx["key"]); ctx["boxes"] = boxes
    ev = strict(TR.check(boxes, blds_of(S)))
    return [dict(frame=e[0], track=e[1], cat=e[2], moving=e[4], bld=e[5], ov_m3=e[6]) for e in ev]


def own_pts(sem, lo, hi):
    if sem is None:
        return np.zeros((0, 3))
    xyz, lab, names = sem; ids = [i for i, n in enumerate(names) if n in OWN]
    m = np.all((xyz >= lo) & (xyz <= hi), 1) & np.isin(lab, ids)
    return xyz[m]


def ins(solid, X):
    return TR.inside(solid, X) if len(X) else np.zeros(0, bool)


def shifted(solid, d):
    d = np.asarray(d, float)
    if solid[0] == "prism":
        return ("prism", solid[1] + d[:2], solid[2], solid[3])
    return (solid[0], solid[1] + np.r_[d[:2], 0.0], solid[2], solid[3], solid[4])


def axes_of(solid):
    if solid[0] == "prism":
        r = Polygon(solid[1]).minimum_rotated_rectangle; C = np.asarray(r.exterior.coords)[:4]
        e = [C[1] - C[0], C[2] - C[1]]
        return [v / max(np.linalg.norm(v), 1e-9) for v in e]
    R = solid[2]; out = []
    for i in range(3):
        if abs(R[2, i]) < 0.7:
            v = R[:2, i]; out.append(v / max(np.linalg.norm(v), 1e-9))
    return out


def fix(S, ctx):
    S = copy.deepcopy(S); key = ctx["key"]; log = dict(module=NAME, actions=[], logged=[])
    allh = detect(S, ctx); boxes = ctx["boxes"]
    hits = [h for h in allh if h["cat"] in HARD]; log["before"] = len(hits); log["before_ped"] = len(allh) - len(hits)
    if not hits:
        log["after"] = 0; return S, log
    sem = FT.load_sem(key); om = {o["id"]: o for o in S["objects"]}
    byb = collections.defaultdict(list)
    for h in hits:
        byb[h["bld"]].append(h)
    bset = {(b[0], b[1]): b for b in boxes}
    new_objs = []
    for bid, hs in byb.items():
        o = om[bid]
        if ctx.get("frozen"):
            log["logged"].append(dict(id=bid, why="frozen16 building", n=len(hs))); continue
        hb = [bset[(h["frame"], h["track"])] for h in hs if (h["frame"], h["track"]) in bset]
        for si, solid in enumerate(TR.solids(o)):
            lo, hi = TR.s_aabb(solid)
            hit_here = [b for b in hb if ins(solid, b[5] + (TR.grid()[::7] * b[7]) @ b[6].T).any()]
            if not hit_here:
                continue
            P = own_pts(sem, lo - 0.05, hi + 0.05); P = P[ins(solid, P)] if len(P) else P
            inc = np.zeros(len(P), bool)
            for b in hit_here:
                u = (P - b[5]) @ b[6]; inc |= np.all(np.abs(u) <= b[7] / 2 + GROW, 1)
            n_sup = int(inc.sum())
            info = dict(id=bid, solid=si, shape=solid[0], n_events=len(hit_here), lidar_in_corridor=n_sup, lidar_in_element=int(len(P)))
            if n_sup > LIDAR_MAX:
                log["logged"].append(dict(info, why="measured in corridor")); continue
            # 1 whole-face retreat
            best = None; near = [b for b in boxes if np.all(b[5] + 8 >= lo) and np.all(b[5] - 8 <= hi)]
            for d in np.arange(0.1, RETREAT_MAX + 1e-6, 0.1):
                for ax in axes_of(solid):
                    for sg in (1, -1):
                        s2 = shifted(solid, sg * d * ax)
                        l2, h2 = TR.s_aabb(s2)
                        if strict(TR.check(near, [dict(id=bid, S=[s2], sbb=[(l2, h2)], lo=l2, hi=h2)])):
                            continue
                        keep = ins(s2, P).mean() if len(P) else 1.0
                        if len(P) and keep < KEEP * 1.0 and keep < ins(solid, P).mean() * KEEP:
                            continue
                        best = (float(d), sg * ax, s2); break
                    if best:
                        break
                if best:
                    break
            if best:
                d, v, s2 = best
                if solid[0] == "prism":
                    V = np.asarray(o["poly"], float); V[:, 0] += v[0] * d; V[:, 1] += v[1] * d; o["poly"] = V.tolist()
                else:
                    parts = [p for p in (o.get("parts") or []) if p.get("shape", "box") in ("box", "cyl", "ell", "cone")]
                    p = parts[si]; p["center"] = [float(p["center"][0] + v[0] * d), float(p["center"][1] + v[1] * d), float(p["center"][2])]
                    o["boxes"] = [TC.env([x for x in o["parts"] if "center" in x])]
                o.setdefault(NAME, []).append(f"retreat {d:.1f} m")
                log["actions"].append(dict(info, how="retreat", d_m=round(d, 2), dir=[round(float(x), 3) for x in v])); continue
            if solid[0] == "prism":
                Pl = Polygon(solid[1]); cut = unary_union([FT.foot(b[5], b[6], b[7], GROW) for b in hit_here])
                rest = Pl.difference(cut); pieces = [g for g in (rest.geoms if isinstance(rest, MultiPolygon) else [rest]) if g.area >= MIN_PIECE]
                V = np.asarray(o["poly"], float); z = float(V[:, 2].min())
                if not pieces or sum(g.area for g in pieces) < 0.5 * Pl.area:   # mostly in the corridor -> whole element removed, no remnant
                    o["_drop"] = True; log["actions"].append(dict(info, how="removed_whole", area=round(Pl.area, 2))); continue
                pieces.sort(key=lambda g: -g.area)
                for k, g in enumerate(pieces):
                    poly = [[float(x), float(y), z] for x, y in list(g.exterior.coords)[:-1]]
                    if k == 0:
                        o["poly"] = poly; o.setdefault(NAME, []).append("corridor cut")
                    else:
                        o2 = copy.deepcopy(o); o2["id"] = f"{bid}_y{k}"; o2["poly"] = poly; new_objs.append(o2)
                log["actions"].append(dict(info, how="corridor_cut", pieces=len(pieces), area_before=round(Pl.area, 2), area_after=round(sum(g.area for g in pieces), 2)))
            else:
                log["logged"].append(dict(info, why="box part: no retreat <= 2 m"))
    S["objects"] = [o for o in S["objects"] if not o.get("_drop")] + new_objs
    aa = detect(S, ctx); after = [h for h in aa if h["cat"] in HARD]; log["after"] = len(after); log["after_ped"] = len(aa) - len(after); log["after_by_bld"] = dict(collections.Counter(h["bld"] for h in after))
    return S, log


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--key", required=True)
    ap.add_argument("--detect-only", action="store_true"); ap.add_argument("--frozen", action="store_true"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); so = os.path.join(a.out, "scene.json"); S = json.load(open(a.inp)); ctx = dict(key=a.key, frozen=a.frozen)
    if a.detect_only:
        h = detect(S, ctx); json.dump(dict(module=NAME, key=a.key, hits=h), open(os.path.join(a.out, NAME + "_detect.json"), "w"), indent=1)
        print(json.dumps(dict(key=a.key, n=len(h)))); return
    if os.path.exists(so):
        sys.exit(f"refuse: {so} exists")
    out, log = fix(S, ctx); log.update(key=a.key, src=a.inp, frozen=a.frozen)
    out.setdefault("converted_from", {})[NAME] = dict(src=a.inp, n_actions=len(log["actions"]))
    json.dump(out, open(so, "w")); json.dump(log, open(os.path.join(a.out, NAME + "_log.json"), "w"), indent=1)
    print(json.dumps(dict(key=a.key, before=log["before"], after=log["after"], actions=dict(collections.Counter(x["how"] for x in log["actions"])), logged=len(log["logged"]))))


if __name__ == "__main__":
    main()

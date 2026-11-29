#!/usr/bin/env python3
"""three general indoor display / assembly rules on top of the r53b scene (post/indoor_fix.py fix output). CPU only; input files are never changed.
  fix   --scene <r53 fixb json> --out <json> [--fps 15]          -> R1 + R2 + R3 applied, <out>.stats.json with before / after counts
  count --scene <any r53-style or r67 json> [--fps 15]             -> problem counts only (json on stdout)
  gold  --scene <gold label scene> --unit <metres_per_unit> [--fps 15] -> R1 detection run on the dataset gold (false-delete check), json on stdout

R1 (impossible big blocks): a static box (pinned in r53, any non-person class except the passable / flat / canopy classes EXEMPT) that crosses the
    waist plane (floor + WAIST = 1.1 m: bottom below it and top above it) is deleted when
      (a) the wearer's camera is inside its footprint by more than DEPTH = 0.3 m (horizontal distance to the nearest side) for >= MIN_T = 0.5 s
          (consecutive frames), or
      (b) a moving person track is inside it by > DEPTH for >= MIN_T and moves >= 0.5 m while inside (walks through it).
    Reason: the wearer's / a person's body occupies floor..head under the head position, a box crossing waist height cannot contain it.
    Boxes lower than the waist plane (tables, beds, sofas, counters) are never deleted (people lean over / sit on them); doors, windows, rugs,
    curtains, walls, vegetation canopies are exempt (passable or not solid). Thin boxes (< 2 x DEPTH wide) can never trigger.
R2 (sitting people not buried): a person box whose footprint overlaps a seat / sofa / chair / bed / bench box by > 30 % of the person footprint is not
    put on the floor; its bottom goes to the seat surface = furniture bottom + SEAT_FRAC (0.45) x furniture height (sofa 1.0 m -> 0.45 m,
    bed 1.2 m with headboard -> 0.54 m), raised further if needed so that at least half of the person sticks out above the drawn furniture box
    (bottom >= furniture top - 0.5 x person height). Highest overlapping seat wins. 'buried' count = footprint overlap > 30 % and less than half
    of the person above the furniture box top. Person size / shape unchanged (still the standing figure).
R3 (floor inside the room): the floor becomes the convex hull of the wall slab corners and the wearer camera path, grown by 0.3 m, when the walls
    form a room (>= 3 slabs, >= 2 directions more than 30 deg apart); otherwise the convex hull of camera path, people and kept furniture grown by 1.0 m.
    (The camera path is added to the wall hull because the wearer always walks on the floor; walls are incomplete, see r58.)
"""
import argparse, json, sys
sys.dont_write_bytecode = True
import numpy as np, cv2

EXEMPT = {"door", "window", "rug", "carpet", "mat", "curtain", "textile", "floor", "ceiling", "wall", "tree", "bush", "plant", "person", "human_hand",
          "human_forearm", "picture", "decor", "railing", "fence"}
SEATS = ("seat", "sofa", "chair", "couch", "bench", "bed", "stool", "armchair")
WAIST, DEPTH, MIN_T, WALK = 1.1, 0.3, 0.5, 0.5
SEAT_FRAC, OVL = 0.45, 0.3


def is_person(o): return o.get("category") == "person" or o.get("kind") == "human"


def yaw_of(R):
    R = np.asarray(R, float) if R is not None else np.eye(3); return float(np.arctan2(R[1][0], R[0][0])), R


def box_geom(b):
    """horizontal rectangle (centre xy, half sizes along the box's horizontal axes, rotation 2x2) + z range of a box dict"""
    c = np.asarray(b["center"], float); s = np.asarray(b["size"], float); R = np.asarray(b.get("R", np.eye(3)), float)
    up = int(np.argmax(np.abs(R[2, :]))); hz = [i for i in range(3) if i != up]
    A = R[:2, hz]  # columns: horizontal axes in world xy
    A = A / np.maximum(np.linalg.norm(A, axis=0, keepdims=True), 1e-9)
    hs = s[hz] / 2; hz_ = s[up] / 2
    return dict(c=c[:2], A=A, hs=hs, z0=c[2] - hz_, z1=c[2] + hz_)


def depth_in(g, P):
    """signed horizontal depth of points P (N,2) inside the rectangle: > 0 inside, = distance to the nearest side"""
    L = (P - g["c"]) @ g["A"]; return np.min(g["hs"] - np.abs(L), axis=1)


def runs(mask):
    out = []; i = 0; n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]: j += 1
            out.append((i, j)); i = j
        else: i += 1
    return out


def corners(g):
    h = g["hs"]; return np.array([g["c"] + g["A"] @ np.array([sx * h[0], sy * h[1]]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def hull_grow(P, r, n=16):
    P = np.asarray(P, float).reshape(-1, 2); t = np.linspace(0, 2 * np.pi, n, endpoint=False); C = np.stack([np.cos(t), np.sin(t)], 1) * r
    Q = (P[:, None, :] + C[None]).reshape(-1, 2).astype(np.float32); H = cv2.convexHull(Q)[:, 0, :]; return H.astype(float)


def raster_area(polys_in, poly_out=None, res=0.05):
    """area (m2) of poly A, and of A minus union(polys B)"""
    A = np.asarray(polys_in, float); allp = [A] + (list(poly_out) if poly_out else []); Q = np.concatenate(allp); lo = Q.min(0) - 0.2; hi = Q.max(0) + 0.2
    W, H = int(np.ceil((hi[0] - lo[0]) / res)) + 1, int(np.ceil((hi[1] - lo[1]) / res)) + 1
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round((A - lo) / res).astype(np.int32)], 1); a = float(m.sum()) * res * res
    if not poly_out: return a, None
    e = np.zeros_like(m)
    for p in poly_out: cv2.fillPoly(e, [np.round((np.asarray(p, float) - lo) / res).astype(np.int32)], 1)
    return a, float((m & (1 - e)).sum()) * res * res


def frame_boxes(o, fids):
    """per frame list of boxes: frame -1 box -> every frame"""
    out = {}
    for b in o.get("boxes", []):
        if b["frame"] < 0:
            for f in fids: out[f] = b
        else: out[int(b["frame"])] = b
    return out


def static_list(objs, model=True):
    """(index, object, [geom..]) for candidate static boxes; model: pinned r53 objects; gold: every non-person object with a whole-window box (parts if present)"""
    L = []
    for i, o in enumerate(objs):
        cat = str(o.get("category", ""))
        if "boxes" not in o or not o["boxes"] or is_person(o) or cat in EXEMPT: continue
        if model:
            if "pinned_r53" not in o and o.get("kind") != "static": continue
            L.append((i, o, [box_geom(o["boxes"][0])]))
        else:
            if o.get("parts"): gs = [box_geom(p) for p in o["parts"] if "center" in p and "size" in p]
            else: gs = [box_geom(b) for b in o["boxes"] if b.get("frame", -1) < 0][:1] or [box_geom(o["boxes"][0])]
            if gs: L.append((i, o, gs))
    return L


def people_tracks(objs, fids, fpos):
    """moving person tracks: list of (id, frames array, xy array); pinned (still) people are skipped"""
    T = []
    for o in objs:
        if not is_person(o) or "boxes" not in o: continue
        if o.get("pinned_r53") or o.get("is_observer") in (True, "True"): continue
        fb = frame_boxes(o, fids); fs = sorted(f for f in fb if f in fpos)
        if len(fs) < 2: continue
        T.append((o["id"], np.array([fpos[f] for f in fs]), np.array([fb[f]["center"][:2] for f in fs], float)))
    return T


def r1_detect(objs, cams, fids, fpos, zf, fps, unit=1.0, model=True):
    """returns list of dicts for boxes R1 would delete, and the per-category 'any penetration' count (no waist test) for context"""
    nmin = max(2, int(round(MIN_T * fps))); dep = DEPTH / unit; waist = zf + WAIST / unit; walk = WALK / unit
    T = people_tracks(objs, fids, fpos); hits = []; loose = []
    for i, o, gs in static_list(objs, model):
        seat = any(k in str(o.get("category", "")) for k in SEATS); why = []; crosses = False
        for g in gs:
            # the solid part of a seat / bed is below its seat surface (the box height includes the back / headboard), as in R2
            top = seat_surface(g) if seat else g["z1"]
            if not (g["z0"] < waist < top): continue
            crosses = True
            d = depth_in(g, cams); r = [(s, e) for s, e in runs(d > dep) if e - s >= nmin]
            if r: why.append(dict(src="camera", frames=int(sum(e - s for s, e in r)), max_depth_m=round(float(d.max()) * unit, 2)))
            for tid, fi, xy in T:
                dp = depth_in(g, xy); fr = fi  # frame positions (index into the window), consecutive check on the position index
                ok = dp > dep; best = 0
                for s, e in runs(ok):
                    if fr[e - 1] - fr[s] + 1 < nmin or (e - s) < 0.8 * (fr[e - 1] - fr[s] + 1): continue
                    path = float(np.linalg.norm(np.diff(xy[s:e], axis=0), axis=1).sum())
                    if path >= walk: best = max(best, e - s)
                if best: why.append(dict(src="person", track=tid, frames=int(best)))
        if why:
            ent = dict(idx=i, id=o.get("id"), category=o.get("category"), crosses_waist=bool(crosses), why=why,
                       size_m=[round(float(v) * unit, 2) for v in (gs[0]["hs"] * 2).tolist() + [gs[0]["z1"] - gs[0]["z0"]]])
            loose.append(ent)
            if crosses: hits.append(ent)
    return hits, loose


def seat_surface(g): return g["z0"] + SEAT_FRAC * (g["z1"] - g["z0"])


def foot_overlap(gp, gs, n=7):
    u = np.linspace(-1, 1, n) * (1 - 1.0 / n); U, V = np.meshgrid(u, u); L = np.stack([U.ravel() * gp["hs"][0], V.ravel() * gp["hs"][1]], 1)
    P = gp["c"] + L @ gp["A"].T; return float((depth_in(gs, P) > 0).mean())


def vol_overlap(gp, gf):
    """fraction of the person box volume inside furniture box gf (horizontal overlap by sampling x vertical overlap)"""
    h = foot_overlap(gp, gf); zo = max(0.0, min(gp["z1"], gf["z1"]) - max(gp["z0"], gf["z0"])) / max(gp["z1"] - gp["z0"], 1e-6); return h * zo


def person_counts(objs, fids, unit=1.0):
    """person-frames with > 30 % of the person volume inside a furniture box; and 'buried' person-frames: footprint overlap with a seat-type box > 30 %
       and less than 0.3 m of the person sticking out above that box"""
    F = [(o, box_geom(o["boxes"][0])) for _, o, _ in static_list(objs, True)] if True else []
    seats = [(o, g) for o, g in F if any(k in str(o.get("category", "")) for k in SEATS)]
    nv = nb = npf = 0
    for o in objs:
        if not is_person(o) or "boxes" not in o: continue
        for f, b in frame_boxes(o, fids).items():
            gp = box_geom(b); npf += 1
            if any(vol_overlap(gp, g) > OVL for _, g in F): nv += 1
            if any(foot_overlap(gp, g) > OVL and (gp["z1"] - g["z1"]) < 0.5 * (gp["z1"] - gp["z0"]) - 1e-6 for _, g in seats): nb += 1
    return dict(person_frames=npf, vol_overlap_gt30=nv, buried_in_seat=nb)


def wall_pts(objs):
    W = [np.asarray(o["poly"], float)[:, :2] for o in objs if o.get("category") == "wall" and "poly" in o]
    dirs = []
    for p in W:
        e = p[1] - p[0] if np.linalg.norm(p[1] - p[0]) >= np.linalg.norm(p[2] - p[1]) else p[2] - p[1]; dirs.append(np.degrees(np.arctan2(e[1], e[0])) % 180)
    two = any(min(abs(a - b), 180 - abs(a - b)) > 30 for a in dirs for b in dirs)
    return W, two


def extent_polys(objs, cams):
    """everything that is certainly inside the home: wall slabs, kept furniture footprints, camera path, people -> one grown convex hull (0.3 m)"""
    P = [cams[:, :2]]
    W, _ = wall_pts(objs); P += W
    for o in objs:
        if "boxes" in o and o["boxes"] and o.get("category") not in ("floor", "ceiling"):
            for b in o["boxes"][:1]: P.append(corners(box_geom(b)))
    return hull_grow(np.concatenate(P), 0.3)


def floor_poly(objs):
    for o in objs:
        if o.get("category") == "floor" and "poly" in o: return np.asarray(o["poly"], float)
    return None


def counts(sc, fps, zf=None):
    objs = sc["objects"]; fids = [int(f["frame"]) for f in sc["frames"]]; fpos = {f: k for k, f in enumerate(fids)}
    cams = np.array([f["c2w"] for f in sc["frames"]], float)[:, :3, 3]
    fp = floor_poly(objs); zf = float(fp[0][2]) if zf is None else zf
    hits, loose = r1_detect(objs, cams[:, :2], fids, fpos, zf, fps)
    pc = person_counts(objs, fids)
    a, out = raster_area(fp[:, :2], [extent_polys(objs, cams)])
    return dict(r1_delete=[dict((k, v) for k, v in h.items() if k != "idx") for h in hits], r1_penetrated_any_height=len(loose),
                **pc, floor_m2=round(a, 2), floor_outside_extent_m2=round(out, 2), floor_outside_frac=round(out / max(a, 1e-6), 3), floor_z=zf)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["fix", "count", "gold"]); ap.add_argument("--scene", required=True); ap.add_argument("--out", default="")
    ap.add_argument("--fps", type=float, default=15.0); ap.add_argument("--unit", type=float, default=1.0)
    ap.add_argument("--r2", choices=["v1", "v2"], default="v1")  # v2 seat = floor + min(0.45, 0.45 h) (bed min(0.5, h)), then raised only to half visible
    a = ap.parse_args(); sc = json.load(open(a.scene))
    if a.cmd == "count": print(json.dumps(counts(sc, a.fps))); sys.exit(0)
    if a.cmd == "gold":
        objs = sc["objects"]; fids = [int(f["frame"]) for f in sc["frames"]]; fpos = {f: k for k, f in enumerate(fids)}
        cams = np.array([f["c2w"] for f in sc["frames"]], float)[:, :3, 3]
        fl = [np.asarray(o["poly"], float)[:, 2].min() for o in objs if o.get("category") == "floor" and "poly" in o]
        zf = float(np.median(fl)) if fl else float(np.median(cams[:, 2]) - 1.55 / a.unit)
        hits, loose = r1_detect(objs, cams[:, :2], fids, fpos, zf, a.fps, unit=a.unit, model=False)
        print(json.dumps(dict(n_static=len(static_list(objs, False)), floor_z=zf, floor_from_poly=bool(fl), r1_delete=[dict((k, v) for k, v in h.items() if k != "idx") for h in hits],
                              penetrated_any_height=[dict((k, v) for k, v in h.items() if k != "idx") for h in loose])))
        sys.exit(0)
    before = counts(sc, a.fps); objs = sc["objects"]; fids = [int(f["frame"]) for f in sc["frames"]]; fpos = {f: k for k, f in enumerate(fids)}
    cams = np.array([f["c2w"] for f in sc["frames"]], float)[:, :3, 3]; zf = before["floor_z"]
    # R1
    hits, _ = r1_detect(objs, cams[:, :2], fids, fpos, zf, a.fps); drop = {h["idx"] for h in hits}
    objs = [o for i, o in enumerate(objs) if i not in drop]
    # R2
    seat_objs = [(o, box_geom(o["boxes"][0])) for _, o, _ in static_list(objs, True) if any(k in str(o.get("category", "")) for k in SEATS)]; n2 = 0; n2p = set(); n2half = 0
    for o in objs:
        if not is_person(o) or "boxes" not in o: continue
        for b in o["boxes"]:
            gp = box_geom(b); hz = gp["z1"] - gp["z0"]; ov = [(o2, g) for o2, g in seat_objs if foot_overlap(gp, g) > OVL]
            if not ov: continue
            if a.r2 == "v2":
                # seat height = floor + min(0.45 m, 45 % of the box height) (bed: floor + min(0.5 m, box height)); then raised only as far as
                # needed so that half of the person is above the drawn box
                def seat2(o2, g):
                    hb = g["z1"] - zf; return zf + (min(0.5, hb) if "bed" in str(o2.get("category", "")) else min(0.45, 0.45 * hb))
                z_seat = max(seat2(o2, g) for o2, g in ov); z_half = max(g["z1"] - 0.5 * hz for _, g in ov); z0 = max(z_seat, z_half); n2half += int(z_half > z_seat)
            else: z0 = max(max(seat_surface(g), g["z1"] - 0.5 * hz) for _, g in ov)
            c = list(b["center"]); c[2] = float(z0 + hz / 2); b["center"] = c; b["seated_r67"] = round(float(z0 - zf), 3); n2 += 1; n2p.add(o["id"])
    # R3
    W, two = wall_pts(objs); room = len(W) >= 3 and two
    if room: H = hull_grow(np.concatenate(W + [cams[:, :2]]), 0.3); src = "walls+camera hull grown 0.3 m"
    else:
        P = [cams[:, :2]] + [corners(box_geom(o["boxes"][0])) for o in objs if "boxes" in o and o["boxes"] and o.get("category") not in ("floor", "ceiling", "tree")]
        H = hull_grow(np.concatenate(P), 1.0); src = "camera+people+furniture hull grown 1.0 m (walls do not form a room)"
    for o in objs:
        if o.get("category") == "floor" and "poly" in o:
            o["poly"] = [[float(x), float(y), zf] for x, y in H]; o["source"] = "r67 R3: " + src
    sc["objects"] = objs; sc["rules_r67"] = dict(R1_deleted=[dict((k, v) for k, v in h.items() if k != "idx") for h in hits], R2_person_boxes_seated=n2, R2_people=sorted(n2p), R2_version=a.r2, R2_raised_for_half_visible=n2half, R3_floor=src)
    after = counts(sc, a.fps, zf=zf)
    json.dump(sc, open(a.out, "w")); json.dump(dict(before=before, after=after, rules=sc["rules_r67"]), open(a.out + ".stats.json", "w"), indent=1)
    print("R67 R1 deleted %d %s | R2 seated boxes %d people %d | R3 %s | floor outside %.3f -> %.3f | vol>30%% %d -> %d | buried %d -> %d" % (
        len(hits), [h["category"] for h in hits], n2, len(n2p), "room" if room else "fallback", before["floor_outside_frac"], after["floor_outside_frac"],
        before["vol_overlap_gt30"], after["vol_overlap_gt30"], before["buried_in_seat"], after["buried_in_seat"]), flush=True)

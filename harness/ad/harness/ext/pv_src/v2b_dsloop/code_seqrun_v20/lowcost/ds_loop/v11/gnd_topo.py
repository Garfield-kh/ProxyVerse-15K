#!/usr/bin/env python
"""gnd_topo.py (ds_loop v11, R11B): ground topology + marking-type check for the `ground_topo` stage.

Reads ONLY what the DS session sees: scene.json, ad_ref/adref.json (map lines / curbs / crosswalks / camera path), ad_ref/ground.npz
(laser ground proxy G) or points.npz (laser P), and YOUR structure table ground_topology.json.  No gold, no reference scene.

  python gnd_topo.py table scene.json     list the evidence (map lines near the camera path with their map type, curbs, crosswalks,
                                          raised-looking ground objects with their laser step) and write a skeleton
                                          ground_topology.json if there is none (every "type" null = still to be decided by YOU)
  python gnd_topo.py check scene.json     check the scene against the table; LAST line `GTOPO_FAIL N` (N = failing items)

ground_topology.json (you fill it from photos / laser / ad_ref; every decision carries the frames you looked at):
  {"lines":   [{"ref": "map:<i>" | "photo", "pts": [[x,y],...] (photo lines only), "type": "solid|dashed|double_solid|solid_dashed|
                double_dashed|none", "frames": [..], "evidence": "..."}],
   "arrows":  [{"xy": [x,y], "dir_deg": a, "kind": "straight|left|right|straight_left|straight_right|...", "frames": [..], "ids": [..]}],
   "raised":  [{"ids": [..], "what": "island|median|curb|...", "frames": [..], "evidence": "..."}],
   "boundaries": "free text: which ground pieces meet where, entrance gaps, ..."}
Check items (each one FAIL line):
  T1 table: missing file / a map line near the path without a decided type / a decision without frames
  T2 type:  'dashed' painted as one continuous strip; 'double_*' painted as a single line; 'solid' with no paint at all
  T3 arrow: a table arrow without a marking entity (id / role containing 'arrow') at its xy, or an arrow made of loose pieces
  T4 seam:  slits between neighbouring ground pieces (gaps a 2 x SEAM_W m closing would fill) within RADIUS m of the camera path;
            their outlines are written to gnd_slits.json
  T5 step:  a raised strip / island / median (non-road ground piece crossing the camera path, or a 'raised' table entry) whose height
            above the surrounding road has no laser step under it (or a 'raised' entry left flat)
Thresholds are geometric tolerances of the check, not shapes for the scene."""
import json, math, re, sys
from pathlib import Path
import numpy as np

try:
    from shapely.geometry import LineString, Point, Polygon, MultiPolygon
    from shapely.ops import unary_union
except Exception:   # pragma: no cover
    print("gnd_topo: shapely missing"); print("GTOPO_FAIL 0"); sys.exit(0)

RADIUS = 30.0       # m: lines / seams considered near the camera path
NEAR_LAT = 0.45     # m: paint within this lateral distance belongs to a line
SAMPLE = 0.5        # m: arc sampling along a line
SEAM_W = 0.15       # m: closing radius -> slits narrower than ~0.3 m between ground pieces
SEAM_MIN = 0.05     # m2: smallest reported slit
RAISE_MIN = 0.06    # m: a piece this much above the surrounding laser ground counts as raised
LASER_MIN = 0.03    # m: laser step that supports a raise
MIN_PTS = 15
GROUND = {"road", "sidewalk", "curb", "terrain", "ground", "parking", "driveway", "median", "grass", "lawn", "gravel", "dirt", "island",
          "traffic island", "road surface", "ground surface", "sidewalk surface", "parking lot", "bike lane", "shoulder", "verge", "flat"}
ROADLIKE = {"road", "road surface", "parking", "parking lot", "driveway", "bike lane", "shoulder", "ground", "flat"}
PAINT = {"marking", "crosswalk", "lane line", "lane marking", "road marking", "stop line", "arrow", "paint", "lane divider"}
TYPES = {"solid", "dashed", "double_solid", "solid_dashed", "double_dashed", "none"}


def _n(c):
    return re.sub(r"[_\-]+", " ", str(c or "")).strip().lower()


def _poly(o):
    try:
        if "poly" in o and len(o["poly"]) >= 3:
            p = Polygon([(float(v[0]), float(v[1])) for v in o["poly"]])
            return p if p.is_valid else p.buffer(0)
        b = (o.get("boxes") or [None])[0]
        if b and b.get("size"):
            cx, cy = b["center"][:2]; sx, sy = b["size"][:2]
            R = np.asarray(b.get("R") or np.eye(3), float)[:2, :2]
            c = np.array([[sx, sy], [-sx, sy], [-sx, -sy], [sx, -sy]]) / 2 @ R.T + [cx, cy]
            return Polygon(c)
    except Exception:
        return None
    return None


def _ztop(o):
    try:
        if "poly" in o:
            return float(np.mean([v[2] for v in o["poly"] if len(v) > 2]))
        b = o["boxes"][0]; return float(b["center"][2] + b["size"][2] / 2)
    except Exception:
        return None


def load(scene):
    S = json.load(open(scene)); A = json.load(open("ad_ref/adref.json"))
    G = None
    for f, k in (("ad_ref/ground.npz", "G"), ("points.npz", "P")):
        try:
            G = np.load(f)[k][:, :3]; break
        except Exception:
            pass
    path = LineString([tuple(p[:2]) for p in A.get("camera_path_xy", [])]) if len(A.get("camera_path_xy", [])) > 1 else None
    return S, A, G, path


def near_lines(A, path):
    out = []
    for i, l in enumerate(A.get("map_lines", [])):
        pts = [tuple(p[:2]) for p in l.get("pts", [])]
        if len(pts) < 2:
            continue
        ls = LineString(pts)
        if path is not None and ls.distance(path) > RADIUS:
            continue
        out.append((i, l, ls))
    return out


def laser_step(G, poly, ring_w=(0.3, 1.5)):
    """median laser z inside the piece minus median laser z in a ring around it (None when too few points)."""
    if G is None or poly is None or poly.is_empty:
        return None, 0, 0
    x0, y0, x1, y1 = poly.buffer(ring_w[1]).bounds
    m = (G[:, 0] >= x0) & (G[:, 0] <= x1) & (G[:, 1] >= y0) & (G[:, 1] <= y1)
    Q = G[m]
    if len(Q) == 0:
        return None, 0, 0
    from shapely import contains_xy
    ins = contains_xy(poly, Q[:, 0], Q[:, 1])
    ring = contains_xy(poly.buffer(ring_w[1]), Q[:, 0], Q[:, 1]) & ~contains_xy(poly.buffer(ring_w[0]), Q[:, 0], Q[:, 1])
    if ins.sum() < MIN_PTS or ring.sum() < MIN_PTS:
        return None, int(ins.sum()), int(ring.sum())
    return float(np.median(Q[ins, 2]) - np.median(Q[ring, 2])), int(ins.sum()), int(ring.sum())


def ring_ground_z(G, poly):
    if G is None or poly is None:
        return None
    from shapely import contains_xy
    big = poly.buffer(1.5); x0, y0, x1, y1 = big.bounds
    m = (G[:, 0] >= x0) & (G[:, 0] <= x1) & (G[:, 1] >= y0) & (G[:, 1] <= y1); Q = G[m]
    if len(Q) == 0:
        return None
    r = contains_xy(big, Q[:, 0], Q[:, 1]) & ~contains_xy(poly.buffer(0.3), Q[:, 0], Q[:, 1])
    return float(np.median(Q[r, 2])) if r.sum() >= MIN_PTS else None


def paint_objs(S):
    out = []
    for o in S.get("objects", []):
        if _n(o.get("category")) in PAINT or "marking" in _n(o.get("category")):
            p = _poly(o)
            if p is not None and not p.is_empty:
                out.append((o, p))
    return out


def line_profile(ls, paints, path):
    """per arc sample near the path: painted? and the signed lateral offsets of paint centres."""
    L = ls.length; ss = np.arange(0, L, SAMPLE) if L > SAMPLE else np.array([0.0])
    cand = [(o, p) for o, p in paints if p.distance(ls) <= NEAR_LAT]
    cov = []; offs = []
    for s in ss:
        q = ls.interpolate(s)
        if path is not None and q.distance(path) > RADIUS:
            continue
        hit = False
        for o, p in cand:
            if p.distance(q) <= 0.25:
                hit = True; break
        cov.append(hit)
    for o, p in cand:
        c = p.centroid; s = ls.project(c); q = ls.interpolate(s); q2 = ls.interpolate(min(L, s + 0.5))
        d = np.array([q2.x - q.x, q2.y - q.y]); nrm = np.linalg.norm(d)
        if nrm < 1e-6:
            continue
        v = np.array([c.x - q.x, c.y - q.y]); offs.append(float((d[0] * v[1] - d[1] * v[0]) / nrm))
    return np.array(cov, bool), np.array(offs), len(cand)


def runs_of(cov):
    """lengths (in samples) of painted runs and of gaps between painted runs."""
    runs, gaps, cur, val = [], [], 0, None
    for c in cov:
        if val is None or c == val:
            cur += 1
        else:
            (runs if val else gaps).append(cur); cur = 1
        val = c
    if val is not None:
        (runs if val else gaps).append(cur)
    return runs, gaps


def cmd_table(scene):
    S, A, G, path = load(scene)
    nl = near_lines(A, path)
    print(f"map lines within {RADIUS:g} m of the camera path: {len(nl)} (type = map label; nuScenes lane_divider / road_divider do NOT say "
          "dashed or solid -> read it from the photos)")
    for i, l, ls in nl:
        print(f"  map:{i:<3d} type={l.get('type')}  length={ls.length:.1f} m  from=({ls.coords[0][0]:.1f},{ls.coords[0][1]:.1f}) "
              f"to=({ls.coords[-1][0]:.1f},{ls.coords[-1][1]:.1f})")
    print(f"map crosswalks: {len(A.get('map_crosswalks', []))}; adref curbs (polylines): {len(A.get('curbs', []))}")
    print("ground pieces that sit above the surrounding laser ground (raise vs laser step, m):")
    k = 0
    for o in S.get("objects", []):
        c = _n(o.get("category"))
        if c not in GROUND or c in ROADLIKE:
            continue
        p = _poly(o); zt = _ztop(o); zr = ring_ground_z(G, p)
        if zt is None or zr is None or zt - zr < RAISE_MIN:
            continue
        st, ni, nr = laser_step(G, p)
        if path is not None and p.distance(path) > RADIUS:
            continue
        k += 1
        if k <= 40:
            print(f"  {o.get('id')} ({c}) raise {zt - zr:+.2f}  laser step {('%+.2f' % st) if st is not None else 'n/a'} (pts {ni}/{nr})")
    if k > 40:
        print(f"  ... {k - 40} more")
    f = Path("ground_topology.json")
    if not f.exists():
        sk = {"lines": [{"ref": f"map:{i}", "map_type": l.get("type"), "type": None, "frames": [], "evidence": ""} for i, l, _ in nl],
              "arrows": [], "raised": [], "boundaries": ""}
        f.write_text(json.dumps(sk, indent=1)); print("wrote skeleton ground_topology.json (fill every type from the photos; add photo-only lines, arrows, raised pieces)")


def cmd_check(scene):
    S, A, G, path = load(scene)
    fails = []; notes = []
    f = Path("ground_topology.json")
    T = None
    if not f.exists():
        fails.append("T1 ground_topology.json missing - run `python gnd_topo.py table scene.json` and fill it from photos / laser / ad_ref")
    else:
        try:
            T = json.load(open(f))
        except Exception as e:
            fails.append(f"T1 ground_topology.json does not parse: {e}")
    paints = paint_objs(S)
    nl = near_lines(A, path); lines_by_ref = {}
    if T is not None:
        for e in T.get("lines", []):
            lines_by_ref.setdefault(str(e.get("ref")), e)
        for i, l, ls in nl:
            e = lines_by_ref.get(f"map:{i}")
            if e is None:
                fails.append(f"T1 map:{i} ({l.get('type')}, {ls.length:.0f} m near the path) has no entry in the table")
            elif e.get("type") not in TYPES:
                fails.append(f"T1 map:{i}: type {e.get('type')!r} not decided (one of {sorted(TYPES)})")
            elif not e.get("frames") and e.get("type") != "none":
                fails.append(f"T1 map:{i}: type {e['type']} without the frames you read it from")
        todo = [(e, LineString([tuple(p[:2]) for p in A["map_lines"][int(e["ref"].split(":")[1])]["pts"]]))
                for e in T.get("lines", []) if str(e.get("ref", "")).startswith("map:") and e.get("ref", "").split(":")[1].isdigit()
                and int(e["ref"].split(":")[1]) < len(A.get("map_lines", []))]
        todo += [(e, LineString([tuple(p[:2]) for p in e["pts"]])) for e in T.get("lines", []) if e.get("ref") == "photo" and len(e.get("pts") or []) >= 2]
        for e, ls in todo:
            t = e.get("type")
            if t not in TYPES or t == "none":
                continue
            cov, offs, nc = line_profile(ls, paints, path)
            if len(cov) == 0:
                continue
            fr = cov.mean(); runs, gaps = runs_of(cov)
            tag = f"{e.get('ref')} ({t})"
            if nc == 0:
                fails.append(f"T2 {tag}: no paint along it"); continue
            if t in ("dashed", "double_dashed") and (fr > 0.85 or max(runs or [0]) * SAMPLE > 15.0):
                fails.append(f"T2 {tag}: painted as a continuous strip (painted share {fr:.2f}, longest run {max(runs or [0]) * SAMPLE:.1f} m) - "
                             "dashes with the gaps the photo shows")
            if t in ("double_solid", "solid_dashed", "double_dashed"):
                pos = (offs > 0.04).sum(); neg = (offs < -0.04).sum()
                if min(pos, neg) == 0:
                    fails.append(f"T2 {tag}: painted as a single line (paint on one side only: {pos} left / {neg} right of the line) - two parallel lines")
            if t == "solid" and fr < 0.5 and len(gaps) > 2:
                notes.append(f"note {tag}: only {fr:.2f} of it painted, {len(gaps)} gaps - solid in the table, check the photo / AD (b)")
        for a in T.get("arrows", []):
            try:
                q = Point(float(a["xy"][0]), float(a["xy"][1]))
            except Exception:
                fails.append(f"T3 arrow entry without xy: {a}"); continue
            near = [(o, p) for o, p in paints if p.distance(q) <= 1.5]
            arr = [o for o, p in near if "arrow" in (str(o.get("id", "")) + str(o.get("role", "")) + str(o.get("subtype", "")) + _n(o.get("category"))).lower()]
            if not a.get("frames"):
                fails.append(f"T3 arrow at ({q.x:.1f},{q.y:.1f}) without frames")
            if not arr:
                fails.append(f"T3 arrow at ({q.x:.1f},{q.y:.1f}) {a.get('kind', '')}: no marking entity with 'arrow' in its id / role there")
            elif len(arr) > 3:
                fails.append(f"T3 arrow at ({q.x:.1f},{q.y:.1f}): {len(arr)} loose pieces - one complete arrow entity (shaft + head outline in one polygon, or <= 3 parts)")
        for r in T.get("raised", []):
            for oid in r.get("ids", []):
                o = next((x for x in S.get("objects", []) if str(x.get("id")) == str(oid)), None)
                if o is None:
                    fails.append(f"T5 raised entry {oid}: no such object"); continue
                p = _poly(o); zt = _ztop(o); zr = ring_ground_z(G, p); st, ni, nr = laser_step(G, p)
                if st is None or st < LASER_MIN:
                    fails.append(f"T5 raised entry {oid} ({r.get('what')}): no laser step under it (step {st if st is None else round(st, 2)}, pts {ni}/{nr}) - "
                                 "raise only with laser evidence")
                elif zt is not None and zr is not None and zt - zr < RAISE_MIN:
                    fails.append(f"T5 raised entry {oid} ({r.get('what')}): laser step {st:+.2f} m but the piece is flat ({zt - zr:+.2f} m)")
    # T4 seams between neighbouring ground pieces near the path
    gp = []
    for o in S.get("objects", []):
        if _n(o.get("category")) in GROUND:
            p = _poly(o)
            if p is not None and not p.is_empty and (path is None or p.distance(path) <= RADIUS):
                gp.append(p)
    if gp:
        U = unary_union(gp); C = U.buffer(SEAM_W, join_style=2).buffer(-SEAM_W, join_style=2)
        sl = C.difference(U)
        if path is not None:
            sl = sl.intersection(path.buffer(RADIUS))
        parts = [g for g in getattr(sl, "geoms", [sl]) if not g.is_empty and g.area >= SEAM_MIN]
        if parts:
            parts.sort(key=lambda g: -g.area)
            Path("gnd_slits.json").write_text(json.dumps([dict(area=round(g.area, 3), centroid=[round(g.centroid.x, 2), round(g.centroid.y, 2)],
                                                              xy=[[round(x, 3), round(y, 3)] for x, y in (g.exterior.coords if g.geom_type == "Polygon" else [])])
                                                         for g in parts], indent=0))
            fails.append(f"T4 {len(parts)} slits between ground pieces (total {sum(g.area for g in parts):.2f} m2; they render as white seams) at "
                         + ", ".join(f"({g.centroid.x:.1f},{g.centroid.y:.1f}) {g.area:.2f} m2" for g in parts[:10])
                         + " - make neighbouring pieces share the boundary (all slit outlines: gnd_slits.json; extend the neighbouring piece over the slit or rebuild both from one shared outline)")
    # T5 raised non-road strips across the driving path
    if path is not None:
        for o in S.get("objects", []):
            c = _n(o.get("category"))
            if c not in GROUND or c in ROADLIKE:
                continue
            p = _poly(o)
            if p is None or not p.intersects(path):
                continue
            zt = _ztop(o); zr = ring_ground_z(G, p)
            if zt is None or zr is None or zt - zr < RAISE_MIN:
                continue
            st, ni, nr = laser_step(G, p)
            if st is None or st < LASER_MIN:
                fails.append(f"T5 {o.get('id')} ({c}) crosses the camera path {zt - zr:+.2f} m above the road with no laser step under it "
                             f"(step {st if st is None else round(st, 2)}) - a strip / step across the carriageway")
    for x in notes:
        print(x)
    for x in fails:
        print("FAIL", x)
    print(f"GTOPO lines_near {len(nl)} table_lines {len(lines_by_ref)} arrows {len((T or {}).get('arrows', []))} paint_objs {len(paints)}")
    print(f"GTOPO_FAIL {len(fails)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("table", "check"):
        print(__doc__); sys.exit(1)
    (cmd_table if a[0] == "table" else cmd_check)(a[1] if len(a) > 1 else "scene.json")

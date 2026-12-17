#!/usr/bin/env python
"""bld_vol_check.py (ds_loop v8, R8V): THIN BUILDING FACADES near the camera path - every building must be ONE closed volume
(a poly+height prism with a real footprint), not a 0.1-0.5 m facade plate.

Uses ONLY the scene.json being checked and its cameras (cameras.json in the cwd, else scene.json frames[*].c2w). No gold, no LiDAR.

A building-like element (category regex BLD / NOT_BLD as v6/slab_check.py; poly+height footprints, single boxes, or each box part of a
parts object; window panels - role 'window_panels' objects / parts with sub 'window_panel' - are ignored) is a THIN FACADE when
  * its footprint min-area rectangle has short side w < 1.0 m (THIN_W), long side L > 2 w, and height h >= 2.6 m (WALL_H = the
    astra_lib.building.facade_object wall / building split from teacher's waymo_11392.. build_buildings.py; lower thin pieces are
    garden walls / parapets and are not counted);
  * it lies within 60 m (NEAR_M) of the camera path (polyline of the camera centres, BEV distance to the footprint);
  * it is NOT closed into a volume: no non-thin building element (w >= 1.0 m) within 1.0 m (GAP, as slab_check) AND it is not part of
    a closed ring of thin plates (a connected set of >= 3 plates touching within GAP, >= 2 directions > 30 deg apart, both ends of every
    plate touching another plate of the set).
Flagged plates are grouped (union-find): adjacent (rect gap <= GAP) or collinear (|cos| > 0.995, lateral offset <= 0.8 m, along gap
<= 3 m = astra_lib.building.merge_collinear, teacher waymo_9985.. build_objects.py).  Per group the tool prints the ids and a suggested
merged footprint: collinear group -> front wall line a->b + the side away from the cameras (depth: merge_facades_to_prism picks it from
evidence, else the 4.0 m gold-calibrated minimum of v6/slab_calib.md); multi-direction group -> min-area rectangle of all corners.

  python bld_vol_check.py [scene.json] [--cams cameras.json] [--near 60] [--json]     LAST line `THIN_NEAR N` (N = thin plates)
Fix: AL.building.merge_facades_to_prism(objects, [ids of one group]) (or building_prism with your own measured footprint)."""
import json, os, re, sys
import numpy as np

BLD = re.compile(r"build|facade|wall|farbld|tower|skyscraper|house|skyline", re.I)
NOT_BLD = re.compile(r"fence|barrier|guard|rail|curb|retaining_low", re.I)
THIN_W, WALL_H, NEAR_M, GAP, CORNER_DEG = 1.0, 2.6, 60.0, 1.0, 30.0
COL_COS, COL_OFF, COL_GAP = 0.995, 0.8, 3.0


def _hull(P):
    P = sorted(set(map(tuple, np.round(np.asarray(P, float), 4))))
    if len(P) < 3:
        return np.array(P)
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def min_rect(xy):
    """min-area rectangle -> (L long, w short, unit long axis u, centre c, 4 corners) (same as v6/slab_check.min_rect)."""
    H = _hull(xy)
    if len(H) < 3:
        if len(H) == 2:
            d = H[1] - H[0]; L = float(np.linalg.norm(d)); u = d / max(L, 1e-9); c = H.mean(0)
            return L, 0.0, u, c, np.array([H[0], H[1], H[1], H[0]])
        c = np.asarray(xy, float).mean(0)
        return 0.0, 0.0, np.array([1.0, 0.0]), c, np.array([c] * 4)
    best = None
    for i in range(len(H)):
        e = H[(i + 1) % len(H)] - H[i]; n = np.linalg.norm(e)
        if n < 1e-9: continue
        u = e / n; v = np.array([-u[1], u[0]]); a = H @ u; b = H @ v
        A = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or A < best[0]:
            best = (A, u, v, a.min(), a.max(), b.min(), b.max())
    _, u, v, a0, a1, b0, b1 = best
    cor = np.array([u * a0 + v * b0, u * a1 + v * b0, u * a1 + v * b1, u * a0 + v * b1])
    c = cor.mean(0); la, lb = a1 - a0, b1 - b0
    return (la, lb, u, c, cor) if la >= lb else (lb, la, v, c, cor)


def is_window(o, part=None):
    if part is not None:
        return part.get("sub") == "window_panel" or part.get("role") == "opening"
    return o.get("role") == "window_panels" or str(o.get("category", "")).lower() in ("window", "window_panel")


def elements(scene):
    """building-like solids -> list of dict(id, obj, cat, xy (n,2), z0, h)."""
    out = []
    for o in scene.get("objects", []):
        cat = str(o.get("category", ""))
        if not BLD.search(cat) or NOT_BLD.search(cat) or o.get("kind") in ("dynamic", "human") or is_window(o):
            continue
        if o.get("poly") is not None:
            p = np.asarray(o["poly"], float); h = o.get("height", o.get("thickness"))
            if p.ndim == 2 and len(p) >= 2 and h is not None:
                out.append(dict(id=str(o.get("id")), obj=str(o.get("id")), cat=cat, xy=p[:, :2], z0=float(p[:, 2].min()), h=float(h)))
            continue
        boxes = [b for b in (o.get("parts") or [b for b in (o.get("boxes") or []) if b.get("frame", -1) in (-1, None)]) if not is_window(o, b)]
        for k, b in enumerate(boxes):
            if b.get("shape", "box") != "box" or "size" not in b:
                continue
            c = np.array(b["center"], float); s = np.array(b["size"], float) / 2; R = np.array(b.get("R") or np.eye(3), float)
            X = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s @ R.T + c
            out.append(dict(id=str(o.get("id")) if len(boxes) == 1 else f"{o.get('id')}#{k}", obj=str(o.get("id")), cat=cat, xy=X[:, :2],
                            z0=float(X[:, 2].min()), h=float(X[:, 2].max() - X[:, 2].min())))
    return out


def cam_centres(scene, cams_path=None):
    for p in ([cams_path] if cams_path else []) + ["cameras.json"]:
        if p and os.path.exists(p):
            try:
                cj = json.load(open(p)); fr = cj.get("frames", cj) if isinstance(cj, dict) else cj
                fr = sorted(fr, key=lambda f: f.get("frame", 0)) if isinstance(fr, list) else fr
                C = [np.asarray(f["c2w"], float)[:3, 3] for f in fr if f.get("c2w") is not None]
                if C: return np.array(C)
            except Exception:
                pass
    C = [np.asarray(f["c2w"], float)[:3, 3] for f in scene.get("frames", []) if isinstance(f, dict) and f.get("c2w") is not None]
    return np.array(C) if C else np.zeros((0, 3))


def _seg_dist(P, A, B):
    """distance of points P (n,2) to segment A-B."""
    d = B - A; L2 = float(d @ d)
    t = np.clip(((P - A) @ d) / L2, 0, 1) if L2 > 1e-12 else np.zeros(len(P))
    return np.linalg.norm(P - (A + t[:, None] * d), axis=1)


def path_dist(cor, C2):
    """BEV distance from a footprint (corners) to the camera polyline (vertex-to-segment both ways; inside -> 0)."""
    if len(C2) == 1:
        return float(np.min(np.linalg.norm(cor - C2[0], axis=1)))
    best = np.inf
    for i in range(len(C2) - 1):
        best = min(best, float(_seg_dist(cor, C2[i], C2[i + 1]).min()))
    for j in range(len(cor)):
        best = min(best, float(_seg_dist(C2, cor[j], cor[(j + 1) % len(cor)]).min()))
    return best


def rect_gap(A, B):
    try:
        from shapely.geometry import Polygon
        return float(Polygon(A).buffer(0).distance(Polygon(B).buffer(0)))
    except Exception:
        d = min(float(_seg_dist(A, B[j], B[(j + 1) % len(B)]).min()) for j in range(len(B)))
        return min(d, min(float(_seg_dist(B, A[j], A[(j + 1) % len(A)]).min()) for j in range(len(A))))


def _ends(e):
    """centre-line end points of a plate."""
    return e["c"] - e["u"] * e["L"] / 2, e["c"] + e["u"] * e["L"] / 2


def _collinear(e, f):
    if abs(float(e["u"] @ f["u"])) < COL_COS:
        return False
    n = np.array([-e["u"][1], e["u"][0]]); fa, fb = _ends(f)
    if max(abs(float((fa - e["c"]) @ n)), abs(float((fb - e["c"]) @ n))) > COL_OFF:
        return False
    ta, tb = sorted([float((fa - e["c"]) @ e["u"]), float((fb - e["c"]) @ e["u"])])
    return not (ta > e["L"] / 2 + COL_GAP or tb < -e["L"] / 2 - COL_GAP)


def analyse(scene, cams_path=None, near=NEAR_M):
    C = cam_centres(scene, cams_path)
    if len(C) == 0:
        return None
    C2 = C[:, :2]
    els = elements(scene)
    for e in els:
        L, w, u, c, cor = min_rect(e["xy"]); e.update(L=L, w=w, u=u, c=c, cor=cor)
        e["thin"] = bool(w < THIN_W and e["h"] >= WALL_H and L > 2 * w and L >= THIN_W)
    thin = [e for e in els if e["thin"]]
    solid = [e for e in els if e["w"] >= THIN_W]
    for e in thin:
        e["dist"] = path_dist(e["cor"], C2)
    near_thin = [e for e in thin if e["dist"] <= near]
    # (1) next to a solid -> skin of a volume
    for e in near_thin:
        e["support"] = None
        for f in solid:
            if f["obj"] == e["obj"] and f["id"] == e["id"]:
                continue
            if np.linalg.norm(f["c"] - e["c"]) > (f["L"] + e["L"]) / 2 + GAP + 1:
                continue
            if rect_gap(e["cor"], f["cor"]) <= GAP:
                e["support"] = f"solid {f['id']}"; break
    # (2) closed rings of thin plates (all thin plates, near or not, can close a ring)
    n = len(thin); adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(thin[i]["c"] - thin[j]["c"]) > (thin[i]["L"] + thin[j]["L"]) / 2 + GAP + 1:
                continue
            if rect_gap(thin[i]["cor"], thin[j]["cor"]) <= GAP:
                adj[i].append(j); adj[j].append(i)
    comp = [-1] * n; k = 0
    for i in range(n):
        if comp[i] >= 0: continue
        st = [i]; comp[i] = k
        while st:
            a = st.pop()
            for b in adj[a]:
                if comp[b] < 0: comp[b] = k; st.append(b)
        k += 1
    ring = set()
    for c_ in range(k):
        mem = [i for i in range(n) if comp[i] == c_]
        if len(mem) < 3:
            continue
        angs = [np.degrees(np.arctan2(thin[i]["u"][1], thin[i]["u"][0])) % 180 for i in mem]
        spread = max(min(abs(a - b), 180 - abs(a - b)) for a in angs for b in angs)
        if spread <= CORNER_DEG:
            continue
        ok = True
        for i in mem:
            for p in _ends(thin[i]):
                if not any(rect_gap(np.array([p, p + 1e-3, p + [0, 1e-3]]), thin[j]["cor"]) <= GAP for j in adj[i]):
                    ok = False; break
            if not ok: break
        if ok:
            ring.update(thin[i]["id"] for i in mem)
    flagged = [e for e in near_thin if not e["support"] and e["id"] not in ring]
    # groups: adjacent or collinear
    m = len(flagged); par = list(range(m))
    def fd(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for i in range(m):
        for j in range(i + 1, m):
            e, f = flagged[i], flagged[j]
            if np.linalg.norm(e["c"] - f["c"]) > (e["L"] + f["L"]) / 2 + COL_GAP + 1:
                continue
            if rect_gap(e["cor"], f["cor"]) <= GAP or _collinear(e, f) or _collinear(f, e):
                par[fd(i)] = fd(j)
    groups = {}
    for i in range(m):
        groups.setdefault(fd(i), []).append(flagged[i])
    rows = []
    for g in sorted(groups.values(), key=lambda g: min(e["dist"] for e in g)):
        P = np.vstack([e["cor"] for e in g])
        z0 = min(e["z0"] for e in g); top = max(e["z0"] + e["h"] for e in g)
        objs = sorted({e["obj"] for e in g})
        u0 = g[0]["u"]
        col = all(abs(float(u0 @ e["u"])) >= COL_COS for e in g)
        if col:
            c = P.mean(0); t = (P - c) @ u0; a = c + u0 * t.min(); b = c + u0 * t.max()
            nrm = np.array([-u0[1], u0[0]]); ic = int(np.argmin(np.linalg.norm(C2 - c, axis=1)))
            front_off = (P - c) @ nrm
            if float((c - C2[ic]) @ nrm) < 0:
                nrm = -nrm; front_off = -front_off
            # front line = the face nearest to the cameras
            a = a + nrm * front_off.min(); b = b + nrm * front_off.min()
            sug = dict(kind="collinear", front_a=np.round(a, 2).tolist(), front_b=np.round(b, 2).tolist(), back_dir=np.round(nrm, 3).tolist(),
                       frontage=round(float(np.linalg.norm(b - a)), 2))
        else:
            L, w, u, c, cor = min_rect(P)
            sug = dict(kind="multi-direction", rect=np.round(cor, 2).tolist(), L=round(L, 2), w=round(w, 2))
        rows.append(dict(ids=[e["id"] for e in g], objects=objs, n=len(g), dist=round(min(e["dist"] for e in g), 1), z0=round(z0, 2),
                         top=round(top, 2), w=[round(float(e["w"]), 2) for e in g], suggest=sug))
    return dict(n_elements=len(els), n_thin=len(thin), n_thin_near=len(near_thin), n_supported=sum(1 for e in near_thin if e["support"]),
                n_ring=sum(1 for e in near_thin if e["id"] in ring), flagged=len(flagged), groups=rows)


def main(argv):
    as_json = "--json" in argv
    argv = [a for a in argv if a != "--json"]
    cams = None; near = NEAR_M
    if "--cams" in argv:
        k = argv.index("--cams"); cams = argv[k + 1]; del argv[k:k + 2]
    if "--near" in argv:
        k = argv.index("--near"); near = float(argv[k + 1]); del argv[k:k + 2]
    path = argv[0] if argv else "scene.json"
    r = analyse(json.load(open(path)), cams, near)
    if r is None:
        print("bld_vol_check: no cameras - skipped"); print("THIN_NEAR 0"); return 0
    print(f"bld_vol_check: {r['n_elements']} building elements; THIN FACADE = footprint short side < {THIN_W} m, h >= {WALL_H} m, within "
          f"{near:.0f} m of the camera path, not closed into a volume (no solid within {GAP} m, not in a closed ring of plates)")
    print(f"  thin plates: {r['n_thin']} total, {r['n_thin_near']} near the path; closed: {r['n_supported']} next to a solid, {r['n_ring']} in a "
          f"ring; open (flagged): {r['flagged']} in {len(r['groups'])} groups")
    for k, g in enumerate(r["groups"]):
        s = g["suggest"]
        if s["kind"] == "collinear":
            sg = (f"merge into ONE prism: front line {s['front_a']} -> {s['front_b']} ({s['frontage']} m), extend away from the cameras "
                  f"along {s['back_dir']} by an evidence depth (merge_facades_to_prism picks it; no evidence -> 4.0 m)")
        else:
            sg = f"merge into ONE prism; min-area rectangle of all corners {s['L']} x {s['w']} m: {s['rect']}"
        print(f"  G{k:02d} n={g['n']} dist {g['dist']} m z {g['z0']}..{g['top']} w={g['w']} ids={g['ids'][:12]}" + (" ..." if len(g["ids"]) > 12 else ""))
        print(f"       {sg}")
        print(f"       AL.building.merge_facades_to_prism(objects, {g['objects'][:12]})")
    if r["groups"]:
        print("  fix: every building = ONE closed volume (poly+height prism, L / concave shapes as a polygon footprint); merge the plates of a "
              "group with merge_facades_to_prism or rebuild with building_prism from a measured footprint; do not change heights")
    if as_json:
        print(json.dumps(r, default=float))
    print(f"THIN_NEAR {r['flagged']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

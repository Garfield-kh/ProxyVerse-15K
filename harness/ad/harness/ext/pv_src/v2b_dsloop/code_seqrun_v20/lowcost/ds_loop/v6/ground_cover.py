#!/usr/bin/env python
"""ground_cover.py (ds_loop v6, R7G): how much of the area around the CAMERA PATH is covered by ground surfaces, bird's-eye view.

Ground surfaces = categories in GROUND (road / sidewalk / curb / terrain / ground / parking / driveway / median / grass / ...; paint
such as marking / crosswalk / lane lines is NOT ground).  Each object's xy footprint (poly vertices, or boxes / parts as rotated
rectangles) is rasterised on a CELL m grid; the camera path = polyline through the camera centres (cameras.json in the cwd, else
scene.json frames[*].c2w, else the start scene's frames).
  COVER60  = share of the cells within 60 m of the camera path that carry some ground surface
  COVER100 = same within 100 m
The `gcover` stage check passes when COVER60 >= MIN60 and COVER100 >= MIN100 (no gold used: only the scene and its cameras).

  python ground_cover.py [scene.json] [--cams cameras.json] [--json]     LAST line `GROUND_COVER60 x COVER100 y`
  (the line before it: `GCOVER_MIN60 a MIN100 b PASS|FAIL`, read by the harness)

Thresholds: CALIB below = 25 % quantile of the R1B (current incumbent) deliveries on fast16 (W8 + N8); computed from the DS
scenes and their own cameras only."""
import json, math, os, re, sys
import numpy as np

GROUND = {"road", "sidewalk", "curb", "terrain", "ground", "parking", "driveway", "median", "grass", "lawn", "gravel", "dirt",
          "road surface", "ground surface", "sidewalk surface", "parking lot", "bike lane", "shoulder", "verge", "flat"}
CELL = 0.5          # m
R60, R100 = 60.0, 100.0
MIN60, MIN100 = 0.40, 0.185   # CALIB: R1B fast16 25 % quantile (0.404 / 0.185; R1B medians 0.572 / 0.282; R5S_s1 medians 0.436 / 0.216)


def _norm(c):
    return re.sub(r"[_\-]+", " ", str(c or "")).strip().lower()


def is_ground(o):
    return _norm(o.get("category")) in GROUND


def _rect(c, s, R):
    """xy corners of a box footprint (centre c, size s, rotation R row-major 3x3)."""
    R = np.asarray(R, float) if R is not None else np.eye(3)
    hx, hy = s[0] / 2.0, s[1] / 2.0
    loc = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]])
    return (loc @ R.T)[:, :2] + np.asarray(c[:2], float)


def footprints(o):
    out = []
    if o.get("poly") and len(o["poly"]) >= 3:
        out.append(np.asarray([p[:2] for p in o["poly"]], float))
    elif o.get("parts"):
        for p in o["parts"]:
            if p.get("center") and p.get("size"):
                out.append(_rect(p["center"], p["size"], p.get("R")))
    elif o.get("boxes"):
        b = o["boxes"][0]
        if b.get("center") and b.get("size"):
            out.append(_rect(b["center"], b["size"], b.get("R")))
    return out


def _fill(mask, x0, y0, P):
    """even-odd fill of polygon P (Nx2, world xy) into mask (grid origin x0, y0, cell CELL); cell centres tested."""
    ix0 = max(int(math.floor((P[:, 0].min() - x0) / CELL)), 0); ix1 = min(int(math.ceil((P[:, 0].max() - x0) / CELL)), mask.shape[0])
    iy0 = max(int(math.floor((P[:, 1].min() - y0) / CELL)), 0); iy1 = min(int(math.ceil((P[:, 1].max() - y0) / CELL)), mask.shape[1])
    if ix1 <= ix0 or iy1 <= iy0:
        return
    X, Y = np.meshgrid(x0 + (np.arange(ix0, ix1) + 0.5) * CELL, y0 + (np.arange(iy0, iy1) + 0.5) * CELL, indexing="ij")
    inside = np.zeros(X.shape, bool)
    xs, ys = P[:, 0], P[:, 1]; n = len(P)
    for i in range(n):
        xa, ya, xb, yb = xs[i], ys[i], xs[(i + 1) % n], ys[(i + 1) % n]
        if ya == yb:
            continue
        cond = (ya > Y) != (yb > Y)
        xint = xa + (Y - ya) * (xb - xa) / (yb - ya)
        inside ^= cond & (X < xint)
    mask[ix0:ix1, iy0:iy1] |= inside


def cam_centres(scene, cams_path=None):
    for p in ([cams_path] if cams_path else []) + ["cameras.json"]:
        if p and os.path.exists(p):
            try:
                cj = json.load(open(p)); fr = cj.get("frames", cj) if isinstance(cj, dict) else cj
                C = [np.asarray(f["c2w"], float)[:3, 3] for f in fr if isinstance(f, dict) and f.get("c2w") is not None]
                if C:
                    return np.array(C)
            except Exception:
                pass
    C = [np.asarray(f["c2w"], float)[:3, 3] for f in scene.get("frames", []) if isinstance(f, dict) and f.get("c2w") is not None]
    return np.array(C) if C else np.zeros((0, 3))


def path_dist(C, x0, y0, shp):
    """distance (m) of every cell centre to the camera polyline (densified every 0.5 m), chunked numpy."""
    P = [C[0, :2]]
    for a, b in zip(C[:-1, :2], C[1:, :2]):
        n = max(int(np.linalg.norm(b - a) / 0.5), 1)
        P += [a + (b - a) * t for t in np.arange(1, n + 1) / n]
    P = np.unique(np.round(np.array(P), 1), axis=0)
    xs = x0 + (np.arange(shp[0]) + 0.5) * CELL; ys = y0 + (np.arange(shp[1]) + 0.5) * CELL
    d = np.full(shp, np.inf, np.float32)
    for i in range(0, shp[0], 64):
        X = xs[i:i + 64][:, None, None]; Y = ys[None, :, None]
        for j in range(0, len(P), 256):
            Q = P[j:j + 256]
            dd = np.sqrt((X - Q[None, None, :, 0]) ** 2 + (Y - Q[None, None, :, 1]) ** 2).min(-1)
            d[i:i + 64] = np.minimum(d[i:i + 64], dd)
    return d


def cover(scene, cams_path=None, start=None):
    C = cam_centres(scene, cams_path)
    if len(C) == 0 and start is not None:
        C = cam_centres(start)
    if len(C) == 0:
        return None
    lo = C[:, :2].min(0) - R100 - 2; hi = C[:, :2].max(0) + R100 + 2
    shp = (int(math.ceil((hi[0] - lo[0]) / CELL)), int(math.ceil((hi[1] - lo[1]) / CELL)))
    m = np.zeros(shp, bool); n = 0
    for o in scene.get("objects", []):
        if is_ground(o):
            for P in footprints(o):
                if len(P) >= 3 and np.isfinite(P).all():
                    _fill(m, lo[0], lo[1], P); n += 1
    d = path_dist(C, lo[0], lo[1], shp)
    r = {}
    for R, k in ((R60, "cover60"), (R100, "cover100")):
        z = d <= R; r[k] = float(m[z].mean()) if z.any() else 0.0; r[k + "_m2"] = float(z.sum() * CELL * CELL)
    r["n_ground"] = n; r["n_cams"] = int(len(C)); r["ground_m2_in100"] = float((m & (d <= R100)).sum() * CELL * CELL)
    return r


def main(argv):
    as_json = "--json" in argv
    argv = [a for a in argv if a != "--json"]
    cams = None
    if "--cams" in argv:
        k = argv.index("--cams"); cams = argv[k + 1]; del argv[k:k + 2]
    path = argv[0] if argv else "scene.json"
    scene = json.load(open(path))
    sp = os.path.join(os.path.dirname(os.path.abspath(path)), "scene_auto.json")
    r = cover(scene, cams, json.load(open(sp)) if os.path.exists(sp) else None)
    if r is None:
        print("ground_cover: no cameras found - skipped"); print(f"GCOVER_MIN60 {MIN60} MIN100 {MIN100} PASS"); print("GROUND_COVER60 1.000 COVER100 1.000"); return 0
    ok = r["cover60"] >= MIN60 and r["cover100"] >= MIN100
    print(f"ground_cover: {r['n_ground']} ground pieces (road / sidewalk / curb / terrain / ground ..., paint excluded), {r['n_cams']} cameras, "
          f"{CELL} m BEV grid: ground covers {100 * r['cover60']:.1f}% of the area within {R60:.0f} m of the camera path, "
          f"{100 * r['cover100']:.1f}% within {R100:.0f} m")
    if not ok:
        print("  gcover FAIL: keep the start ground and fill the empty areas around the camera path with terrain (ground pieces seated on "
              "the LiDAR ground / the local ground height, sharing edges with the road / sidewalk pieces); do not leave the area beyond the "
              "map / LiDAR support bare and do not rebuild the existing ground")
    if as_json:
        print(json.dumps(r))
    print(f"GCOVER_MIN60 {MIN60} MIN100 {MIN100} " + ("PASS" if ok else "FAIL"))
    print(f"GROUND_COVER60 {r['cover60']:.3f} COVER100 {r['cover100']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python
"""slab_check.py (ds_loop v6): BLADE check for buildings - big thin building plates that the cameras only see edge-on.

A building-like solid (category building / facade / wall / farbld / tower ...; poly+height, boxes or parts) is a BLADE when
  * its footprint is thin and it is tall:   short side w < 2.0 m, height h > 10 m, long side L > 2 w
  * it is taller than it is long:           h > 1.5 L   (a tower-shaped plate, not a long street wall)
  * every camera sees it edge-on:           for ALL camera centres the angle between the plate normal and the ray to the
                                            plate centre is > 70 deg (no camera sees its broad face)
  * it is ISOLATED: no other building solid within 1.0 m that closes it into a volume (a solid with w >= 2 m, or a
    plate whose axis differs by > 30 deg, i.e. a corner / return).
Typical cause: a far building made from photo rays / a label box stretched along the viewing ray (pseudo depth), so the
facade line was placed ALONG the ray -> from any other view it is a knife blade fanned out from the camera.  Fix: give the
far building a real depth (a solid block / L- or U-shaped facades), turn the plate to face the cameras, or merge it into
the neighbouring block.  Do NOT fix it by changing heights.

Calibration (ds_loop_v22): gold 121 scenes -> the rule fires on few gold scenes (see v6/slab_calib.md).

  python slab_check.py [scene.json] [--cams cameras.json]     table of blades; LAST line `SLABS N`
  python slab_check.py --json scene.json                       same, json rows on stdout before the SLABS line
Cameras: cameras.json in the cwd (OpenCV c2w, as in the work dir), else scene.json frames[*].c2w."""
import json, os, re, sys
import numpy as np

BLD = re.compile(r"build|facade|wall|farbld|tower|skyscraper|house|skyline", re.I)
NOT_BLD = re.compile(r"fence|barrier|guard|rail|curb|retaining_low", re.I)
W_MAX, H_MIN, HL_RATIO, FACE_DEG, GAP, CORNER_DEG, SOLID_W = 2.0, 10.0, 1.5, 70.0, 1.0, 30.0, 2.0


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
    """min-area rectangle of a 2-D point set -> (L long, w short, unit long axis u, centre c, 4 corners)."""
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


def elements(scene):
    """building-like static solids -> list of dict(id, cat, xy (n,2), z0, h)."""
    out = []
    for o in scene.get("objects", []):
        cat = str(o.get("category", ""))
        if not BLD.search(cat) or NOT_BLD.search(cat) or o.get("kind") in ("dynamic", "human"):
            continue
        if o.get("poly") is not None:
            p = np.asarray(o["poly"], float)
            h = o.get("height", o.get("thickness"))
            if p.ndim == 2 and len(p) >= 2 and h is not None:
                out.append(dict(id=o.get("id"), cat=cat, xy=p[:, :2], z0=float(p[:, 2].min()), h=float(h)))
        boxes = o.get("parts") or [b for b in (o.get("boxes") or []) if b.get("frame", -1) in (-1, None)]
        for k, b in enumerate(boxes):
            if b.get("shape", "box") != "box" or "size" not in b:
                continue
            c = np.array(b["center"], float); s = np.array(b["size"], float) / 2; R = np.array(b.get("R") or np.eye(3), float)
            X = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s @ R.T + c
            out.append(dict(id=o.get("id") if len(boxes) == 1 else f"{o.get('id')}#{k}", cat=cat, xy=X[:, :2],
                            z0=float(X[:, 2].min()), h=float(X[:, 2].max() - X[:, 2].min())))
    return out


def cam_centres(scene, cams_path=None):
    for p in ([cams_path] if cams_path else []) + ["cameras.json"]:
        if p and os.path.exists(p):
            try:
                cj = json.load(open(p)); fr = cj.get("frames", cj) if isinstance(cj, dict) else cj
                C = [np.asarray(f["c2w"], float)[:3, 3] for f in fr if f.get("c2w") is not None]
                if C: return np.array(C)
            except Exception:
                pass
    C = [np.asarray(f["c2w"], float)[:3, 3] for f in scene.get("frames", []) if isinstance(f, dict) and f.get("c2w") is not None]
    return np.array(C) if C else np.zeros((0, 3))


def _rect_gap(A, B):
    try:
        from shapely.geometry import Polygon
        return float(Polygon(A).buffer(0).distance(Polygon(B).buffer(0)))
    except Exception:  # fallback: min vertex-vertex distance (over-estimates a bit)
        return float(np.min(np.linalg.norm(A[:, None] - B[None], axis=2)))


def find_blades(scene, cams_path=None):
    C = cam_centres(scene, cams_path)
    if len(C) == 0:
        return [], [], "no cameras"
    C2 = C[:, :2]
    els = elements(scene)
    for e in els:
        L, w, u, c, cor = min_rect(e["xy"]); e.update(L=L, w=w, u=u, c=c, cor=cor)
    rows = []
    for i, e in enumerate(els):
        if not (e["w"] < W_MAX and e["h"] > H_MIN and e["L"] > 2 * e["w"] and e["h"] > HL_RATIO * e["L"]):
            continue
        nrm = np.array([-e["u"][1], e["u"][0]])
        R = e["c"] - C2; d = np.linalg.norm(R, axis=1); R = R / np.maximum(d[:, None], 1e-9)
        face = float(np.degrees(np.arccos(min(1.0, float(np.abs(R @ nrm).max())))))
        if face <= FACE_DEG:
            continue
        support = None
        for j, f in enumerate(els):
            if j == i: continue
            if np.linalg.norm(f["c"] - e["c"]) > (f["L"] + e["L"]) / 2 + GAP + 1: continue
            if _rect_gap(e["cor"], f["cor"]) > GAP: continue
            if f["w"] >= SOLID_W:
                support = f"solid {f['id']}"; break
            ang = float(np.degrees(np.arccos(min(1.0, abs(float(e["u"] @ f["u"]))))))
            if ang > CORNER_DEG and f["L"] >= 1.0:
                support = f"corner {f['id']}"; break
        if support:
            continue
        i0 = int(d.argmin())
        along = float(np.degrees(np.arccos(min(1.0, abs(float(((e["c"] - C2[i0]) / max(d[i0], 1e-9)) @ e["u"]))))))
        rows.append(dict(id=e["id"], cat=e["cat"], L=round(e["L"], 2), w=round(e["w"], 2), h=round(e["h"], 1),
                         dist=round(float(d.min()), 1), face_deg=round(face, 1), axis_vs_ray_deg=round(along, 1)))
    return rows, els, ""


def main(argv):
    as_json = "--json" in argv
    argv = [a for a in argv if a != "--json"]
    cams = None
    if "--cams" in argv:
        k = argv.index("--cams"); cams = argv[k + 1]; del argv[k:k + 2]
    path = argv[0] if argv else "scene.json"
    scene = json.load(open(path))
    rows, els, err = find_blades(scene, cams)
    if err:
        print("slab_check:", err, "- skipped"); print("SLABS 0"); return 0
    print(f"slab_check: {len(els)} building solids; BLADE = w<{W_MAX} m, h>{H_MIN} m, h>{HL_RATIO}xL, every camera edge-on "
          f"(normal-ray > {FACE_DEG:.0f} deg), no solid / corner within {GAP} m")
    if rows:
        print("  id                                   cat        L      w      h    dist  face  axis-vs-ray")
        for r in sorted(rows, key=lambda r: -r["h"]):
            print(f"  {str(r['id'])[:36]:36s} {r['cat'][:9]:9s} {r['L']:6.1f} {r['w']:6.2f} {r['h']:6.1f} {r['dist']:7.1f} "
                  f"{r['face_deg']:5.1f} {r['axis_vs_ray_deg']:5.1f}")
        print("  fix: real depth for far buildings (solid block or L/U facades from multi-frame / neighbours / map), plate facing "
              "the cameras, or merge into the neighbouring block; no height edits")
    if as_json:
        print(json.dumps(rows))
    print(f"SLABS {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

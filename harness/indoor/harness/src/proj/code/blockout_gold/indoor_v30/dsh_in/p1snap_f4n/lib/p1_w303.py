"""W303 WALL_FACE_OFFSET (LaMAR / EgoBody mesh route, p1_l6 lane).
A shell wall is drawn as a 10 cm slab. On LaMAR the slab sits on a random side of the fitted plane (the plane normal is not oriented): measured over
0620 / 0613, the scanned wall surface lies at the slab's FRONT face for some walls (+5 cm toward the cameras) and at its BACK face for others
(-5 cm) -> those slabs stand 10 cm into the room and swallow everything mounted on the wall (lamar_0620 t=45: the television is built, 11 cm
thick, but sits inside wall_16 and is never drawn).
detector: per thin wall part (thickness 2-15 cm, >= 0.5 m x 0.5 m): scan triangles labelled wall (struct_trilabel 3) inside its footprint (5 cm
inset) within 30 cm of the slab centre; the camera side = sign of the median camera offset (cameras within 8 m); d = median offset of those
triangles toward the cameras. Flag when the room-facing face is off the measured surface by > 2.5 cm (|d - t/2| > 0.025), >= 200 triangles and
the surface is a clear sheet (inter-quartile range <= 4 cm).
fix: shift the part along its normal so its room-facing face lies on the measured surface (shift = d - t/2, capped at 15 cm); the envelope box is
recomputed from the parts. Gold walls: run the detector with --gold for the tally.
v2 (k7): 0620 first test err_c 0.0576 -> 0.0496 but hole 0.0083 -> 0.0101 (OUT): a slab pushed back (away from the cameras) leaves
an open seam where it met the neighbouring wall / column. A slab shifted away from the cameras is lengthened along its horizontal in-plane axis by
|shift| + 2 cm at both ends (the extra length is inside the neighbouring wall, never drawn in the room).
v2 on 0620: err_c 0.0576 -> 0.0479, hole 0.0083 -> 0.0094 (still OUT). v3: the slab also grows down / up by |shift| + 5 cm, so the strip between
the floor (ceiling) polygon edge, which stays at the old room face, and the pushed-back wall shows wall, not background.
"""
import numpy as np


def _corners(p):
    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float)
    g = np.array([[a, b, d] for a in (-.5, .5) for b in (-.5, .5) for d in (-.5, .5)]); return c + (g * s) @ R.T


def detect(sc, Wc, cc, tol=0.025, min_n=200, iqr_max=0.04):
    out = []
    for x in sc["objects"]:
        if x.get("category") != "wall": continue
        for j, b in enumerate(x.get("parts") or []):
            if "size" not in b or "center" not in b: continue
            sz = np.asarray(b["size"], float); R = np.asarray(b.get("R", np.eye(3)), float); ax = int(np.argmin(sz)); o = [a for a in range(3) if a != ax]
            if not (0.02 <= sz[ax] <= 0.15) or min(sz[o]) < 0.5: continue
            c = np.asarray(b["center"], float); n = R[:, ax]
            near = np.linalg.norm(cc - c, axis=1) < 8
            if not near.any(): continue
            sg = np.sign(np.median((cc[near] - c) @ n))
            if sg == 0: continue
            L = (Wc - c) @ R; m = np.all(np.abs(L[:, o]) < sz[o] / 2 - 0.05, 1) & (np.abs(L[:, ax]) < 0.3)
            if m.sum() < min_n: continue
            q = L[m, ax] * sg; d = float(np.median(q)); iqr = float(np.subtract(*np.percentile(q, [75, 25])))
            sh = d - sz[ax] / 2
            if abs(sh) > tol and iqr <= iqr_max:
                out.append(dict(id=x["id"], part=j, shift=round(float(np.clip(sh, -0.15, 0.15)), 3), sign=float(sg), n=int(m.sum()), iqr=round(iqr, 3)))
    return out


def fix(sc, items):
    byid = {x["id"]: x for x in sc["objects"]}; touched = set()
    for it in items:
        x = byid.get(it["id"])
        if x is None: continue
        b = x["parts"][it["part"]]; sz = np.asarray(b["size"], float); R = np.asarray(b.get("R", np.eye(3)), float); n = R[:, int(np.argmin(sz))]
        b["center"] = (np.asarray(b["center"], float) + n * it["sign"] * it["shift"]).tolist(); touched.add(x["id"])
        if it["shift"] < 0:      # v2: pushed back -> close the seams at both ends
            ax = int(np.argmin(sz)); o = [a for a in range(3) if a != ax]; h = min(o, key=lambda a: abs(R[2, a]))
            sz[h] += 2 * (abs(it["shift"]) + 0.02)
            v = max(o, key=lambda a: abs(R[2, a]))      # v3: also down / up by |shift| + 5 cm: the floor / ceiling polygon edge stays where the old room face was
            if abs(R[2, v]) > 0.9: sz[v] += 2 * (abs(it["shift"]) + 0.05)
            b["size"] = sz.tolist()
    for i in touched:
        x = byid[i]; C = np.concatenate([_corners(p) for p in x["parts"] if "size" in p]); lo, hi = C.min(0), C.max(0)
        if x.get("boxes"): x["boxes"][0].update(center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=np.eye(3).tolist())
        x.setdefault("fixed_by", []).append(dict(det="W303")) if isinstance(x.get("fixed_by", []), list) else None
    return len(items)

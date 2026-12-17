"""Seal window gaps v2: windshield/rear_window were 6 cm slanted thin plates, with triangular gaps between them and the boxy cabin.
The outer-surface plane stays fixed; thicken toward the cabin to cover the missing triangles, and restore the original inset at both ends. Only when pointwise proof
(1) all triangular gaps are covered (2) all extra volume is buried in the body/cabin/roof; only then write; otherwise skip and log the reason.
Only change center/size of existing parts; do not add shapes or touch the renderer. Write seal=2; idempotent."""
import copy, json, sys
import numpy as np
ROLES = ("windshield", "rear_window")
HOST = ("cabin", "cab", "upper_body")
SOLID = ("body", "cabin", "cab", "upper_body", "roof", "hood", "cargo", "chassis", "bed", "side_panel", "window_band")
EXT = 0.04      # original plate inset .036 at each end; restore it and add 4 mm
PAD = 0.02
BURY = 0.10    # narrow strips within 10 cm of a solid count as buried (between truck glass bottom edge and hood, van side-panel bevel)
G = np.linspace(-1, 1, 15)


def _inside(pt, q, tol=1e-3):
    R = np.array(q["R"], float); d = R.T @ (pt - np.array(q["center"], float))
    return bool(np.all(np.abs(d) <= np.array(q["size"], float) / 2 + tol))


def _seal_one(p, P):
    R = np.array(p["R"], float)
    if abs(R[2, 2]) > 0.995 or abs(R[2, 2]) < 0.05:
        return None, "upright"
    c = np.array(p["center"], float); l, w, t = p["size"]; u, nrm = R[:, 0], R[:, 2]
    hs_ = [q for q in P if q.get("role") in HOST and q.get("shape", "box") == "box" and np.allclose(q["R"], np.eye(3), atol=1e-6)]
    if not hs_:
        return None, "no_host"
    h = min(hs_, key=lambda q: abs(q["center"][0] - c[0]) - q["size"][0] / 2)
    hc, hs = np.array(h["center"], float), np.array(h["size"], float)
    nin = nrm if np.dot(hc - c, nrm) > 0 else -nrm
    outer = c - nin * t / 2
    sx = 1.0 if c[0] > hc[0] else -1.0
    xf = hc[0] + sx * hs[0] / 2
    ends = [outer + u * (l / 2 + EXT), outer - u * (l / 2 + EXT)]; zb = min(e[2] for e in ends); zt = max(e[2] for e in ends)   # gap height computed from the glass itself
    corner = np.array([xf, c[1], zb])
    T = float(np.dot(corner - outer, nin)) + PAD
    if T <= t + 0.01:
        return None, "no_gap"
    nc = outer + nin * T / 2; L2 = l + 2 * EXT
    new = dict(p); new["center"] = [float(v) for v in nc]; new["size"] = [float(L2), float(w), float(T)]
    solids = [q for q in P if q is not p and q.get("role") in SOLID and q.get("shape", "box") in ("box", "tray")]

    def in_gap(pt):      # triangles between the cabin face and the glass outer surface
        return sx * (pt[0] - xf) >= -1e-3 and zb - 1e-3 <= pt[2] <= zt + 1e-3 and np.dot(pt - outer, nin) >= -1e-3
    # (1) Coverage: all points in the triangular gap are inside the new plate (middle 90 %, sides out to the plate width)
    for a in G:
        for b in G:
            z = zb + (zt - zb) * (a + 1) / 2 * .98 + .002
            # x of the glass outer surface at this height
            s = (z - outer[2]) / u[2] if abs(u[2]) > 1e-6 else 0
            xo = outer[0] + s * u[0]
            x = xf + (xo - xf) * (b + 1) / 2 * .98
            pt = np.array([x, c[1], z])
            if not _inside(pt, new) and sx * (xo - xf) > 0.01:
                return None, "gap_not_covered"
    # (2) Burial: points in the new plate are either inside a solid or inside a triangle
    for a in G:
        for b in G:
            for y in (-1, 0, 1):
                pt = nc + a * u * L2 / 2 * .995 + b * nin * T / 2 * .995 + R[:, 1] * y * w / 2 * .995
                if in_gap(pt) or any(_inside(pt, q, BURY) for q in solids):
                    continue
                return None, "exposed"
    new["seal"] = 2
    return new, "ok"


def seal_parts(P):
    P = copy.deepcopy(P); why = {}
    # Constants are in meters. Scenes with relative units must be converted to meters first; otherwise the glass is over-extended and the test cannot catch it
    Lb = max([q["size"][0] for q in P if q.get("role") in SOLID] or [0])
    if not 1.5 <= Lb <= 30:
        return P, {"not_metric": sum(p.get("role") in ROLES for p in P)}
    for i, p in enumerate(P):
        if p.get("role") not in ROLES or p.get("seal"):
            continue
        q, r = _seal_one(p, P)
        why[r] = why.get(r, 0) + 1
        if q is not None:
            P[i] = q
    return P, why


def seal_scene(s):
    tot = {}
    for o in s.get("objects", []):
        lp = o.get("lparts")
        if not lp or not any(p.get("role") in ROLES for p in lp):
            continue
        o["lparts"], w = seal_parts(lp)
        for k, v in w.items():
            tot[k] = tot.get(k, 0) + v
    return tot


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    s = json.load(open(src)); print(seal_scene(s)); json.dump(s, open(dst, "w"))

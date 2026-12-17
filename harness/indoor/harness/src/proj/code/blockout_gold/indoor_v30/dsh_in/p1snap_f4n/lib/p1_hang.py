"""p1_hang.py (local_p1, h round): which objects are MOUNTED (hung on a wall / ceiling) -- learned from the 20 dev golds, used by
chk_in.det_w205 so that ceiling lamps, wall lamps, pictures, clocks, hooks ... are never 'dropped to the floor' (gold review: W205 moved a
ceiling lamp down; e_final: adt FrameLarge / WallClothesHanger / lamar clock_14 flagged).
Gold rule: a static non-structure gold object whose bottom is > 0.30 m above the floor under it, with no other solid's top within 8 cm under
its footprint, is mounted.  Its class tokens (category / subtype words) are mounted classes; the largest distance from such a gold object to the
nearest barrier (wall / column / window ...) or the ceiling is the mount tolerance.
W205 exemption = mounted class AND (within the tolerance of a barrier or of the ceiling).  Calibration file: _goldfp/hang_cal.json.
  python p1_hang.py --cal          (gold tally + gold W205 false positives after the exemption)"""
import sys, os, re, json, numpy as np
from tcommon import *

CALF = f"{OUT}/_goldfp/hang_cal.json"
_STRUCT = ("wall", "floor", "ceiling", "door", "window", "column", "pillar", "arch", "stairs", "railing", "partition", "duct", "pipe", "radiator",
           "rug", "mat", "glass", "cladding", "beam", "frame_struct")
_STOP = {"object", "other", "static", "p1", "obj", "adt", "the", "of", "and", "small", "large"}


def toks(o):
    c = f"{o.get('category', o.get('class', ''))} {o.get('subtype') or ''}".lower().replace("_", " ")
    return {t for t in re.split(r"[^a-z]+", c) if len(t) > 2 and t not in _STOP}


def _boxes(o):
    import chk_in as CK
    return CK.solids(o)


def _barriers(sc):
    import chk_in as CK
    B, Cz = [], []
    for o in sc["objects"]:
        S = _boxes(o)
        if not S or CK.is_person(o): continue
        c = CK.cat(o)
        if CK.has(c, CK.CEIL_TOK): Cz += [np.vstack(S)]; continue
        if CK.has(c, CK.FLOOR_TOK): continue
        if CK.has(c, CK.BARRIER_TOK): B += S
    return B, Cz


def _dist_box(p, S):
    """distance from point p to the axis-aligned envelope of corner set S (cheap; walls are mostly axis aligned in the building frame)"""
    lo, hi = S.min(0), S.max(0); d = np.maximum(np.maximum(lo - p, p - hi), 0); return float(np.linalg.norm(d))


def mount_dist(o, B, Cz):
    """smallest distance from the object's envelope corners / face centres to a barrier envelope or a ceiling envelope"""
    S = np.vstack(_boxes(o)); lo, hi = S.min(0), S.max(0); c = (lo + hi) / 2
    probes = np.array([[lo[0], c[1], c[2]], [hi[0], c[1], c[2]], [c[0], lo[1], c[2]], [c[0], hi[1], c[2]], [c[0], c[1], hi[2]]])
    best = 9e9
    for Q in B + Cz:
        for p in probes: best = min(best, _dist_box(p, Q))
    return best


def mounted_in_gold(sc):
    """[(obj, gap above floor, mount distance)] for gold objects hanging free"""
    import chk_in as CK
    objs = sc["objects"]; out = []; B, Cz = _barriers(sc)
    fl = [np.vstack(_boxes(o)) for o in objs if CK.has(CK.cat(o), CK.FLOOR_TOK) and _boxes(o)]
    fz_all = float(np.median([F[:, 2].max() for F in fl])) if fl else None
    tops = []
    for i, o in enumerate(objs):
        if CK.is_person(o) or CK.has(CK.cat(o), CK.FLOOR_TOK + CK.CEIL_TOK): continue
        for S in _boxes(o): tops.append((i, S[:, :2].min(0), S[:, :2].max(0), float(S[:, 2].max())))
    for i, o in enumerate(objs):
        if not CK.is_static(o) or CK.has(CK.cat(o), CK.BARRIER_TOK + CK.FLOOR_TOK + CK.CEIL_TOK) or any(t in CK.cat(o) for t in _STRUCT): continue
        S = np.vstack(_boxes(o)); bot = float(S[:, 2].min()); a, b = S[:, :2].min(0), S[:, :2].max(0); c = (a + b) / 2
        fz = None
        for F in fl:
            if np.all(F[:, :2].min(0) <= c) and np.all(c <= F[:, :2].max(0)): fz = float(F[:, 2].max()) if fz is None else max(fz, float(F[:, 2].max()) if F[:, 2].max() <= bot + 0.05 else fz)
        fz = fz if fz is not None else fz_all
        if fz is None or bot - fz <= 0.30: continue
        sup = False
        for j, la, lb, zt in tops:
            if j == i: continue
            if np.all(np.minimum(b, lb) - np.maximum(a, la) > 0) and bot - 0.08 <= zt <= bot + 0.05: sup = True; break
        if not sup: out.append((o, bot - fz, mount_dist(o, B, Cz)))
    return out


def calibrate():
    import chk_in as CK
    keys = sorted(k for k in os.listdir(f"{OUT}/_diag/e_final") if os.path.isdir(f"{OUT}/_diag/e_final/{k}"))
    cls = {}; per = {}
    for k in keys:
        rows = mounted_in_gold(jload(gold_scene(k))); per[k] = [(r[0]["id"], r[0].get("category"), round(r[1], 2), round(r[2], 2)) for r in rows]
        for o, g, d in rows:
            for t in toks(o): cls.setdefault(t, []).append(d)
    # a token is a mounted class when gold hangs it at least twice (one-off tokens are noise of free text categories)
    hang = {t: dict(n=len(v), d_max=round(float(max(v)), 2), d_p90=round(float(np.percentile(v, 90)), 2)) for t, v in cls.items() if len(v) >= 2}
    tol = float(np.percentile([d for v in cls.values() for d in v], 90)) if cls else 0.3
    jdump(dict(classes=hang, tol=round(min(max(tol, 0.10), 0.60), 2), per=per, n=len(keys)), CALF)
    return keys


_CAL = None
def cal():
    global _CAL
    if _CAL is None: _CAL = jload(CALF) if os.path.exists(CALF) else dict(classes={}, tol=0.0)
    return _CAL


def exempt(o, sc):
    """True when W205 must leave o where it is: a gold mounted class near a wall / ceiling"""
    c = cal(); t = toks(o) & set(c["classes"])
    if not t: return False
    B, Cz = _barriers(sc); return mount_dist(o, B, Cz) <= c["tol"]


if __name__ == "__main__" and sys.argv[1] == "--cal":
    keys = calibrate(); c = cal()
    print("mounted classes", {k: v["n"] for k, v in sorted(c["classes"].items(), key=lambda x: -x[1]["n"])}, "tol", c["tol"])

"""W230 BODY_PATH_BLOCKED (local_p1, lamar_CAB_0120_1501 desk row as one huge block over the corridor, ego_kitchen box
at the lens): an estimated static object occupies the space the camera holder's BODY walked through.
body column per frame (every 2nd camera frame): xy within R_BODY = 0.15 m of the camera centre, z from head - 0.90 m to head - 0.30 m (chest; the
head band itself is W222's).  A frame counts for an object when a body-column sample lies inside one of its parts.
detect: estimated static object (not a seat / sofa / bed: the wearer sits; not wall / floor / ceiling / door / window / stairs, not GT) with >= MIN_FR such frames; MIN_FR = 1 + the
        largest count over the objects of the 20 dev golds (python p1_w230.py --cal) -> gold false positives 0.
fix:    W222-style greedy axis cuts in each part frame that remove the body-column samples (a kept sample costs 3), parts mapped with the same
        affine; a part left with < 12 % of its samples is removed; an object with no part left is removed (no evidence it stands there).
usage: --cal | import detect(scene, cams, is_gt) / fix(scene, items, cams); cams = [(frame, c2w 4x4)]"""
import sys, os, json, numpy as np
from tcommon import *
from p1_w222 import _grid, best_cuts, G
from humpen import SEAT
R_BODY = 0.15; Z_HI = 0.30; Z_LO = 0.90; CALF = f"{OUT}/_goldfp/w230_cal.json"
SKIP = ("wall", "floor", "ceiling", "door", "window", "stairs", "opening", "glass", "rug", "mat")


def body_samples(heads):
    """(F, K, 3) torso column samples per frame: 5 points in a ring + centre, 5 heights"""
    ang = np.linspace(0, 2 * np.pi, 6)[:-1]; ring = np.r_[[[0.0, 0.0]], np.c_[np.cos(ang), np.sin(ang)] * R_BODY * 0.95]
    zs = np.linspace(-Z_LO, -Z_HI, 5)
    off = np.array([[x, y, z] for x, y in ring for z in zs])
    return heads[:, None, :] + off[None]


def parts(x): return [p for p in (x.get("parts") or x.get("boxes") or []) if "center" in p and "size" in p]


def inside(p, X, pad=0.0):
    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float) / 2 + pad
    return np.all(np.abs((X - c) @ R) <= s, axis=-1)


def cand(s, is_gt):
    for x in s["objects"]:
        if x.get("kind") != "static" or "poly" in x or not parts(x): continue
        if any(k in str(x.get("category", "")).lower() for k in SKIP): continue
        if SEAT.search(str(x.get("category", "")) + " " + str(x["id"])): continue        # the wearer may sit (gold ego_kitchen sofa: 152 frames)
        if is_gt(x): continue
        yield x


def count(x, B):
    hit = np.zeros(B.shape[0], bool)
    for p in parts(x): hit |= inside(p, B).any(1)
    return int(hit.sum())


def heads_of(cams, step=2): return np.array([np.asarray(c2w, float)[:3, 3] for _, c2w in cams[::step]])


def calibrate():
    import chk_in as CK
    keys = [l.strip() for l in open(f"{OUT}/_dev20.txt") if l.strip()]; mx = 0; where = None; per = {}
    for k in keys:
        pk = CK.Pkg(pkg(k)); cams = [(f, pk.cam[f][1]) for f in sorted(pk.cam)]; B = body_samples(heads_of(cams))
        s = jload(gold_scene(k)); m = 0
        for x in cand(s, lambda x: x["id"].startswith("adt_")):        # ADT GT objects: truth layer, never judged (as in P1)
            n = count(x, B)
            if n > m: m = n; w = x["id"]
            if n > mx: mx, where = n, f"{k}:{x['id']}:{x.get('category')}"
        per[k] = m
    r = dict(gold_max_frames=mx, where=where, per_segment=per, min_frames=mx + 1); jdump(r, CALF); return r


def min_frames(): return (jload(CALF) if os.path.exists(CALF) else calibrate())["min_frames"]


def detect(s, cams, is_gt=lambda x: False):
    B = body_samples(heads_of(cams)); m = min_frames(); out = []
    for x in cand(s, is_gt):
        n = count(x, B)
        if n >= m: out.append(dict(id=x["id"], category=x.get("category"), frames=n))
    return out


def fix(s, items, cams):
    B = body_samples(heads_of(cams)).reshape(-1, 3); by = {x["id"]: x for x in s["objects"]}; n = 0; drop = []
    for it in items:
        x = by.get(it["id"])
        if x is None: continue
        newp = []
        for p in parts(x):
            c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); sz = np.asarray(p["size"], float)
            L = _grid() * sz; X = c + L @ R.T
            near = np.zeros(len(X), int)
            Bin = B[inside(p, B, pad=0.15)]
            if len(Bin):
                d = np.linalg.norm((X[:, None, :] - Bin[None]) , axis=2); near = (d < max(0.6 * sz.max() / G, 0.12)).sum(1)
            free = near >= 1
            if not free.any(): newp.append(p); continue
            if (~free).mean() < 0.12: continue
            lo, hi = best_cuts(L, free, sz)
            mid = (lo + hi) / 2; q = dict(p); q["center"] = (c + R @ mid).tolist(); q["size"] = (hi - lo).tolist()
            if "size_xyz" in q: q["size_xyz"] = q["size"]
            newp.append(q)
        if not newp: drop.append(x["id"]); n += 1; continue
        if x.get("parts"): x["parts"] = newp
        P = np.concatenate([np.asarray(q["center"]) + (np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)]) * np.asarray(q["size"])) @ np.asarray(q.get("R", np.eye(3))).T for q in newp])
        lo, hi = P.min(0), P.max(0); x["boxes"] = [dict(x["boxes"][0] if x.get("boxes") else {}, center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=np.eye(3).tolist())]
        x.setdefault("fixed_by", []).append(dict(det="W230", frames=it["frames"])) if isinstance(x.get("fixed_by", []), list) else None
        n += 1
    if drop: s["objects"] = [x for x in s["objects"] if x["id"] not in set(drop)]
    return n


if __name__ == "__main__":
    if "--cal" in sys.argv: r = calibrate(); print({k: v for k, v in r.items() if k != "per_segment"}); print(r["per_segment"])
    else:
        import chk_in as CK
        for f in sys.argv[2:]:
            k = sys.argv[1] if sys.argv[1] != "-" else f.split("/")[-2]; pk = CK.Pkg(pkg(k)); cams = [(i, pk.cam[i][1]) for i in sorted(pk.cam)]
            r = detect(jload(f), cams); print(k, len(r), r[:6])

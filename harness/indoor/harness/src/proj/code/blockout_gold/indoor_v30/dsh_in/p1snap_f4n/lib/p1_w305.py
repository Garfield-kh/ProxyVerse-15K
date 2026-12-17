"""W305 SAME_ITEM_DUPLICATE / W306 CONTAINER_FLOOR_CONTENTS: typed W217 sub-lanes (mesh route LaMAR / EgoBody, p1_l6 after
W301 / W302, before the W217 carve).  lamar_1501 after W301 / W302 still had 28 interpenetrating pairs; the carve returned "nothing fixable"
for all of them because the smaller object sits INSIDE the bigger one (envelope cuts cannot free it).

W305 SAME_ITEM_DUPLICATE: the two objects of a W217 pair carry the same L3 decision word (p1_<word>_<n>, e.g. monitor / monitor, office_chair /
  office_chair) and the same category, and >= 60 % of the smaller one's part volume lies inside the bigger one: two scan pieces of one item
  fitted twice (the split pieces are not siblings, so W301 does not see them) -> the smaller is dropped.  Different words (armchair in a sofa,
  ego_kitchen lesson) are never dropped.
W306 CONTAINER_FLOOR_CONTENTS: the bigger object is a container (shelf / cabinet / ...) fitted as ONE solid box and >= 2 other objects stand
  inside its footprint ON THE FLOOR (their bottom below the container bottom + 5 cm, which W302 excludes): a solid box cannot have chairs /
  monitors standing inside it, so the box spans a workplace row, not a cabinet -> the container is cut back (W222 greedy axis cuts in its box
  frame, samples inside the contents to be removed) to the part of the box free of them; if less than 15 % of the box stays it is dropped.
"""
import re, numpy as np
import p1_w217 as W217

CONT = re.compile(r"shelf|shelv|bookcase|book_case|cabinet|wardrobe|cupboard|rack|locker|sideboard|dresser", re.I)


def word(i):
    m = re.match(r"p1_(.+?)_\d+(_[a-z]+\d*)*$", re.sub(r"(_r\d+)+$", "", i)); return m.group(1) if m else None


def detect_dup(pairs, byid, r_min=0.6):
    out = []
    for it in pairs:
        a, b = byid.get(it["small"]), byid.get(it["big"])
        if a is None or b is None or it["r"] < r_min: continue
        wa, wb = word(a["id"]), word(b["id"])
        if wa and wa == wb and a.get("category") == b.get("category"): out.append(it)
    return out


def fix_dup(sc, items):
    drop = set()
    for it in items:
        if it["big"] in drop: continue
        drop.add(it["small"])
    sc["objects"] = [x for x in sc["objects"] if x["id"] not in drop]
    return len(drop)


def _corners(p):
    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float)
    g = np.array([[a, b, d] for a in (-.5, .5) for b in (-.5, .5) for d in (-.5, .5)]); return c + (g * s) @ R.T


def detect_floor_contents(pairs, byid, min_n=2):
    by = {}
    for it in pairs:
        b, a = byid.get(it["big"]), byid.get(it["small"])
        if b is None or a is None or not CONT.search(f"{b.get('category', '')} {b['id']}"): continue
        ps = [p for p in (b.get("parts") or []) if "size" in p]
        if len(ps) != 1: continue                                   # only one solid box
        p = ps[0]; c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float)
        L = (np.concatenate([_corners(q) for q in (a.get("parts") or a.get("boxes"))]) - c) @ R; cen = L.mean(0)
        if abs(cen[0]) > s[0] / 2 or abs(cen[1]) > s[1] / 2: continue
        if L[:, 2].min() >= -s[2] / 2 + 0.05: continue             # standing on a shelf level: W302's case
        by.setdefault(b["id"], []).append(it)
    return [dict(big=k, contents=[i["small"] for i in v], r=[i["r"] for i in v]) for k, v in by.items() if len(v) >= min_n]


def fix_floor_contents(sc, items):
    from p1_w222 import _grid, best_cuts
    byid = {x["id"]: x for x in sc["objects"]}; n = 0; drop = set()
    for it in items:
        x = byid.get(it["big"])
        if x is None: continue
        p = [q for q in x["parts"] if "size" in q][0]; c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float)
        L = _grid() * s; X = c + L @ R.T; free = np.zeros(len(X), bool)
        for i in it["contents"]:
            if i in byid: free |= W217.inside(X, W217.parts(byid[i]))
        if not free.any(): continue
        lo, hi = best_cuts(L, free, s); k = (hi - lo) / s
        if np.prod(np.clip(k, 0, 1)) < 0.15: drop.add(x["id"]); n += 1; continue
        if np.all(k > 0.97):       # v2: cuts cannot free them (contents spread along the box) -> open the box: top slab + two end panels
            la = 0 if s[0] >= s[1] else 1; t = 0.04; new = []
            new.append(dict(shape="box", center=(c + R @ np.array([0, 0, s[2] / 2 - t / 2])).tolist(), size=[s[0], s[1], t], R=R.tolist(), role="top"))
            for sg in (-1, 1):
                lc = np.zeros(3); lc[la] = sg * (s[la] / 2 - t / 2); ls = s.copy(); ls[la] = t; ls[2] = s[2] - t; lc[2] = -t / 2
                new.append(dict(shape="box", center=(c + R @ lc).tolist(), size=ls.tolist(), R=R.tolist(), role="side_panel"))
            x["parts"] = [q for q in x["parts"] if q is not p] + new
            if isinstance(x.get("fixed_by", []), list): x.setdefault("fixed_by", []).append(dict(det="W306", around=it["contents"], opened=True))
            n += 1; continue
        mid = (lo + hi) / 2; p["center"] = (c + R @ mid).tolist(); p["size"] = (s * k).tolist()
        C = _corners(p); x["boxes"][0].update(center=((C.min(0) + C.max(0)) / 2).tolist(), size=(C.max(0) - C.min(0)).tolist(), R=np.eye(3).tolist())
        if isinstance(x.get("fixed_by", []), list): x.setdefault("fixed_by", []).append(dict(det="W306", around=it["contents"], scale=np.round(k, 3).tolist()))
        n += 1
    if drop: sc["objects"] = [x for x in sc["objects"] if x["id"] not in drop]
    return n

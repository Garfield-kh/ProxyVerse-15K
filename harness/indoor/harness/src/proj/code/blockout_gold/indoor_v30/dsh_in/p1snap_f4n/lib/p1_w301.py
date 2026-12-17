"""W301 / W302: typed sub-lanes of W217 FURN_INTERPEN for the mesh route (LaMAR / EgoBody).
The one W217 carve lane for all pairs was gated OUT on lamar_1501 (44 pairs; 0.1233 -> 0.1250): different pair types need different fixes, and
one bad type sank the good ones. Each type is its own lane with its own depth gate; W217 then carves what is left.

W301 SPLIT_SIBLING_OVERLAP: the two objects of a W217 pair are pieces of the SAME source piece (W227 oversize split / support cut: ids equal after
  removing the _r<k> suffixes, e.g. p1_monitor_2297_r0 / _r1) and the smaller one lies >= 60 % inside the bigger: the split was re-fitted twice
  over the same material -> the smaller sibling is dropped (its material is already inside the bigger one). < 60 % -> left to W217 carve.
W302 CONTAINER_CONTENTS: the bigger object is a container (shelf / bookcase / cabinet / wardrobe / rack) fitted as one solid box and the smaller
  one stands INSIDE its footprint, above its bottom (+5 cm) and below its top: a solid box cannot hold contents -> the container's main part is
  rebuilt as an open shelf in its own frame: back panel, two sides, top, plinth (8 cm) and one board under every content level (content bottoms,
  merged within 6 cm, >= 12 cm above the plinth and >= 8 cm below the top), open side = the depth side facing the cameras. Envelope unchanged.
"""
import re, numpy as np
import p1_w217 as W217

CONT = re.compile(r"shelf|shelv|bookcase|book_case|cabinet|wardrobe|cupboard|rack|locker|sideboard|dresser", re.I)
T_BOARD = 0.025


def base_id(i):
    return re.sub(r"(_r\d+)+$", "", i)


def detect_sibling(pairs, byid, r_min=0.6):
    out = []
    for it in pairs:
        if it["small"] == it["big"] or it["r"] < r_min: continue
        if base_id(it["small"]) == base_id(it["big"]) and (it["small"] != base_id(it["small"]) or it["big"] != base_id(it["big"])):
            out.append(it)
    return out


def fix_sibling(sc, items):
    drop = set()
    for it in items:
        if it["big"] in drop: continue
        drop.add(it["small"])
    sc["objects"] = [x for x in sc["objects"] if x["id"] not in drop]
    return len(drop)


def _main_part(x):
    P = x.get("parts") or []
    if not P: return None, None
    k = int(np.argmax([np.prod(p["size"]) for p in P])); return k, P[k]


def _corners(p):
    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float)
    g = np.array([[a, b, d] for a in (-.5, .5) for b in (-.5, .5) for d in (-.5, .5)])
    return c + (g * s) @ R.T


def detect_container(pairs, byid):
    out = []
    for it in pairs:
        b, a = byid.get(it["big"]), byid.get(it["small"])
        if b is None or a is None or not CONT.search(f"{b.get('category', '')} {b['id']}"): continue
        if CONT.search(f"{a.get('category', '')} {a['id']}") and not re.search(r"shelf|shelv|bookcase", f"{b.get('category', '')} {b['id']}"): continue
        k, p = _main_part(b)
        if p is None: continue
        c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float)
        Ca = np.concatenate([_corners(q) for q in (a.get("parts") or a.get("boxes") or [])])
        L = (Ca - c) @ R
        zb = L[:, 2].min()
        cen = L.mean(0)
        if abs(cen[0]) > s[0] / 2 or abs(cen[1]) > s[1] / 2: continue        # content centre outside the container footprint
        if zb < -s[2] / 2 + 0.05 or zb > s[2] / 2 - 0.02: continue          # on the floor below the container / on its top
        out.append(dict(it, level=float(zb)))
    return out


def hollow(x, levels, cam_c):
    k, p = _main_part(x); c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float)
    da = 0 if s[0] < s[1] else 1; wa = 1 - da; v = R.T @ (cam_c - c); sg = 1.0 if v[da] >= 0 else -1.0; t = T_BOARD; new = []

    def box(lc, ls, tag):
        new.append(dict(shape="box", center=(c + R @ lc).tolist(), size=np.maximum(ls, 0.01).tolist(), R=R.tolist(), role=tag))
    z3 = np.zeros(3)
    lc = z3.copy(); lc[da] = -sg * (s[da] / 2 - t / 2); ls = s.copy(); ls[da] = t; box(lc, ls, "back")
    for sw in (-1, 1):
        lc = z3.copy(); lc[wa] = sw * (s[wa] / 2 - t / 2); ls = s.copy(); ls[wa] = t; box(lc, ls, "side")
    lc = z3.copy(); lc[2] = s[2] / 2 - t / 2; ls = s.copy(); ls[2] = t; box(lc, ls, "top")
    lc = z3.copy(); lc[2] = -s[2] / 2 + 0.04; ls = s.copy(); ls[2] = 0.08; box(lc, ls, "plinth")
    lv = sorted(z for z in levels if -s[2] / 2 + 0.08 + 0.12 <= z <= s[2] / 2 - 0.08); merged = []
    for z in lv:
        if merged and z - merged[-1][-1] < 0.06: merged[-1].append(z)
        else: merged.append([z])
    for g in merged:
        z = min(g); lc = z3.copy(); lc[2] = z - t / 2 - 0.002; ls = s.copy(); ls[2] = t; box(lc, ls, "board")
    x["parts"] = x["parts"][:k] + new + x["parts"][k + 1:]
    x.setdefault("fixed_by", []).append(dict(det="W302", levels=[round(min(g), 3) for g in merged], open_axis=int(da)))
    return len(new)


def fix_container(sc, items, cam_c_fn):
    byid = {x["id"]: x for x in sc["objects"]}; lev = {}
    for it in items:
        if it["big"] in byid: lev.setdefault(it["big"], []).append(it["level"])
    n = 0
    for bid, L in lev.items():
        x = byid[bid]; k, p = _main_part(x)
        if p is None: continue
        hollow(x, L, cam_c_fn(np.asarray(p["center"], float))); n += 1
    return n

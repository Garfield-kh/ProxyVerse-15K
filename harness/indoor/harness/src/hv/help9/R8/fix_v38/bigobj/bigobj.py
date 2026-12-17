"""bigobj.py (R8 fix_v38): tabletop decor built too big -> uniform shrink to the class range, scene.json level, zero token.
  python bigobj.py IN.json OUT.json LOG.json [--detect]
Root cause (data): the whole-home start lends every 'plant' as movable furniture (gold_help MOVABLE regex) and
lends a tray / vase / flower piece whenever the donor gold built it >= .5 m (layer_of size test), so a donor gold that built a tabletop plant or a
tiered stand at .55-.9 m carries that size into every recording of the home. Small things were meant never to be lent.
Detector: object whose category is tabletop decor (PLANT or TRAY below), resting on a raised support (the bottom of the object within 6 cm of the
top of a part of another static object that is >= .25 m tall and whose footprint holds the object's centre; a tray on such a support also counts),
and whose size is over the class range.
Class range (data, not picked):
  PLANT (plant, potted_plant, planter, flower, vase, orchid, pot, centerpiece): footprint long side <= .40 m, height <= .65 m
     = p75 of the 34 Nymeria gold potted_plant instances of asset_lib_v0 (route_tpl/_probe/asset_lib_v0/potted_plant.jsonl: p75 .39 x .37 x .64;
       that set mixes floor plants in, so the range is loose for tabletop ones). ADT ground truth tabletop vases are <= .26 m tall.
  TRAY (tray, bowl, platter, tiered/cake stand): footprint long side <= .41 m
     = largest tabletop tray / bowl in the ADT ground truth (adt_MuffinPan .40, adt_BambooPlate .40, adt_WhiteFlatwareTray .38; R8/fix_v38/bigobj/adt_ref.json).
Support test: oriented top face of a flat (untilted) part, whole-category exclusions, tray chains without loops,
supports whose id says plant stand / pedestal / planter / garden / yard skipped (made for big plants); objects with per-frame boxes, box-local
lparts or a tilted box are never touched. F_MIN .95 is a tolerance: objects up to ~5 % over the range are left.
Fix: uniform scale f = min(cap_w / long side, cap_h / height) about the bottom centre (stays on its support, keeps its shape and look);
things resting on it move with it (same transform of their position, own size kept). Floor plants, hanging plants, trees are never touched.
--detect: counts only, no OUT."""
import json, sys, re, copy, argparse, numpy as np

PLANT = re.compile(r"^(plant|plants|potted_plant|potted plant|planter|flower|flowers|flower_pot|flowerpot|vase|orchid|pot|centerpiece|houseplant)$")
TRAY = re.compile(r"^(tray|bowl|platter|tiered_stand|tiered stand|cake_stand|cake stand|serving_tray|fruit_bowl|fruit bowl)$")
CAPS = {"plant": (.40, .65), "tray": (.41, None)}
NOSUP = re.compile(r"^(floor|ground|rug|carpet|mat|wall|ceiling|beam|person|human|terrain|deck|stairs|step|landing|platform|window|door|curtain|picture|mirror|railing|fence|handrail|rail|bed)$")   # whole category (checker: substrings hit windowsill / bedside_table)
SUPID_PLANT = re.compile(r"plant|pedestal|planter|pot_shelf|garden|yard", re.I)   # a plant stand / pedestal / garden pot shelf is made for big plants
NOTDECOR = re.compile(r"lamp|shade|light|hanging", re.I)   # id says it is a lampshade / hanging pot labelled vase / plant
SURF_MIN = .35   # support surface at least this high over the support's own bottom (coffee table .40-.45, dining .75, counter .9; hearth / plinth lower)
TRAY_H_MIN = .20   # flat trays and bowls do not block the view; stacked stands do
F_MIN = .95   # under 5 % over the range: left alone


def fam(o):
    c = str(o.get("category", "")).lower().strip()
    if PLANT.match(c): return "plant"
    if TRAY.match(c): return "tray"
    return None


def static_parts(o):
    P = [p for p in (o.get("parts") or []) if isinstance(p, dict) and "center" in p and "size" in p]
    if not P: P = [b for b in (o.get("boxes") or []) if "center" in b and "size" in b and b.get("frame", -1) in (-1, None)]
    return P


def corners(p):
    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); h = np.asarray(p["size"], float) / 2
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    return c + (s * h) @ R.T


def aabb(P):
    C = np.vstack([corners(p) for p in P]); return C.min(0), C.max(0)


def extent(o):
    """footprint long side, footprint short side, height of the object (box if it has one, else parts AABB)"""
    B = [b for b in (o.get("boxes") or []) if "size" in b and b.get("frame", -1) in (-1, None)]
    if B:
        s = np.asarray(B[0]["size"], float); R = np.asarray(B[0].get("R", np.eye(3)), float)
        up = int(np.argmax(np.abs(R[2, :])))   # box axis that points up
        hz = s[up]; hor = sorted([s[i] for i in range(3) if i != up], reverse=True)
        return hor[0], hor[1], hz
    lo, hi = aabb(static_parts(o)); d = hi - lo; hor = sorted(d[:2], reverse=True); return hor[0], hor[1], d[2]


def is_static(o):
    """static and touchable here: no per-frame boxes, no box-local template parts (lparts, people layer), box not tilted (checker)"""
    if o.get("kind") in ("human", "dynamic") or str(o.get("category", "")).lower() in ("person",) or o.get("lparts"): return False
    for b in (o.get("boxes") or []):
        if b.get("frame", -1) not in (-1, None): return False
        if "R" in b and np.abs(np.asarray(b["R"], float)[2, :]).max() < .95: return False
    return True


def on_part(p, xy, zb, tol=.06, pad=.03):
    """xy over the oriented top face of part p (box / cyl / cup / ell footprint taken as its oriented rectangle) and zb at that top"""
    C = corners(p); top = C[:, 2].max()
    if abs(top - zb) >= tol: return None
    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); h = np.asarray(p["size"], float) / 2
    if np.abs(R[2, :]).max() < .95: return None   # tilted part: no flat top
    loc = (np.r_[xy, c[2]] - c) @ R; up = int(np.argmax(np.abs(R[2, :])))
    return abs(top - zb) if all(abs(loc[i]) <= h[i] + pad for i in range(3) if i != up) else None


def support_of(o, objs, BB, _seen=None):
    """id of the raised support the object rests on, else None"""
    seen = (_seen or set()) | {o.get("id")}
    P = static_parts(o)
    if not P: return None
    lo, hi = aabb(P); zb = lo[2]; cxy = (lo[:2] + hi[:2]) / 2; best = None
    pad = max(.03, .25 * min(hi[:2] - lo[:2]))   # centre may overhang the face edge by a quarter of the object's width (it still rests on it)
    for q in objs:
        if q is o or q.get("id") in seen or q.get("id") not in BB or not is_static(q) or NOSUP.match(str(q.get("category", "")).lower().strip()): continue
        qlo, qhi = BB[q["id"]]
        if qhi[2] - qlo[2] < .25 and not (fam(q) == "tray"): continue
        if not (qlo[0] - .05 <= cxy[0] <= qhi[0] + .05 and qlo[1] - .05 <= cxy[1] <= qhi[1] + .05): continue
        if qlo[2] > zb + .06 or qhi[2] < zb - .06: continue
        for p in static_parts(q):
            d = on_part(p, cxy, zb, pad=pad)
            if d is None or not (corners(p)[:, 2].max() - qlo[2] >= SURF_MIN or fam(q) == "tray"): continue
            if fam(q) == "tray" and not support_of(q, objs, BB, seen): continue   # a tray counts only when it is on a raised support itself
            if best is None or d < best[0]: best = (d, q["id"])
    return None if best is None else best[1]


def xf_point(c, piv, f): return (piv + (np.asarray(c, float) - piv) * f).tolist()


def scale_obj(o, piv, f):
    for key in ("parts",):   # lparts objects never get here (is_static)
        for p in (o.get(key) or []):
            if isinstance(p, dict) and "center" in p and "size" in p:
                p["center"] = xf_point(p["center"], piv, f); p["size"] = (np.asarray(p["size"], float) * f).tolist()
                for k2 in ("t", "floor"):   # wall / floor thickness of cups
                    if isinstance(p.get(k2), (int, float)): p[k2] = float(p[k2]) * f
    for b in (o.get("boxes") or []):
        if "center" in b and "size" in b:
            b["center"] = xf_point(b["center"], piv, f); b["size"] = (np.asarray(b["size"], float) * f).tolist()


def move_obj(o, piv, f):
    """position follows the transform, size kept (a thing resting on a scaled one)"""
    P = static_parts(o)
    if not P: return
    lo, hi = aabb(P); c0 = np.r_[(lo[:2] + hi[:2]) / 2, lo[2]]; d = np.asarray(xf_point(c0, piv, f)) - c0
    for key in ("parts", "boxes"):
        for p in (o.get(key) or []):
            if isinstance(p, dict) and "center" in p: p["center"] = (np.asarray(p["center"], float) + d).tolist()


def scan(sc):
    objs = [o for o in sc.get("objects", []) if o.get("id") is not None]
    BB = {}
    for o in objs:
        P = static_parts(o)
        if P: BB[o["id"]] = aabb(P)
    out = []
    for o in objs:
        fm = fam(o)
        if not fm or not is_static(o) or o["id"] not in BB or NOTDECOR.search(str(o["id"])): continue
        sid = support_of(o, objs, BB)
        if sid is None or SUPID_PLANT.search(str(sid)): continue
        L, S, Hz = extent(o); cw, ch = CAPS[fm]
        if fm == "tray" and Hz < TRAY_H_MIN: continue
        f = min(1.0, cw / max(L, 1e-6), (ch / max(Hz, 1e-6)) if ch else 1.0)
        out.append(dict(id=o["id"], cat=o.get("category"), fam=fm, support=sid, size=[round(L, 3), round(S, 3), round(Hz, 3)], f=round(f, 3), f_exact=f,
                        over=bool(f < F_MIN), src=str(o.get("evidence", ""))[:90]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("log"); ap.add_argument("--detect", action="store_true")
    a = ap.parse_args(); sc = json.load(open(a.inp)); det = scan(sc)
    log = dict(inp=a.inp, code="R8/fix_v38/bigobj/bigobj.py", caps=CAPS, before=dict(n_tabletop=len(det), n_over=sum(d["over"] for d in det)), cands=det, changes=[])
    if a.detect:
        json.dump(log, open(a.log, "w"), indent=1); print(a.inp, log["before"]); return
    byid = {o.get("id"): o for o in sc["objects"]}
    BB = {o["id"]: aabb(static_parts(o)) for o in sc["objects"] if o.get("id") is not None and static_parts(o)}
    for d in sorted([d for d in det if d["over"]], key=lambda d: d["f"]):
        o = byid[d["id"]]; lo, hi = aabb(static_parts(o)); piv = np.r_[(lo[:2] + hi[:2]) / 2, lo[2]]; top0 = hi[2]
        riders = []
        for q in sc["objects"]:   # things resting on it (bottom near its old top, centre over its footprint)
            if q is o or q.get("id") not in BB or not is_static(q): continue
            qlo, qhi = BB[q["id"]]; qc = (qlo[:2] + qhi[:2]) / 2
            if abs(qlo[2] - top0) < .06 and lo[0] <= qc[0] <= hi[0] and lo[1] <= qc[1] <= hi[1] and (qhi - qlo).max() < (hi - lo).max(): riders.append(q)
        scale_obj(o, piv, d["f_exact"])
        for q in riders: move_obj(q, piv, d["f_exact"]); BB[q["id"]] = aabb(static_parts(q))
        BB[o["id"]] = aabb(static_parts(o))
        o["bigobj"] = dict(f=d["f"], old=d["size"], why=f"tabletop {d['fam']} over range {CAPS[d['fam']]}")
        log["changes"].append(dict(id=d["id"], cat=d["cat"], f=d["f"], old=d["size"], new=[round(x * d["f"], 3) for x in d["size"]], support=d["support"],
                                   riders=[q["id"] for q in riders]))
    after = scan(sc); log["after"] = dict(n_tabletop=len(after), n_over=sum(d["over"] for d in after))
    post = sc.setdefault("post", {})
    if isinstance(post, dict): post["bigobj"] = dict(code="R8/fix_v38/bigobj/bigobj.py", n_changes=len(log["changes"]))
    json.dump(sc, open(a.out, "w")); json.dump(log, open(a.log, "w"), indent=1)
    print(a.inp, log["before"], "->", log["after"], [c["id"] for c in log["changes"]])


if __name__ == "__main__":
    main()

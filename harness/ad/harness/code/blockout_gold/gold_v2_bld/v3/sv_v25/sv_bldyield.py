

import argparse, collections, copy, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_common as C
import sv_addcars as A
import traj_replay_check as TR
import traj_clip as TC

CODE_VERSION = "sv_bldyield_v25a"
GROW = TC.GROW; MIN_PIECE = 0.5; MIN_AREA = 8.0; MIN_DEPTH = TC.MIN_DEPTH
TIERS = f"{C.MV}/_check/gold_missing_vehicles_tiered_occ.json"
CACHE = f"{C.G}/gold_new/rounds/FINAL121_SV/cars/_cache"
SELECT = "A,B:5"

SOLID_CLS = ("building", "wall", "fence")
OWN = {t: SOLID_CLS for t in ("building", "house", "facade", "wall", "fence")}

def own_classes(cat):
    for t in ("facade", "building", "house", "wall", "fence"):
        if t in cat:
            return OWN[t]
    return None

def load_sem(key):
    f = (__import__("sys").path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/gm_360")) or __import__("mat360")).sem_path(key, f"{TR.STG}/{key}/materials/points_static_sem.npz")
    if not os.path.exists(f):
        return None
    d = np.load(f); names = [str(x) for x in d["seg_classes"]]
    return d["xyz"].astype(float), d["sem"].astype(int), names

def box_tuple(b):
    return (np.asarray(b["center"], float), np.asarray(b["R"], float), np.abs(np.asarray(b["size"], float)))

def grown_pts(box):
    c, R, s = box
    return TC.box_points(c, R, s, GROW)

def lidar_in(sem, own, box, solid):

    if sem is None or not own:
        return None
    X, L, names = sem; ids = [names.index(n) for n in own if n in names]
    c, R, s = box; s2 = s + 2 * GROW
    lo, hi = C.box_aabb(c, R, s2)
    m = np.all((X >= lo) & (X <= hi), 1) & np.isin(L, ids)
    if not m.any():
        return 0
    Y = X[m]; Y = Y[C.in_box(Y, c, R, s2)]
    if not len(Y):
        return 0
    return int(TR.inside(solid, Y).sum())

def hard_set(key, S, rep_add=None):

    if rep_add is None:
        _, rep_add = A.add_cars(key, S, tiers=TIERS, select=SELECT, occ_cache=CACHE)
    gts = {o["id"]: o for o in C.load_gt360(key)}
    style = A.scene_style(S); _, _, FG = A._mods(); sup = FG.Support(S); lgd = FG.LidarGround(key)
    blocks = C.block_solids(S); out = []
    for r in rep_add["rejected"]:
        if r["reason"] != "bld_interpen":
            continue
        gt = gts.get(r["gt360_id"])
        if gt is None:
            continue
        if r.get("category") == "cone":
            o, _ = A.build_cone(key, gt)
        else:
            o, _ = A.build_vehicle(key, gt, style)
        if o is None:
            continue
        A.land(o, sup, lgd)
        bx = viol_boxes(o, blocks)
        out.append(dict(hid=o["id"], src="rejected_gt360", gt360_id=r["gt360_id"], boxes=bx, cls=gt["cls"]))
    import sv_vehcheck as VC
    vb = VC.check(S)["veh_bld"]; O = {o["id"]: o for o in S["objects"]}
    for vid in sorted({x["veh"] for x in vb}):
        o = O[vid]; bx = viol_boxes(o, blocks)
        if bx:
            out.append(dict(hid=vid, src="scene_vehicle", boxes=bx, cls=C.cat(o)))
    return out, rep_add

def viol_boxes(o, blocks):
    res = []
    for b in o["boxes"]:
        box = box_tuple(b); vol = float(np.prod(box[2]))
        hits = [(bid, ov) for bid, _, ov in C.box_block_overlap(box, blocks) if C.viol(ov, vol)]
        if hits:
            res.append(dict(frame=b.get("frame", -1), box=box, blds=[h[0] for h in hits]))
    return res

def _parts_hit(o, boxes):

    hit = collections.defaultdict(list)
    if "poly" in o and not o.get("parts"):
        s = TR.solids(o)
        if not s:
            return hit
        for bx in boxes:
            if TR.inside(s[0], grown_pts(bx)).any():
                hit["poly"].append(bx)
        return hit
    for i, p in enumerate(o.get("parts") or []):
        if "center" not in p:
            continue
        for bx in boxes:
            U, _ = TC.part_local(p, grown_pts(bx))
            if len(U):
                hit[i].append(bx)
    return hit

def _part_solid(p):
    return (p.get("shape", "box"), np.asarray(p["center"], float), np.asarray(p["R"], float), np.asarray(p["size"], float), p.get("axis"))

def yield_entity(o, boxes, sem, log):

    cat = C.cat(o); own = own_classes(cat); hit = _parts_hit(o, boxes)
    if not hit:
        return "none", o
    o2 = copy.deepcopy(o); rec = dict(id=o["id"], category=cat, own=own, pieces=[])
    changed = False; supported = False
    if "poly" in hit:
        s = TR.solids(o)[0]; n = sum(lidar_in(sem, own, bx, s) or 0 for bx in hit["poly"])
        piece = dict(piece="poly", n_boxes=len(hit["poly"]), own_pts=n, provenance=str(o.get("provenance"))[:60])
        if sem is None or own is None:
            piece["action"] = "logged_no_lidar_class"; rec["pieces"].append(piece); log.append(rec); return "logged", o
        if n > 0:
            piece["action"] = "lidar_supported"; rec["pieces"].append(piece); log.append(rec); return "supported", o
        V = np.asarray(o["poly"], float)
        if TR.is_bld(o):
            B = np.concatenate([grown_pts(bx) for bx in hit["poly"]])
            B = B[TR.inside(s, B)][:, :2]
            V2, a = TC.poly_retreat(V[:, :2], B); piece.update(a)
            if V2 is None and not TC.poly_inferred(o):

                piece["action"] = "kept_observed_no_room"; rec["pieces"].append(piece); rec["result"] = "logged"; log.append(rec)
                return "logged", o
            if V2 is None:
                piece.update(area_m2=round(TC.poly_area(V[:, :2]), 1), height=o.get("height"))
                rec["pieces"].append(piece); rec["result"] = "removed"; log.append(rec); return "removed", None
            z = V[0, 2] if V.shape[1] > 2 else None
            o2["poly"] = [[float(x), float(y)] + ([float(z)] if z is not None else []) for x, y in V2]
        else:
            from shapely.geometry import Polygon
            from shapely.ops import unary_union
            Pg = Polygon(V[:, :2]).buffer(0)
            cut = unary_union([Polygon(bx[0][:2] + (np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * (bx[2][:2] + 2 * GROW)) @ bx[1][:2, :2].T)
                               for bx in hit["poly"]])
            rest = Pg.difference(cut)
            pcs = [q for q in (getattr(rest, "geoms", [rest]) if not rest.is_empty else []) if q.geom_type == "Polygon"]
            kept = sorted([q for q in pcs if q.area >= MIN_PIECE], key=lambda q: -q.area)
            piece.update(action="cut_prism", area_before=round(Pg.area, 2), pieces_after=[round(q.area, 2) for q in kept],
                         fragments_dropped=[round(q.area, 2) for q in pcs if q.area < MIN_PIECE])
            if not kept:
                rec["pieces"].append(piece); rec["result"] = "removed"; log.append(rec); return "removed", None
            from scipy.spatial import cKDTree
            kd = cKDTree(V[:, :2]); outs = []
            for k, q in enumerate(kept):
                xy = np.asarray(q.exterior.coords)[:-1]
                zz = V[kd.query(xy)[1], 2] if V.shape[1] > 2 else np.zeros(len(xy))
                oq = copy.deepcopy(o); oq["id"] = o["id"] if k == 0 else f"{o['id']}_sy{k}"
                oq["poly"] = [[round(float(a_), 4), round(float(b_), 4), round(float(c_), 4)] for (a_, b_), c_ in zip(xy, zz)]
                oq["sv_bldyield"] = dict(version=CODE_VERSION, parent=o["id"], piece=k)
                outs.append(oq)
            rec["pieces"].append(piece); rec["result"] = "changed"; log.append(rec)
            return "changed", outs
        o2["sv_bldyield"] = dict(version=CODE_VERSION, rule="poly_retreat")
        rec["pieces"].append(piece); rec["result"] = "changed"; log.append(rec); return "changed", o2
    P = o2["parts"]; drop = set(); mod = set()
    for i, bxs in sorted(hit.items()):
        p = P[i]; sol = _part_solid(p); n = sum(lidar_in(sem, own, bx, sol) or 0 for bx in bxs)
        piece = dict(piece=i, name=p.get("name"), provenance=p.get("provenance"), shape=p.get("shape", "box"), n_boxes=len(bxs), own_pts=n)
        if sem is None or own is None:
            piece["action"] = "logged_no_lidar_class"; rec["pieces"].append(piece); continue
        if n > 0:
            piece["action"] = "lidar_supported"; supported = True; rec["pieces"].append(piece); continue
        if p.get("shape", "box") != "box":
            piece["action"] = "logged_non_box"; rec["pieces"].append(piece); continue
        U = np.concatenate([TC.part_local(p, grown_pts(bx))[0] for bx in bxs]); s = np.abs(np.asarray(p["size"], float))
        p2, a = TC.retreat(p, U, s); piece.update(a)
        small = p2 is not None and (np.prod(np.abs(np.asarray(p2["size"], float))[:2]) < MIN_AREA or min(np.abs(np.asarray(p2["size"], float))[:2]) < MIN_DEPTH)
        if (p2 is None or small) and not TC.is_inferred(p):

            piece["action"] = "kept_observed_no_room"; rec["pieces"].append(piece); continue
        if p2 is None:
            drop.add(i)
        else:
            if small:
                drop.add(i); piece["action"] = "removed_small_after_retreat"
            else:
                p2["sv_bldyield"] = dict(version=CODE_VERSION, axis=a["axis"], side=a["side"], d=a["d"]); P[i] = p2; mod.add(i)
        changed = True; rec["pieces"].append(piece)
    if not changed:
        rec["result"] = "supported" if supported else "logged"; log.append(rec); return rec["result"], o
    body_before = [p for p in o["parts"] if TC.is_body(p) and "center" in p]
    P2 = [p for k, p in enumerate(P) if k not in drop]
    body = [p for p in P2 if TC.is_body(p) and "center" in p]
    if not body:
        rec["result"] = "removed"; log.append(rec); return "removed", None
    keep = []
    for p in P2:
        if TC.is_body(p) or "center" not in p:
            keep.append(p); continue
        c = np.asarray(p["center"], float)[None]
        def near(bl):
            return any(np.all(np.abs((c - np.asarray(q["center"], float)) @ np.asarray(q["R"], float)) <= np.abs(np.asarray(q["size"], float)) / 2 + 0.5) for q in bl)
        if near(body_before) and not near(body):
            rec.setdefault("orphan_removed", []).append(p.get("name")); continue
        keep.append(p)
    o2["parts"] = keep; o2["boxes"] = [TC.env([x for x in keep if "center" in x])]
    rec["result"] = "changed"; log.append(rec)
    return "changed", o2

def yield_scene(key, S, hard, sem=None, log=None):

    log = [] if log is None else log
    sem = load_sem(key) if sem is None else sem
    byb = collections.defaultdict(list)
    for h in hard:
        for b in h["boxes"]:
            for bid in b["blds"]:
                byb[bid].append(b["box"])
    th0 = TC.thin3_ids(S); new_objs = []; res = {}
    O = {o["id"]: o for o in S["objects"]}
    for bid, bxs in byb.items():
        o = O.get(bid)
        if o is None:
            continue
        st, o2 = yield_entity(o, bxs, sem, log)
        res[bid] = st
        if st == "changed":
            outs = o2 if isinstance(o2, list) else [o2]
            g0 = TC.n_groups(o.get("parts") or []); g1 = max([TC.n_groups(x.get("parts") or []) for x in outs])
            th1 = TC.thin3_ids(dict(objects=outs)); was_thin = str(o["id"]) in th0
            bad = []
            if o.get("parts") and g1 > g0:
                bad.append(f"fragments {g0}->{g1}")
            if not was_thin and th1:
                bad.append("thin3_new")
            if bad:
                log.append(dict(id=bid, result="restored", why=bad)); res[bid] = "restored"; continue
            new_objs.append((bid, outs))
        elif st == "removed":
            new_objs.append((bid, []))
    rep = {bid: outs for bid, outs in new_objs}

    def compose(rp):
        objs = []
        for o in S["objects"]:
            if o["id"] in rp:
                objs += rp[o["id"]]
            else:
                objs.append(o)
        S2 = dict(S); S2["objects"] = objs
        return S2

    for _ in range(5):
        S2 = compose(rep); blocks = C.block_solids(S2); clear = set()
        for h in hard:
            if all(not [1 for bid, _, ov in C.box_block_overlap(b["box"], blocks) if C.viol(ov, float(np.prod(b["box"][2])))] for b in h["boxes"]):
                clear.add(h["hid"])
        useless = [bid for bid in rep if not any(h["hid"] in clear for h in hard if any(bid in b["blds"] for b in h["boxes"]))]
        if not useless:
            break
        for bid in useless:
            rep.pop(bid); res[bid] = "restored"; log.append(dict(id=bid, result="restored", why=["no hard object cleared by this cut"]))
    return compose(rep), res, log

def yield_and_readd(key, S, drop=()):
    t0 = time.time(); log = []
    hard, rep0 = hard_set(key, S)
    summ = dict(key=key, code=CODE_VERSION, n_hard=len(hard), n_hard_rejected=sum(1 for h in hard if h["src"] == "rejected_gt360"),
                n_hard_scene=sum(1 for h in hard if h["src"] == "scene_vehicle"))
    if not hard:
        summ.update(changed=False, secs=round(time.time() - t0, 1)); return S, dict(summary=summ, log=log)
    S1, res, log = yield_scene(key, S, hard, log=log)
    summ["entities"] = dict(collections.Counter(res.values()))

    targets = {h["gt360_id"] for h in hard if h["src"] == "rejected_gt360"}
    S2, rep1 = A.add_cars(key, S1, tiers=TIERS, select=SELECT, occ_cache=CACHE)
    ids1 = {o["id"] for o in S1["objects"]}
    add = [o for o in S2["objects"] if o.get("sv_add") and o["id"] not in ids1 and o["sv_add"].get("gt360_id") in targets and o["id"] not in set(drop)]
    for o in add:
        o["sv_add"] = dict(o["sv_add"], readd_by=CODE_VERSION)
    S3 = dict(S1); S3["objects"] = S1["objects"] + add
    still = [dict(gt360_id=r["gt360_id"], reason=r["reason"], hits=r.get("bld_hits") or r.get("overlaps")) for r in rep1["rejected"]
             if r["gt360_id"] in targets and r["gt360_id"] not in {o["sv_add"]["gt360_id"] for o in add}]

    import sv_vehcheck as VC
    vb_after = VC.check(S3)["counts"] if summ["n_hard_scene"] else None
    summ.update(readded=len(add), readded_ids=[o["id"] for o in add], still_rejected=len(still),
                changed=bool(add) or any(v in ("changed", "removed") for v in res.values()), veh_bld_after=vb_after,
                secs=round(time.time() - t0, 1))
    S3.setdefault("converted_from", {})
    if isinstance(S3["converted_from"], dict):
        S3["converted_from"]["sv_bldyield"] = dict(version=CODE_VERSION, readded=len(add))
    return S3, dict(summary=summ, still_rejected=still, entities=res, log=log,
                    hard=[dict(hid=h["hid"], src=h["src"], cls=h["cls"], n_boxes=len(h["boxes"]),
                               blds=sorted({b for x in h["boxes"] for b in x["blds"]})) for h in hard])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--log", default=""); ap.add_argument("--drop", default="")
    a = ap.parse_args()
    S = json.load(open(a.inp))
    S2, lg = yield_and_readd(a.key, S, [x for x in a.drop.split(",") if x])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(S2, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
    C.jdump(lg, a.log or os.path.splitext(a.out)[0] + "_bldyield.json")
    print(a.key, json.dumps(lg["summary"], default=str), flush=True)

if __name__ == "__main__":
    main()

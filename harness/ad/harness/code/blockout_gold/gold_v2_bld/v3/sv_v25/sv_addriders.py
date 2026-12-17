

import argparse, collections, copy, glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_common as C, sv_detect as D, sv_addcars as A

CODE_VERSION = "sv_addriders_v25b"
_HREF = None

def rider_h_ref():

    global _HREF
    if _HREF is None:
        cf = f"{D.CACHE_DIR}/rider_h_ref.json" if hasattr(D, "CACHE_DIR") else f"{C.G}/gold_new/rounds/FINAL121_SV/cars/_cache/rider_h_ref.json"
        if os.path.exists(cf):
            _HREF = json.load(open(cf))["h"]
        else:
            H = [float(np.median([t["size"][2] for t in o["track"]])) for f in glob.glob(f"{C.MV}/waymo/*/objects_gt_360.json")
                 for o in json.load(open(f))["objects"] if o["cls"] == "cyclist"]
            _HREF = float(np.median(H)); C.jdump(dict(h=_HREF, n=len(H), src="median track height of Waymo cyclist GT boxes, objects_gt_360"), cf)
    return _HREF

def _f16more():
    import f16_more as FM
    return FM

def raise_box(b, h):
    s = list(b["size"])
    if s[2] >= h:
        return b
    c = list(b["center"]); bot = c[2] - s[2] / 2; s[2] = h; c[2] = bot + h / 2
    return dict(b, center=c, size=s)

def humans_inside(o, S):
    hum = [q for q in S["objects"] if q.get("kind") == "human" and q.get("boxes")]
    if not hum:
        return None
    fo = C.frame_boxes(o); best = (0.0, None)
    for q in hum:
        fq = C.frame_boxes(q); fr = set(fo) & set(fq) if -1 not in fo else set(fq)
        if not fr:
            continue
        n = sum(1 for f in fr if C.in_box(C.box_at(fq, f)[0][None], *C.box_at(fo, f))[0])
        sh = n / len(fr)
        if sh > best[0]:
            best = (sh, q["id"])
    return best if best[0] >= 0.5 else None

def rider_object(key, gt, moto, oid):
    FM = _f16more(); ds = key.split("_")[0]; tr = sorted(gt["track"], key=lambda t: t["f"]); h = rider_h_ref() if ds == "nuscenes" else 0.0
    bx = [raise_box(dict(frame=int(x["f"]), center=[float(v) for v in x["center"]], size=[float(v) for v in x["size"]], R=C.yaw_R(x["R"]).tolist()), h) for x in tr]
    ref = np.median([b["size"] for b in bx], 0)
    o = dict(id=oid, category="rider_vehicle", kind="dynamic", src="gt360", conf=0.95, boxes=bx,
             lparts=FM.cyclist_parts(float(ref[0]), float(ref[1]), float(ref[2]), oid, moto=moto), lparts_size=[float(x) for x in ref],
             vehicle_tmpl=dict(template="motorcyclist" if moto else "cyclist", how="sv cars3: gt360 track + f16 cyclist_parts (bike + seated glyph)",
                               src_cls=gt["cls"], size_ref=[float(x) for x in ref], version="f16_rider_v24"))
    return o

def convert_existing(o, key, gt, moto):
    FM = _f16more(); ds = key.split("_")[0]; h = rider_h_ref() if ds == "nuscenes" else 0.0
    before = C.cat(o)
    if C.is_static_box(o):
        b = raise_box(o["boxes"][0], h); o["boxes"] = [b]; ref = np.abs(np.asarray(b["size"], float))
        lp = FM.cyclist_parts(float(ref[0]), float(ref[1]), float(ref[2]), o["id"], moto=moto)
        import replace_vehicles_v4 as RV
        o["parts"] = RV.to_world(lp, np.asarray(b["center"], float), np.asarray(b["R"], float)); o.pop("lparts", None); o.pop("lparts_size", None)
    else:
        o["boxes"] = [raise_box(b, h) for b in o["boxes"]]; ref = np.median([b["size"] for b in o["boxes"]], 0)
        o["lparts"] = FM.cyclist_parts(float(ref[0]), float(ref[1]), float(ref[2]), o["id"], moto=moto); o["lparts_size"] = [float(x) for x in ref]
        o.pop("parts", None)
    o["category"] = "rider_vehicle"
    o["vehicle_tmpl"] = dict(template="motorcyclist" if moto else "cyclist", how="sv cars3: existing bike without rider -> f16 cyclist_parts",
                             src_cls=gt["cls"], size_ref=[float(x) for x in ref], version="f16_rider_v24", category_before=before)
    return o

def has_rider(o):
    ps = (o.get("lparts") or []) + (o.get("parts") or [])
    return any(p.get("role") == "head" or p.get("shape") == "ell" for p in ps)

def all_gt_rows(key, S, gts):

    ids, fam = D.scene_index(S); attrs = D.ridden_attr(); out = []
    for o in gts.values():
        fm = D.family(o["cls"])
        if fm not in ("two_wheeler", "cyclist"):
            continue
        if fm == "cyclist":
            ridden = True
        else:
            a = attrs.get(str(o["src_id"])); ridden = None if a is None else (a.get("with_rider", 0) > a.get("without_rider", 0))
        if not (ridden or (ridden is None and o.get("moving"))):
            continue
        how, mid, md = D.match(o, ids, fam, fm)
        out.append(dict(id=o["id"], src_id=o["src_id"], cls=o["cls"], family=fm, ridden=ridden, moving=bool(o.get("moving")),
                        tier="all", nf_occ=None, min_range_m=round(D.min_range(key, o), 1), matched=how, match_id=mid, match_dist_m=md))
    return out

def add_riders(key, base, gt360=None, select="A,B:5", occ_cache=None, drop=()):
    t0 = time.time(); _, _, FG = A._mods(); ds = key.split("_")[0]
    S0 = json.load(open(base)) if isinstance(base, str) else base; S = copy.deepcopy(S0)
    gts = {o["id"]: o for o in C.load_gt360(key, gt360)}
    if select == "all":
        cands = all_gt_rows(key, S0, gts)
    else:
        det = D.detect(key, S0, gt360, occ_cache)
        cands = [r for r in det["rows"] if r["family"] in ("two_wheeler", "cyclist") and (r["ridden"] or (r["ridden"] is None and r["moving"])) and D.sel(r, select)]
    blocks = C.block_solids(S); sup = FG.Support(S); lgd = FG.LidarGround(key)
    byid = {str(o["id"]): o for o in S["objects"]}
    added, converted, rejected, skipped, bld = [], [], [], [], []
    for r in cands:
        gt = gts[r["id"]]; moto = ("motor" in gt["cls"])
        row = dict(gt360_id=r["id"], src_id=gt["src_id"], cls=gt["cls"], family="rider", template="motorcyclist" if moto else "cyclist",
                   tier=r["tier"], nf_occ=r["nf_occ"], min_range_m=r["min_range_m"], moving=bool(gt.get("moving")))
        if r["matched"] == "id":
            o = byid.get(str(r["match_id"]))
            if o is None or has_rider(o) or C.is_rider_obj(o):
                skipped.append(dict(row, reason="existing_has_rider", match_id=r["match_id"])); continue
            hi = humans_inside(o, S)
            if hi:
                skipped.append(dict(row, reason="person_already_on_bike", person=hi[1])); continue
            if o["id"] in drop:
                rejected.append(dict(row, reason="gate_regression", id=o["id"])); continue
            o2 = convert_existing(copy.deepcopy(o), key, gt, moto)
            bh = A.bld_hits(o2, blocks)
            if bh:
                rejected.append(dict(row, reason="bld_interpen_after_raise", id=o["id"], bld_hits=bh)); continue
            o.clear(); o.update(o2); o["sv_add"] = dict(version=CODE_VERSION, gt360_id=r["id"], tier=r["tier"], family="rider", converted=True)
            converted.append(dict(row, id=o["id"], category_before=o2["vehicle_tmpl"]["category_before"], n_frames=len(o["boxes"]))); continue
        if r["matched"]:
            skipped.append(dict(row, reason="dup_" + r["matched"], match_id=r["match_id"])); continue
        oid = C.gold_id(ds, gt["src_id"])
        if oid in byid:
            skipped.append(dict(row, reason="dup_id_collision")); continue
        o = rider_object(key, gt, moto, oid)
        hi = humans_inside(o, S)
        if hi:
            skipped.append(dict(row, reason="person_already_on_bike", person=hi[1])); continue
        lnd = A.land(o, sup, lgd)
        row.update(id=oid, category="rider_vehicle", static=False, n_frames=len(o["boxes"]), box=dict(first=o["boxes"][0], last=o["boxes"][-1]), land=lnd)
        if oid in drop:
            rejected.append(dict(row, reason="gate_regression")); continue
        bh = A.bld_hits(o, blocks)
        if bh:
            rejected.append(dict(row, reason="bld_interpen", bld_hits=bh))
            bld.append(dict(key=key, gt360_id=r["id"], id=oid, cls=gt["cls"], tier=r["tier"], static=False, hits=bh, box=row["box"])); continue
        pool = [(q, *A.track_aabb(q)) for q in S["objects"] if (C.is_vehicle_obj(q) or C.is_rider_obj(q)) and q.get("boxes")]
        vh = [h for h in A.veh_hits(o, pool) if h["viol_frames"] > 0]
        if vh:
            rejected.append(dict(row, reason="veh_interpen", overlaps=vh)); continue
        o["sv_add"] = dict(version=CODE_VERSION, gt360_id=r["id"], tier=r["tier"], nf_occ=r["nf_occ"], family="rider")
        S["objects"].append(o); byid[oid] = o; added.append(row)
    S.setdefault("converted_from", {})
    if isinstance(S["converted_from"], dict):
        S["converted_from"]["sv_addriders"] = dict(version=CODE_VERSION, base=base if isinstance(base, str) else None, select=select, added=len(added), converted=len(converted))
    rep = dict(key=key, base=base if isinstance(base, str) else None, code=CODE_VERSION, select=select, rider_h_ref=rider_h_ref(),
               summary=dict(candidates=len(cands), added=len(added), converted=len(converted), rejected=len(rejected),
                            rejected_by=dict(collections.Counter(x["reason"] for x in rejected)), skipped_by=dict(collections.Counter(x["reason"] for x in skipped)),
                            secs=round(time.time() - t0, 1)),
               added=added, converted=converted, rejected=rejected, skipped=skipped, bld_vs_gtcar=bld)
    return S, rep

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--gt360", default=None); ap.add_argument("--select", default="A,B:5"); ap.add_argument("--occ_cache", default=None); ap.add_argument("--drop", default="")
    a = ap.parse_args()
    S, rep = add_riders(a.key, a.base, a.gt360, a.select, a.occ_cache, set(x for x in a.drop.split(",") if x))
    os.makedirs(a.out, exist_ok=True); C.jdump(rep, f"{a.out}/added_riders.json")
    json.dump(S, open(f"{a.out}/scene.json.tmp", "w")); os.replace(f"{a.out}/scene.json.tmp", f"{a.out}/scene.json")
    print(a.key, json.dumps(rep["summary"]), flush=True)

if __name__ == "__main__":
    main()

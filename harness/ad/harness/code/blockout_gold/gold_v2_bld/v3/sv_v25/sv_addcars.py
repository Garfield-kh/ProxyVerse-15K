#!/usr/bin/env python
"""sv_addcars (FINAL121_SV) -- GENERIC FIX: add the GT vehicles / parked two-wheelers / traffic cones that the side cameras see
(unoccluded) but the gold scene lacks.  Same placement as the v4b vehicle layer (vehicle_tmpl/replace_vehicles_v4.py):
  template  replace_vehicles_v4.classify (dataset class + GT box size; no photo votes exist for the new vehicles) -> Waymo
            'undetermined_generic' / nuScenes size_fallback -> v4 size-only car->pickup rule; head = template default;
            parts = vehicle_templates_v4.vehicle_parts(template, GT L, W, H)  (all parts inside the GT box, wheels on its bottom).
  static    (GT static, not moving): ONE box frame -1 = the GT track's median centre / median size, yaw of the track sample nearest the
            median centre (= replace_vehicles_v4.static_frame 'label_track'); world parts on it.
  moving    per-frame boxes = the objects_gt_360 track exactly (front-camera frame numbers; nuScenes keyframes interpolated to the front
            timestamps, no extrapolation: frames outside the track have no box, the renderer hides the object there); R = yaw of the
            GT R (gold boxes are upright); lparts in the box frame at the median size (renderer scales per frame).
  cones     category 'cone', one static GT box, no parts (drawn by the renderer's cone template like every gold cone).
  barriers / other movable objects: no template without a photo subtype vote -> listed only.
  landing   = f16_post step E (f16_ground): only a FLOATING box is lowered -- gap = bottom - highest support under 9 bottom samples
            (ground slab, or a static solid top <= bottom + 5 cm; f16_ground.Support); gap > 0.2 m (FG.GAP) and <= 1.5 m -> z -= gap
            (z only, never lifted, as E); kept when the bottom is within 0.3 m of the LiDAR ground (f16_ground.LidarGround: the slab
            is wrong there, the GT z is right); tracks: every floating frame to contact (land_track).
Not added (counted): ridden two-wheelers (nuScenes cycle.with_rider majority / Waymo cyclist -- the rider is a person, gold people are
temporal SMPL only), side-only people, duplicates (same GT id in the scene, centre track within 2.5 m of a scene vehicle, or plan
overlap >= 30 % of the smaller box with a scene / already-added vehicle in a shared frame).
Rejected (kept out, logged in added.json 'rejected'):
  bld_interpen  the GT box enters a building / house / facade / wall / fence solid (> max(0.05 m3, 2 %), traj_replay_check rule) in any
                frame: GT is the truth, so the building is wrong -> not added here; listed for the building-fix module (BLD_VS_GTCAR).
  veh_interpen  overlaps a scene / added vehicle beyond the same threshold but < 30 % (not a duplicate).
CLI:  python sv_addcars.py --key K --base scene.json [--gt360 F] [--tiers gold_missing_vehicles_tiered_occ.json] [--select A,B:5]
                           --out DIR      -> DIR/scene.json, DIR/added.json
Import: add_cars(key, base_scene_dict_or_path, ...) -> (scene, report).  No scene ids anywhere."""
import argparse, collections, copy, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_common as C
import sv_detect as D

CODE_VERSION = "sv_addcars_v25a"
DUP_SHARE = 0.30
FLOAT_MAX, TOUCH, LGUARD, FG_GAP = 1.5, 0.02, 0.3, 0.2      # = f16_ground MAXDROP, TOUCH, LGUARD, GAP
NUS_SHORT = {"vehicle.car": "car", "vehicle.truck": "truck", "vehicle.bus.rigid": "bus", "vehicle.bus.bendy": "bus", "vehicle.trailer": "trailer",
             "vehicle.construction": "construction_vehicle", "vehicle.motorcycle": "motorcycle", "vehicle.bicycle": "bicycle",
             "vehicle.emergency.police": "car", "vehicle.emergency.ambulance": "emergency_vehicle"}


def _mods():
    import replace_vehicles_v4 as RV
    import vehicle_templates_v4 as VT
    import f16_ground as FG
    return RV, VT, FG


def pick_template(ds, cls, size):
    """replace_vehicles_v4 decision chain without photo votes -> (template, how, detail)"""
    RV, VT, _ = _mods()
    src_cls = cls if ds == "nuscenes" else "vehicle"
    t, how, det = RV.classify(ds, src_cls, size, None, None, None)
    if t is None and ds == "waymo" and how == "undetermined":
        t, how = "vehicle", "undetermined_generic"
    if t is None and how == "undetermined":
        t, how, fdet = RV.size_fallback(ds, src_cls, size, None, None); det = dict(det, **fdet)
    if t is not None and ds == "nuscenes" and src_cls == "vehicle.car" and t != "convertible":
        if RV.size_ok("pickup", size) and not any(RV.size_ok(x, size) for x in ("sedan", "hatchback", "suv", "mpv", "van")):
            det["v4_from"] = t; t = "pickup"; how = how + "+v4_car_pickup(size_only)"
    return t, how, det


def scene_style(S):
    """nuScenes gold scenes keep vehicles either as raw 'vehicle.*' categories or as short ones; follow the scene's majority"""
    c = collections.Counter("raw" if C.cat(o).startswith("vehicle.") else "short" for o in S["objects"] if C.is_vehicle_obj(o))
    return "raw" if c["raw"] > c["short"] else "short"


def build_vehicle(key, gt, S_style):
    RV, VT, _ = _mods()
    ds = key.split("_")[0]; cls = gt["cls"]
    tr = sorted(gt["track"], key=lambda t: t["f"])
    size = np.median([t["size"] for t in tr], 0)
    t, how, det = pick_template(ds, cls, size)
    if t is None:
        return None, dict(reason="no_template", how=how)
    oid = C.gold_id(ds, gt["src_id"]); bendy = (cls == "vehicle.bus.bendy"); head = None
    info = dict(template=t, how=how, src_cls=cls if ds == "nuscenes" else "vehicle", size_ref=[float(x) for x in size], bendy=bendy,
                version="vehicle_tmpl_v4_v23c")
    if t in VT.HEADS:
        head = VT.HEADS[t]; info.update(head=head, head_src="template_default(no_head_vote)")
    parts = VT.vehicle_parts(t, float(size[0]), float(size[1]), float(size[2]), oid, bendy=bendy, head=head)
    inside, th, vol, nroles = VT.check_parts(parts, *[float(x) for x in size])
    static = bool(gt.get("static")) and not bool(gt.get("moving"))
    if ds == "waymo":
        category = RV.CAT_OF[t]; info["category_before"] = "vehicle"
    else:
        category = cls if S_style == "raw" else NUS_SHORT.get(cls, RV.CAT_OF.get(t, "vehicle"))
    o = dict(id=oid, category=category, kind="static" if static else "dynamic", src="gt360", conf=0.95)
    if static:
        Cc = np.array([x["center"] for x in tr]); c = np.median(Cc, 0)
        Rm = C.yaw_R(tr[int(np.argmin(np.linalg.norm(Cc - c, axis=1)))]["R"])
        o["boxes"] = [dict(frame=-1, center=c.tolist(), size=[float(x) for x in size], R=Rm.tolist())]
        o["parts"] = RV.to_world(parts, c, Rm)
    else:
        o["boxes"] = [dict(frame=int(x["f"]), center=[float(v) for v in x["center"]], size=[float(v) for v in x["size"]], R=C.yaw_R(x["R"]).tolist()) for x in tr]
        o["lparts"] = parts; o["lparts_size"] = [float(x) for x in size]
    o["vehicle_tmpl"] = info
    return o, dict(template=t, how=how, inside=inside, min_thick=round(th, 3), n_parts=len(parts), n_roles=nroles, static=static)


def build_cone(key, gt):
    ds = key.split("_")[0]; tr = gt["track"]
    Cc = np.array([x["center"] for x in tr]); c = np.median(Cc, 0); size = np.median([x["size"] for x in tr], 0)
    Rm = C.yaw_R(tr[int(np.argmin(np.linalg.norm(Cc - c, axis=1)))]["R"])
    o = dict(id=C.gold_id(ds, gt["src_id"]), category="cone", kind="static", src="gt360", conf=0.95,
             boxes=[dict(frame=-1, center=c.tolist(), size=[float(x) for x in size], R=Rm.tolist())])
    return o, dict(template="renderer:cone", static=True)


# ------------------------------------------------------------------ landing
def _bottom(b):
    c, R, s = np.asarray(b["center"], float), np.asarray(b["R"], float), np.abs(np.asarray(b["size"], float))
    U = np.array([[x, y, -0.5] for x in (-0.45, 0, 0.45) for y in (-0.45, 0, 0.45)])
    W = (R @ (U * s).T).T + c
    return W[:, :2], float(c[2] - s[2] / 2)


def land_dz(b, sup, lgd, oid):
    X, zb = _bottom(b)
    g = sup.R.ground_z(X); f = np.isfinite(g)
    if f.sum() < 3:
        return None, "no_ground"
    gap = zb - float(np.max(g[f]))
    if gap > TOUCH:
        s = sup.support(X, zb, {oid}); fs = np.isfinite(s)
        if fs.sum() >= 3:
            gap = zb - float(np.max(s[fs]))
    if gap <= FG_GAP:
        return 0.0, ("contact" if gap >= -TOUCH else "below_slab_kept")
    if lgd is not None:
        lg = lgd.lg(np.asarray(b["center"])[:2])
        if lg is not None and zb - lg <= LGUARD:
            return 0.0, "on_lidar_ground"
    if gap > FLOAT_MAX:
        return 0.0, "float_large_kept"
    return -gap, "landed"


def land(o, sup, lgd):
    bx = o["boxes"]
    res = [land_dz(b, sup, lgd, o["id"]) for b in bx]
    dz = np.array([r[0] if r[0] is not None else 0.0 for r in res])
    dzs = dz          # f16_ground.land_track t2: every floating frame lands to contact (no median smoothing)
    for b, d in zip(bx, dzs):
        if d:
            b["center"] = [b["center"][0], b["center"][1], b["center"][2] + float(d)]
    for p in o.get("parts") or []:
        if dzs[0]:
            p["center"] = [p["center"][0], p["center"][1], p["center"][2] + float(dzs[0])]
    how = collections.Counter(r[1] for r in res)
    return dict(how=dict(how), dz_med=round(float(np.median(dzs)), 3), dz_max_abs=round(float(np.max(np.abs(dzs))), 3) if len(dzs) else 0)


# ------------------------------------------------------------------ gates
def track_aabb(o):
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for b in o["boxes"]:
        l, h = C.box_aabb(np.asarray(b["center"], float), np.asarray(b["R"], float), np.abs(np.asarray(b["size"], float)))
        lo = np.minimum(lo, l); hi = np.maximum(hi, h)
    return lo, hi


def bld_hits(o, blocks):
    lo, hi = track_aabb(o)
    cand = [b for b in blocks if not (np.any(b["lo"] > hi) or np.any(b["hi"] < lo))]
    if not cand:
        return []
    hits = collections.defaultdict(lambda: [0, 0.0, None, ""])
    for b in o["boxes"]:
        box = (np.asarray(b["center"], float), np.asarray(b["R"], float), np.abs(np.asarray(b["size"], float)))
        vol = float(np.prod(box[2]))
        for bid, bc, ov in C.box_block_overlap(box, cand):
            if C.viol(ov, vol):
                h = hits[bid]; h[0] += 1; h[3] = bc
                if ov > h[1]:
                    h[1] = ov; h[2] = b.get("frame", -1)
    return [dict(bld=k, category=v[3], frames=v[0], max_ov_m3=round(v[1], 3), worst_frame=v[2]) for k, v in hits.items()]


def veh_hits(o, others):
    """[(other id, max overlap m3, max share of smaller, frames)] against other vehicle objects (shared frames; static = every frame)"""
    lo, hi = track_aabb(o); fo = C.frame_boxes(o); out = []
    for q, qlo, qhi in others:
        if np.any(qlo > hi) or np.any(qhi < lo):
            continue
        fq = C.frame_boxes(q)
        frames = set(fo) | set(fq) if (-1 in fo or -1 in fq) else set(fo) & set(fq)
        mx, ms, nf = 0.0, 0.0, 0
        for f in frames:
            a = C.box_at(fo, f); b = C.box_at(fq, f)
            if a is None or b is None:
                continue
            ov = C.box_box_overlap(a, b)
            if ov <= 0:
                continue
            sh = ov / max(1e-6, min(np.prod(a[2]), np.prod(b[2])))
            if C.viol(ov, min(np.prod(a[2]), np.prod(b[2]))):
                nf += 1
            mx = max(mx, ov); ms = max(ms, sh)
            if -1 in fo and -1 in fq:
                break
        if mx > 0:
            out.append(dict(other=q["id"], other_cat=C.cat(q), max_ov_m3=round(mx, 3), max_share=round(ms, 3), viol_frames=nf))
    return out


# ------------------------------------------------------------------ main entry
def load_tiers(path, key):
    if not path:
        return None
    if not os.path.exists(path):   # gold-set tier file absent (new key, not one of the gold scenes) -> no tier entries
        return []
    d = json.load(open(path))
    return d.get(key, []) if isinstance(d, dict) else [r for r in d if r.get("key") == key]


def add_cars(key, base, gt360=None, tiers=None, select="A,B:5", occ_cache=None, add_cones=True):
    t0 = time.time(); _, _, FG = _mods(); ds = key.split("_")[0]
    S0 = json.load(open(base)) if isinstance(base, str) else base
    S = copy.deepcopy(S0)
    det = D.detect(key, S0, gt360, occ_cache)
    gts = {o["id"]: o for o in C.load_gt360(key, gt360)}
    rows = {r["id"]: r for r in det["rows"]}
    T = load_tiers(tiers, key) if isinstance(tiers, str) else tiers
    # candidate vehicles: the tier list (if given) filtered by the selection spec on (tier, max unoccluded side frames); else the detector
    cands = []
    if T is not None:
        for m in T:
            nf = max((m.get("side_vis_occ") or {}).values() or [0])
            if D.sel(dict(tier=m["tier"], nf_occ=nf), select):
                r = rows.get(m["id"])
                cands.append(dict(r or {}, id=m["id"], tier=m["tier"], nf_occ=nf, list_row=True, in_detector=r is not None))
    else:
        cands = [dict(r, list_row=False, in_detector=True) for r in det["rows"] if r["family"] in ("vehicle", "two_wheeler", "cyclist") and D.sel(r, select)]
    other = [r for r in det["rows"] if r["family"] in ("cone", "barrier", "other") and r["matched"] is None and D.sel(r, select)]
    style = scene_style(S)
    blocks = C.block_solids(S)
    sup = FG.Support(S); lgd = FG.LidarGround(key)
    veh_pool = []
    for q in S["objects"]:
        if C.is_vehicle_obj(q) or C.is_rider_obj(q):
            lo, hi = track_aabb(q) if q.get("boxes") else (None, None)
            if lo is not None:
                veh_pool.append((q, lo, hi))
    ids = {str(o["id"]) for o in S["objects"]}
    added, rejected, dup, skipped, listed = [], [], [], [], []
    bld_list = []
    for cnd in cands:
        gt = gts.get(cnd["id"]); rr = rows.get(cnd["id"], {})
        base_row = dict(gt360_id=cnd["id"], src_id=gt["src_id"] if gt else cnd.get("src_id"), cls=gt["cls"] if gt else cnd.get("cls"),
                        tier=cnd["tier"], nf_occ=cnd.get("nf_occ"), min_range_m=rr.get("min_range_m"),
                        moving=bool(gt.get("moving")) if gt else None)
        if gt is None:
            skipped.append(dict(base_row, reason="not_in_gt360")); continue
        fam = D.family(gt["cls"])
        if fam == "cyclist" or (fam == "two_wheeler" and (rr.get("ridden") or (rr.get("ridden") is None and gt.get("moving")))):
            skipped.append(dict(base_row, reason="ridden_two_wheeler", family=fam)); continue
        if rr.get("matched"):
            dup.append(dict(base_row, reason="dup_" + rr["matched"], match_id=rr.get("match_id"), match_dist_m=rr.get("match_dist_m"))); continue
        o, info = build_vehicle(key, gt, style)
        if o is None:
            skipped.append(dict(base_row, **info)); continue
        if o["id"] in ids:
            dup.append(dict(base_row, reason="dup_id_collision", match_id=o["id"])); continue
        lnd = land(o, sup, lgd)
        row = dict(base_row, id=o["id"], category=o["category"], family=fam, static=info["static"], template=info["template"], how=info["how"],
                   n_frames=len(o["boxes"]), box=o["boxes"][0] if info["static"] else dict(first=o["boxes"][0], last=o["boxes"][-1]),
                   land=lnd, template_inside=info["inside"])
        bh = bld_hits(o, blocks)
        if bh:
            rejected.append(dict(row, reason="bld_interpen", bld_hits=bh))
            bld_list.append(dict(key=key, gt360_id=cnd["id"], id=o["id"], cls=gt["cls"], tier=cnd["tier"], static=info["static"], hits=bh,
                                 box=row["box"])); continue
        vh = veh_hits(o, veh_pool)
        dupv = [h for h in vh if h["max_share"] >= DUP_SHARE]
        badv = [h for h in vh if h["viol_frames"] > 0 and h["max_share"] < DUP_SHARE]
        if dupv:
            dup.append(dict(row, reason="dup_overlap", overlaps=dupv)); continue
        if badv:
            rejected.append(dict(row, reason="veh_interpen", overlaps=badv)); continue
        row["gate"] = dict(bld="ok", veh="ok", veh_touch=[h for h in vh][:5])
        o["sv_add"] = dict(version=CODE_VERSION, gt360_id=cnd["id"], tier=cnd["tier"], nf_occ=cnd.get("nf_occ"), family=fam)
        S["objects"].append(o); ids.add(o["id"]); veh_pool.append((o, *track_aabb(o))); added.append(row)
    for r in other:
        gt = gts[r["id"]]
        base_row = dict(gt360_id=r["id"], src_id=gt["src_id"], cls=gt["cls"], family=r["family"], tier=r["tier"], nf_occ=r["nf_occ"],
                        min_range_m=r["min_range_m"], center_mid=r["center_mid"], size=r["size"])
        if r["family"] != "cone" or not add_cones:
            listed.append(dict(base_row, reason="no_template")); continue
        o, info = build_cone(key, gt)
        if o["id"] in ids:
            dup.append(dict(base_row, reason="dup_id_collision")); continue
        lnd = land(o, sup, lgd)
        row = dict(base_row, id=o["id"], category="cone", static=True, template=info["template"], box=o["boxes"][0], land=lnd)
        bh = bld_hits(o, blocks)
        if bh:
            rejected.append(dict(row, reason="bld_interpen", bld_hits=bh))
            bld_list.append(dict(key=key, gt360_id=r["id"], id=o["id"], cls=gt["cls"], tier=r["tier"], static=True, hits=bh, box=row["box"])); continue
        vh = [h for h in veh_hits(o, veh_pool) if h["viol_frames"] > 0]
        if vh:
            rejected.append(dict(row, reason="veh_interpen", overlaps=vh)); continue
        o["sv_add"] = dict(version=CODE_VERSION, gt360_id=r["id"], tier=r["tier"], nf_occ=r["nf_occ"], family="cone")
        S["objects"].append(o); ids.add(o["id"]); added.append(row)
    S.setdefault("converted_from", {})
    if isinstance(S["converted_from"], dict):
        S["converted_from"]["sv_addcars"] = dict(version=CODE_VERSION, base=base if isinstance(base, str) else None, select=select,
                                                 added=len(added), rule=__doc__.split("\n")[0])
    cnt = collections.Counter()
    for a in added:
        k = "cone" if a.get("category") == "cone" else ("two_wheeler" if a["family"] == "two_wheeler" else ("static" if a["static"] else "moving"))
        cnt[k] += 1
    rep = dict(key=key, base=base if isinstance(base, str) else None, code=CODE_VERSION, select=select, tiers=tiers if isinstance(tiers, str) else None,
               summary=dict(candidates=len(cands), added=len(added), added_by=dict(cnt),
                            added_by_tier=dict(collections.Counter(a["tier"] for a in added if a.get("category") != "cone")),
                            rejected=len(rejected), rejected_by=dict(collections.Counter(r["reason"] for r in rejected)),
                            duplicate=len(dup), duplicate_by=dict(collections.Counter(r["reason"] for r in dup)),
                            skipped_by=dict(collections.Counter(r["reason"] for r in skipped)),
                            ridden_two_wheelers=sum(1 for r in skipped if r["reason"] == "ridden_two_wheeler"),
                            other_listed=len(listed), other_listed_by=dict(collections.Counter(r["cls"] for r in listed)),
                            side_people=det["side_people"].get("only_side", 0),
                            side_people_unoccluded=det["side_people"].get("only_side_unoccluded", 0),
                            land=dict(collections.Counter(k for a in added for k, v in a["land"]["how"].items() for _ in range(1))),
                            secs=round(time.time() - t0, 1)),
               added=added, rejected=rejected, duplicates=dup, skipped=skipped, other_listed=listed, bld_vs_gtcar=bld_list)
    return S, rep


def write(out, S, rep):
    os.makedirs(out, exist_ok=True)
    C.jdump(rep, f"{out}/added.json")
    json.dump(S, open(f"{out}/scene.json.tmp", "w")); os.replace(f"{out}/scene.json.tmp", f"{out}/scene.json")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--gt360", default=None); ap.add_argument("--tiers", default=None); ap.add_argument("--select", default="A,B:5")
    ap.add_argument("--occ_cache", default=None); ap.add_argument("--no_cones", action="store_true")
    ap.add_argument("--drop", default="", help="comma list of added ids to leave out (gate regression found them)")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    S, rep = add_cars(a.key, a.base, a.gt360, a.tiers, a.select, a.occ_cache, not a.no_cones)
    if a.drop:
        dr = set(a.drop.split(","))
        S["objects"] = [o for o in S["objects"] if not (o.get("sv_add") and o["id"] in dr)]
        keep = []
        for r in rep["added"]:
            (rep["rejected"].append(dict(r, reason="gate_regression")) if r["id"] in dr else keep.append(r))
        rep["added"] = keep; rep["summary"]["added"] = len(keep); rep["summary"]["dropped_gate_regression"] = sorted(dr)
        rep["summary"]["rejected"] = len(rep["rejected"]); rep["summary"]["rejected_by"] = dict(collections.Counter(r["reason"] for r in rep["rejected"]))
        cnt = collections.Counter("cone" if x.get("category") == "cone" else ("two_wheeler" if x["family"] == "two_wheeler" else ("static" if x["static"] else "moving")) for x in keep)
        rep["summary"]["added_by"] = dict(cnt)
    write(a.out, S, rep)
    print(a.key, json.dumps(rep["summary"]), flush=True)


if __name__ == "__main__":
    main()

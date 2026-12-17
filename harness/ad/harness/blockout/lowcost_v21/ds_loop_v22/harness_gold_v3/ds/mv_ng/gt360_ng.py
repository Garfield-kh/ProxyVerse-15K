

"""gt360_ng.py (release copy; see the README)"""

import json, os, sys, time
from multiprocessing import Pool
import numpy as np
P = (__import__('os').environ['V2B_PROJ']); LB = __import__('os').environ.get('PV_SEQ_LABELS') or P + '/labels/_seqrun_v19'   # sequence label packs (ad/gold/up sequence build)
MV = __import__("os").environ.get("MV_ROOT") or f"{P}/labels/_multiview_v24"
GOLD = json.load(open(f"{P}/blockout/lowcost_v21/ds_loop_v22/gold121.json")) if os.environ.get("GT360_GOLDMATCH") == "1" else {}
GVEH = {"car", "truck", "bus", "trailer", "van", "vehicle", "construction_vehicle", "emergency_vehicle", "rider_vehicle", "motorcycle", "bicycle"}
WTYPE = {1: "vehicle", 2: "pedestrian", 3: "sign", 4: "cyclist"}
NUS = None

def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def Tm(t, q):
    M = np.eye(4); M[:3, :3] = q2R(q); M[:3, 3] = t; return M

def group(ds, cls, moving):
    c = cls.lower()
    if ds == "waymo":
        g = {"vehicle": "vehicle", "pedestrian": "pedestrian", "cyclist": "cyclist", "sign": "sign"}.get(c, "other")
    elif c.startswith("vehicle.bicycle") or c.startswith("vehicle.motorcycle"):
        g = "two_wheeler"
    elif c.startswith("vehicle."):
        g = "vehicle"
    elif c.startswith("human."):
        g = "pedestrian"
    else:
        g = "other"
    if g == "vehicle":
        g = "vehicle_moving" if moving else "vehicle_parked"
    return g

def finish(ds, clip, objs, cm, orig):

    oid = {o["src_id"]: o["id"] for o in orig}
    cams = {ch: (np.array(c["K"], float), c["W"], c["H"], {x["f"]: np.linalg.inv(np.array(x["c2w"])) for x in c["frames"] if "c2w" in x}) for ch, c in cm["cams"].items()}
    FRONT = "FRONT" if ds == "waymo" else "CAM_FRONT"
    out = []
    for o in objs:
        C = np.array([t["center"] for t in o["track"]]); mov = bool(len(C) and np.linalg.norm(C - C[0], axis=1).max() > 1.0)
        vis = {}
        for ch, (K, W, H, w2c) in cams.items():
            n = 0
            for t in o["track"]:
                if o["npts"].get(t["f"], 0) < 1 or t["f"] not in w2c:
                    continue
                M = w2c[t["f"]]; X = M[:3, :3] @ np.asarray(t["center"]) + M[:3, 3]
                if not (0.5 < X[2] < 60):
                    continue
                u = K @ X; u = u[:2] / u[2]
                if 0 <= u[0] < W and 0 <= u[1] < H:
                    n += 1
            if n:
                vis[ch] = n
        g = group(ds, o["cls"], mov)
        out.append(dict(id=len(out) + 1, src_id=o["src_id"], cls=o["cls"], cls_src="gt", cls_conf=1.0, box_src="gt", group=g, static=not mov,
                        kind=("human" if g == "pedestrian" else ("static" if not mov else "dynamic")), moving=mov,
                        in_orig_gt=o["src_id"] in oid, orig_id=oid.get(o["src_id"]), vis=vis,
                        only_side=bool(vis) and FRONT not in vis, n_frames=len(o["track"]),
                        track=[dict(f=t["f"], center=list(map(float, t["center"])), size=list(map(float, o["size"] if "size" not in t else t["size"])),
                                    R=np.asarray(t["R"]).tolist(), key=t.get("key", True), interp=t.get("interp", False), npts=int(o["npts"].get(t["f"], 0))) for t in o["track"]]))
    return out

def gold_match(ds, key, objs):
    g = json.load(open(GOLD[key]["gold"]))
    gv = []
    for o in g["objects"]:
        if str(o.get("category", "")).lower() not in GVEH or "boxes" not in o:
            continue
        d = {}; st = None
        for b in o["boxes"]:
            if b.get("frame", -1) == -1:
                st = np.array(b["center"], float)
            else:
                d[int(b["frame"])] = np.array(b["center"], float)
        gv.append((o["id"], o.get("category"), d, st))
    for o in objs:
        if not o["group"].startswith("vehicle") and o["group"] not in ("two_wheeler", "cyclist"):
            continue
        best = (None, 1e9, None)
        for gid, gc, d, st in gv:
            ds_ = [np.linalg.norm(np.array(t["center"]) - (st if st is not None else d[t["f"]])) for t in o["track"] if st is not None or t["f"] in d]
            if ds_:
                m = float(np.median(ds_))
                if m < best[1]:
                    best = (gid, m, gc)
        o["gold_match"] = best[0] if best[1] < 2.5 else None; o["gold_dist_m"] = round(best[1], 2) if best[0] is not None else None
        o["gold_match_cat"] = best[2] if best[1] < 2.5 else None
    return objs

def waymo(seg):
    import pyarrow.parquet as pq
    lab = json.load(open(f"{LB}/waymo/{seg}/cameras.json")); meta = json.load(open(f"{LB}/waymo/{seg}/meta.json"))
    off = np.array(meta["world_origin_offset"], float); f_of = {int(c["src_ts"]): f for f, c in enumerate(lab)}
    vp = pq.read_table(f"{P}/data/waymo/vehicle_pose/{seg}.parquet").to_pandas()
    V = {int(r["key.frame_timestamp_micros"]): np.array(r["[VehiclePoseComponent].world_from_vehicle.transform"]).reshape(4, 4) for _, r in vp.iterrows()}
    B = "[LiDARBoxComponent]."; tb = pq.read_table(f"{P}/data/waymo/lidar_box/{seg}.parquet").to_pandas()
    objs = {}
    for _, r in tb.iterrows():
        ts = int(r["key.frame_timestamp_micros"])
        if ts not in f_of:
            continue
        f = f_of[ts]; M = V[ts]; h = float(r[B + "box.heading"])
        Rl = np.array([[np.cos(h), -np.sin(h), 0], [np.sin(h), np.cos(h), 0], [0, 0, 1]])
        c = M[:3, :3] @ np.array([r[B + "box.center.x"], r[B + "box.center.y"], r[B + "box.center.z"]]) + M[:3, 3] - off
        o = objs.setdefault(r["key.laser_object_id"], dict(src_id=r["key.laser_object_id"], cls=WTYPE.get(int(r[B + "type"]), "other"), track=[], npts={}))
        o["track"].append(dict(f=f, center=c, R=M[:3, :3] @ Rl, size=[float(r[B + "box.size.x"]), float(r[B + "box.size.y"]), float(r[B + "box.size.z"])], key=True, interp=False))
        o["npts"][f] = int(r[B + "num_lidar_points_in_box"])
    for o in objs.values():
        o["track"].sort(key=lambda t: t["f"]); o["size"] = o["track"][0]["size"]
    return list(objs.values())

def nus(sc):
    lab = json.load(open(f"{LB}/nuscenes/{sc}/cameras.json")); meta = json.load(open(f"{LB}/nuscenes/{sc}/meta.json"))
    off = np.array(meta["world_origin_offset"], float)
    S = NUS["meta"][sc]; front = {x["ts"]: x for x in S["CAM_FRONT"]}
    Tf, fts = [], []
    for c in lab:
        x = front[int(c["src_ts"])]
        raw = Tm(x["ego_t"], x["ego_q"]) @ Tm(x["cs_t"], x["cs_q"]); raw[:3, 3] -= off
        Tf.append(np.array(c["c2w"]) @ np.linalg.inv(raw)); fts.append(int(c["src_ts"]))
    fts = np.array(fts, np.int64); key_f = {int(np.argmin(np.abs(fts - x["ts"]))) for x in S["CAM_FRONT"] if x["key"] and np.abs(fts - x["ts"]).min() < 1000}
    objs = []
    for inst, anns in NUS["ann"][sc].items():
        ts = np.array([a[0] for a in anns], np.int64); o = dict(src_id=inst, cls=anns[0][5], track=[], npts={}, size=[anns[0][2][1], anns[0][2][0], anns[0][2][2]])
        for f, t in enumerate(fts):
            if t < ts[0] - 25000 or t > ts[-1] + 25000:
                continue
            j = int(np.searchsorted(ts, t)); j0, j1 = max(0, min(j - 1, len(ts) - 1)), min(j, len(ts) - 1)
            if j0 == j1 or ts[j1] == ts[j0]:
                w = 0.0
            else:
                w = float(np.clip((t - ts[j0]) / (ts[j1] - ts[j0]), 0, 1))
            a0, a1 = anns[j0], anns[j1]
            c = (1 - w) * np.array(a0[1]) + w * np.array(a1[1]) - off
            q0, q1 = np.array(a0[3]), np.array(a1[3])
            if np.dot(q0, q1) < 0:
                q1 = -q1
            q = (1 - w) * q0 + w * q1; q /= np.linalg.norm(q)
            T = Tf[f]; o["track"].append(dict(f=f, center=T[:3, :3] @ c + T[:3, 3], R=T[:3, :3] @ q2R(q), key=f in key_f, interp=f not in key_f))
            o["npts"][f] = min(a0[4], a1[4]) if 0 < w < 1 else (a0[4] if w == 0 else a1[4])
        if o["track"]:
            objs.append(o)
    return objs

def one(key):
    t0 = time.time(); ds, clip = key.split("_", 1)
    orig = json.load(open(f"{LB}/{ds}/{clip}/objects_gt.json")); cm = json.load(open(f"{MV}/{ds}/{clip}/cameras_mv.json"))
    raw = waymo(clip) if ds == "waymo" else nus(clip)
    objs = finish(ds, clip, raw, cm, orig)
    if key in GOLD: objs = gold_match(ds, key, objs)

    by = {o["src_id"]: {t["f"]: np.array(t["center"]) for t in o["track"]} for o in objs}
    dc, dcs = [], []
    for o in orig:
        for t in o["track"]:
            if t["f"] in by.get(o["src_id"], {}):
                e = float(np.linalg.norm(by[o["src_id"]][t["f"]] - np.array(t["center"]))); dc.append(e)
                if not o.get("moving"):
                    dcs.append(e)
    od = f"{MV}/{ds}/{clip}"
    json.dump(dict(seq=clip, dataset=ds, note=__doc__, objects=objs), open(f"{od}/objects_gt_360.json.tmp", "w")); os.replace(f"{od}/objects_gt_360.json.tmp", f"{od}/objects_gt_360.json")
    side = [ch for ch in cm["cams"] if ch not in ("FRONT", "CAM_FRONT")]
    def cnt(sel):
        r = {}
        for o in objs:
            if sel(o):
                r[o["group"]] = r.get(o["group"], 0) + 1
        return r
    seen = lambda o: bool(o["vis"])
    summ = dict(key=key, n_orig=len(orig), n_orig_matched=sum(1 for o in orig if o["src_id"] in by), n_360=len(objs),
                n_360_seen=sum(1 for o in objs if seen(o)), by_group_all=cnt(lambda o: True), by_group_seen=cnt(seen),
                by_group_new_seen=cnt(lambda o: seen(o) and not o["in_orig_gt"]),
                by_group_new_side_seen=cnt(lambda o: not o["in_orig_gt"] and any(ch in o["vis"] for ch in side)),
                by_group_only_side=cnt(lambda o: o["only_side"]),
                orig_center_diff_m_median=float(np.median(dc)) if dc else None, orig_center_diff_m_p95=float(np.percentile(dc, 95)) if dc else None,
                orig_center_diff_static_m_median=float(np.median(dcs)) if dcs else None, sec=round(time.time() - t0, 1))
    miss = []
    for o in objs:
        if "gold_match" not in o or o["gold_match"] is not None:
            continue
        sv = {ch: n for ch, n in o["vis"].items() if ch in side}
        if not sv:
            continue
        tm = o["track"][len(o["track"]) // 2]; bc = max(sv, key=sv.get)
        miss.append(dict(id=o["id"], src_id=o["src_id"], cls=o["cls"], group=o["group"], moving=o["moving"], in_orig_gt=o["in_orig_gt"], only_side=o["only_side"],
                         center_mid=[round(v, 2) for v in tm["center"]], f_mid=tm["f"], size=[round(v, 2) for v in tm["size"]], side_vis=sv, best_cam=bc,
                         nearest_gold_m=o.get("gold_dist_m")))
    summ["n_gold_missing_side_vehicles"] = len(miss)
    summ["n_side_vehicles"] = sum(1 for o in objs if "gold_match" in o and any(ch in o["vis"] for ch in side))
    summ["n_side_vehicles_in_gold"] = summ["n_side_vehicles"] - len(miss)
    print("done", key, summ["n_orig"], "->", summ["n_360"], "seen", summ["n_360_seen"], "gold_missing", len(miss), "diff_med", summ["orig_center_diff_m_median"], summ["sec"], "s", flush=True)
    return summ, miss

def load_nus():
    global NUS
    M = f"{P}/data/nuscenes/trainval/v1.0-trainval"; meta = json.load(open(f"{MV}/nuscenes/_nus_meta_subset.json"))["scenes"]
    names = set(meta); scene = {s["token"]: s["name"] for s in json.load(open(f"{M}/scene.json")) if s["name"] in names}
    samp = {s["token"]: (scene[s["scene_token"]], s["timestamp"]) for s in json.load(open(f"{M}/sample.json")) if s["scene_token"] in scene}
    inst_cat = {i["token"]: i["category_token"] for i in json.load(open(f"{M}/instance.json"))}
    cat = {c["token"]: c["name"] for c in json.load(open(f"{M}/category.json"))}
    ann = {n: {} for n in names}
    for a in json.load(open(f"{M}/sample_annotation.json")):
        s = samp.get(a["sample_token"])
        if s is None:
            continue
        ann[s[0]].setdefault(a["instance_token"], []).append((s[1], a["translation"], a["size"], a["rotation"], a["num_lidar_pts"] + a["num_radar_pts"] * 0, cat[inst_cat[a["instance_token"]]]))
    for n in ann:
        for k in ann[n]:
            ann[n][k].sort(key=lambda x: x[0])
    NUS = dict(meta=meta, ann=ann)

if __name__ == "__main__":
    keys = sys.argv[1:]
    if any(k.startswith("nuscenes") for k in keys):
        load_nus(); print("nus loaded", flush=True)
    with Pool(int(os.environ.get("NPROC", "8"))) as pool:
        res = pool.map(one, keys, chunksize=1)
    os.makedirs(f"{MV}/_check", exist_ok=True)
    tag = os.environ.get("TAG", "")
    json.dump([r[0] for r in res], open(f"{MV}/_check/gt360_summary{tag}.json", "w"), indent=1)
    json.dump({k: r[1] for k, r in zip(keys, res)}, open(f"{MV}/_check/gold_missing_vehicles{tag}.json", "w"), indent=1)

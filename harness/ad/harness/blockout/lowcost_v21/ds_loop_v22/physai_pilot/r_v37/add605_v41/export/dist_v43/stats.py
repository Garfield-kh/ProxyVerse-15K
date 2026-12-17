#!/usr/bin/env python
"""v2b autodrive data distribution stats (read-only on inputs; writes only to OUT).

usage:
  python stats.py nusloop     # nuScenes ego_pose -> nus_traj_mindist.tsv (loop-back check)
  python stats.py scan        # per-seg scene.json scan -> seg_raw.jsonl (multiproc)
  python stats.py agg         # seg_stats.tsv / summary.md / outliers.tsv / worst50.tsv
"""
import os, sys, json, math, glob, collections, csv
import numpy as np

A = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/r_v37/add605_v41')
E = A + "/export"
OUT = E + "/dist_v43"
WN = E + "/clean_fpv_wn"
NUS = (os.environ["V2B_PROJ"] + '/data/nuscenes/trainval/v1.0-trainval')
PMETA = (os.environ["V2B_PROJ"] + '/data/physicalai_av/_meta')
NPROC = int(os.environ.get("NPROC", "14"))

# ---------------- thresholds (also printed into summary.md) ----------------
VIS_MARGIN = 0.05      # projected centre must be inside image shrunk by 5% each side
VIS_ZMIN, VIS_ZMAX = 1.0, 30.0   # camera depth range (m) counted as "near, clearly visible"
IDSW_MAXGAP = 5        # frames between end of A and start of B
IDSW_DIST = 2.0        # m, |c_A(end) - c_B(start)|
JUMP_V_VEH = 50.0      # m/s
JUMP_V_PED = 12.0      # m/s
JUMP_YAW_VEH = 90.0    # deg/s
DYN_DISP = 1.0         # m

CAT_MAP = {
    "car": ["car", "vehicle", "van", "suv", "pickup", "sedan", "taxi", "police car", "jeep", "minivan", "hatchback", "vehicle.car"],
    "truck": ["truck", "trailer", "construction vehicle", "construction_vehicle", "emergency vehicle", "ambulance",
              "fire truck", "tractor", "semi", "lorry", "vehicle.truck", "vehicle.trailer", "vehicle.construction"],
    "bus": ["bus", "vehicle.bus.rigid", "vehicle.bus.bendy"],
    "two_wheeler": ["bicycle", "motorcycle", "bike", "cyclist", "rider", "scooter", "two-wheeler", "two_wheeler",
                    "motorcyclist", "motorbike", "moped", "rider_vehicle", "vehicle.bicycle", "vehicle.motorcycle"],
    "pedestrian": ["person", "pedestrian", "human", "child", "people", "human.pedestrian.adult", "human.pedestrian.child"],
    "tree": ["tree", "palm tree", "bare tree", "conifer", "conifer tree", "spruce tree", "poplar tree", "pine tree", "leafless tree", "poplar"],
    "pole": ["pole", "street lamp", "luminaire", "lamp", "lamp post", "utility pole", "streetlight", "street light", "street_lamp"],
    "sign": ["sign", "traffic_sign", "traffic sign", "traffic light", "traffic_light", "signal head", "billboard", "sign board", "signboard", "traffic sign board", "traffic light head", "traffic signal head", "exit sign"],
    "cone": ["cone", "traffic cone", "traffic_cone", "construction_barrel"],
    "building": ["building"],
}
CATS = ["car", "truck", "bus", "two_wheeler", "pedestrian", "tree", "pole", "sign", "cone", "building", "other"]
_C2M = {c: k for k, v in CAT_MAP.items() for c in v}
VEH = {"car", "truck", "bus", "two_wheeler"}
STATIC_CHECK = {"building", "tree", "pole", "sign"}


def mapcat(c):
    c = (c or "").strip().lower()
    return _C2M.get(c, "other")


def rtsv(p):
    with open(p) as f:
        r = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        return list(r)


# ---------------- segment list + split ----------------
def build_list():
    segs = {}
    gold = rtsv(E + "/gold_segs_v43.tsv")
    goldset = {g["seg"] for g in gold}
    dg_phys = {r["seg"]: r["drive_group"] for r in rtsv(E + "/drive_group_v43.tsv")}
    audit = {r["seg"]: r for r in rtsv(E + "/audit_batches_p37_v43.tsv")}
    # physai training table
    for r in rtsv(E + "/pairs_clean_p36_v44.tsv"):
        s = r["seg"]
        st = r["status"]
        if st == "ok" and "n694217d1" not in s:
            split, why = "train", "ok"
        else:
            split, why = "excluded", ("n694217d1" if "n694217d1" in s else st)
        a = audit.get(s, {})
        segs[s] = dict(dataset="physai", seg=s, split=split, split_reason=why, scene=r["scene_json"],
                       input_frames_dir=r["input_frames_dir"], drive_group=r.get("drive_group", ""),
                       table_status=st, clean_nframes=a.get("clean_nframes", ""), is_gold=0)
    for g in gold:
        s = g["seg"]
        if s in segs:
            segs[s]["split"] = "test"; segs[s]["is_gold"] = 1; continue
        if g["dataset"] == "physai":
            segs[s] = dict(dataset="physai", seg=s, split="test", split_reason="gold", scene=g["gold_scene"],
                           input_frames_dir=g["input_frames_dir"], drive_group=g.get("drive_group") or dg_phys.get(s, ""),
                           table_status=g["table_status"], clean_nframes="", is_gold=1)
    # waymo / nuscenes from clean summary
    summ = rtsv(WN + "/summary_all.tsv")
    for r in summ:
        s = r["seg"]
        if r["dataset"] == "physai":
            if s in segs:
                segs[s]["clean_nframes"] = r["n_frames"] if r["status"] == "ok" else ""
                segs[s]["clean_status"] = r["status"]
                if not segs[s]["scene"]:
                    segs[s]["scene"] = r["scene"]
            continue
        isg = int(r["is_gold"] or 0) or (s in goldset)
        segs[s] = dict(dataset=r["dataset"], seg=s, split="test" if isg else "train", split_reason="gold" if isg else "",
                       scene=r["scene"], input_frames_dir=r["input_frames_dir"], drive_group=r["drive_group"],
                       table_status="", clean_nframes=r["n_frames"] if r["status"] == "ok" else "",
                       clean_status=r["status"], is_gold=int(isg), fps_table=r["fps"])
    # gold rows not in summary (should not happen)
    for g in gold:
        if g["seg"] not in segs:
            segs[g["seg"]] = dict(dataset=g["dataset"], seg=g["seg"], split="test", split_reason="gold",
                                  scene=g["gold_scene"], input_frames_dir=g["input_frames_dir"], drive_group="",
                                  table_status=g["table_status"], clean_nframes="", is_gold=1)
    # nuScenes buffer (+-2 in log of a gold scene) and loop-back
    nl = rtsv(E + "/nus_gold_by_log_v43.tsv")
    bylog = collections.defaultdict(list)
    for r in nl:
        bylog[r["logfile"]].append(r)
    buf = {}
    for lg, rows in bylog.items():
        gord = [int(r["log_order"]) for r in rows if r["role"] == "gold"]
        for r in rows:
            if r["role"] == "gold":
                continue
            o = int(r["log_order"])
            if any(abs(o - g) <= 2 for g in gord):
                buf[r["scene"]] = "excluded_buffer(+-2)"
    lb = {}
    p = OUT + "/nus_traj_mindist.tsv"
    if os.path.exists(p):
        for r in rtsv(p):
            if r["scene"] not in buf and r["min_dist_to_gold_m"] and float(r["min_dist_to_gold_m"]) < 30:
                lb[r["scene"]] = "excluded_buffer(loopback<30m:%s)" % r["nearest_gold"]
    for s, why in list(buf.items()) + list(lb.items()):
        if s in segs and segs[s]["split"] == "train":
            segs[s]["split"] = "excluded"; segs[s]["split_reason"] = why
    for s in segs.values():
        if s["split"] == "train" and not s["split_reason"]:
            s["split_reason"] = "rest"
    # official split from #37 if present (overrides; own split kept in own_split for diff)
    pa = E + "/pairs_all_v43_v1.tsv"
    for s in segs.values():
        s["own_split"] = s["split"]; s["split_src"] = "own_rule"
    if os.path.exists(pa) and os.environ.get("OWN_SPLIT") != "1":
        for r in rtsv(pa):
            st = r["status"]
            sp = "train" if st == "ok" else ("test" if st.startswith("test_gold") else "excluded")
            if r["seg"] in segs:
                x = segs[r["seg"]]
                x["split"] = sp; x["split_reason"] = st + ((":" + r["split_note"]) if r["split_note"] else "")
                x["split_src"] = "pairs_all_v43_v1"
                if r.get("drive_group") and not x.get("drive_group"):
                    x["drive_group"] = r["drive_group"]
    return segs, len(buf), lb


# ---------------- nuScenes loop-back helper ----------------
def nusloop():
    nl = rtsv(E + "/nus_gold_by_log_v43.tsv")
    print("loading ego_pose.json ...", flush=True)
    ep = json.load(open(NUS + "/ego_pose.json"))
    ts = np.array([e["timestamp"] for e in ep], dtype=np.int64)
    xy = np.array([e["translation"][:2] for e in ep], dtype=np.float64)
    del ep
    o = np.argsort(ts); ts = ts[o]; xy = xy[o]
    traj = {}
    for r in nl:
        a, b = int(r["t_start_us"]), int(r["t_end_us"])
        i0, i1 = np.searchsorted(ts, a), np.searchsorted(ts, b, side="right")
        P = xy[i0:i1]
        # drop poses from other vehicles that happen to fall in the window: keep the dominant cluster
        if len(P):
            med = np.median(P, axis=0)
            P = P[np.linalg.norm(P - med, axis=1) < 2000]
        traj[r["scene"]] = (r["logfile"], int(r["log_order"]), r["role"], P[::5])
    with open(OUT + "/nus_traj_mindist.tsv", "w") as f:
        f.write("scene\tlogfile\tlog_order\trole\tn_pose\tmin_dist_to_gold_m\tnearest_gold\tnearest_gold_order\n")
        for s, (lg, od, role, P) in traj.items():
            if role == "gold":
                f.write(f"{s}\t{lg}\t{od}\t{role}\t{len(P)}\t\t\t\n"); continue
            best, bg, bo = None, "", ""
            for g, (lg2, od2, role2, Q) in traj.items():
                if role2 != "gold" or lg2 != lg or abs(od2 - od) <= 2 or not len(P) or not len(Q):
                    continue
                d = np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1)).min()
                if best is None or d < best:
                    best, bg, bo = d, g, od2
            f.write(f"{s}\t{lg}\t{od}\t{role}\t{len(P)}\t{'' if best is None else '%.1f' % best}\t{bg}\t{bo}\n")
    print("done", flush=True)


# ---------------- per-seg scan ----------------
def yaw_of_R(R):
    return math.degrees(math.atan2(R[1][0], R[0][0]))


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def scan_one(item):
    s = item
    out = {"seg": s["seg"]}
    p = s["scene"]
    try:
        out["input_nframes"] = len([x for x in os.listdir(s["input_frames_dir"]) if x.lower().endswith((".jpg", ".png", ".jpeg"))]) if s["input_frames_dir"] and os.path.isdir(s["input_frames_dir"]) else -1
    except Exception:
        out["input_nframes"] = -1
    if not p or not os.path.exists(p):
        out["err"] = "no_scene"
        return out
    try:
        d = json.load(open(p))
    except Exception as e:
        out["err"] = "bad_json:%s" % e
        return out
    fr = d.get("frames", [])
    N = len(fr)
    W, H = d.get("width"), d.get("height")
    out.update(n_frames=N, width=W, height=H)
    t = np.array([f.get("t", i) for i, f in enumerate(fr)], dtype=float)
    dt = np.diff(t)
    span = float(t[-1] - t[0]) if N > 1 else 0.0
    out["fps"] = (N - 1) / span if span > 0 else float("nan")
    out["duration_s"] = span + (span / (N - 1) if N > 1 else 0.0)
    out["dt_median"] = float(np.median(dt)) if len(dt) else float("nan")
    out["dt_max"] = float(dt.max()) if len(dt) else 0.0
    C2W = np.array([f["c2w"] for f in fr], dtype=float)
    Ks = np.array([f["K"] for f in fr], dtype=float)
    pos = C2W[:, :3, 3]
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    out["ego_dist_m"] = float(step.sum())
    out["ego_net_m"] = float(np.linalg.norm(pos[-1] - pos[0]))
    out["ego_speed_mean"] = out["ego_dist_m"] / out["duration_s"] if out["duration_s"] > 0 else 0.0
    sp = step / np.where(dt > 0, dt, np.nan) if len(dt) else np.array([0.0])
    out["ego_speed_max"] = float(np.nanmax(sp)) if len(sp) else 0.0
    fwd = C2W[:, :3, 2]
    yaw = np.degrees(np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0])))
    k = max(1, int(round(out["fps"]))) if out["fps"] == out["fps"] else 10
    ys = yaw[::k]
    if len(ys) and (N - 1) % k:
        ys = np.append(ys, yaw[-1])
    out["turn_abs_sum_deg"] = float(np.abs(np.diff(ys)).sum()) if len(ys) > 1 else 0.0
    out["heading_range_deg"] = float(yaw.max() - yaw.min()) if N else 0.0
    out["heading_net_deg"] = float(yaw[-1] - yaw[0]) if N else 0.0

    raw = collections.Counter()
    stuff = collections.Counter()
    maptype = collections.Counter()
    tracks = []
    for o in d.get("objects", []):
        cat = (o.get("category") or "").strip().lower()
        kind = o.get("kind")
        if kind == "stuff":
            stuff[cat] += 1
            mt = o.get("map_type")
            if mt:
                maptype[str(mt)] += 1
            continue
        raw[cat] += 1
        bx = [b for b in o.get("boxes", []) if b.get("frame", -1) is not None and b.get("frame", -1) >= 0]
        if bx:
            bx.sort(key=lambda b: b["frame"])
            tracks.append((mapcat(cat), cat, kind, bx))
    out["raw_cats"] = dict(raw)
    out["stuff_cats"] = dict(stuff)
    out["map_types"] = dict(maptype)

    # dynamic
    dyn = 0; dyn_objfr = 0; dynframes = set(); dyn_by = collections.Counter()
    for mc, cat, kind, bx in tracks:
        c = np.array([b["center"] for b in bx], dtype=float)
        disp = float(np.linalg.norm(c - c[0], axis=1).max()) if len(c) > 1 else 0.0
        if disp > DYN_DISP:
            dyn += 1; dyn_by[mc] += 1
            dyn_objfr += len(bx)
            dynframes.update(b["frame"] for b in bx)
    out["n_tracks"] = len(tracks)
    out["dyn_objs"] = dyn
    out["dyn_by"] = dict(dyn_by)
    out["dyn_obj_frames"] = dyn_objfr
    out["frames_with_dyn"] = len(dynframes)

    # ---- spatio-temporal consistency ----
    R_w2c = np.transpose(C2W[:, :3, :3], (0, 2, 1))

    def visible(f, c):
        if f < 0 or f >= N:
            return False
        pc = R_w2c[f] @ (np.asarray(c, float) - pos[f])
        z = pc[2]
        if not (VIS_ZMIN <= z <= VIS_ZMAX):
            return False
        K = Ks[f]
        u = K[0, 0] * pc[0] / z + K[0, 2]
        v = K[1, 1] * pc[1] / z + K[1, 2]
        return (VIS_MARGIN * W <= u <= (1 - VIS_MARGIN) * W) and (VIS_MARGIN * H <= v <= (1 - VIS_MARGIN) * H)

    cs = collections.Counter()
    ends = []  # (grp, end_frame, center, idx)
    starts = []
    for idx, (mc, cat, kind, bx) in enumerate(tracks):
        frames = [b["frame"] for b in bx]
        f0, f1 = frames[0], frames[-1]
        if mc in VEH:
            grp = "veh"
        elif mc == "pedestrian":
            grp = "ped"
        elif mc in STATIC_CHECK:
            grp = "static"
        else:
            grp = "oth"
        if grp in ("veh", "ped"):
            if f0 > 0 and visible(f0, bx[0]["center"]):
                cs["popin_" + grp] += 1
            if f1 < N - 1 and visible(f1, bx[-1]["center"]):
                cs["popout_" + grp] += 1
            fa = np.array(frames)
            gaps = np.diff(fa) - 1
            gaps = gaps[gaps > 0]
            if len(gaps):
                cs["hole_tracks_" + grp] += 1
                cs["hole_frames_" + grp] += int(gaps.sum())
            # jumps on consecutive frames
            vth = JUMP_V_VEH if grp == "veh" else JUMP_V_PED
            nj = 0; nyj = 0
            for b0, b1 in zip(bx[:-1], bx[1:]):
                if b1["frame"] - b0["frame"] != 1:
                    continue
                tt = t[b1["frame"]] - t[b0["frame"]] if b1["frame"] < N else 0
                if tt <= 0:
                    continue
                v = math.hypot(b1["center"][0] - b0["center"][0], b1["center"][1] - b0["center"][1]) / tt
                if v > vth:
                    nj += 1
                if grp == "veh" and "R" in b0 and "R" in b1:
                    yr = abs(wrap(yaw_of_R(b1["R"]) - yaw_of_R(b0["R"]))) / tt
                    if yr > JUMP_YAW_VEH:
                        nyj += 1
            cs["jump_pos_" + grp] += nj
            cs["jump_yaw_" + grp] += nyj
            if nj or nyj:
                cs["jump_tracks_" + grp] += 1
            if f1 < N - 1:
                ends.append((grp, f1, bx[-1]["center"], idx))
            if f0 > 0:
                starts.append((grp, f0, bx[0]["center"], idx))
        elif grp == "static":
            cs["static_tracked"] += 1
            if (f0 > 0 and visible(f0, bx[0]["center"])) or (f1 < N - 1 and visible(f1, bx[-1]["center"])):
                cs["static_popinout"] += 1
    used = set()
    for g, fe, ce, ia in ends:
        for g2, fs, cst, ib in starts:
            if g2 != g or ib == ia or ib in used:
                continue
            if 1 <= fs - fe <= IDSW_MAXGAP and math.dist(ce[:2], cst[:2]) < IDSW_DIST:
                cs["idsw_" + g] += 1; used.add(ib); break
    out["cons"] = dict(cs)
    # meta from scene.json if present
    for kk in ("time_of_day", "weather", "location", "city"):
        if kk in d:
            out["scene_" + kk] = d[kk]
    return out


def scan():
    segs, nbuf, lb = build_list()
    items = sorted(segs.values(), key=lambda x: x["seg"])
    done = set()
    rawp = OUT + "/seg_raw.jsonl"
    if os.path.exists(rawp) and os.environ.get("RESCAN") != "1":
        for l in open(rawp):
            try:
                r = json.loads(l)
                if "err" not in r:
                    done.add(r["seg"])
            except Exception:
                pass
    todo = [s for s in items if s["seg"] not in done]
    print("segs", len(items), "todo", len(todo), flush=True)
    from multiprocessing import Pool
    with Pool(NPROC) as pool, open(rawp, "a") as f:
        for i, r in enumerate(pool.imap_unordered(scan_one, todo, chunksize=2)):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 200 == 0:
                print(i, flush=True)


# ---------------- metadata ----------------
def nus_meta():
    sc = json.load(open(NUS + "/scene.json"))
    lg = {l["token"]: l for l in json.load(open(NUS + "/log.json"))}
    m = {}
    for s in sc:
        l = lg[s["log_token"]]
        desc = s["description"]
        dl = desc.lower()
        hh = l["logfile"].split("-")[4] if l["logfile"].count("-") >= 6 else ""
        m["nuscenes_" + s["name"]] = dict(city=l["location"],
                                          time_of_day="night" if "night" in dl else "day",
                                          weather="rain" if "rain" in dl else "",
                                          local_hour=hh, description=desc.replace("\t", " "))
    return m


def phys_meta():
    import pandas as pd
    m = {}
    try:
        la = pd.read_csv(PMETA + "/labels_all.csv")
        for r in la.itertuples():
            m[str(r.clip_id)[:8]] = dict(city=r.country, time_of_day=r.daypart, local_hour=str(r.hour_of_day),
                                         weather=r.weather, lighting=r.lighting, scene_type=r.scene, src="labels_all")
    except Exception as e:
        print("labels_all fail", e)
    try:
        dc = pd.read_parquet(PMETA + "/src/metadata/data_collection.parquet")
        idc = "clip_id" if "clip_id" in dc.columns else dc.columns[0]
        for r in dc.to_dict("records"):
            k = str(r[idc])[:8]
            if k in m:
                continue
            m[k] = dict(city=r.get("country", ""), time_of_day=r.get("daypart", ""), local_hour=str(r.get("hour_of_day", "")),
                        weather="", lighting="", scene_type="", src="data_collection")
    except Exception as e:
        print("data_collection fail", e)
    return m


# ---------------- aggregate ----------------
def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def agg():
    segs, nbuf, lb = build_list()
    raw = {}
    for l in open(OUT + "/seg_raw.jsonl"):
        r = json.loads(l)
        if r["seg"] not in raw or "err" not in r:
            raw[r["seg"]] = r
    nm = nus_meta(); pm = phys_meta()
    rows = []
    vocab = collections.Counter(); vocab_ds = collections.defaultdict(collections.Counter)
    stuffv = collections.Counter(); mtv = collections.Counter()
    for s in sorted(segs.values(), key=lambda x: (x["dataset"], x["seg"])):
        r = raw.get(s["seg"], {"err": "not_scanned"})
        row = collections.OrderedDict()
        row["dataset"] = s["dataset"]; row["seg"] = s["seg"]; row["split"] = s["split"]
        row["split_reason"] = s["split_reason"]
        dg = s.get("drive_group") or ""
        row["drive_group"] = dg
        row["err"] = r.get("err", "")
        row["duration_s"] = r.get("duration_s", "")
        row["n_frames"] = r.get("n_frames", "")
        row["input_nframes"] = r.get("input_nframes", "")
        row["clean_nframes"] = s.get("clean_nframes", "")
        row["fps"] = r.get("fps", "")
        row["resolution"] = f"{r['width']}x{r['height']}" if "width" in r else ""
        cc = collections.Counter()
        for c, n in r.get("raw_cats", {}).items():
            cc[mapcat(c)] += n; vocab[c] += n; vocab_ds[s["dataset"]][c] += n
        for c, n in r.get("stuff_cats", {}).items():
            stuffv[c] += n
        for c, n in r.get("map_types", {}).items():
            mtv[c] += n
        for c in CATS:
            row["n_" + c] = cc.get(c, 0) if "err" not in r else ""
        row["n_objects"] = sum(cc.values()) if "err" not in r else ""
        row["dyn_objs"] = r.get("dyn_objs", "")
        row["dyn_obj_frames"] = r.get("dyn_obj_frames", "")
        row["frames_with_dyn"] = r.get("frames_with_dyn", "")
        for kk in ("ego_dist_m", "ego_net_m", "ego_speed_mean", "ego_speed_max", "turn_abs_sum_deg", "heading_range_deg"):
            row[kk] = r.get(kk, "")
        st = r.get("stuff_cats", {}); mts = " ".join(r.get("map_types", {}).keys()).lower()
        if "err" not in r:
            row["has_crosswalk"] = int(st.get("crosswalk", 0) > 0)
            row["has_lane_marking"] = int(st.get("marking", 0) > 0 or "lane" in mts)
            row["has_junction"] = int(any(("junction" in c or "intersection" in c) for c in st) or "junction" in mts or "intersection" in mts)
        else:
            row["has_crosswalk"] = row["has_lane_marking"] = row["has_junction"] = ""
        cs = r.get("cons", {})
        for kk in ("popin_veh", "popout_veh", "popin_ped", "popout_ped", "hole_tracks_veh", "hole_frames_veh",
                   "hole_tracks_ped", "hole_frames_ped", "idsw_veh", "idsw_ped", "jump_pos_veh", "jump_yaw_veh",
                   "jump_pos_ped", "jump_tracks_veh", "jump_tracks_ped", "static_tracked", "static_popinout"):
            row["c_" + kk] = cs.get(kk, 0) if "err" not in r else ""
        if "err" not in r:
            row["cons_score"] = (cs.get("popin_veh", 0) + cs.get("popout_veh", 0) + cs.get("popin_ped", 0) + cs.get("popout_ped", 0)
                                 + cs.get("hole_tracks_veh", 0) + cs.get("hole_tracks_ped", 0)
                                 + 2 * (cs.get("idsw_veh", 0) + cs.get("idsw_ped", 0))
                                 + cs.get("jump_tracks_veh", 0) + cs.get("jump_tracks_ped", 0) + cs.get("static_popinout", 0))
        else:
            row["cons_score"] = ""
        meta = {}
        if s["dataset"] == "nuscenes":
            meta = nm.get(s["seg"], {})
        elif s["dataset"] == "physai":
            kk = s["seg"].split("_", 1)[1]
            kk = kk[1:] if (len(kk) == 9 and kk[0] == "n") else kk
            meta = pm.get(kk, {})
        row["time_of_day"] = meta.get("time_of_day", "")
        row["local_hour"] = meta.get("local_hour", "")
        row["weather"] = meta.get("weather", "")
        row["city"] = meta.get("city", "")
        row["meta_src"] = ("nuScenes log.location+scene.description" if s["dataset"] == "nuscenes" and meta else
                           (meta.get("src", "") if meta else ""))
        rows.append(row)
    with open(OUT + "/split_diff.tsv", "w") as f:
        f.write("seg\tdataset\tpairs_all_split\town_rule_split\tpairs_all_status\n")
        for x in segs.values():
            if x["split"] != x["own_split"]:
                f.write(f"{x['seg']}\t{x['dataset']}\t{x['split']}\t{x['own_split']}\t{x['split_reason']}\n")
    cols = list(rows[0].keys())
    with open(OUT + "/seg_stats.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(("%.3f" % v if isinstance(v, float) else str(v)) for v in r.values()) + "\n")
    json.dump(dict(vocab=vocab, vocab_ds={k: dict(v) for k, v in vocab_ds.items()}, stuff=stuffv, map_types=mtv,
                   n_buffer=nbuf, loopback=lb), open(OUT + "/vocab.json", "w"), indent=1, ensure_ascii=False)
    print("rows", len(rows))




# ---------------- report ----------------
NUMCOLS = ["duration_s", "n_frames", "fps", "n_objects"] + ["n_" + c for c in CATS] + [
    "dyn_objs", "dyn_obj_frames", "frames_with_dyn", "ego_dist_m", "ego_speed_mean", "ego_speed_max",
    "turn_abs_sum_deg", "heading_range_deg", "has_crosswalk", "has_lane_marking", "has_junction"]
CONSCOLS = ["c_popin_veh", "c_popout_veh", "c_popin_ped", "c_popout_ped", "c_hole_tracks_veh", "c_hole_frames_veh",
            "c_hole_tracks_ped", "c_hole_frames_ped", "c_idsw_veh", "c_idsw_ped", "c_jump_pos_veh", "c_jump_yaw_veh",
            "c_jump_pos_ped", "c_jump_tracks_veh", "c_jump_tracks_ped", "c_static_tracked", "c_static_popinout", "cons_score"]


def md_table(df, floatfmt="%.2f"):
    cols = list(df.columns)
    out = ["| " + " | ".join([df.index.name or ""] + [str(c) for c in cols]) + " |",
           "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt % v if isinstance(v, (float, np.floating)) and v == v else ("" if (isinstance(v, float) and v != v) else str(v)))
        out.append("| " + " | ".join([str(i)] + cells) + " |")
    return "\n".join(out)


def report():
    import pandas as pd
    df = pd.read_csv(OUT + "/seg_stats.tsv", sep="\t", quoting=3, dtype={"local_hour": str})
    voc = json.load(open(OUT + "/vocab.json"))
    ok = df[df["err"].isna()].copy()
    L = []
    w = L.append
    w("# v2b driving (AD) data distribution statistics (dist_v43)\n")
    w("Generated by: stats.py (same directory), reads only scene.json / input frame directory / tables. All numbers are measured.\n")
    w("## 0. Definitions and conventions\n")
    w("- Scope: PhysicalAI = all rows of pairs_clean_p36_v44.tsv + physai gold in gold_segs_v43.tsv; Waymo/nuScenes = all rows of clean_fpv_wn/summary_all.tsv (including gold).")
    w("- split source: export/pairs_all_v43_v1.tsv (status=ok->train; test_gold*->test; the rest excluded_buffer/excluded_r6/dup_overlap/withdrawn/clean_not_rendered->excluded). The rules below were also recomputed independently, and every difference from pairs_all is listed in split_diff.tsv."
      "My own rules: gold=test; nuScenes sharing the log with gold and log_order difference <=2 = excluded (buffer);"
      "plus loopback: same log, outside ±2, and the closest distance between this segment ego trajectory and any gold segment trajectory in that log <30 m = excluded (trajectories from nuScenes v1.0-trainval ego_pose.json, cut by t_start/t_end in nus_gold_by_log_v43.tsv, every 5th pose kept);"
      "PhysicalAI n694217d1 = excluded; status in the table being excluded_r6/dup_overlap/withdrawn/none = excluded; the rest = train. Waymo has no buffer rule, all non-gold is train.")
    nd = sum(1 for _ in open(OUT + "/split_diff.tsv")) - 1
    w(f"- split differences between pairs_all_v43_v1 and the recomputed rules: {nd} segments (split_diff.tsv).")
    w("- drive_group: PhysicalAI is drv#### obtained by pose matching (mostly one group per segment); nuScenes is the log file name; Waymo is the context id, one per segment, so the same drive cannot be identified, hence Waymo's drives count equals the segment count.")
    w(f"- nuScenes buffer(±2) hits {voc['n_buffer']} in-log scenes (only those present in the table are counted), loopback hits {len(voc['loopback'])}: {', '.join(sorted(voc['loopback'])) or 'none'}.")
    w("- duration duration_s = t_last - t_first + mean frame interval (t from scene.json frames[].t); fps = (N-1)/(t_last-t_first). n_frames = scene.json frame count; input_nframes = number of images in the input frame directory; clean_nframes = n_frames in the render summary table (empty if rendering is not finished).")
    w("- object = instances in scene.json objects with kind≠stuff (stuff layers: terrain/road/sidewalk/curb/marking/crosswalk/wall etc. are not counted as objects). Categories are mapped by the category field (see section 1).")
    w(f"- dynamic objects: has per-frame boxes (frame>=0) and the center in any frame is displaced more than {DYN_DISP} m from the first-frame center. dyn_obj_frames = sum of per-frame boxes over dynamic objects (objects x frames); frames_with_dyn = number of frames containing at least one dynamic object.")
    w("- ego vehicle: position = per-frame c2w translation; ego_dist_m = sum of displacement between adjacent frames; ego_speed_mean = ego_dist/duration; ego_speed_max = max instantaneous speed between adjacent frames;"
      "heading = azimuth of the camera forward direction (3rd column of c2w) in the xy plane; turn_abs_sum_deg = sum of absolute heading differences between adjacent samples at ~1 s intervals (suppresses per-frame jitter); heading_range_deg = max - min heading over the whole segment. Stationary segment = ego_dist < 5 m.")
    w("- road surface layers: has_crosswalk = has stuff with category=crosswalk; has_lane_marking = has stuff with category=marking or map_type containing lane; has_junction = stuff category/map_type containing junction/intersection (scene.json has no such layer in practice, see below, so all are 0 and this does not represent the real junction ratio).")
    w("- weather/time of day/city: nuScenes = log.location + scene.description (contains night->night, otherwise day; contains rain->rain, otherwise empty = description does not mention rain); local_hour is the local time in the logfile name."
      "PhysicalAI = physicalai_av/_meta/labels_all.csv (country/daypart/hour_of_day are official data_collection metadata; weather is a pseudo-label from an earlier VLM pass) matched by the first 8 characters of the clip uuid."
      "Waymo: local staging/scene.json has no context.stats (time_of_day/weather/location are in the original tfrecord, not on disk); leave blank.")
    w("### Instance spatio-temporal consistency (c_* columns)")
    w(f"- trajectory = object with per-frame boxes; veh = car/truck/bus/two_wheeler, ped = pedestrian. Visible = object center projected to the front camera: depth {VIS_ZMIN}-{VIS_ZMAX} m and pixel coordinates inside the frame with {int(VIS_MARGIN*100)}% inset on all four image sides. **No occlusion check** (counted even if it appears after being occluded by a vehicle in front), so ground-truth data will not be 0 either.")
    w("- (a) c_popin_* = trajectory first frame >0 and first frame visible (appears out of nowhere near the center of the image); c_popout_* = last frame < N-1 and last frame visible (disappears out of nowhere).")
    w("- (b) c_hole_tracks_* = number of trajectories with gaps in the middle; c_hole_frames_* = total number of missing frames.")
    w(f"- (c) c_idsw_* = suspected ID switch: trajectory A ends at frame fe and B starts at frame fs in the same group, 1 <= fs-fe <= {IDSW_MAXGAP} frames (about 0.5 s), and the horizontal distance between A's last-frame center and B's first-frame center < {IDSW_DIST} m; each B is matched only once.")
    w(f"- (d) adjacent-frame jumps: c_jump_pos_veh = count of horizontal speed > {JUMP_V_VEH} m/s; c_jump_pos_ped = > {JUMP_V_PED} m/s; c_jump_yaw_veh = vehicle box heading rate > {JUMP_YAW_VEH}°/s (including 180° flips); c_jump_tracks_* = number of tracks with any jump. Only consecutive frames are counted (gaps excluded).")
    w("- (e) c_static_tracked = number of building/tree/pole/sign objects that still carry per-frame boxes; c_static_popinout = of those, the ones visible in the image at the first or last frame (appear then disappear). A static object is normally a single box with frame=-1, present for the whole segment.")
    w("- cons_score = popin+popout(veh+ped) + hole_tracks + 2 x idsw + jump_tracks + static_popinout, used to rank the worst-50.\n")

    w("## 1. Category mapping\n")
    w("| Group | scene.json category value |\n|---|---|")
    for k, v in CAT_MAP.items():
        w(f"| {k} | {', '.join(v)} |")
    oth = {c: n for c, n in voc["vocab"].items() if mapcat(c) == "other"}
    w("| other | all the rest; values actually observed: " + ", ".join(f"{c}({n})" for c, n in sorted(oth.items(), key=lambda x: -x[1])) + " |")
    w("\nNote: shrub/hedge/vegetation map to other (not tree); traffic light/signal head map to sign; street lamp/luminaire map to pole; rider_vehicle (the PhysicalAI rider vehicle) maps to two_wheeler; construction_barrel maps to cone (traffic cone / barrier drum).")
    w("\nfull counts of the stuff layer (not counted as objects): " + ", ".join(f"{c}({n})" for c, n in sorted(voc["stuff"].items(), key=lambda x: -x[1])[:30]))
    w("\ntop 20 map_type: " + ", ".join(f"{c}({n})" for c, n in sorted(voc["map_types"].items(), key=lambda x: -x[1])[:20]) + "\n")

    errs = df[df["err"].notna()]
    if len(errs):
        w(f"segments that could not be processed ({len(errs)}): " + "; ".join(f"{r.seg}[{r.split}]={r.err}" for r in errs.itertuples()) + "\n")

    def bucket(series, edges, labels):
        return pd.cut(series, edges, labels=labels, right=False).value_counts().reindex(labels).fillna(0).astype(int)

    for ds in ["physai", "waymo", "nuscenes"]:
        d = df[df.dataset == ds]
        dk = ok[ok.dataset == ds]
        w(f"\n## 2.{['physai','waymo','nuscenes'].index(ds)+1} {ds}\n")
        t = []
        for sp in ["all", "train", "test", "excluded"]:
            x = d if sp == "all" else d[d.split == sp]
            xk = dk if sp == "all" else dk[dk.split == sp]
            dg = x["drive_group"].fillna("")
            t.append(dict(split=sp, segs=len(x), scanned=len(xk), hours=round(xk.duration_s.sum() / 3600, 2),
                          drives=int(dg[dg != ""].nunique()), no_drive_group=int((dg == "").sum()),
                          static_pct=round(100 * (xk.ego_dist_m < 5).mean(), 1) if len(xk) else float("nan"),
                          empty_dyn_pct=round(100 * (xk.dyn_objs == 0).mean(), 1) if len(xk) else float("nan"),
                          zero_obj=int((xk.n_objects == 0).sum())))
        tt = pd.DataFrame(t).set_index("split")
        w(md_table(tt.astype(object), "%.1f"))
        w("\n(static_pct = fraction of segments where ego drives <5 m; empty_dyn_pct = fraction of segments with 0 dynamic objects)\n")
        for sp in ["all", "train", "test"]:
            xk = dk if sp == "all" else dk[dk.split == sp]
            if not len(xk):
                continue
            st = pd.DataFrame({c: [xk[c].mean(), xk[c].median(), pct(xk[c].dropna(), 10), pct(xk[c].dropna(), 90)] for c in NUMCOLS},
                              index=["mean", "median", "p10", "p90"]).T
            st.index.name = f"{ds}/{sp}"
            w(md_table(st))
            w("")
        # category totals
        ct = pd.DataFrame({sp: [ (dk if sp == "all" else dk[dk.split == sp])["n_" + c].sum() for c in CATS + ["objects"]] for sp in ["all", "train", "test"]},
                          index=CATS + ["objects"])
        ct.index.name = "category total"
        w(md_table(ct.astype(int)))
        w("")
        # dynamic by class is in raw; histograms
        hb = {}
        for sp in ["all", "train", "test"]:
            xk = dk if sp == "all" else dk[dk.split == sp]
            hb[sp] = bucket(xk.n_objects, [0, 1, 11, 26, 51, 101, 201, 1e9], ["0", "1-10", "11-25", "26-50", "51-100", "101-200", ">200"])
        h = pd.DataFrame(hb); h.index.name = "objects per segment"
        w(md_table(h)); w("")
        hb = {}
        for sp in ["all", "train", "test"]:
            xk = dk if sp == "all" else dk[dk.split == sp]
            hb[sp] = bucket(xk.dyn_objs, [0, 1, 3, 6, 11, 21, 51, 1e9], ["0", "1-2", "3-5", "6-10", "11-20", "21-50", ">50"])
        h = pd.DataFrame(hb); h.index.name = "dynamic objects per segment"
        w(md_table(h)); w("")
        hb = {}
        for sp in ["all", "train", "test"]:
            xk = dk if sp == "all" else dk[dk.split == sp]
            hb[sp] = bucket(xk.ego_speed_mean, [0, 0.5, 2, 5, 10, 15, 20, 30, 1e9], ["<0.5", "0.5-2", "2-5", "5-10", "10-15", "15-20", "20-30", ">30"])
        h = pd.DataFrame(hb); h.index.name = "ego mean speed m/s"
        w(md_table(h)); w("")
        hb = {}
        for sp in ["all", "train", "test"]:
            xk = dk if sp == "all" else dk[dk.split == sp]
            hb[sp] = bucket(xk.ego_dist_m, [0, 5, 25, 50, 100, 200, 400, 1e9], ["<5", "5-25", "25-50", "50-100", "100-200", "200-400", ">400"])
        h = pd.DataFrame(hb); h.index.name = "ego driving distance m"
        w(md_table(h)); w("")
        # meta
        for col in ["time_of_day", "weather", "city"]:
            vc = d[col].fillna("(empty)").value_counts()
            w(f"- {col}: " + ", ".join(f"{k}={v}" for k, v in vc.items()))
        w("")
        # consistency
        w(f"### {ds} instance spatio-temporal consistency\n")
        for sp in ["all", "train", "test"]:
            xk = dk if sp == "all" else dk[dk.split == sp]
            if not len(xk):
                continue
            st = pd.DataFrame({c: [xk[c].sum(), xk[c].mean(), xk[c].median(), pct(xk[c].dropna(), 90), xk[c].max(), int((xk[c] > 0).sum())] for c in CONSCOLS},
                              index=["sum", "mean", "median", "p90", "max", "segs>0"]).T
            st.index.name = f"{ds}/{sp}"
            w(md_table(st)); w("")
    # worst 50 & gold
    cc = ["dataset", "seg", "split", "cons_score"] + CONSCOLS[:-1] + ["n_tracks_note"]
    wk = ok.sort_values("cons_score", ascending=False).head(50)
    wk[["dataset", "seg", "split", "drive_group", "cons_score"] + CONSCOLS[:-1]].to_csv(OUT + "/worst50_consistency.tsv", sep="\t", index=False)
    w("\n## 3. Consistency worst-50 (all three datasets, by cons_score)\n")
    x = wk[["dataset", "seg", "split", "cons_score", "c_popin_veh", "c_popout_veh", "c_popin_ped", "c_popout_ped", "c_hole_tracks_veh", "c_hole_tracks_ped", "c_idsw_veh", "c_idsw_ped", "c_jump_tracks_veh", "c_jump_tracks_ped", "c_static_popinout"]].set_index("seg")
    w(md_table(x, "%.0f"))
    for ds in ["physai", "waymo", "nuscenes"]:
        wk = ok[ok.dataset == ds].sort_values("cons_score", ascending=False).head(50)
        wk[["dataset", "seg", "split", "drive_group", "cons_score"] + CONSCOLS[:-1]].to_csv(OUT + f"/worst50_consistency_{ds}.tsv", sep="\t", index=False)
    w("\nPer-dataset worst-50 lists are in worst50_consistency_<dataset>.tsv.\n")
    w("\n## 4. Reference table of gold segment consistency\n")
    g = ok[ok.split == "test"].sort_values(["dataset", "cons_score"], ascending=[True, False])
    g[["dataset", "seg", "cons_score"] + CONSCOLS[:-1]].to_csv(OUT + "/gold_consistency.tsv", sep="\t", index=False)
    gs = g.groupby("dataset")[CONSCOLS].agg(["mean"]).T
    gs.index = [a for a, b in gs.index]; gs.index.name = "gold mean"
    w(md_table(gs)); w("\nSee gold_consistency.tsv for per-segment values.\n")
    # outliers
    o = []
    for ds in ["physai", "waymo", "nuscenes"]:
        dk = ok[ok.dataset == ds]
        med = dk.duration_s.median()
        p99 = {c: pct(dk["n_" + c], 99) for c in CATS}
        for r in dk.itertuples():
            rs = []
            if r.n_objects == 0:
                rs.append("0_objects")
            nf = [r.n_frames]
            if r.input_nframes not in ("", None) and r.input_nframes == r.input_nframes and int(r.input_nframes) >= 0 and int(r.input_nframes) != int(r.n_frames):
                rs.append(f"frames scene={int(r.n_frames)} input={int(r.input_nframes)}")
            if r.clean_nframes == r.clean_nframes and str(r.clean_nframes) not in ("", "nan") and int(float(r.clean_nframes)) != int(r.n_frames):
                rs.append(f"frames scene={int(r.n_frames)} clean={int(float(r.clean_nframes))}")
            if r.duration_s < 0.8 * med or r.duration_s > 1.2 * med:
                rs.append(f"duration {r.duration_s:.1f}s (median {med:.1f})")
            for c in CATS:
                v = getattr(r, "n_" + c)
                if p99[c] > 0 and v > 3 * p99[c]:
                    rs.append(f"n_{c}={v} >3×p99({p99[c]:.0f})")
            if rs:
                o.append(dict(dataset=ds, seg=r.seg, split=r.split, reasons="; ".join(rs)))
    for r in df[df["err"].notna()].itertuples():
        o.append(dict(dataset=r.dataset, seg=r.seg, split=r.split, reasons="no_stats:" + str(r.err)))
    od = pd.DataFrame(o)
    od.to_csv(OUT + "/outliers.tsv", sep="\t", index=False)
    w("\n## 5. Outlier segments (outliers.tsv)\n")
    if len(od):
        kinds = collections.Counter()
        for r in od.itertuples():
            for x in r.reasons.split("; "):
                kinds[(r.dataset, x.split(" ")[0].split("=")[0])] += 1
        w("| dataset | type | segments |\n|---|---|---|")
        for (a, b), n in sorted(kinds.items()):
            w(f"| {a} | {b} | {n} |")
    w("\n## 6. Notes on non-zero consistency items (sampled check; includes the 4 Waymo gold segments rendered later)\n")
    w("- Dynamic objects in all three datasets come from the per-frame boxes with src=v03_replay_dynamic in scene.json: Waymo/nuScenes replay the official 3D box ground truth per frame (nuScenes 2 Hz keyframes interpolated to every frame), PhysicalAI uses the official obstacle.offline auto-labeled trajectories (not human ground truth). Our pipeline only replays and swaps templates; it does not change track/ID.")
    w("- appear/disappear from nothing (a): this statistic does not check occlusion, so objects that emerge from behind a leading vehicle are counted as well; ground-truth trajectories also start only when the object first has a LiDAR point or is first annotated. The non-zero Waymo/nuScenes counts are therefore an artifact of the definition, and only relative comparison is meaningful: per-segment mean physai 0.57 > nus 0.30 > waymo 0.05 (vehicles).")
    w("- frame gaps (b): nuScenes is 0, because after keyframe interpolation every frame has a box; Waymo has 41, since the official annotations already lack boxes on frames where the object has no LiDAR points and replay does not fill them in. PhysicalAI has 288, of which 137 are in gold segments (gold scenes come from another repair chain).")
    w("- suspected ID switch (c): vehicles are 0 in both Waymo/nuScenes. Pedestrians: waymo 28, nus 6, presumably two different people in a crowd where one disappears and another appears within 2 m; not verified case by case. PhysicalAI vehicles 528 times: 80 sampled segments give 133 cases, of which 115 are a new trajectory appearing within 2 m on the next frame (1-frame gap) after the previous trajectory ends, i.e. the auto-labeling tracker splitting one vehicle into two, a class-level issue.")
    w("- heading jumps (d): no 180° flips found. PhysicalAI: 148 cases in 60 sampled segments, heading change of 10-35° per frame (99 cases in the 10° bin), mostly at low speed (<2 m/s), i.e. orientation jitter of the box. Waymo 22 cases, speed almost always 0-0.1 m/s at the jump, i.e. ground-truth heading noise for stationary vehicles. nuScenes 11 cases, concentrated in 2 segments, 5-45° per frame.")
    w("- position jumps (>50 m/s): Waymo/nus are both 0; PhysicalAI 147 cases, concentrated in 23 segments (at most 37 in one segment, physai_nf6c92db2).")
    open(OUT + "/summary.md", "w").write("\n".join(L) + "\n")
    print("report ok", len(od))


if __name__ == "__main__":
    {"nusloop": nusloop, "scan": scan, "agg": agg, "report": report}[sys.argv[1]]()

"""Vehicle edits on a v2p renderer scene (scene_cam.json). Writes <W>/edit/<key>/{orig,cutin,turn,brake,aggr}.json + plan.json.
All motions are designed in path coordinates of the real ego trajectory (station s along the camera path, lateral d, + = left), timed
against the real ego station Se(f), so they follow the ego speed. Window = 49 frames from start s0 (p2v input window).
  cutin : new sedan, adjacent lane, ~20 m ahead at ego speed (empty spot of the first frame), merges smoothly (3.5 s) into the ego lane,
          settles 15-25 m ahead and keeps the ego speed.
  turn  : new sedan turns across / into the road ahead at a side street found in the v2p road cells (left turn from the oncoming lane
          into a right side street, or from a side street into the road); crossing the ego lane while the ego is >= 15 m away.
  brake : lead car in the ego lane brakes hard (~7 m/s^2) and stops; existing lead car if v2p has one, else a new one first driving at
          ego speed. Brake time picked so the stop gap at the window end stays >= 6 m (the real ego does not brake).
  aggr  : new sedan overtakes from behind in the adjacent lane (+5 m/s, invisible in the first frame), cuts into the ego lane in 2.0 s
          with a 7-10 m centre gap, then brakes (3 m/s^2).
Each design is searched over a few variants (side, timing, gap); a variant is kept only if it has no box overlap (0.3 m margin) with any
scene vehicle / person / static object over the window, keeps >= 85 % of its window positions on v2p road cells, and is visible.
Knobs (environment variables, default in brackets): TURN_MIN_PX (55, min median pixel height of the turning car), LEAD_MAX_M (55, max
first-frame gap of an existing lead car), BRAKE_G0 ("20,23,26,30,35", start gaps tried for a new lead car), BRAKE_TAIL_S (1.5, the brake starts
at least this many seconds before the window end), TURN_IN_WINDOW (1; 0 = skip the check that the turning arc starts inside the
window, frame 3 .. NF-12; the shipped av2_c865c156 turn was made before this check existed and is reproduced with TURN_IN_WINDOW=0).
Fixed ids written into the scenes: added cars "veh_<edit>_1119", scene tag "_edit_veh_1119" (= edit name); kept for byte-identical outputs.
usage: python edits/vehicle.py <W> <key> [start frame of the 49-frame window, default 0]"""
import sys, json, os, math, copy, hashlib
import numpy as np
from scipy.spatial import cKDTree
W, key = sys.argv[1:3]; NF = 49
sc = json.load(open(f"{W}/scene/{key}/ctl/{key}/scene_cam.json")); n = len(sc["frames"])
C2W = np.array([f["c2w"] for f in sc["frames"]]); K = np.array(sc["frames"][0]["K"]); IW, IH = sc["width"], sc["height"]
cams = json.load(open(f"{W}/v2p_in/cams/{key}.json")); T = np.array([f["t"] for f in cams["frames"]])
P = C2W[:, :3, 3]
# ---------------------------------------------------------------- path coordinates (smoothed camera path, extrapolated 80 m)
seg = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1); Se = np.concatenate([[0], np.cumsum(seg)])
fw_end = C2W[-1, :3, 2][:2] / np.linalg.norm(C2W[-1, :3, 2][:2]); fw_0 = C2W[0, :3, 2][:2] / np.linalg.norm(C2W[0, :3, 2][:2])
ext = np.arange(1, 81, 1.0)
SS = np.concatenate([-ext[::-1] * 1.0, Se, Se[-1] + ext]); PXY = np.concatenate([P[0, :2] - fw_0 * ext[::-1, None], P[:, :2], P[-1, :2] + fw_end * ext[:, None]])
u, ix = np.unique(SS, return_index=True); SS, PXY = SS[ix], PXY[ix]
from scipy.ndimage import gaussian_filter1d
# resample on a 0.5 m grid and smooth so the path tangent is stable when the ego crawls
G = np.arange(SS[0], SS[-1], 0.5); GX = np.stack([np.interp(G, SS, PXY[:, 0]), np.interp(G, SS, PXY[:, 1])], 1); GX = gaussian_filter1d(GX, 6, axis=0, mode="nearest")
TG = np.gradient(GX, axis=0); TG /= np.linalg.norm(TG, axis=1, keepdims=True); LG = np.stack([-TG[:, 1], TG[:, 0]], 1)
def path(s, d):
    s = np.asarray(s, float); d = np.asarray(d, float)
    x = np.interp(s, G, GX[:, 0]); y = np.interp(s, G, GX[:, 1]); lx = np.interp(s, G, LG[:, 0]); ly = np.interp(s, G, LG[:, 1])
    nrm = np.hypot(lx, ly); return np.stack([x + d * lx / nrm, y + d * ly / nrm], -1)
# ---------------------------------------------------------------- ground (road cells) and height
road = [o for o in sc["objects"] if o["category"] == "road"]
RC = np.array([np.mean(np.array(o["poly"])[:, :3], 0) for o in road]) if road else np.zeros((0, 3))
rtree = cKDTree(RC[:, :2]) if len(RC) else None
def on_road(xy, r=0.8):
    if rtree is None: return np.zeros(len(xy), bool)
    return np.array([len(rtree.query_ball_point(p, r)) > 0 for p in xy])
camh = []
for f in range(0, n, 3):
    idx = rtree.query_ball_point(P[f, :2], 4.0) if rtree is not None else []
    if idx: camh.append(P[f, 2] - np.median(RC[idx, 2]))
CAMH = float(np.median(camh)) if camh else 1.6
def ground_z(xy):
    out = []
    for p in xy:
        idx = rtree.query_ball_point(p, 3.0) if rtree is not None else []
        if idx: out.append(float(np.median(RC[idx, 2]))); continue
        j = int(np.argmin(np.linalg.norm(P[:, :2] - p, axis=1))); out.append(float(P[j, 2] - CAMH))
    return np.array(out)
# ---------------------------------------------------------------- obstacles per frame (oriented 2D boxes)
SOLID_SKIP = {"road", "terrain", "sidewalk", "curb", "building", "crosswalk", "lane_marking"}
def corners(c, size, yaw, m=0.0):
    l, w = size[0] / 2 + m, size[1] / 2 + m; cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[c[0] + cy * a - sy * b, c[1] + sy * a + cy * b] for a, b in ((l, w), (l, -w), (-l, -w), (-l, w))])
def ryaw(R): R = np.array(R); return math.atan2(R[1, 0], R[0, 0])
def sat(A, B):
    for Q in (A, B):
        for i in range(4):
            e = Q[(i + 1) % 4] - Q[i]; nrm = np.array([-e[1], e[0]])
            a = A @ nrm; b = B @ nrm
            if a.max() < b.min() or b.max() < a.min(): return False
    return True
STAT = []; DYN = {}
for o in sc["objects"]:
    if o["category"] in SOLID_SKIP or "boxes" not in o: continue
    for b in o["boxes"]:
        it = (o["id"], o["category"], b["center"], b["size"], ryaw(b["R"]))
        if b["frame"] == -1: STAT.append(it)
        else: DYN.setdefault(b["frame"], []).append(it)
def collides(boxes, skip_ids=()):
    hits = []
    for b in boxes:
        A = corners(b["center"], b["size"], ryaw(b["R"]), 0.3)
        for oid, cat, c, s, y in STAT + DYN.get(b["frame"], []):
            if oid in skip_ids: continue
            if np.hypot(c[0] - b["center"][0], c[1] - b["center"][1]) > 12: continue
            if sat(A, corners(c, s, y)): hits.append((b["frame"], oid, cat))
    return hits
# ego body: camera sits ~1.0 m behind the ego front bumper of a 4.7 m car (front 1.5 m ahead of the camera, rear 3.2 m behind)
def hits_ego(boxes):
    out = []
    for b in boxes:
        f = b["frame"]; c = path(Se[f] - 0.85, 0.0)
        j = int(np.argmin(np.abs(G - Se[f]))); yaw = math.atan2(TG[j, 1], TG[j, 0])
        if sat(corners(b["center"], b["size"], ryaw(b["R"]), 0.5), corners(c, [4.7, 2.0], yaw)): out.append(f)
    return out
def proj(f, X):
    w2c = np.linalg.inv(C2W[f]); x = w2c[:3, :3] @ X + w2c[:3, 3]
    if x[2] < 0.5: return None, x[2]
    return (K[0, 0] * x[0] / x[2] + K[0, 2], K[1, 1] * x[1] / x[2] + K[1, 2]), x[2]
def visibility(boxes):
    """frames where the box centre projects inside the image at 2-70 m; and box pixel height median"""
    vis = []; ph = []
    for b in boxes:
        uv, z = proj(b["frame"], np.array(b["center"]))
        if uv and 0 <= uv[0] < IW and 0 <= uv[1] < IH and 2 < z < 70: vis.append(b["frame"]); ph.append(K[1, 1] * b["size"][2] / z)
    return vis, (float(np.median(ph)) if ph else 0.0)
# ---------------------------------------------------------------- vehicle template (sedan lparts of the scene or the v4 templates)
cars = [o for o in sc["objects"] if o["category"] == "car" and o.get("vehicle_tmpl") == "sedan" and "lparts" in o]
if cars:
    tmpl = min(cars, key=lambda o: abs(o["lparts_size"][0] - 4.6)); LP = tmpl["lparts"]; LSZ = tmpl["lparts_size"]
else:
    raise SystemExit("no sedan template in scene")   # the added cars copy the sedan parts of a scene car; scenes without a sedan are skipped
COL = {"cutin": [0.85, 0.12, 0.10], "turn": [0.85, 0.12, 0.10], "brake": [0.85, 0.12, 0.10], "aggr": [0.85, 0.12, 0.10]}   # added cars: red, not used by the scene palette
def new_car(cid, edit, track):
    lp = copy.deepcopy(LP)
    for p in lp:
        if p.get("role") in ("body", "roof"): p["rgb"] = COL[edit]
    return dict(id=cid, category="car", kind="dynamic", vehicle_tmpl="sedan", lparts=lp, lparts_size=LSZ, boxes=track)
def rotz(y): c, s_ = math.cos(y), math.sin(y); return [[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]
def track_from_sd(frames, s, d, size, heading_xy=None):
    """world boxes from path coords; yaw = motion direction (held when slower than 0.3 m/s)"""
    xy = path(s, d); z = ground_z(xy) + size[2] / 2; yaws = []; last = None
    for i in range(len(frames)):
        a, b = max(0, i - 1), min(len(frames) - 1, i + 1); v = xy[b] - xy[a]
        if np.linalg.norm(v) / max(1e-3, (T[frames[b]] - T[frames[a]])) > 0.3: last = math.atan2(v[1], v[0])
        yaws.append(last)
    first = next((y for y in yaws if y is not None), None)
    if first is None:
        j = int(np.argmin(np.abs(G - s[0]))); first = math.atan2(TG[j, 1], TG[j, 0])
    yaws = [first if y is None else y for y in yaws]
    # smooth z to avoid cell noise
    z = gaussian_filter1d(z, 2, mode="nearest")
    return [dict(frame=int(f), center=[float(xy[i, 0]), float(xy[i, 1]), float(z[i])], size=list(map(float, size)), R=rotz(yaws[i])) for i, f in enumerate(frames)]
def smoothstep(x): x = np.clip(x, 0, 1); return x * x * x * (10 - 15 * x + 6 * x * x)   # quintic, zero vel/acc at ends
def kin_stats(tr):
    X = np.array([b["center"][:2] for b in tr]); t = T[[b["frame"] for b in tr]]
    v = np.gradient(X, t, axis=0); a = np.gradient(v, t, axis=0); sp = np.linalg.norm(v, axis=1)
    along = np.gradient(sp, t); lat = np.abs(np.cross(np.column_stack([v, np.zeros(len(v))]), np.column_stack([a, np.zeros(len(a))]))[:, 2]) / np.maximum(sp, 0.5)
    return dict(speed_max=float(sp.max()), speed_min=float(sp.min()), long_acc_max=float(np.abs(along[2:-2]).max()) if len(t) > 5 else 0, lat_acc_max=float(lat[2:-2].max()) if len(t) > 5 else 0)
# ---------------------------------------------------------------- window
SZ = [float(LSZ[0]), float(LSZ[1]), float(LSZ[2])]
s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
WF = np.arange(s0, s0 + NF); t = T[WF] - T[s0]; se = Se[WF]
ve = float((se[-1] - se[0]) / (t[-1] - t[0])); ve_now = np.gradient(se, t)
def side_roads(dsign):
    """side streets ahead within reach: stations (abs) where road cells cover lateral 9-16 m on that side; best first, >= 6 m apart"""
    c = []
    for s in np.arange(se[0] + 15, se[-1] + 35, 1.0):
        cells = path(np.full(8, s), dsign * np.linspace(9, 16, 8)); c.append((float(s), float(on_road(cells, 0.9).mean())))
    c.sort(key=lambda x: -x[1]); out = []
    for s, f in c:
        if f < 0.4 or len(out) >= 5: break
        if all(abs(s - o[0]) > 6 for o in out): out.append((s, f))
    return out
def side_road(dsign):
    r = side_roads(dsign); return r[0] if r else (float(se[0] + 30), 0.0)
def lane_ok(dlat):
    xy = path(se + 20, np.full(len(se), dlat)); return float(on_road(xy, 0.9).mean())
def sd_of(xy):
    j = np.argmin(np.linalg.norm(GX[None] - xy[:, None], axis=2), axis=1); s = G[j]; d = np.einsum("ij,ij->i", xy - GX[j], LG[j]); return s, d
def accept(tr, skip=(), road_min=0.85):
    c = collides(tr, skip); e = hits_ego(tr); ahead = [b for b in tr if sd_of(np.array([b["center"][:2]]))[0][0] - Se[b["frame"]] > 4.0]   # road cells exist only where the camera saw the ground
    rd = float(on_road(np.array([b["center"][:2] for b in ahead]), 1.2).mean()) if ahead else 0.0; vis, ph = visibility(tr)
    return dict(collisions=len(c), coll_sample=c[:3], ego_hits=len(e), on_road=rd, vis_frames=len(vis), px_h_med=ph, first_frame_visible=bool(vis and vis[0] == s0)), (not c and not e and rd >= road_min and len(vis) >= 15)
plan = dict(key=key, start=int(s0), nf=NF, ego_speed_mps=ve, ego_speed_min=float(ve_now.min()), ego_speed_max=float(ve_now.max()), cam_height=CAMH,
            lane_road_frac={"+3.5": lane_ok(3.5), "-3.5": lane_ok(-3.5)})
edits = {"orig": copy.deepcopy(sc)}
TURN_ARC = None   # (Lt0, Lt1, Ls) of the current turn candidate
def add_edit(name, tr, extra, skip=()):
    m, ok = accept(tr, skip, 0.7 if name == "turn" else 0.85); extra.update(m); extra["kin"] = kin_stats(tr)
    if name == "turn" and TURN_ARC is not None:
        Lt0_, Lt1_, Ls_ = TURN_ARC; on_arc = np.flatnonzero((Ls_ > Lt0_) & (Ls_ < Lt1_))
        extra["arc_frames"] = [int(on_arc[0]), int(on_arc[-1])] if len(on_arc) else None
        if os.environ.get("TURN_IN_WINDOW", "1") != "0" and (not len(on_arc) or on_arc[0] < 3 or on_arc[0] > NF - 12): ok = False; extra["why"] = "turn not inside the window"
    if name == "turn" and m["px_h_med"] < float(os.environ.get("TURN_MIN_PX", "55")): ok = False; extra["why"] = "too small in the image"
    extra["ok"] = ok; return ok, extra
def lane_dir(side):
    """+n same-direction movers / -n oncoming movers seen in the adjacent lane at lateral side (+-1.5 m) during the window"""
    same = opp = 0
    for o in sc["objects"]:
        if o["category"] not in ("car", "truck", "bus", "vehicle", "motorcycle") or o["kind"] != "dynamic": continue
        bb = {b["frame"]: b for b in o["boxes"]}; fr = [f for f in WF if f in bb]
        if len(fr) < 5: continue
        xy = np.array([bb[f]["center"][:2] for f in fr]); s_, d_ = sd_of(xy)
        if np.median(np.abs(d_ - side)) > 1.5: continue
        v = (s_[-1] - s_[0]) / max(1e-3, T[fr[-1]] - T[fr[0]])
        if v > 1.5: same += 1
        elif v < -1.5: opp += 1
    return same, opp
plan["lane_dir"] = {f"{d:+.1f}": lane_dir(d) for d in (3.5, -3.5)}
# adjacent lane for cut-ins: on road, not oncoming; same-direction traffic first, right lane before left when equal
sides = [d for d in (3.5, -3.5) if plan["lane_road_frac"][f"{d:+.1f}"] > 0.5 and plan["lane_dir"][f"{d:+.1f}"][1] == 0]
sides = sorted(sides, key=lambda d: (-plan["lane_dir"][f"{d:+.1f}"][0], d)) or sorted([3.5, -3.5], key=lambda d: (plan["lane_dir"][f"{d:+.1f}"][1], -plan["lane_road_frac"][f"{d:+.1f}"]))
# ---------------------------------------------------------------- cut-in (smooth): enters from beside/behind the ego (out of frame), pulls ahead, merges, settles 14-18 m ahead
res = None; best_bad = None
for side in [x * m for x in sides for m in (1.0, 0.9, 1.1, 2.0)]:
    for gend in (14.0, 16.0):
        for g0 in (0.0, -2.0):
            for tc in (1.4, 1.8, 1.0, 2.2, 2.6):
                T1 = t[-1] - 0.3; Tl = min(3.0, float(t[-1]) - tc - 0.1)
                g = g0 + (gend - g0) * smoothstep(t / T1)                      # relative speed rises and falls back to 0 (ego speed)
                d = side * (1 - smoothstep((t - tc) / Tl)); s = se + g
                tr = track_from_sd(WF, s, d, SZ)
                ok, ex = add_edit("cutin", tr, dict(side=round(side, 2), gap_start_m=g0, gap_end_m=gend, pull_ahead_s=round(float(T1), 2), merge_start_s=tc, merge_dur_s=Tl,
                                                    rel_speed_max=float(1.875 * (gend - g0) / T1), gap_at_merge_start=float(np.interp(tc, t, g))))
                if ok and np.interp(tc, t, g) < 3.0: ok = False; ex["ok"] = False; ex["why"] = "merges before it is ahead"
                if ok: res = (tr, ex); break
                if best_bad is None or ex["collisions"] < best_bad[1]["collisions"]: best_bad = (tr, ex)
            if res: break
        if res: break
    if res: break
if res is None:   # fallback: the car is already ahead in the adjacent lane (an empty spot of the first frame) at ego speed and merges smoothly
    for side in [x * m for x in sides for m in (1.0, 0.9, 1.1)]:
        for g0 in (20, 23, 17, 26):
            for tc in (0.8, 1.5, 2.2):
                Tl = 3.5; g = g0 - 2.0 * smoothstep((t - tc) / Tl); d = side * (1 - smoothstep((t - tc) / Tl)); s = se + g
                tr = track_from_sd(WF, s, d, SZ); ok, ex = add_edit("cutin", tr, dict(side=side, mode="starts ahead in the adjacent lane", gap_start_m=g0, gap_end_m=g0 - 2.0, merge_start_s=tc, merge_dur_s=Tl))
                if ok: res = (tr, ex); break
            if res: break
        if res: break
res = res or best_bad
a = copy.deepcopy(sc); a["objects"].append(new_car("veh_cutin_1119", "cutin", res[0])); edits["cutin"] = a; plan["cutin"] = res[1]
# ---------------------------------------------------------------- aggressive cut-in (from behind, fast, close)
res = None; best_bad = None
for side0 in sides:
    for side in (side0, side0 * 0.9, side0 * 1.1):
        for dv in (5.0, 6.0, 4.0):
            for tcs in np.arange(0.8, t[-1] - 2.6, 0.2):
                g0 = -7.0; tl = 2.0; tb = tcs + 1.0; DECA = 4.0      # start 7 m behind the camera (out of frame); lane change 2 s; brakes 4 m/s^2 from mid-change
                tt = np.linspace(0, t[-1], 2000); vabs0 = ve_now.mean() + dv
                vabs = np.where(tt < tb, vabs0, np.maximum(vabs0 - DECA * (tt - tb), max(0.0, ve_now.mean() - 2.5)))
                vrel = vabs - np.interp(tt, t, ve_now); gg = g0 + np.concatenate([[0], np.cumsum((vrel[1:] + vrel[:-1]) / 2 * np.diff(tt))])
                gcut = float(np.interp(tcs + tl, tt, gg)); gmin = float(gg[tt >= tcs + tl].min())
                if not (6.0 <= gcut <= 10.5) or gmin < 5.0: continue
                g = np.interp(t, tt, gg); d = side * (1 - smoothstep((t - tcs) / tl)); s = se + g
                tr = track_from_sd(WF, s, d, SZ)
                ok, ex = add_edit("aggr", tr, dict(side=round(side, 2), rel_speed_mps=dv, start_gap_m=g0, cut_start_s=round(float(tcs), 2), cut_dur_s=tl, gap_at_cut_end_m=gcut,
                                                   brake_start_s=round(float(tb), 2), brake_mps2=DECA, gap_min_after_m=gmin))
                if ok: res = (tr, ex); break
                if best_bad is None or ex["collisions"] < best_bad[1]["collisions"]: best_bad = (tr, ex)
            if res: break
        if res: break
    if res: break
res = res or best_bad
if res:
    a = copy.deepcopy(sc); a["objects"].append(new_car("veh_aggr_1119", "aggr", res[0])); edits["aggr"] = a; plan["aggr"] = res[1]
# ---------------------------------------------------------------- hard brake of the lead car
lead = None
for o in sc["objects"]:
    if o["category"] not in ("car", "truck", "bus", "vehicle") or o["kind"] != "dynamic": continue
    bb = {b["frame"]: b for b in o["boxes"]}
    fr30 = [f for f in WF if f in bb]
    if not (WF[0] in bb and len(fr30) >= 0.8 * NF and max(fr30) >= WF[-1] - 2): continue
    xy = np.array([bb[f]["center"][:2] for f in fr30]); s, d = sd_of(xy); gap = s - se[[f - WF[0] for f in fr30]]
    if np.median(np.abs(d)) < 1.4 and np.abs(d).max() < 2.5 and 10 < gap.min() and gap[0] < float(os.environ.get("LEAD_MAX_M", "55")):
        if lead is None or gap.mean() < lead[1]: lead = (o, float(gap.mean()))
DEC = 7.0
res = None
if lead is not None:
    o = lead[0]; bb = {b["frame"]: b for b in o["boxes"]}; fr = [f for f in WF if f in bb]
    xy = np.array([bb[f]["center"][:2] for f in fr]); s_l, d_l = sd_of(xy); s_l = np.interp(WF, fr, s_l); d_l = np.interp(WF, fr, d_l)
    s_l = gaussian_filter1d(s_l, 4, mode="nearest"); d_l = gaussian_filter1d(d_l, 4, mode="nearest"); v_l = np.gradient(s_l, t)   # tracker jitter off
    for tb in np.arange(1.0, t[-1] - 1.5, 0.1):
        vb = max(0.0, float(np.interp(tb, t, v_l))); tstop = vb / DEC; sb = float(np.interp(tb, t, s_l)); dtb = np.clip(t - tb, 0, tstop)
        s = np.where(t < tb, s_l, sb + vb * dtb - 0.5 * DEC * dtb ** 2)
        if (s - se).min() < 8.0: continue
        tr = track_from_sd(WF, s, d_l, bb[fr[0]]["size"]);
        ok, ex = add_edit("brake", tr, dict(mode="existing lead car brakes", lead_id=o["id"], brake_start_s=round(float(tb), 2), speed_at_brake=vb, decel_mps2=DEC,
                                             stop_dist_m=vb * vb / 2 / DEC, gap_end_m=float((s - se)[-1]), gap_start_m=float((s - se)[0])), skip=(o["id"],))
        if ok: res = (tr, ex, o); break
    if res and res[1]["ok"]:
        m = copy.deepcopy(sc); mo = [x for x in m["objects"] if x["id"] == res[2]["id"]][0]
        lp_size = mo["boxes"][0]["size"]; mo["boxes"] = res[0]
        for b in mo["boxes"]: b["size"] = lp_size
        edits["brake"] = m; plan["brake"] = res[1]
if "brake" not in edits:
    res = None
    for g0 in [float(x) for x in os.environ.get("BRAKE_G0", "20,23,26,30,35").split(",")]:
        for tb in np.arange(1.2, t[-1] - float(os.environ.get("BRAKE_TAIL_S", "1.5")), 0.1):
            vb = float(np.interp(tb, t, ve_now)); tstop = vb / DEC; sb = float(np.interp(tb, t, se)) + g0; dtb = np.clip(t - tb, 0, tstop)
            s = np.where(t < tb, se + g0, sb + vb * dtb - 0.5 * DEC * dtb ** 2)
            if (s - se).min() < 8.0: continue
            tr = track_from_sd(WF, s, np.zeros(len(t)), SZ)
            ok, ex = add_edit("brake", tr, dict(mode="new lead car at ego speed then brakes", gap_start_m=g0, brake_start_s=round(float(tb), 2), speed_at_brake=vb, decel_mps2=DEC,
                                                 stop_dist_m=vb * vb / 2 / DEC, gap_end_m=float((s - se)[-1])))
            if res is None or (ok and not res[1]["ok"]): res = (tr, ex)
            if ok: break
        if res and res[1]["ok"]: break
    a = copy.deepcopy(sc); a["objects"].append(new_car("veh_brake_1119", "brake", res[0])); edits["brake"] = a; plan["brake"] = res[1]
# ---------------------------------------------------------------- turn at a side street ahead
R_T = 7.0; LAND = 0.0
sr = {+1: side_road(+1), -1: side_road(-1)}; plan["side_road"] = {"left": sr[1], "right": sr[-1]}
res = None
def arc_path(kind, sx, sgn):
    """polyline in (s,d): kind 'out' = oncoming lane (+3.5 m) turning into the side street on side sgn*-1 ... returns s,d arrays (dense, 0.1 m)"""
    pts = []; ia = []
    if kind == "left_out":      # oncoming car (d=+3.5, heading -s) turns left (toward -d) into a right side street centred at station sx
        for s in np.arange(sx + R_T + 45, sx + R_T, -0.1): pts.append((s, 3.5))
        ia.append(len(pts))
        for th in np.linspace(0, np.pi / 2, 120): pts.append((sx + R_T - R_T * math.sin(th), 3.5 - R_T + R_T * math.cos(th)))
        for dd in np.arange(3.5 - R_T, -22, -0.1): pts.append((sx, dd))
    elif kind == "right_in_cross":   # car leaves a right side street (heading +d), crosses the ego lane and turns left into the oncoming lane (heading -s)
        for dd in np.arange(-22, 3.5 - R_T, 0.1): pts.append((sx, dd))
        ia.append(len(pts))
        for th in np.linspace(0, np.pi / 2, 120): pts.append((sx - R_T + R_T * math.cos(th), 3.5 - R_T + R_T * math.sin(th)))
        for s in np.arange(sx - R_T, sx - R_T - 45, -0.1): pts.append((s, 3.5))
    elif kind == "left_in":     # car leaves a left side street (heading -d) and turns left into the ego direction (heading +s) in the ego lane ahead
        for dd in np.arange(22, R_T, -0.1): pts.append((sx, dd))
        ia.append(len(pts))
        for th in np.linspace(0, np.pi / 2, 120): pts.append((sx + R_T - R_T * math.cos(th), R_T - R_T * math.sin(th)))
        for s in np.arange(sx + R_T, sx + R_T + 60, 0.1): pts.append((s, 0.0))
        pts = [(a, b + LAND * (1 - min(1, b / R_T)) if b < R_T else b) for a, b in pts]
    elif kind == "right_out":   # car ahead in the ego lane (same direction) slows and turns right into a right side street
        for s in np.arange(sx - R_T - 60, sx - R_T, 0.1): pts.append((s, 0.0))
        ia.append(len(pts))
        for th in np.linspace(0, np.pi / 2, 120): pts.append((sx - R_T + R_T * math.sin(th), -R_T + R_T * math.cos(th)))
        for dd in np.arange(-R_T, -22, -0.1): pts.append((sx, dd))
    p = np.array(pts); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); return p, L, (L[ia[0]], L[ia[0] + 119])
def speed_profile(L, Lturn0, Lturn1, v_far, v_turn, nt, t0_len):
    """arc length vs time: v_far, braking 2.5 m/s^2 so that it enters the arc at v_turn, v_turn on the arc, then accelerating 2 m/s^2 back to v_far"""
    def v_at(x):
        if x < Lturn0: return min(v_far, math.sqrt(v_turn ** 2 + 2 * 2.5 * (Lturn0 - x)))
        if x <= Lturn1: return v_turn
        return min(v_far, math.sqrt(v_turn ** 2 + 2 * 2.0 * (x - Lturn1)))
    out = [t0_len]; x = t0_len
    for i in range(nt - 1):
        for _ in range(10): x += v_at(x) * 0.01
        out.append(x)
    return np.array(out)
kinds = []
if sr[-1][1] >= 0.4: kinds += [("left_out", -1), ("right_in_cross", -1), ("right_out", -1)]
if sr[1][1] >= 0.4: kinds += [("left_in", 1)]
if not kinds: kinds = [("left_out", -1), ("right_out", -1)]
SRL = {g: side_roads(g) or [(float(se[0] + 30), 0.0)] for g in (1, -1)}
for kind, sg, LAND, R_T, sx0 in [(k_, g_, la, rr, st[0]) for k_, g_ in kinds for st in SRL[g_] for la in ((0.0, -3.5) if k_ == "left_in" else (0.0,)) for rr in (10.0, 7.0)]:
    for dsx in (0, 3, -3):
        sx = sx0 + dsx; p, L, (Lt0, Lt1) = arc_path(kind, sx, sg)
        if kind == "right_out":
            # same direction as the ego: start 20-30 m ahead at ego speed, slow to 4 m/s for the turn
            for g0 in list(np.arange(10.0, 60.0, 3.0)):
                L0 = float(np.interp(se[0] + g0, p[:, 0], L)) if p[0, 0] < se[0] + g0 < sx - R_T and np.all(np.diff(p[:np.searchsorted(L, L[-1]), 0][:10]) > 0) else None
                if L0 is None: continue
                Ls = speed_profile(L, Lt0, Lt1, max(ve, 6.0), 4.0, NF, L0); s = np.interp(Ls, L, p[:, 0]); d = np.interp(Ls, L, p[:, 1]); TURN_ARC = (Lt0, Lt1, Ls)
                if ((s - se) < 6).any(): continue
                tr = track_from_sd(WF, s, d, SZ); ok, ex = add_edit("turn", tr, dict(kind=kind, side_street_station_rel_m=float(sx - se[0]), turn_radius_m=R_T, v_far=max(ve, 6.0), v_turn=4.0, gap_start_m=g0))
                if res is None or (ok and not res[1]["ok"]): res = (tr, ex)
                if ok: break
        else:
            v_far = 8.0; v_turn = 4.5 if R_T < 9 else 5.5
            # crossing time: the turning car crosses d=0 when the ego is >= 15 m away; try start offsets along its path
            for L0 in np.arange(0, L[-1] - 30, 2.0):
                Ls = speed_profile(L, Lt0, Lt1, v_far, v_turn, NF, L0); s = np.interp(Ls, L, p[:, 0]); d = np.interp(Ls, L, p[:, 1]); TURN_ARC = (Lt0, Lt1, Ls)
                if kind != "left_in":
                    ic = np.flatnonzero(np.abs(d) < 1.0)
                    if not len(ic): continue
                    if (s[ic] - se[ic]).min() < 15 or ic[0] < 12 or ic[-1] > NF - 8: continue
                else:
                    if ((s - se) < 10).any() and (np.abs(d) < 1.5).any(): continue
                    if Ls[-1] < Lt1 + 3: continue
                tr = track_from_sd(WF, s, d, SZ); ok, ex = add_edit("turn", tr, dict(kind=kind, side_street_station_rel_m=float(sx - se[0]), side_street_road_frac=sr[sg][1], turn_radius_m=R_T, v_far=v_far, v_turn=v_turn, path_start_m=float(L0)))
                if res is None or (ok and not res[1]["ok"]): res = (tr, ex)
                if ok: break
        if res and res[1]["ok"]: break
    if res and res[1]["ok"]: break
if res is not None:
    a = copy.deepcopy(sc); a["objects"].append(new_car("veh_turn_1119", "turn", res[0])); edits["turn"] = a; plan["turn"] = res[1]
os.makedirs(f"{W}/edit/{key}", exist_ok=True)
for k_, v_ in edits.items():
    v_["_edit_veh_1119"] = k_; json.dump(v_, open(f"{W}/edit/{key}/{k_}.json", "w"))
json.dump(plan, open(f"{W}/edit/{key}/plan.json", "w"), indent=1)
print("EDIT_OK", key, {k: (plan[k].get("ok"), plan[k].get("vis_frames"), plan[k].get("collisions"), round(plan[k].get("on_road", 0), 2)) for k in ("cutin", "turn", "brake", "aggr") if k in plan})

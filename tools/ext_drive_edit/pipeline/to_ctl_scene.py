#!/usr/bin/env python3
"""v2p export (scene_r41.json after fixrules / persist / fixground, + head C ground_r23.json) -> scene json for the AD scene renderer
(pipeline/edit_render.py). Colours are baked where the renderer would not give them on its own:
  vehicles   : lparts of vehicle_templates_v4.vehicle_parts (body colour by md5(id), as in the dataset scenes)
  people     : category "pedestrian", kind dynamic, no poses -> the renderer's fixed person template (shirt colour by crc32(id))
  vegetation : world parts, trunk BARK + crown ellipsoid CROWN(id) green
  buildings  : regularised footprints as poly + height (kind stuff, grey by the renderer)
  ground     : head C road / sidewalk / terrain cells as thin polygons
  poles, lamps, lights, signs, cones: renderer category templates; fence / railing / barrier: renderer grey boxes
Rules: static classes (vegetation, poles, signs, lights, fences, barriers, cones) -> one box for the whole segment (frame -1, median
pose); vehicles that do not move (tracker kind static, or p90 distance to the median position < --park_m) and whose centre stays more than
--path_m (2.2 m) from the ego path -> one pinned box for the whole segment (a still vehicle on the ego path is a lead car cut into short
near-static pieces by the tracker, so it stays per-frame); moving vehicles and people -> per-frame boxes over the tracked frame range, gaps
interpolated, positions / yaw smoothed, size = track median. Short tracks (hits < --min_hits) are dropped.
Cameras: <EXT_CAMS>/<key>.json written by prep.py (K, size, t), c2w replaced by the export scene's frames (camera height after fixground).
Outputs <out>/<key>/: scene_cam.json (camera view), scene_orbit.json (orbit cameras, buildings cut at --bld_cap m, red ego marker),
stats_r52.json, and with --label_scene also label_orbit.json.
env: EXT_CAMS (required), PV_VT_DIR (directory of vehicle_templates_v4.py of the scene renderer; required)
usage: EXT_CAMS=<W>/v2p_in/cams python pipeline/to_ctl_scene.py --key K --export <dir with K/scene_r41.json> --ground <ground_r23.json or ''> --out <dir>"""
import argparse, json, math, os, sys, zlib, hashlib
sys.dont_write_bytecode = True
import numpy as np
if not os.environ.get("PV_VT_DIR"): sys.exit("set PV_VT_DIR (directory of vehicle_templates_v4.py of the scene renderer: harness/ad/gold/src/code/blockout_gold/gold_seqrun_v20/vehicle_tmpl)")
sys.path.insert(0, os.environ["PV_VT_DIR"])
import vehicle_templates_v4 as VT
STATIC_CLS = {"tree", "bush", "shrub", "hedge", "pole", "street_lamp", "traffic_light", "traffic_sign", "fence", "railing", "barrier", "traffic_cone", "wall"}
VEG = {"tree", "bush", "shrub", "hedge"}
VEH = {"car": None, "truck": "box_truck", "bus": "bus", "bicycle": "bicycle", "motorcycle": "motorcycle", "trailer": "trailer", "construction_vehicle": "vehicle"}
PERSON = {"person", "pedestrian"}
BARK = (0.32, 0.27, 0.22)


def h01(oid):
    return (zlib.crc32(str(oid).encode()) % 1000) / 1000.0


def crown(oid):
    h = h01(oid); return [0.30 + 0.08 * h, 0.46 + 0.10 * h, 0.26 + 0.06 * h]


def rotz(y):
    c, s = math.cos(y), math.sin(y); return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def box_yaw_size(b):
    """yaw of the longer horizontal box axis and size [long, short, height]"""
    R = np.array(b["R"], float); s = np.array(b["size"], float)
    up = int(np.argmax(np.abs(R[2, :]))); hz = [i for i in range(3) if i != up]
    f = max(hz, key=lambda i: s[i]); o = [i for i in hz if i != f][0]
    return math.atan2(R[1, f], R[0, f]), [float(s[f]), float(s[o]), float(s[up])]


def med_yaw_pi(ys):
    """circular median of yaws defined modulo pi"""
    a = np.array(ys) * 2.0; m = math.atan2(np.median(np.sin(a)), np.median(np.cos(a))); return m / 2.0


def smooth(x, w):
    if w <= 1 or len(x) < 3: return x.copy()
    w = min(w, len(x) - (1 - len(x) % 2)); w = w if w % 2 == 1 else w - 1
    if w <= 1: return x.copy()
    p = w // 2; xp = np.concatenate([2 * x[0] - x[p:0:-1], x, 2 * x[-1] - x[-2:-p - 2:-1]])
    return np.convolve(xp, np.ones(w) / w, mode="valid")


def track(o):
    """dense arrays over the tracked range: frames, centres [n,3], yaw (unwrapped mod pi), size (median)"""
    bs = sorted(o["boxes"], key=lambda b: b["frame"]); fr = np.array([b["frame"] for b in bs], int)
    C = np.array([b["center"] for b in bs], float); YS = [box_yaw_size(b) for b in bs]
    y = np.array([v[0] for v in YS]); S = np.median(np.array([v[1] for v in YS]), 0)
    for i in range(1, len(y)):
        y[i] = y[i] - math.pi * round((y[i] - y[i - 1]) / math.pi)
    full = np.arange(fr[0], fr[-1] + 1)
    Cf = np.stack([np.interp(full, fr, C[:, j]) for j in range(3)], 1); yf = np.interp(full, fr, y)
    return full, Cf, yf, S


def static_box(o):
    YS = [box_yaw_size(b) for b in o["boxes"]]; C = np.median(np.array([b["center"] for b in o["boxes"]], float), 0)
    S = np.median(np.array([v[1] for v in YS]), 0); y = med_yaw_pi([v[0] for v in YS])
    return dict(frame=-1, center=[float(v) for v in C], size=[float(v) for v in S], R=rotz(y)), y, S, C


def veg_parts(oid, C, S, y):
    L, W, H = [float(v) for v in S]; R = rotz(y); z0 = C[2] - H / 2
    if H >= 4 and max(L, W) < 2.5 * H:
        tr = dict(shape="cyl", axis=2, center=[C[0], C[1], z0 + 0.2 * H], size=[max(0.24, 0.1 * min(L, W))] * 2 + [0.4 * H], R=R, rgb=list(BARK), role="trunk")
        cr = dict(shape="ell", center=[C[0], C[1], z0 + 0.65 * H], size=[L, W, 0.7 * H], R=R, rgb=crown(oid), role="crown")
        return [tr, cr]
    return [dict(shape="ell", center=[float(C[0]), float(C[1]), float(C[2])], size=[L, W, H], R=R, rgb=crown(oid), role="crown")]


def veh_template(cat, S):
    if VEH.get(cat): return VEH[cat]
    L, W, H = S
    return "van" if (L >= 5.6 or H >= 2.0) else ("suv" if H >= 1.65 else "sedan")


def cams(k):
    return _cams_r64(k)


def _cams_r52(k):
    return json.load(open(os.path.join(os.environ["EXT_CAMS"], k + ".json")))   # cams json of prep.py


def _cams_r64(k):
    """original cameras (K, size, t) with c2w replaced by the export scene's frames (camera z after fixground)"""
    cj = _cams_r52(k); sc = json.load(open(os.path.join(_A.export, k, "scene_r41.json"))); assert len(sc["frames"]) == len(cj["frames"])
    for f, s in zip(cj["frames"], sc["frames"]): f["c2w"] = s["c2w"]
    return cj


def convert(a):
    global _A; _A = a
    src = json.load(open(os.path.join(a.export, a.key, "scene_r41.json"))); CF = cams(a.key)["frames"]
    assert len(CF) == len(src["frames"]), ("frames", len(CF), len(src["frames"]))
    dev = max(float(np.abs(np.array(f["c2w"], float)[:3, 3] - np.array(c["c2w"], float)[:3, 3]).max()) for f, c in zip(src["frames"], CF))
    E = np.array([c["c2w"] for c in CF], float)[:, :2, 3]; t = np.linspace(0, 1, 9)[:-1]
    EGO = np.concatenate([E[:-1] + (E[1:] - E[:-1]) * s for s in t] + [E[-1:]], 0)
    out = []; st = dict(key=a.key, cam_dev_m=dev, dropped_short=0, n_static=0, n_parked=0, n_moving_vehicle=0, n_person=0, n_building=0, n_ground=0, by_cat={})
    for o in src["objects"]:
        cat = o["category"]; oid = str(o["id"]); st["by_cat"][cat] = st["by_cat"].get(cat, 0) + 1
        if "poly" in o:
            if cat == "building":
                out.append(dict(id=oid, category="building", kind="stuff", poly=o["poly"], height=float(o["height"]), thickness=0.1)); st["n_building"] += 1
            continue
        if not o.get("boxes"): continue
        if int(o.get("hits", len(o["boxes"]))) < a.min_hits: st["dropped_short"] += 1; continue
        if cat in STATIC_CLS:
            b, y, S, C = static_box(o); d = dict(id=oid, category=cat, kind="static", boxes=[b])
            if cat in VEG: d["parts"] = veg_parts(oid, C, S, y)
            out.append(d); st["n_static"] += 1; continue
        if cat in VEH:
            full, Cf, yf, S = track(o); md = np.median(Cf[:, :2], 0); p90 = float(np.percentile(np.linalg.norm(Cf[:, :2] - md, axis=1), 90))
            vt = veh_template(cat, S); lp = VT.vehicle_parts(vt, float(S[0]), float(S[1]), float(S[2]), oid)
            dpath = float(np.min(np.linalg.norm(EGO[None, :, :] - Cf[:, None, :2], axis=2))); onpath = dpath < a.path_m
            if onpath and (o.get("kind") == "static" or p90 < a.park_m):
                st["n_still_on_ego_path"] = st.get("n_still_on_ego_path", 0) + 1
            if (o.get("kind") == "static" or p90 < a.park_m) and not onpath:
                b, y, S2, C = static_box(o)
                out.append(dict(id=oid, category=cat, kind="static", boxes=[dict(b, size=[float(v) for v in S])], lparts=lp, lparts_size=[float(v) for v in S], vehicle_tmpl=vt)); st["n_parked"] += 1; continue
            xs, ys, zs = smooth(Cf[:, 0], a.win), smooth(Cf[:, 1], a.win), smooth(Cf[:, 2], 2 * a.win + 1); yy = smooth(yf, a.win)
            v = np.stack([np.gradient(xs), np.gradient(ys)], 1); sp = np.linalg.norm(v, axis=1); fw = np.stack([np.cos(yy), np.sin(yy)], 1)
            m = sp > 0.05
            if m.sum() >= 3 and float(np.mean(np.sum(fw[m] * v[m], 1))) < 0: yy = yy + math.pi
            bx = [dict(frame=int(f), center=[float(xs[i]), float(ys[i]), float(zs[i])], size=[float(v_) for v_ in S], R=rotz(float(yy[i]))) for i, f in enumerate(full)]
            out.append(dict(id=oid, category=cat, kind="dynamic", boxes=bx, lparts=lp, lparts_size=[float(v_) for v_ in S], vehicle_tmpl=vt)); st["n_moving_vehicle"] += 1; continue
        if cat in PERSON:
            full, Cf, yf, S = track(o); xs, ys, zs = smooth(Cf[:, 0], a.win), smooth(Cf[:, 1], a.win), smooth(Cf[:, 2], 2 * a.win + 1); yy = smooth(yf, a.win)
            S = [max(0.35, float(S[0])), max(0.3, float(S[1])), float(np.clip(S[2], 1.2, 2.0))]
            bx = [dict(frame=int(f), center=[float(xs[i]), float(ys[i]), float(zs[i])], size=S, R=rotz(float(yy[i]))) for i, f in enumerate(full)]
            out.append(dict(id=oid, category="pedestrian", kind="dynamic", boxes=bx)); st["n_person"] += 1; continue
        b, y, S, C = static_box(o); out.append(dict(id=oid, category=cat, kind="static", boxes=[b])); st["n_static"] += 1
    if a.ground and os.path.isfile(a.ground):
        for g in json.load(open(a.ground))["objects"]:
            if g.get("poly"): out.append(dict(id=g["id"], category=g["category"], kind="stuff", poly=g["poly"], thickness=float(g.get("thickness", 0.05)))); st["n_ground"] += 1
    frames = [dict(frame=int(f["frame"]), t=float(c.get("t", 0.0)), K=c["K"], c2w=c["c2w"], image=None) for f, c in zip(src["frames"], CF)]
    sc = dict(dataset=src.get("dataset"), seq="r52_" + a.key, width=int(src["width"]), height=int(src["height"]), up="z", units="m", camera_axes="opencv", outdoor=True,
              frames=frames, objects=out, source_r52=dict(export=os.path.join(a.export, a.key, "scene_r41.json"), ground=a.ground, rules="to_ctl_scene_r52b.py"))
    return sc, st


def orbit(sc, a, CF):
    C = np.array([fr["c2w"] for fr in sc["frames"]], float); P = C[:, :3, 3]; n = len(P); fw = C[:, :3, 2].copy(); fw[:, 2] = 0
    fw /= np.maximum(np.linalg.norm(fw, axis=1, keepdims=True), 1e-9); up = np.array([0.0, 0.0, 1.0]); el = math.radians(a.orbit_el)
    fx = float(CF[0]["K"][0][0]); d = a.orbit_d * fx / (700.0 * sc["width"] / 1024.0); a0 = math.atan2(-fw[0, 1], -fw[0, 0]); fr_o = []; eb = []
    for k, fr in enumerate(sc["frames"]):
        phi = a0 + 2 * math.pi * k / n; tgt = P[k] - up * a.cam_h; eye = tgt + d * np.array([math.cos(el) * math.cos(phi), math.cos(el) * math.sin(phi), math.sin(el)])
        z = (tgt - eye) / np.linalg.norm(tgt - eye); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x); M = np.eye(4); M[:3, 0] = x; M[:3, 1] = y; M[:3, 2] = z; M[:3, 3] = eye
        fr_o.append(dict(frame=fr["frame"], t=fr.get("t", 0.0), K=fr["K"], c2w=M.tolist(), image=None)); lf = np.cross(up, fw[k])
        eb.append(dict(frame=fr["frame"], center=(P[k] - fw[k] * 1.5 - up * (a.cam_h - 0.75)).tolist(), size=[4.6, 1.9, 1.5], R=np.stack([fw[k], lf, up], 1).tolist()))
    ego = dict(id="ego_marker_r52", category="ego_marker", kind="dynamic", boxes=eb, lparts_size=[4.6, 1.9, 1.5], lparts=[dict(center=[0, 0, 0], R=np.eye(3).tolist(), size=[4.6, 1.9, 1.5], shape="box", rgb=[0.95, 0.1, 0.1])])
    return fr_o, ego, d


STRUCT = ("building", "wall", "house", "shelter")
DROP_ORBIT = ("roof", "canopy")


def cap_obj(o, cap):
    c = str(o.get("category", "")).lower()
    if any(s in c for s in DROP_ORBIT): return None
    if not any(s in c for s in STRUCT): return o
    if "poly" in o:
        return dict(o, height=min(float(o["height"]), cap)) if "height" in o else o
    if o.get("parts"):
        z0 = min(p["center"][2] - p["size"][2] / 2 for p in o["parts"]); top = z0 + cap; ps = []
        for p in o["parts"]:
            b, t = p["center"][2] - p["size"][2] / 2, p["center"][2] + p["size"][2] / 2
            if b >= top: continue
            t = min(t, top); ps.append(dict(p, center=[p["center"][0], p["center"][1], (b + t) / 2], size=[p["size"][0], p["size"][1], t - b]))
        return dict(o, parts=ps) if ps else None
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--export", required=True); ap.add_argument("--ground", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--label_scene", default=""); ap.add_argument("--min_hits", type=int, default=5); ap.add_argument("--park_m", type=float, default=1.0); ap.add_argument("--path_m", type=float, default=2.2); ap.add_argument("--win", type=int, default=5)
    ap.add_argument("--bld_cap", type=float, default=8.0); ap.add_argument("--orbit_el", type=float, default=40.0); ap.add_argument("--orbit_d", type=float, default=48.0); ap.add_argument("--cam_h", type=float, default=1.6)
    a = ap.parse_args(); od = os.path.join(a.out, a.key); os.makedirs(od, exist_ok=True)
    sc, st = convert(a); CF = cams(a.key)["frames"]
    sc["_edit_camera_override"] = True   # edit_render.py then uses these (fixground-shifted) c2w instead of asserting they equal the cam file; K still from the cam file
    json.dump(sc, open(os.path.join(od, "scene_cam.json"), "w"))
    fr_o, ego, d = orbit(sc, a, CF); so = dict(sc); so["frames"] = fr_o; so["_edit_camera_override"] = True; so["seq"] = "r52orb_" + a.key
    so["objects"] = [x for x in (cap_obj(o, a.bld_cap) for o in sc["objects"]) if x is not None] + [ego]
    json.dump(so, open(os.path.join(od, "scene_orbit.json"), "w")); st["orbit_d_m"] = d
    if a.label_scene:
        ls = json.load(open(a.label_scene)); assert len(ls["frames"]) == len(fr_o)
        lo = dict(ls); lo["frames"] = fr_o; lo["_edit_camera_override"] = True
        lo["objects"] = [x for x in (cap_obj(o, a.bld_cap) for o in ls["objects"]) if x is not None] + [ego]
        st["label_objects"] = len(ls["objects"]); st["label_orbit_objects"] = len(lo["objects"]) - 1
        json.dump(lo, open(os.path.join(od, "label_orbit.json"), "w"))
    json.dump(st, open(os.path.join(od, "stats_r52.json"), "w"), indent=1); print("R52_SCENE", json.dumps(st), flush=True)

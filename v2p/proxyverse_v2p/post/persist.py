#!/usr/bin/env python3
"""Moving objects after the last sighting (overrides the "moving" rule below):
   objects seen only briefly have a small displacement anyway, so a plain displacement test would freeze passing cars / people.
   - people and two-wheelers: never held to the end. After the last sighting they move on at the last velocity for EXTRAP_S (2 s)
     (a small velocity means they stay roughly in place for 2 s) and then disappear.
   - cars (vehicle group without two-wheelers): held still to the end only if the seen time span >= HOLD_MIN_SPAN_S (3 s) AND the
     no-motion test (p90 xy distance to the median < STILL_SPREAD 1.0 m); otherwise 2 s at the last velocity, then gone.
   - other non-static categories: the rule below. Static objects, gap interpolation and both guards: as below.
   Fixed defaults, not tuned on any frames. Output line PERSIST_R73; added boxes keep the field name "persist_r71" (tag) for compatibility.
display-only persistence of model objects outside the camera view (fixed rules, no tuning). Metrics are NOT changed by this file.
Why: proxyverse_v2p/post/stitch_core.py writes a box for an object only on the frames where the model saw it (static_whole_segment=False), so in the
orbit view an object vanishes as soon as it leaves the camera view. The gold scenes keep static objects for the whole segment.
Rules (per object with per-frame boxes; poly objects and frame -1 boxes are left as they are):
  static (kind == "static" or static_whole_segment): from the first frame it was seen to the end of the segment, every missing frame gets a
          copy of the last seen box (same position / size / rotation). --static_whole: also the frames before the first sighting (copy of the first box).
  moving (every other object with boxes: cars, people, two-wheelers, ...):
          gaps (missing frames between two seen frames): centre linear in time between the neighbouring seen boxes, size / rotation of the nearer one.
          after the last sighting: velocity = least-squares xy slope over the seen boxes of the last ~1 s (MOTION_WIN) (z velocity 0);
          speed < STILL_V (0.3 m/s), or the whole track stays put (p90 xy distance of its seen boxes to their median < STILL_SPREAD 1.0 m,
          the same test as the parking rule (--park_m) of the renderer-scene converter; without it, detection jitter of parked cars
          gave > 0.3 m/s, they were pushed 2 s and then vanished, and to_ctl no longer pinned them) -> held still (copy of the last box) to the end of the segment; otherwise it keeps moving at
          that velocity for EXTRAP_S (2 s) after the last sighting and then disappears. Fewer than 2 boxes in total -> no extension.
  guards (stop the extension / hold at the first frame where one is hit, gap frames are skipped instead):
    camera : the camera centre of that frame lies inside the box grown by --cam_margin m (default 1.0; the driving rig uses 2.5 = half an ego car)
    overlap: the BEV centre distance to a box that the model really saw in that frame, of another object of the same group (vehicles incl.
             two-wheelers / people / same category otherwise), is < 0.5 * (min(L,W) of both) -> the object was picked up again by another track.
Times: --cams <json with frames[].t, same order / count as the scene frames> (driving: nuScenes frames are not evenly spaced), else frame number / --fps.
Run this BEFORE the ground rule S of the domain (post/fixground.py / post/fixground_gs.py snap every per-frame box, so the
added boxes are snapped too); indoor: after post/indoor_rules.py (its floor rule already set z of the copied boxes; extrapolated boxes keep z).
Added boxes carry "persist_r71": "hold" | "hold_pre" | "interp" | "still" | "extrap". The field "hits" is not changed.
usage: python -B scripts/persist.py --scene <in.json> --out <out.json> [--fps F | --cams <cams.json>] [--static_whole] [--cam_margin 1.0]
       prints one line PERSIST_R71 {json counts}; writes <out>.stats.json"""
import argparse, json, math, os, sys
sys.dont_write_bytecode = True
import numpy as np

STILL_V, EXTRAP_S, MOTION_WIN, STILL_SPREAD = 0.3, 2.0, 1.0, 1.0
VEH = {"car", "truck", "bus", "van", "trailer", "vehicle", "bicycle", "motorcycle", "scooter", "rider", "two_wheeler"}
PED = {"person", "pedestrian", "human"}
TWO = {"bicycle", "motorcycle", "scooter", "rider", "two_wheeler"}
HOLD_MIN_SPAN_S = 3.0


def group(cat):
    c = str(cat)
    return "veh" if c in VEH else ("ped" if c in PED else c)


def box_inside(b, p, margin):
    R = np.array(b["R"], float); q = R.T @ (np.asarray(p, float) - np.array(b["center"], float)); h = np.array(b["size"], float) / 2 + margin
    return bool(np.all(np.abs(q) <= h))


def minlw(b):
    R = np.array(b["R"], float); s = np.array(b["size"], float); up = int(np.argmax(np.abs(R[2, :])))
    return float(min(s[i] for i in range(3) if i != up))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True); ap.add_argument("--fps", type=float, default=0.0)
    ap.add_argument("--cams", default=""); ap.add_argument("--static_whole", action="store_true"); ap.add_argument("--cam_margin", type=float, default=1.0)
    a = ap.parse_args()
    sc = json.load(open(a.scene)); F = [int(f["frame"]) for f in sc["frames"]]; n = len(F); fi = {f: i for i, f in enumerate(F)}
    if a.cams:
        cf = json.load(open(a.cams))["frames"]; assert len(cf) == n, ("cams frames", len(cf), n); T = np.array([float(c["t"]) for c in cf])
    else:
        assert a.fps > 0, "need --fps or --cams"; T = np.array(F, float) / a.fps
    CAM = np.array([f["c2w"] for f in sc["frames"]], float)[:, :3, 3]
    objs = [o for o in sc["objects"] if o.get("boxes") and "poly" not in o and not any(int(b["frame"]) == -1 for b in o["boxes"])]
    # boxes the model really saw, per frame index: (object id, xy, min(L,W), group)
    seen_at = [[] for _ in range(n)]
    for o in objs:
        g = group(o.get("category"))
        for b in o["boxes"]:
            i = fi.get(int(b["frame"]))
            if i is not None: seen_at[i].append((id(o), np.array(b["center"][:2], float), minlw(b), g))
    st = dict(objects=len(objs), static_objs_extended=0, moving_objs_extended=0, static_frames=0, static_pre_frames=0, moving_interp_frames=0,
              moving_still_frames=0, moving_extrap_frames=0, stop_camera=0, stop_overlap=0, skip_gap_camera=0, skip_gap_overlap=0, moving_no_ext_single_box=0,
              moving_still_objs=0, moving_extrap_objs=0, static_seen_frames=0, moving_seen_frames=0, r73_ped_two_no_hold=0, r73_car_hold=0, r73_car_no_hold=0)

    def blocked(o, b, i):
        if box_inside(b, CAM[i], a.cam_margin): return "camera"
        g = group(o.get("category")); xy = np.array(b["center"][:2], float); m = minlw(b)
        for oid, xy2, m2, g2 in seen_at[i]:
            if oid != id(o) and g2 == g and np.linalg.norm(xy - xy2) < 0.5 * (m + m2): return "overlap"
        return None

    def mk(b, i, tag, center=None):
        return dict(b, frame=F[i], center=[float(v) for v in (b["center"] if center is None else center)], persist_r71=tag)

    for o in objs:
        bs = sorted([b for b in o["boxes"] if int(b["frame"]) in fi], key=lambda b: fi[int(b["frame"])])
        if not bs: continue
        I = [fi[int(b["frame"])] for b in bs]; have = set(I); add = []
        static = o.get("kind") == "static" or bool(o.get("static_whole_segment"))
        if static:
            st["static_seen_frames"] += len(bs); last = 0
            for i in range(I[0] + 1, n):
                while last + 1 < len(I) and I[last + 1] <= i: last += 1
                if i in have: continue
                nb = mk(bs[last], i, "hold"); why = blocked(o, nb, i)
                if why: st["stop_" + why] += 1; break
                add.append(nb); st["static_frames"] += 1
            if a.static_whole:
                for i in range(I[0] - 1, -1, -1):
                    nb = mk(bs[0], i, "hold_pre"); why = blocked(o, nb, i)
                    if why: st["stop_" + why] += 1; break
                    add.append(nb); st["static_pre_frames"] += 1
            if add: st["static_objs_extended"] += 1
        else:
            st["moving_seen_frames"] += len(bs)
            for j in range(len(I) - 1):                                     # gaps
                i0, i1 = I[j], I[j + 1]
                for i in range(i0 + 1, i1):
                    w = (T[i] - T[i0]) / max(T[i1] - T[i0], 1e-6); c = (1 - w) * np.array(bs[j]["center"], float) + w * np.array(bs[j + 1]["center"], float)
                    nb = mk(bs[j] if w < 0.5 else bs[j + 1], i, "interp", c); why = blocked(o, nb, i)
                    if why: st["skip_gap_" + why] += 1; continue
                    add.append(nb); st["moving_interp_frames"] += 1
            if len(bs) < 2: st["moving_no_ext_single_box"] += 1
            else:
                tl = T[I[-1]]; win = [j for j in range(len(I)) if T[I[j]] >= tl - MOTION_WIN]
                if len(win) < 2: win = [len(I) - 2, len(I) - 1]
                tw = np.array([T[I[j]] for j in win]); Pw = np.array([bs[j]["center"] for j in win], float); tw0 = tw - tw.mean()
                v = (tw0[:, None] * (Pw - Pw.mean(0))).sum(0) / max(float((tw0 ** 2).sum()), 1e-9); v[2] = 0.0     # least-squares velocity over the window
                Pa = np.array([b["center"] for b in bs], float)[:, :2]; spread = float(np.percentile(np.linalg.norm(Pa - np.median(Pa, 0), axis=1), 90))
                cat = str(o.get("category")); span = float(T[I[-1]] - T[I[0]])
                if cat in PED or cat in TWO: still = False; st["r73_ped_two_no_hold"] += 1                       # r73 rule 1
                elif cat in VEH: still = span >= HOLD_MIN_SPAN_S and spread < STILL_SPREAD; st["r73_car_hold" if still else "r73_car_no_hold"] += 1   # r73 rule 2
                else: still = float(np.linalg.norm(v[:2])) < STILL_V or spread < STILL_SPREAD                       # other categories: r71 rule
                for i in range(I[-1] + 1, n):
                    if still: nb = mk(bs[-1], i, "still")
                    else:
                        if T[i] - tl > EXTRAP_S + 1e-6: break
                        nb = mk(bs[-1], i, "extrap", np.array(bs[-1]["center"], float) + v * (T[i] - tl))
                    why = blocked(o, nb, i)
                    if why: st["stop_" + why] += 1; break
                    add.append(nb); st["moving_still_frames" if still else "moving_extrap_frames"] += 1
                if any(b.get("persist_r71") == "still" for b in add): st["moving_still_objs"] += 1
                if any(b.get("persist_r71") == "extrap" for b in add): st["moving_extrap_objs"] += 1
            if add: st["moving_objs_extended"] += 1
        if add: o["boxes"] = sorted(bs + add, key=lambda b: fi[int(b["frame"])]); o["persist_r71_added"] = len(add)
    st["static_frames_total"] = st["static_frames"] + st["static_pre_frames"]
    st["moving_frames_total"] = st["moving_interp_frames"] + st["moving_still_frames"] + st["moving_extrap_frames"]
    sc["persist_r71"] = dict(rule="r73", hold_min_span_s=HOLD_MIN_SPAN_S, stats=st, source=os.path.abspath(a.scene), static_whole=a.static_whole, cam_margin=a.cam_margin, still_v=STILL_V, still_spread=STILL_SPREAD, extrap_s=EXTRAP_S, motion_win=MOTION_WIN,
                             times=("cams " + a.cams) if a.cams else "frame / %g" % a.fps)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"; json.dump(sc, open(tmp, "w")); os.replace(tmp, a.out); json.dump(st, open(a.out + ".stats.json", "w"), indent=1)
    print("PERSIST_R73", json.dumps(st), flush=True)


if __name__ == "__main__":
    main()

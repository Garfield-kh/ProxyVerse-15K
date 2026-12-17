#!/usr/bin/env python3
"""consfix_final.py (FINAL rules for training + gold; copy of consfix.py). Only change vs consfix.py: new fix e = out-of-frame hole interpolation (runs after d,a; before b,c): a gap of 1..HOLE_MAX frames inside a veh/ped track whose
interpolated centres are all NOT stats.py-visible is filled (centre linear in t, size of the box before, yaw interpolated); in-frame holes untouched.
--- original consfix.py doc ---
consfix.py (instance spatio-temporal consistency fix for PhysicalAI scenes).
Reads an original scene.json (never modified) and writes OUT/<seg>/scene_v2.json + fix_log.json.
Fixes (vehicle tracks only: car/truck/bus/two_wheeler per dist_v43/stats.py mapcat):
  a  merge     : A ends fe, B starts fs, 1<=fs-fe<=2, |cA(fe)-cB(fs)|<=2 m (xy), same mapped category, each size dim within +-20%,
                 B start vs A last-velocity extrapolation error < 1 m, heading diff not in (45,135) deg (>135: B rotated 180 to A's convention, flip180) -> B's boxes appended to A (A keeps id/colour/template),
                 gap frames interpolated, merged boxes take A's last size; flag cons_fix.merged_from.
  b  yaw       : per-frame speed (centre displacement over +-2 frames) < 2 m/s -> low-speed runs replaced by a 9-frame running median
                 of their own heading (no hard lock: locking to a fast heading made 45 deg ramps on gold 02ffe5e4); then median(5) + moving average(5) on unwrapped yaw.
                 Applied as a z-rotation on top of the original R (pitch/roll kept). flag cons_fix.yaw_smoothed.
                 Guard: track reverted to its original headings if the smoothed track has more >90 deg/s steps or any change > 30 deg.
  c  backfill  : (vehicles + pedestrians) popin tracks (first frame > 0 and visible like stats.py) extended backwards at initial velocity
                 (heading/size of the first box) up to 10 frames, stopping when out of view, occluded by a nearer vehicle
                 box, overlapping another vehicle, or at frame 0. flag cons_fix.backfill. Optional (--no-backfill).
  d  teleport  : (runs first) vehicle tracks with a centre step > 50 m/s: whole track dropped if it is garbage (median step > 8 m or
                 >30% steps > 20 m; flag teleport_dropped); otherwise boxes next to a bad step whose centre is off the neighbours' midpoint by
                 > max(1 m, 0.4 x median step) are re-interpolated in time from the nearest good boxes (track ends: box dropped);
                 flag teleport_fixed. Bad steps left after 5 passes -> fix_log mask (frame_start, frame_end).
writes OUT/<seg>/scene_v2f.json + fix_log_f.json.  usage: python consfix_final.py --scene S --seg K --out DIR [--no-backfill] [--fixes a,b,c]"""
import argparse, json, math, os, sys, copy
import numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/r_v37/add605_v41/export/dist_v43'))
import stats as ST

MERGE_GAP = 2; MERGE_DIST = 2.0; MERGE_SIZE = 0.20; MERGE_PRED = 1.0
YAW_V = 2.0; BACK_N = 10; YAW_MAXCHG = 30.0; HOLE_MAX = 20


def yaw_R(R):
    return math.atan2(R[1][0], R[0][0])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def set_yaw(R, new):
    d = new - yaw_R(R)
    return (Rz(d) @ np.asarray(R, float)).tolist()


def wrapr(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def vel_end(bx, t, k=3, first=False):
    """velocity (xy+z) from the last (or first) up-to-k consecutive boxes."""
    seq = bx[:k + 1] if first else bx[-(k + 1):]
    if len(seq) < 2:
        return np.zeros(3)
    c0, c1 = np.array(seq[0]["center"]), np.array(seq[-1]["center"])
    dt = t[seq[-1]["frame"]] - t[seq[0]["frame"]]
    return (c1 - c0) / dt if dt > 0 else np.zeros(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True); ap.add_argument("--seg", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fixes", default="d,a,e,b,c")
    a = ap.parse_args()
    fixes = set(a.fixes.split(","))
    d = json.load(open(a.scene))
    N = len(d["frames"]); t = np.array([f.get("t", i * 0.1) for i, f in enumerate(d["frames"])], float)
    C2W = np.array([f["c2w"] for f in d["frames"]], float); Ks = np.array([f["K"] for f in d["frames"]], float)
    pos = C2W[:, :3, 3]; Rw2c = np.transpose(C2W[:, :3, :3], (0, 2, 1)); W, H = d["width"], d["height"]
    log = {"seg": a.seg, "scene_in": (a.scene if os.environ.get("PV_PROVENANCE_HOST") == "1" else os.path.basename(a.scene)), "fixes": sorted(fixes), "merge": [], "yaw": [], "backfill": []}

    def proj(f, c):
        pc = Rw2c[f] @ (np.asarray(c, float) - pos[f]); z = pc[2]
        if z <= 0.1:
            return None
        K = Ks[f]; return (K[0, 0] * pc[0] / z + K[0, 2], K[1, 1] * pc[1] / z + K[1, 2], z)

    def visible(f, c):
        p = proj(f, c)
        if p is None:
            return False
        u, v, z = p
        return ST.VIS_ZMIN <= z <= ST.VIS_ZMAX and ST.VIS_MARGIN * W <= u <= (1 - ST.VIS_MARGIN) * W and ST.VIS_MARGIN * H <= v <= (1 - ST.VIS_MARGIN) * H

    objs = d["objects"]
    veh = []  # indices of vehicle tracks
    ped = []  # pedestrian tracks (backfill only)
    for i, o in enumerate(objs):
        if o.get("kind") == "stuff":
            continue
        bx = [b for b in o.get("boxes", []) if b.get("frame", -1) is not None and b.get("frame", -1) >= 0]
        if bx and ST.mapcat(o.get("category")) in ST.VEH and o.get("kind") != "human":
            o["boxes"] = sorted(o["boxes"], key=lambda b: b["frame"])
            veh.append(i)
        elif bx and ST.mapcat(o.get("category")) == "pedestrian":
            o["boxes"] = sorted(o["boxes"], key=lambda b: b["frame"])
            ped.append(i)

    def tb(i):
        return objs[i]["boxes"]

    removed = set()
    # ---------------- d: position teleports (vehicle centre jumps > stats.JUMP_V_VEH) ----------------
    log["teleport"] = []; log["mask"] = []
    if "d" in fixes:
        vth = ST.JUMP_V_VEH
        def bad_steps(bx):
            out = []
            for k in range(1, len(bx)):
                f0, f1 = bx[k - 1]["frame"], bx[k]["frame"]
                if f1 - f0 != 1: continue
                dt = t[f1] - t[f0]
                if dt > 0 and math.hypot(bx[k]["center"][0] - bx[k - 1]["center"][0], bx[k]["center"][1] - bx[k - 1]["center"][1]) / dt > vth:
                    out.append(k)
            return out
        for i in veh:
            bx = tb(i)
            bs = bad_steps(bx)
            if not bs: continue
            c = np.array([b["center"] for b in bx], float); st = np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1)
            med = float(np.median(st)) if len(st) else 0.0
            ent = {"id": objs[i].get("id"), "cat": objs[i].get("category"), "n": len(bx), "n_bad": len(bs), "med_step_m": round(med, 2)}
            if len(bx) >= 3 and (med > 8.0 or float(np.mean(st > 20.0)) > 0.3):
                removed.add(i); ent["action"] = "drop_track"; log["teleport"].append(ent)
                objs[i]["cons_fix"] = dict(objs[i].get("cons_fix", {}), teleport_dropped=True)
                continue
            fixed = 0
            for it in range(5):
                bs = bad_steps(bx)
                if not bs: break
                n = len(bx); c = np.array([b["center"] for b in bx], float)
                thr = max(1.0, 0.4 * med)
                mark = set()
                for k in bs:
                    for q in (k - 1, k):
                        if 0 < q < n - 1:
                            pred = 0.5 * (c[q - 1] + c[q + 1])
                            if np.linalg.norm((c[q] - pred)[:2]) > thr: mark.add(q)
                    if k == n - 1 and not mark & {k - 1, k}: mark.add(k)      # edge: last box is the outlier
                    if k == 1 and not mark & {0, 1}: mark.add(0)
                if not mark: break
                drop = [q for q in mark if q == 0 or q == n - 1]
                for q in sorted(mark):
                    if q in drop: continue
                    lo = q - 1
                    while lo in mark: lo -= 1
                    hi = q + 1
                    while hi in mark: hi += 1
                    if lo < 0 or hi >= n: drop.append(q); continue
                    w = (t[bx[q]["frame"]] - t[bx[lo]["frame"]]) / (t[bx[hi]["frame"]] - t[bx[lo]["frame"]])
                    bx[q]["center"] = (c[lo] * (1 - w) + c[hi] * w).tolist(); bx[q]["cons_fix"] = "teleport_interp"; fixed += 1
                if drop:
                    bx = [b for k2, b in enumerate(bx) if k2 not in drop]; fixed += len(drop)
            objs[i]["boxes"] = bx
            rest = bad_steps(bx)
            ent.update(action="interp", n_fixed_boxes=fixed, n_bad_after=len(rest))
            objs[i].setdefault("cons_fix", {})["teleport_fixed"] = fixed
            for k in rest:
                log["mask"].append({"frame_start": bx[k - 1]["frame"], "frame_end": bx[k]["frame"], "reason": f"teleport_unfixed {objs[i].get('id')}"})
            log["teleport"].append(ent)

    # ---------------- a: fragment merge ----------------
    if "a" in fixes:
        changed = True
        while changed:
            changed = False
            cands = []
            for ia in veh:
                if ia in removed:
                    continue
                A = tb(ia); fe = A[-1]["frame"]
                if fe >= N - 1:
                    continue
                vA = vel_end(A, t)
                sA = np.array(A[-1]["size"], float)
                for ib in veh:
                    if ib == ia or ib in removed:
                        continue
                    B = tb(ib); fs = B[0]["frame"]
                    if not (1 <= fs - fe <= MERGE_GAP):
                        continue
                    if ST.mapcat(objs[ia].get("category")) != ST.mapcat(objs[ib].get("category")):
                        continue
                    cA, cB = np.array(A[-1]["center"]), np.array(B[0]["center"])
                    dxy = float(np.linalg.norm((cB - cA)[:2]))
                    if dxy > MERGE_DIST:
                        continue
                    sB = np.array(B[0]["size"], float)
                    rel = np.abs(sB - sA) / np.maximum(sA, 1e-6)
                    if rel.max() > MERGE_SIZE:
                        continue
                    pred = cA + vA * (t[fs] - t[fe])
                    perr = float(np.linalg.norm((cB - pred)[:2]))
                    if perr >= MERGE_PRED:
                        continue
                    dyaw = abs(math.degrees(wrapr(yaw_R(B[0]["R"]) - yaw_R(A[-1]["R"]))))
                    if 45 < dyaw < 135:  # perpendicular heading: do not merge
                        continue
                    cands.append((perr, ia, ib, fe, fs, dxy, float(rel.max())))
            cands.sort()
            usedA, usedB = set(), set()
            for perr, ia, ib, fe, fs, dxy, rmax in cands:
                if ia in usedA or ib in usedB or ia in removed or ib in removed:
                    continue
                usedA.add(ia); usedB.add(ib)
                A = tb(ia); B = tb(ib); sA = list(A[-1]["size"])
                flip = abs(wrapr(yaw_R(B[0]["R"]) - yaw_R(A[-1]["R"]))) > math.pi / 2
                if flip:  # same box, heading labelled 180 deg apart -> align B to A's convention
                    B = [dict(b, R=(Rz(math.pi) @ np.asarray(b["R"], float)).tolist()) for b in B]
                gap = []
                for g in range(fe + 1, fs):
                    w = (t[g] - t[fe]) / (t[fs] - t[fe])
                    ya, yb = yaw_R(A[-1]["R"]), yaw_R(B[0]["R"])
                    gap.append({"frame": g, "center": (np.array(A[-1]["center"]) * (1 - w) + np.array(B[0]["center"]) * w).tolist(),
                                "size": sA, "R": set_yaw(A[-1]["R"], ya + wrapr(yb - ya) * w), "cons_fix": "merge_gap"})
                nb = [dict(b, size=sA) for b in B]
                objs[ia]["boxes"] = A + gap + nb
                cf = objs[ia].setdefault("cons_fix", {})
                cf.setdefault("merged_from", []).append({"id": objs[ib].get("id"), "fe": fe, "fs": fs})
                removed.add(ib)
                log["merge"].append({"A": objs[ia].get("id"), "B": objs[ib].get("id"), "cat": objs[ia].get("category"),
                                     "catB": objs[ib].get("category"), "fe": int(fe), "fs": int(fs), "dist_m": round(dxy, 3),
                                     "pred_err_m": round(perr, 3), "size_rel_max": round(rmax, 3), "flip180": bool(flip)})
                changed = True
    # ---------------- e: out-of-frame hole interpolation ----------------
    log["holefill"] = []
    if "e" in fixes:
        for i in veh + ped:
            if i in removed:
                continue
            bx = tb(i); out = []; nfill = 0; nskip_in = 0
            for k in range(len(bx)):
                out.append(bx[k])
                if k == len(bx) - 1:
                    break
                b0, b1 = bx[k], bx[k + 1]; f0, f1 = b0["frame"], b1["frame"]
                if f0 < 0 or f1 - f0 < 2:
                    continue
                if f1 - f0 - 1 > HOLE_MAX:
                    log["holefill"].append({"id": objs[i].get("id"), "f0": int(f0), "f1": int(f1), "skip": "too_long"}); continue
                gap = []; inf = False
                y0, y1 = yaw_R(b0["R"]), yaw_R(b1["R"])
                for g in range(f0 + 1, f1):
                    w = (t[g] - t[f0]) / (t[f1] - t[f0]) if t[f1] > t[f0] else (g - f0) / (f1 - f0)
                    c = np.array(b0["center"]) * (1 - w) + np.array(b1["center"]) * w
                    if visible(g, c):
                        inf = True; break
                    gap.append({"frame": g, "center": c.tolist(), "size": list(b0["size"]), "R": set_yaw(b0["R"], y0 + wrapr(y1 - y0) * w), "cons_fix": "hole_interp"})
                if inf:
                    nskip_in += f1 - f0 - 1
                    log["holefill"].append({"id": objs[i].get("id"), "f0": int(f0), "f1": int(f1), "skip": "in_frame"}); continue
                out.extend(gap); nfill += len(gap)
                log["holefill"].append({"id": objs[i].get("id"), "f0": int(f0), "f1": int(f1), "n": len(gap)})
            if nfill:
                objs[i]["boxes"] = out
                objs[i].setdefault("cons_fix", {})["hole_interp"] = nfill
    # ---------------- b: yaw stabilisation ----------------
    if "b" in fixes:
        for i in veh:
            if i in removed:
                continue
            bx = tb(i); n = len(bx)
            if n < 3:
                continue
            fr = np.array([b["frame"] for b in bx]); c = np.array([b["center"] for b in bx], float)
            yaw0 = np.unwrap(np.array([yaw_R(b["R"]) for b in bx]))
            sp = np.zeros(n)
            for k in range(n):
                lo, hi = max(0, k - 2), min(n - 1, k + 2)
                dt = t[fr[hi]] - t[fr[lo]]
                sp[k] = np.linalg.norm((c[hi] - c[lo])[:2]) / dt if dt > 0 else 0.0
            fast = sp >= YAW_V
            y = yaw0.copy()
            med = float(np.median(yaw0))
            fi = np.where(fast)[0]
            k = 0
            while k < n:  # each low-speed run
                if fast[k]:
                    k += 1; continue
                e = k
                while e < n and not fast[e]:
                    e += 1
                run = yaw0[k:e]
                # low-speed run: wide running median (9 frames, clipped to the run) instead of a hard lock -> removes
                # jitter spikes but still follows a slow genuine turn (hard lock to a fast heading caused 45 deg ramps)
                ref = np.array([np.median(run[max(0, q - 4):q + 5]) for q in range(e - k)])
                y[k:e] = ref
                k = e
            y = np.unwrap(y)
            # median 5 then moving average 5 (edge-padded); both non-overshooting
            pad = np.pad(y, 2, mode="edge")
            ym = np.array([np.median(pad[k:k + 5]) for k in range(n)])
            pad = np.pad(ym, 2, mode="edge")
            ys = np.array([pad[k:k + 5].mean() for k in range(n)])
            dlt = np.abs(np.array([wrapr(v) for v in ys - yaw0]))
            if dlt.max() < math.radians(0.5):
                continue
            def njump(yy):
                return sum(1 for q in range(1, n) if fr[q] - fr[q - 1] == 1 and t[fr[q]] > t[fr[q - 1]]
                           and abs(math.degrees(wrapr(yy[q] - yy[q - 1]))) / (t[fr[q]] - t[fr[q - 1]]) > ST.JUMP_YAW_VEH)
            if njump(ys) > njump(yaw0) or dlt.max() > math.radians(YAW_MAXCHG):   # no-regression guard per track
                log["yaw"].append({"id": objs[i].get("id"), "n": n, "reverted": True, "jumps_before": njump(yaw0), "jumps_after": njump(ys),
                                   "max_change_deg": round(math.degrees(dlt.max()), 1)})
                continue
            for k, b in enumerate(bx):
                b["R"] = set_yaw(b["R"], float(ys[k]))
            objs[i].setdefault("cons_fix", {})["yaw_smoothed"] = {"n_low_speed": int((~fast).sum()), "max_change_deg": round(math.degrees(dlt.max()), 1)}
            log["yaw"].append({"id": objs[i].get("id"), "n": n, "n_low_speed": int((~fast).sum()), "max_change_deg": round(math.degrees(dlt.max()), 1),
                               "mean_change_deg": round(math.degrees(dlt.mean()), 2)})
    # ---------------- c: late-start backfill ----------------
    if "c" in fixes:
        live = [i for i in veh + ped if i not in removed]
        bm = {i: {b["frame"]: b for b in tb(i)} for i in live}

        def blocked(f, i, c, sz):
            p = proj(f, c)
            if p is None:
                return "behind"
            u, v, z = p
            for j in live:
                if j == i or f not in bm[j]:
                    continue
                bj = bm[j][f]; cj = np.array(bj["center"]); sj = np.array(bj["size"], float)
                if np.linalg.norm((cj - c)[:2]) < 0.5 * (max(sj[:2]) + max(sz[:2])) * 0.8:
                    return "overlap"
                pj = proj(f, cj)
                if pj is None or pj[2] >= z:
                    continue
                r = 0.5 * max(sj) * Ks[f][0, 0] / pj[2]  # approx projected half extent (px)
                if abs(pj[0] - u) < r and abs(pj[1] - v) < r * 0.8:
                    return "occluded"
            return None

        for i in live:
            bx = tb(i); f0 = bx[0]["frame"]
            if f0 <= 0 or not visible(f0, bx[0]["center"]):
                continue
            v0 = vel_end(bx, t, k=4, first=True); b0 = bx[0]; c0 = np.array(b0["center"]); sz = np.array(b0["size"], float)
            new = []; why = "max_n"
            for k in range(1, BACK_N + 1):
                f = f0 - k
                if f < 0:
                    why = "frame0"; break
                c = c0 - v0 * (t[f0] - t[f])
                if not visible(f, c):
                    why = "left_view"; break
                bl = blocked(f, i, c, sz)
                if bl:
                    why = bl; break
                new.append({"frame": f, "center": c.tolist(), "size": list(b0["size"]), "R": b0["R"], "cons_fix": "backfill"})
            ent = {"id": objs[i].get("id"), "cat": objs[i].get("category"), "f0": int(f0), "n_added": len(new), "stop": why,
                   "speed_mps": round(float(np.linalg.norm(v0[:2])), 2), "depth_m": round(proj(f0, c0)[2], 1)}
            log["backfill"].append(ent)
            if new:
                objs[i]["boxes"] = new[::-1] + bx
                objs[i].setdefault("cons_fix", {})["backfill"] = {"n": len(new), "stop": why}
    if removed:
        d["objects"] = [o for k, o in enumerate(objs) if k not in removed]
    d.setdefault("cons_fix_1114", {"script": (os.path.abspath(__file__) if os.environ.get("PV_PROVENANCE_HOST") == "1" else os.path.basename(__file__)), "fixes": sorted(fixes), "scene_in": (a.scene if os.environ.get("PV_PROVENANCE_HOST") == "1" else os.path.basename(a.scene))})
    od = os.path.join(a.out, a.seg); os.makedirs(od, exist_ok=True)
    json.dump(d, open(od + "/scene_v2f.json.tmp", "w")); os.replace(od + "/scene_v2f.json.tmp", od + "/scene_v2f.json")
    log["n_merge"] = len(log["merge"]); log["n_yaw"] = sum(1 for e in log["yaw"] if not e.get("reverted")); log["n_yaw_reverted"] = sum(1 for e in log["yaw"] if e.get("reverted")); log["n_backfill"] = sum(1 for e in log["backfill"] if e["n_added"])
    log["n_holefill_frames"] = sum(e.get("n", 0) for e in log["holefill"]); log["n_holefill_tracks"] = len({e["id"] for e in log["holefill"] if e.get("n")})
    log["n_teleport_tracks"] = len(log["teleport"]); log["n_mask"] = len(log["mask"])
    json.dump(log, open(od + "/fix_log_f.json", "w"), indent=1)
    print(a.seg, "merge", log["n_merge"], "yaw", log["n_yaw"], "backfill", log["n_backfill"], flush=True)


if __name__ == "__main__":
    main()

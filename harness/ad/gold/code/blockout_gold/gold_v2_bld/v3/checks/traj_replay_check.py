#!/usr/bin/env python
"""traj_replay_check: model-free "trajectory replay" check of building candidates against dataset GT tracks.

For every scene and every building candidate version, replay the dataset's own annotated trajectories frame by frame:
  * ego vehicle: per-frame camera pose (cameras.json, dataset GT pose x calibration) -> vehicle-sized box (dataset-level rig constants)
  * every GT track of vehicles / pedestrians / cyclists (labels/<seq>/objects_gt.json, already parsed into the scene frame;
    scene frame == labels world frame, verified: camera c2w identical, scene vehicle boxes within cm of the GT tracks)
and compute, per frame, the intersection volume of each box with each building (category building / house, observed or inferred).
A violation = one (frame, track, building) with intersection > max(ABS_M3, REL * box volume)  (default 0.05 m3, 2 %).
The looser rule (> min(...)) is also counted ("loose") for reference.

Building solids follow merge_gold3.py exactly (parts box/cyl/ell/cone, or footprint prism poly+height>=1, or the single static box).
Per building we also tag its source by exact geometry match: G2 -> FP2r10 -> FP3 -> (else the version's own label).
No per-scene special cases.

  python traj_replay_check.py --out DIR [--procs N] [--keys a,b]
"""
import argparse, glob, hashlib, json, math, os, sys, time, traceback
from multiprocessing import Pool
import numpy as np

P = os.environ["V2B_PROJ"]
G = f"{P}/blockout/gold_seqrun_v20"
BLD = f"{G}/gold_v2_bld"
STG = f"{G}/v2far/_staging"
SNAP = f"{G}/gold_new/rounds/SNAP17"
G2J = f"{P}/blockout/lowcost_v21/ds_loop_v22/gold121_g2.json"
ABS_M3, REL = 0.05, 0.02
BLD_CATS = ("building", "house")

# ego rigs (dataset-level constants, vehicle frame x fwd y left z up, origin = rear-axle centre on the ground)
#   waymo: Jaguar I-Pace 4.68 x 1.89 x 1.56; camera->origin offset is measured per scene from frame 0
#          (the waymo scene frame origin IS the first-frame vehicle origin, translation only)
#   nuscenes: Renault Zoe 4.08 x 1.73 x 1.56; CAM_FRONT at (1.70, 0.02, 1.51) in the ego frame (nuScenes calibrated_sensor)
EGO = {"waymo": dict(size=(4.68, 1.89, 1.56), cx=1.50),
       "nuscenes": dict(size=(4.08, 1.73, 1.56), cx=1.38, cam=(1.70, 0.02, 1.51))}


def cat_of(cls):
    c = str(cls).lower()
    if c.startswith("human.pedestrian") or c == "pedestrian":
        return "pedestrian"
    if c in ("cyclist",) or c in ("vehicle.bicycle", "vehicle.motorcycle"):
        return "cyclist"
    if c.startswith("vehicle") or c == "vehicle":
        return "vehicle"
    return None


# ---------------- building solids (same semantics as object_tmpl/merge_gold3.py) ----------------
def is_bld(o):
    return str(o.get("category", "")).lower() in BLD_CATS


def solids(o):
    if "poly" in o:
        if float(o.get("height") or 0) < 1.0:
            return []
        V = np.asarray(o["poly"], float); z0 = float(V[:, 2].min()) if V.shape[1] > 2 else 0.0
        return [("prism", V[:, :2], z0, z0 + float(o["height"]))]
    out = []
    for p in (o.get("parts") or []):
        if p.get("shape", "box") in ("box", "cyl", "ell", "cone"):
            out.append((p.get("shape", "box"), np.asarray(p["center"], float), np.asarray(p["R"], float), np.asarray(p["size"], float), p.get("axis")))
    if not out and o.get("boxes"):
        b = o["boxes"][0]
        if b.get("frame", -1) == -1:
            out.append(("box", np.asarray(b["center"], float), np.asarray(b["R"], float), np.asarray(b["size"], float), None))
    return out


def _pip(V, X):
    x, y = X[:, 0:1], X[:, 1:2]; xi, yi = V[:, 0][None], V[:, 1][None]; xj, yj = np.roll(V[:, 0], 1)[None], np.roll(V[:, 1], 1)[None]
    c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / np.where(yj - yi == 0, 1e-12, yj - yi) + xi)
    return c.sum(1) % 2 == 1


def inside(s, X):
    if s[0] == "prism":
        return _pip(s[1], X) & (X[:, 2] >= s[2]) & (X[:, 2] <= s[3])
    sh, c, R, sz, ax = s; u = (X - c) @ R / np.maximum(sz, 1e-6)
    if sh == "box":
        return np.all(np.abs(u) <= 0.5, 1)
    if sh == "cyl":
        a = 2 if ax is None else int(ax); o = [i for i in range(3) if i != a]
        return (np.hypot(u[:, o[0]], u[:, o[1]]) <= 0.5) & (np.abs(u[:, a]) <= 0.5)
    if sh == "ell":
        return np.linalg.norm(u, axis=1) <= 0.5
    if sh == "cone":
        return (np.abs(u[:, 2]) <= 0.5) & (np.hypot(u[:, 0], u[:, 1]) <= 0.5 * (0.5 - u[:, 2]))
    return np.zeros(len(X), bool)


CORN = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])


def s_aabb(s):
    if s[0] == "prism":
        return np.r_[s[1].min(0), s[2]], np.r_[s[1].max(0), s[3]]
    C = s[1] + (CORN * s[3]) @ s[2].T
    return C.min(0), C.max(0)


def gsig(o):
    g = {k: o.get(k) for k in ("parts", "poly", "height", "boxes") if k in o}
    return hashlib.md5(json.dumps(g, sort_keys=True, default=float).encode()).hexdigest()[:16]


def load_blds(path):
    d = json.load(open(path)); out = []
    for o in d["objects"]:
        if not is_bld(o):
            continue
        S = solids(o)
        if not S:
            continue
        bbs = [s_aabb(s) for s in S]
        lo = np.min([b[0] for b in bbs], 0); hi = np.max([b[1] for b in bbs], 0)
        pv = json.dumps(o.get("provenance", "")) + json.dumps([p.get("provenance") for p in (o.get("parts") or [])])
        out.append(dict(id=o["id"], S=S, sbb=bbs, lo=lo, hi=hi, sig=gsig(o), inferred="inferred" in pv))
    return out


# ---------------- tracks ----------------
GRID = None


def grid():
    global GRID
    if GRID is None:
        n = (20, 10, 10)
        ax = [(np.arange(k) + 0.5) / k - 0.5 for k in n]
        GRID = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return GRID


def yaw_R(fwd):
    f = np.array([fwd[0], fwd[1], 0.0]); f /= max(np.linalg.norm(f), 1e-9)
    l = np.array([-f[1], f[0], 0.0])
    return np.c_[f, l, [0, 0, 1.0]]


def load_tracks(key):
    ds = key.split("_")[0]
    L = glob.glob(f"{STG}/{key}/materials/labels/*_seq")[0]
    gt = json.load(open((__import__("sys").path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/gm_360')) or __import__("mat360")).gt_path(key, f"{L}/objects_gt.json")))
    cams = json.load(open(f"{STG}/{key}/materials/cameras.json"))["frames"]
    nF = len(cams)
    boxes = []                                        # (frame, tid, cat, cls, moving, center, R, size)
    for o in gt:
        c = cat_of(o.get("cls"))
        if c is None:
            continue
        tid = str(o.get("src_id") or o["id"])
        for t in o.get("track") or []:
            f = int(t["f"])
            if 0 <= f < nF:
                boxes.append((f, tid, c, o.get("cls"), bool(o.get("moving")), np.asarray(t["center"], float), np.asarray(t["R"], float), np.abs(np.asarray(t["size"], float))))
    rig = EGO[ds]; sz = np.array(rig["size"])
    if ds == "waymo":
        c0 = np.asarray(cams[0]["c2w"], float); Ry0 = yaw_R(c0[:3, 2])
        off = Ry0.T @ (c0[:3, 3] - 0.0)              # camera position in the vehicle(yaw) frame of frame 0
    else:
        off = np.array(rig["cam"])
    for fr in cams:
        T = np.asarray(fr["c2w"], float); Ry = yaw_R(T[:3, 2])
        org = T[:3, 3] - Ry @ off
        ctr = org + Ry @ np.array([rig["cx"], 0.0, sz[2] / 2])
        boxes.append((int(fr["frame"]), "ego", "ego", "ego", True, ctr, Ry, sz))
    return boxes, nF, (off.tolist() if ds == "waymo" else None)


def check(boxes, blds):
    """-> list of events (frame, tid, cat, cls, moving, bld_id, ov_m3, box_vol)"""
    if not blds:
        return []
    LO = np.array([b["lo"] for b in blds]); HI = np.array([b["hi"] for b in blds])
    U = grid(); ev = []
    for (f, tid, cat, cls, mv, c, R, sz) in boxes:
        C = c + (CORN * sz) @ R.T; blo, bhi = C.min(0), C.max(0)
        cand = np.where(np.all(LO <= bhi, 1) & np.all(HI >= blo, 1))[0]
        if not len(cand):
            continue
        vol = float(np.prod(sz)); X = c + (U * sz) @ R.T
        for bi in cand:
            b = blds[bi]; m = np.zeros(len(X), bool)
            for s, (slo, shi) in zip(b["S"], b["sbb"]):
                if np.any(slo > bhi) or np.any(shi < blo):
                    continue
                m |= inside(s, X)
            if m.any():
                ov = vol * float(m.mean())
                if ov > min(ABS_M3, REL * vol):
                    ev.append((f, tid, cat, cls, mv, b["id"], round(ov, 4), round(vol, 3)))
    return ev


# ---------------- versions ----------------
def versions(key, snap_inp, g2map):
    V = {}
    if key in g2map and os.path.exists(g2map[key]):
        V["G2"] = dict(path=g2map[key], label="G2")
    p = f"{BLD}/v3_all121_fp2r10/{key}/final/scene.json"
    if os.path.exists(p):
        V["FP2r10"] = dict(path=p, label="FP2 r10")
    p = f"{BLD}/v3_all121_fp3/{key}/final/scene.json"
    if os.path.exists(p):
        V["FP3"] = dict(path=p, label="FP3")
    rj = f"{BLD}/v3/expert_b_fp2r10/{key}/result.json"
    if os.path.exists(rj):
        r = json.load(open(rj)); p = r.get("final") or f"{BLD}/v3/expert_b_fp2r10/{key}/final/scene.json"
        if p and os.path.exists(p):
            V["Expert"] = dict(path=p, label="Expert", verdict=r.get("verdict"), best_round=r.get("best_round"))
    if snap_inp and os.path.exists(snap_inp.get("new", "")):
        V["SNAP17"] = dict(path=snap_inp["new"], label=str(snap_inp.get("bld_ver")), bld=snap_inp.get("bld"))
    return V


SRC_LABEL = {"G2": "G2", "FP2r10": "FP2 r10", "FP3": "FP3", "Expert": "Expert"}


def snap_src_label(bld_ver):
    s = str(bld_ver)
    if s.startswith("expert"):
        return "Expert"
    if s.startswith("FP3"):
        return "FP3"
    if s.startswith("FP2r10") or s.startswith("FP2"):
        return "FP2 r10"
    return s.split(" ")[0]


def run_key(args):
    key, snap_inp, g2map, out = args
    t0 = time.time()
    try:
        boxes, nF, waymo_off = load_tracks(key)
        V = versions(key, snap_inp, g2map)
        B = {v: load_blds(V[v]["path"]) for v in V}
        sigs = {v: {b["sig"] for b in B[v]} for v in ("G2", "FP2r10", "FP3") if v in B}
        res = dict(key=key, n_frames=nF, n_boxes=len(boxes), n_tracks=len({b[1] for b in boxes}), waymo_cam_off=waymo_off, versions={})
        for v in V:
            own = snap_src_label(V[v]["label"]) if v == "SNAP17" else SRC_LABEL[v]
            src = {}
            # inherited buildings: identical geometry to G2 -> "G2"; to FP2r10 (for FP3 / teacher / snapshot) -> "FP2 r10"
            refs = [] if v == "G2" else (["G2"] if v == "FP2r10" else ["G2", "FP2r10"])
            for b in B[v]:
                s = own
                for ref in refs:
                    if ref in sigs and b["sig"] in sigs[ref]:
                        s = SRC_LABEL[ref]; break
                src[b["id"]] = s
            inf = {b["id"]: b["inferred"] for b in B[v]}
            ev = check(boxes, B[v])
            E = []
            for (f, tid, cat, cls, mv, bid, ov, vol) in ev:
                strict = ov > max(ABS_M3, REL * vol)
                E.append(dict(frame=f, track=tid, cat=cat, cls=cls, moving=mv, bld=bid, bld_src=src.get(bid), bld_inferred=inf.get(bid),
                              ov_m3=ov, box_m3=vol, share=round(ov / vol, 4), strict=strict))
            St = [e for e in E if e["strict"]]
            info = {k: V[v][k] for k in V[v] if k != "path"}
            res["versions"][v] = dict(path=V[v]["path"], **info, n_bld=len(B[v]),
                                      n_viol=len(St), viol_m3=round(sum(e["ov_m3"] for e in St), 3),
                                      n_pairs=len({(e["track"], e["bld"]) for e in St}),
                                      n_viol_loose=len(E), viol_m3_loose=round(sum(e["ov_m3"] for e in E), 3),
                                      by_cat={c: sum(1 for e in St if e["cat"] == c) for c in ("ego", "vehicle", "cyclist", "pedestrian")},
                                      events=E)
        res["sec"] = round(time.time() - t0, 1)
        json.dump(res, open(f"{out}/per_key/{key}.json", "w"))
        return key, None
    except Exception:
        return key, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--keys", default=""); ap.add_argument("--topn", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/per_key", exist_ok=True)
    pick = json.load(open(f"{SNAP}/PICK_snap.json"))
    keys = sorted(pick) if not a.keys else a.keys.split(",")
    g2 = json.load(open(G2J)); g2map = {k: v.get("gold") for k, v in g2.items()}
    jobs = []
    for k in keys:
        ip = f"{SNAP}/{k}/inputs.json"
        jobs.append((k, json.load(open(ip)) if os.path.exists(ip) else None, g2map, a.out))
    errs = {}
    with Pool(min(a.procs, len(jobs))) as pool:
        for k, e in pool.imap_unordered(run_key, jobs):
            if e:
                errs[k] = e; print("ERR", k, e.splitlines()[-1], flush=True)
            else:
                print("ok", k, flush=True)
    json.dump(errs, open(f"{a.out}/errors.json", "w"), indent=1)
    summarize(a.out, keys)
    if a.topn > 0:
        sketches(a.out, a.topn)


VORDER = ["SNAP17", "FP3", "FP2r10", "Expert", "G2"]
CANDS = ["FP3", "FP2r10", "Expert"]          # PICK_final121 candidates (G2 = old gold reference; SNAP17 = transitional pick)


def load_all(out, keys):
    R = {}
    for k in keys:
        f = f"{out}/per_key/{k}.json"
        if os.path.exists(f):
            R[k] = json.load(open(f))
    return R


def pairs_of(k, v, ver):
    """distinct (track, building) places of strict violations"""
    D = {}
    for e in ver["events"]:
        if not e["strict"]:
            continue
        p = D.setdefault((e["track"], e["bld"]), dict(key=k, version=v, track=e["track"], cat=e["cat"], cls=e["cls"], moving=e["moving"],
                                                       bld=e["bld"], bld_src=e["bld_src"], bld_inferred=e["bld_inferred"], frames=[],
                                                       max_m3=0.0, max_share=0.0, worst_frame=None, sum_m3=0.0, box_m3=e["box_m3"]))
        p["frames"].append(e["frame"]); p["sum_m3"] += e["ov_m3"]
        if e["ov_m3"] > p["max_m3"]:
            p["max_m3"], p["max_share"], p["worst_frame"] = e["ov_m3"], e["share"], e["frame"]
    out = []
    for p in D.values():
        fr = sorted(p["frames"]); p["n_frames"] = len(fr); p["frame_range"] = [fr[0], fr[-1]]; del p["frames"]
        p["sum_m3"] = round(p["sum_m3"], 3); out.append(p)
    return out


def summarize(out, keys):
    R = load_all(out, keys)
    S = dict(rule=f"violation = (frame, track, building) with box/building intersection > max({ABS_M3} m3, {REL:.0%} of box volume); "
                  f"loose = > min(...). tracks: ego (vehicle-size box from camera pose) + GT vehicles / pedestrians / cyclists (objects_gt.json). "
                  f"buildings: category {BLD_CATS} incl. inferred; solids as merge_gold3.py.",
             generated=(time.strftime("%m-%d %H:%M") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), versions={}, per_key={}, all_cands_violate=[], top_places=[])
    allp = []
    for k in sorted(R):
        r = R[k]; row = {}
        for v in VORDER:
            if v not in r["versions"]:
                row[v] = None; continue
            x = r["versions"][v]
            row[v] = dict(label=x["label"], n_viol=x["n_viol"], viol_m3=x["viol_m3"], n_places=x["n_pairs"], by_cat=x["by_cat"],
                          n_viol_nonped=x["n_viol"] - x["by_cat"].get("pedestrian", 0),
                          n_viol_loose=x["n_viol_loose"], verdict=x.get("verdict"), path=x["path"])
            allp += pairs_of(k, v, x)
        S["per_key"][k] = row
        have = [v for v in CANDS if row.get(v)]
        if have and all(row[v]["n_viol"] > 0 for v in have):
            S["all_cands_violate"].append(dict(key=k, cands={v: row[v]["n_viol"] for v in have},
                                               min_cand=min(have, key=lambda v: (row[v]["n_viol_nonped"], row[v]["viol_m3"])),
                                               nonped={v: row[v]["n_viol_nonped"] for v in have},
                                               G2=(row["G2"] or {}).get("n_viol")))
    for v in VORDER:
        rows = [S["per_key"][k][v] for k in S["per_key"] if S["per_key"][k].get(v)]
        bc = {}
        for x in rows:
            for c, n in x["by_cat"].items():
                bc[c] = bc.get(c, 0) + n
        srcs = {}
        for p in allp:
            if p["version"] == v:
                srcs[p["bld_src"]] = srcs.get(p["bld_src"], 0) + 1
        S["versions"][v] = dict(n_scenes=len(rows), scenes_with_viol=sum(x["n_viol"] > 0 for x in rows),
                                scenes_with_nonped_viol=sum(x["n_viol_nonped"] > 0 for x in rows),
                                n_viol=sum(x["n_viol"] for x in rows), viol_m3=round(sum(x["viol_m3"] for x in rows), 2),
                                n_places=sum(x["n_places"] for x in rows), by_cat=bc, places_by_bld_src=srcs)
    allp.sort(key=lambda p: -p["sum_m3"])
    S["top_places_all_versions"] = allp[:200]
    S["top_places"] = [p for p in allp if p["version"] == "SNAP17"][:10]
    json.dump(S, open(f"{out}/SUMMARY.json", "w"), indent=1)
    json.dump(allp, open(f"{out}/places_all.json", "w"))
    # markdown table
    L = ["# Trajectory replay building-crossing check" + (f" ({S['generated']})" if S['generated'] else ""), "", "Rule: " + S["rule"], "",
         "## Summary by version", "", "| version | scenes | scenes with violations | of which non-pedestrian violations | violation frames | violation volume m³ (per-frame accumulated) | violation places (trajectory x building) | ego/vehicle/cyclist/pedestrian frames | violation places by building source |",
         "|---|---|---|---|---|---|---|---|---|"]
    for v in VORDER:
        x = S["versions"][v]; bc = x["by_cat"]
        L.append(f"| {v} | {x['n_scenes']} | {x['scenes_with_viol']} | {x['scenes_with_nonped_viol']} | {x['n_viol']} | {x['viol_m3']} | {x['n_places']} | "
                 f"{bc.get('ego',0)}/{bc.get('vehicle',0)}/{bc.get('cyclist',0)}/{bc.get('pedestrian',0)} | "
                 + ", ".join(f"{s}:{n}" for s, n in sorted(x["places_by_bld_src"].items(), key=lambda t: -t[1])) + " |")
    L += ["", f"## Scenes where all three candidates (FP3 / FP2r10 / Expert) violate: {len(S['all_cands_violate'])} scenes", "",
          "| scene | FP3 | FP2r10 | Expert | non-pedestrian frame count per candidate | lightest | G2 |", "|---|---|---|---|---|---|---|"]
    for a_ in S["all_cands_violate"]:
        c = a_["cands"]
        L.append(f"| {a_['key']} | {c.get('FP3','-')} | {c.get('FP2r10','-')} | {c.get('Expert','-')} | "
                 + ", ".join(f"{v}:{n}" for v, n in a_["nonped"].items()) + f" | {a_['min_cand']} | {a_['G2']} |")
    L += ["", "## Violating frame count per scene (volume m³ in parentheses; - = candidate absent)", "", "| scene | " + " | ".join(VORDER) + " | building used by SNAP17 |", "|---|" + "---|" * (len(VORDER) + 1)]
    for k, row in S["per_key"].items():
        cells = []
        for v in VORDER:
            x = row.get(v)
            cells.append("-" if not x else (f"**{x['n_viol']}** ({x['viol_m3']})" if x["n_viol"] else "0"))
        L.append(f"| {k} | " + " | ".join(cells) + f" | {(row.get('SNAP17') or {}).get('label','-')} |")
    L += ["", "## SNAP17 top 10 violation places (by per-frame accumulated volume)", "", "| # | scene | trajectory | category | building | building source | inferred building | frame range | frames | max intersection m³ (of box %) | worst frame |", "|---|" + "---|" * 10]
    for i, p in enumerate(S["top_places"]):
        L.append(f"| {i+1} | {p['key']} | {p['track']} | {p['cat']} ({p['cls']}) | {p['bld']} | {p['bld_src']} | {p['bld_inferred']} | "
                 f"{p['frame_range'][0]}-{p['frame_range'][1]} | {p['n_frames']} | {p['max_m3']:.2f} ({p['max_share']:.0%}) | {p['worst_frame']} |")
    open(f"{out}/SUMMARY.md", "w").write("\n".join(L) + "\n")


def sketches(out, topn):
    import cv2
    S = json.load(open(f"{out}/SUMMARY.json")); os.makedirs(f"{out}/sketch", exist_ok=True)
    for i, p in enumerate(S["top_places"][:topn]):
        k = p["key"]; r = json.load(open(f"{out}/per_key/{k}.json")); path = r["versions"][p["version"]]["path"]
        blds = load_blds(path); boxes, nF, _ = load_tracks(k)
        tr = sorted([b for b in boxes if b[1] == p["track"]], key=lambda b: b[0]); ego = sorted([b for b in boxes if b[1] == "ego"], key=lambda b: b[0])
        wb = next(b for b in tr if b[0] == p["worst_frame"]); c0 = wb[5][:2]
        W, half = 900, 40.0; sc = W / (2 * half)
        def px(xy):
            q = (np.asarray(xy)[..., :2] - c0) * sc
            return np.stack([W / 2 + q[..., 0], W / 2 - q[..., 1]], -1).astype(np.int32)
        img = np.full((W, W, 3), 255, np.uint8)
        for b in blds:
            hit = b["id"] == p["bld"]; col = (40, 40, 220) if hit else (170, 170, 170)
            for s in b["S"]:
                if s[0] == "prism":
                    poly = px(s[1])
                else:
                    sh, c, R, sz, ax = s
                    if sh == "cyl" and (ax is None or int(ax) == 2):
                        cv2.circle(img, tuple(px(c[:2])), max(int(sz[0] / 2 * sc), 1), col, -1 if hit else 1); continue
                    C = c + (CORN[[0, 2, 6, 4]] * sz) @ R.T; poly = px(C)
                if hit:
                    ov = img.copy(); cv2.fillPoly(ov, [poly], (200, 200, 255)); img = cv2.addWeighted(ov, 0.6, img, 0.4, 0)
                cv2.polylines(img, [poly], True, col, 2 if hit else 1)
        cv2.polylines(img, [px(np.array([b[5] for b in ego]))], False, (150, 150, 0), 2)
        cv2.polylines(img, [px(np.array([b[5] for b in tr]))], False, (0, 140, 0), 2)
        for b in tr:
            if p["frame_range"][0] <= b[0] <= p["frame_range"][1] and b[0] % 5 == 0:
                C = b[5] + (CORN[[0, 2, 6, 4]] * b[7]) @ b[6].T; cv2.polylines(img, [px(C)], True, (0, 200, 255), 1)
        C = wb[5] + (CORN[[0, 2, 6, 4]] * wb[7]) @ wb[6].T; cv2.fillPoly(img, [px(C)], (0, 120, 255))
        cv2.line(img, (20, W - 20), (20 + int(10 * sc), W - 20), (0, 0, 0), 2); cv2.putText(img, "10 m", (20, W - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        txt = [f"#{i+1} {k} [{p['version']}]", f"track {p['track'][:16]} {p['cat']} frames {p['frame_range'][0]}-{p['frame_range'][1]} worst f{p['worst_frame']}",
               f"bld {p['bld'][:40]} src={p['bld_src']} inferred={p['bld_inferred']} max {p['max_m3']:.2f} m3 ({p['max_share']:.0%})",
               "red=hit building  green=track  orange=worst-frame box  olive=ego path"]
        for j, t in enumerate(txt):
            cv2.putText(img, t, (10, 22 + 20 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cv2.imwrite(f"{out}/sketch/top{i+1:02d}_{k}.png", img)


if __name__ == "__main__":
    main()

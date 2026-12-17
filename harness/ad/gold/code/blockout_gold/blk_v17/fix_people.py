

import argparse, copy, glob, hashlib, json, os, re, shutil
import numpy as np, cv2

P = (__import__('os').environ['V2B_PROJ'])
S1 = f"{P}/blockout/gold/blk_v17_strict1"
CHAIN_K = 1.202
FOOT_LIFT_M = 0.03
JN = ['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3',
      'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder', 'left_elbow',
      'right_elbow', 'left_wrist', 'right_wrist', 'left_hand', 'right_hand']
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]

def chain(J):
    n = lambda a, b: float(np.linalg.norm(J[a] - J[b]))
    return 0.5 * (n(1, 4) + n(4, 7) + n(2, 5) + n(5, 8)) + n(0, 3) + n(3, 6) + n(6, 9) + n(9, 12) + n(12, 15)

def is_person(o):
    c = str(o.get("category", "")).lower()
    return ("person" in c or "pedestrian" in c or o.get("kind") == "human") and not (len(o["boxes"]) == 1 and o["boxes"][0]["frame"] == -1)

def corners(b):
    s = np.array(b["size"], float) / 2; R = np.array(b["R"], float); c = np.array(b["center"], float)
    g = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s
    return g @ R.T + c

def project(X, fr):
    K = np.array(fr["K"], float); c2w = np.array(fr["c2w"], float); w2c = np.linalg.inv(c2w)
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    if (Xc[:, 2] <= 0.05).any():
        return None
    uv = Xc @ K.T; return uv[:, :2] / uv[:, 2:3]

def smooth_runs(fs, V, gap):

    out = V.copy(); runs = []; s = 0
    for i in range(1, len(fs) + 1):
        if i == len(fs) or fs[i] - fs[i - 1] > gap:
            runs.append((s, i)); s = i
    for a, b in runs:
        if b - a < 3:
            continue
        seg = V[a:b]; med = seg.copy()
        for i in range(1, b - a - 1):
            med[i] = np.median(seg[i - 1:i + 2], axis=0)
        mn = med.copy()
        for i in range(1, b - a - 1):
            mn[i] = med[i - 1:i + 2].mean(axis=0)
        out[a:b] = mn
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--height", default="box", choices=["box", "pose"])
    a = ap.parse_args()
    key = a.key; ds = key.split("_")[0]; D = f"{S1}/{ds}/scenes/{key}"; ST = f"{S1}/_staging/{key}"; M = f"{ST}/materials"
    init = json.load(open(f"{D}/init_scene.json")); deliv = json.load(open(f"{D}/scene.json"))
    cams = json.load(open(f"{M}/cameras.json")); cf = {int(fr["frame"]): fr for fr in cams["frames"]}; W, H = cams["width"], cams["height"]
    br = json.load(open(f"{ST}/bridge/LABELS_TO_SCENE.json")); Tm = np.array(br["T_pkg_to_scene"], float)
    raw = json.load(open(f"{ST}/bridge/FRAME_MAP.json")); raw = raw.get("map", raw)
    fmap = {int(k): int(v) for k, v in raw.items()}
    finv = {v: k for k, v in fmap.items()}
    sT = float(np.cbrt(abs(np.linalg.det(Tm[:3, :3]))))
    clips = sorted(d for d in os.listdir(f"{M}/labels") if os.path.isdir(f"{M}/labels/{d}") and os.path.exists(f"{M}/labels/{d}/meta.json"))
    off = {}; acc = 0
    for c in clips:
        off[c] = acc; acc += int(json.load(open(f"{M}/labels/{c}/meta.json"))["n_frames"])
    meta0 = json.load(open(f"{M}/labels/{clips[0]}/meta.json"))
    fps = float(meta0.get("fps") or 0) or 5.0
    gap = max(1, int(round(0.5 * fps)))
    rep = dict(key=key, fps=fps, gap_frames=gap, clips=off, chain_k=CHAIN_K, tracks={})
    persons = [o for o in init["objects"] if is_person(o)]
    dids = {str(o["id"]) for o in deliv["objects"] if is_person(o)}
    rep["person_ids_init"] = len(persons); rep["person_ids_delivered"] = len(dids)
    rep["delivered_people_equal_init"] = all(json.dumps(o, sort_keys=True) == json.dumps(next((d for d in deliv["objects"] if str(d["id"]) == str(o["id"])), None), sort_keys=True)
                                             for o in persons)
    new_objs = {}; poses_out = {}; inst_cache = {}

    def inst(g):
        if g not in inst_cache:
            p = f"{M}/labels/inst/{g:05d}.png"; inst_cache[g] = cv2.imread(p, -1) if os.path.exists(p) else None
        return inst_cache[g]

    for o in persons:
        oid = str(o["id"]); ent = str(o.get("v03_entity") or oid)
        pid = int(re.split(r"[_:]", oid)[-1])
        clip = next((c for c in clips if c in ent or c in oid or c.endswith(oid.split(":")[0])), clips[0] if len(clips) == 1 else None)
        hp = f"{M}/labels/{clip}/humans_pose_v2.json" if clip else None
        hv = json.load(open(hp)) if hp and os.path.exists(hp) else None
        u = 1.0 if (hv is None or hv.get("metric")) else float(hv.get("metric_scale_used") or 1.0)
        u_sc = u / sT
        bs = sorted(o["boxes"], key=lambda b: b["frame"]); fs = [b["frame"] for b in bs]
        h = np.array([b["size"][2] for b in bs], float)

        rel = []; why = {}
        for b in bs:
            f = b["frame"]; fr = cf.get(f); r = "ok"
            uv = project(corners(b), fr) if fr else None
            if uv is None:
                r = "behind_or_nocam"
            else:
                x0, y0 = uv.min(0); x1, y1 = uv.max(0)
                if x0 <= 2 or y0 <= 2 or x1 >= W - 3 or y1 >= H - 3:
                    r = "border"
                else:
                    g = finv.get(f, f); im = inst(g)
                    if im is not None:
                        sy = im.shape[0] / H; m = im == pid
                        if m.sum() < 4:
                            r = "no_mask"
                        else:
                            ys, xs = np.nonzero(m)
                            if ys.min() <= 0 or xs.min() <= 0 or ys.max() >= im.shape[0] - 1 or xs.max() >= im.shape[1] - 1:
                                r = "mask_border"
                            elif (ys.max() - ys.min() + 1) / sy < 0.7 * (y1 - y0):
                                r = "occluded"
            why[f] = r; rel.append(r == "ok")
        rel = np.array(rel)
        base = h[rel] if rel.sum() >= 1 else h
        med = float(np.median(base)); keep = np.abs(base - med) / med <= 0.25
        H_box = float(np.median(base[keep])) if keep.any() else med
        selL = [b for b, r in zip(bs, rel) if r] or bs
        L = float(np.median([b["size"][0] for b in selL])); Wd = float(np.median([b["size"][1] for b in selL]))

        pf = {}
        if hv is not None:
            pe = next((p for p in hv["persons"] if int(p["id"]) == pid), None)
            for fr_ in (pe["frames"] if pe else []):
                if fr_.get("tier") in ("A", "B") and fr_.get("chosen") and fr_["chosen"].get("kp3d_world"):
                    g = off[clip] + int(fr_["f"]); f = fmap.get(g)
                    if f is None:
                        continue
                    J = np.array(fr_["chosen"]["kp3d_world"], float)[:24]
                    J = J @ Tm[:3, :3].T + Tm[:3, 3]
                    pf[f] = J
        chains = [chain(J) for J in pf.values()]
        H_pose = float(np.median(chains) * CHAIN_K) if chains else None

        H_use, src = H_box, "box_median"
        if H_pose is not None and a.height == "pose" and 1.0 <= H_pose * u_sc <= 2.2:
            H_use, src = H_pose, "pose_v2_AB"

        V = np.array([[b["center"][0], b["center"][1], b["center"][2] - b["size"][2] / 2] for b in bs], float)
        Vs = smooth_runs(np.array(fs), V, gap)
        nb = []
        for b, v in zip(bs, Vs):
            nb.append(dict(b, center=[float(v[0]), float(v[1]), float(v[2] + H_use / 2)], size=[L, Wd, H_use]))
        no = copy.deepcopy(o); no["boxes"] = nb
        no["people_fix"] = f"v17 fix_people.py: constant size ({src}), feet kept + 3-median/3-mean smoothing"

        att = {}
        for f, J in pf.items():
            cand = [ff for ff in fs if abs(ff - f) <= gap]
            if not cand:
                continue
            ff = min(cand, key=lambda q: (abs(q - f), q))
            if ff in att and abs(att[ff][0] - ff) <= abs(f - ff):
                continue
            att[ff] = (f, J)
        if att and H_pose:
            s = H_use / (np.median(chains) * CHAIN_K)
            bmap = {b["frame"]: b for b in nb}; jo = {}
            for ff, (f, J) in sorted(att.items()):
                b = bmap[ff]; feet = b["center"][2] - H_use / 2
                Jl = J.copy(); fz = Jl[[7, 8, 10, 11], 2].min()
                Jl = (Jl - np.array([Jl[0, 0], Jl[0, 1], fz])) * s
                Jl += np.array([b["center"][0], b["center"][1], feet + FOOT_LIFT_M / u_sc])
                jo[str(ff)] = np.round(Jl, 5).tolist()
            poses_out[oid] = jo
            no.pop("lparts", None); no.pop("lparts_size", None)
            if abs(u_sc - 1) > 1e-6:
                no["pose_units_to_m"] = u_sc
            no["people_fix"] += f"; poses.json A/B ({len(jo)} frames)"
        new_objs[oid] = no
        hb = h; hn = np.array([b["size"][2] for b in nb])
        rep["tracks"][oid] = dict(pid=pid, clip=clip, n_frames=len(bs), frames=[fs[0], fs[-1]], reliable=int(rel.sum()),
                                  rejected={k: sum(1 for v in why.values() if v == k) for k in set(why.values()) if k != "ok"},
                                  h_before=dict(min=float(hb.min()), median=float(np.median(hb)), max=float(hb.max()),
                                                spread_rel=float((hb.max() - hb.min()) / np.median(hb))),
                                  h_after=float(hn[0]), h_after_m=float(hn[0] * u_sc), height_src=src, H_box=H_box,
                                  H_pose=H_pose, units_to_m=u_sc, pose_AB_frames=len(pf), poses_attached=len(poses_out.get(oid, {})))

    rep["tracks_with_poses"] = sum(1 for t in rep["tracks"].values() if t["poses_attached"])
    rep["tracks_total"] = len(rep["tracks"])

    def apply(sc):
        s2 = copy.deepcopy(sc); n = 0
        for i, o in enumerate(s2["objects"]):
            if str(o["id"]) in new_objs and is_person(o):
                s2["objects"][i] = copy.deepcopy(new_objs[str(o["id"])]); n += 1
        s2["people_fix"] = "v17 fix_people.py (people only; static objects untouched); poses in poses.json next to this file"
        return s2, n

    for src_, dst in (("init_scene.json", "init_scene_people_v2.json"), ("scene.json", "scene_people_v2.json")):
        bak = f"{D}/{src_[:-5]}.people_v1.json"
        if not os.path.exists(bak):
            shutil.copy2(f"{D}/{src_}", bak)
        s2, n = apply(json.load(open(f"{D}/{src_}")))

        s0 = json.load(open(f"{D}/{src_}"))
        st0 = [json.dumps(o, sort_keys=True) for o in s0["objects"] if str(o["id"]) not in new_objs]
        st1 = [json.dumps(o, sort_keys=True) for o in s2["objects"] if str(o["id"]) not in new_objs]
        assert st0 == st1, "static objects changed"
        json.dump(s2, open(f"{D}/{dst}", "w")); rep[f"replaced_in_{dst}"] = n
    pj = dict(pose_source="humans_pose_v2 (labelpack) tiers A/B only, chosen (fused Multi-HMR + Human3R) skeleton; re-anchored by fix_people.py "
                          "v17: per-track uniform scale to the track height, pelvis xy -> box centre, lowest foot joint -> box bottom + 3 cm",
              joint_names=JN, parents=PAR, coords="world (scene.json frame, z-up, scene units; metres = units x object pose_units_to_m)",
              stats=dict(persons_total=rep["tracks_total"], persons_with_pose=rep["tracks_with_poses"],
                         pose_frames=sum(len(v) for v in poses_out.values())), objects=poses_out)
    json.dump(pj, open(f"{D}/poses.json", "w"))
    json.dump(rep, open(f"{D}/people_v2_report.json", "w"), indent=1)
    for t, v in rep["tracks"].items():
        print(f"{t:40s} n={v['n_frames']:3d} rel={v['reliable']:3d} h {v['h_before']['min']:.3f}/{v['h_before']['median']:.3f}/{v['h_before']['max']:.3f} "
              f"spread {v['h_before']['spread_rel']:.2f} -> {v['h_after']:.3f} ({v['h_after_m']:.2f} m, {v['height_src'][:16]}; pose {(v['H_pose'] or 0) * v['units_to_m']:.2f} m) poses {v['poses_attached']}/{v['pose_AB_frames']} rej {v['rejected']}")
    print("tracks with poses", rep["tracks_with_poses"], "/", rep["tracks_total"], "delivered==init people:", rep["delivered_people_equal_init"])

if __name__ == "__main__":
    main()

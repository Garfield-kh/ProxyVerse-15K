#!/usr/bin/env python3
"""Temporal-consistency audit of v2b label packs.  CPU only, deterministic, read-only on labels.

  run  : python audit_temporal.py run  [--mode picks|sample|both] [--n_sample 30] [--workers 64]
         -> $P/labels/_audit_temporal_v17/{audit_picks.json, audit_sample.json, worst.json, REPORT.md}
  page : python audit_temporal.py page --json_dir <dir> --out <index.html>   (local; builds the dashboard page)

Metrics (per dataset x source[gt/fit] x group[person/vehicle/other_dyn/static_obj]):
  1 box tracks   : length, observed frac, gaps, size CV / max-med ratio (h,l,w), jitter vs 5-frame median path,
                   accel > limit, teleports, heading flips >90 deg (GT) / axis jumps >45 deg (fitted, axis mod 180)
  2 mask tracks  : from inst/*.png; 3D centre = median world point of mask pixels (depth conf>=2); fragmentation
                   (track B born <=G frames after track A died, same class family, warped-mask agreement >=0.5 or
                   3D centre close), merge/swap suspects (centre jump AND area ratio >2), area volatility,
                   warp agreement of consecutive frames, births / deaths
  3 class        : multi-family votes, per-frame seg-majority flips inside a mask track, fragments with other class
  4 pose v2      : A/B coverage over all person-frames, body-height CV of chosen poses, pelvis jumps
  5 depth conf   : conf histogram on person / vehicle / other dyn / static-object / background pixels
"""
import os, sys, json, glob, math, random, argparse, time, io, base64
from collections import Counter, defaultdict

P = (__import__("os").environ['V2B_PROJ'])
LB = f"{P}/labels"
OUTD = f"{LB}/_audit_temporal_v17"
DATASETS = ["waymo", "nuscenes", "ca1m", "scannetpp", "dronescapes", "dl3dv", "spatialvid", "oxspires"]
PICKS = {
    "waymo": ["3577352947946244999_3980_000_4000_000", "30779396576054160_1880_000_1900_000", "12866817684252793621_480_000_500_000"],
    "nuscenes": ["scene-0916", "scene-0221", "scene-0103"],
    "ca1m": ["45261179", "45662921", "42897501"],
    "scannetpp": ["7bc286c1b6", "09c1414f1b", "4e0b8cbd33"],
    "oxspires": ["2024-03-13-observatory-quarter-02_c013", "2024-03-14-blenheim-palace-01_c010", "2024-05-20-bodleian-library-02_c004"],
    "dl3dv": ["8K_0341e71a8f_s000", "2K_48f9a4e18c_s000", "11K_f33bfc22a1_s096"],
    "spatialvid": ["e107736a-ab0b", "00de627f-18b3", "c3a49a4b-a7f6"],
    "dronescapes": ["barsana_2580_121", "herculane_8880_121", "gradistei_8880_121"],
}
GT_BOX = {"gt", "gt_anno_obb", "gt_mesh_fit"}
GROUPS = ["person", "vehicle", "other_dyn", "static_obj"]
# per-frame physical limits
ACC_LIM = {"person": 5.0, "vehicle": 10.0}
TELE = {"person": 1.0, "vehicle": 3.0, "other_dyn": 1.0}     # m per frame (spec) ...
VMAX = {"person": 5.0, "vehicle": 30.0, "other_dyn": 5.0}    # ... raised to VMAX*dt at low fps
PROC_W = 512                                                  # processing width for mask/depth work
LAYER = ""         # "" = original layers; "tc_v17" = objects_tc_v17.json / inst per tc_v17_meta.inst_layer / humans_pose_v2_tc_v17.json
MIN_AREA = 150     # px at PROC_W: smaller masks get no 3D centre (Waymo GT check: mask-depth centre of tiny masks is off by >10 m at p90)


# ---------------------------------------------------------------- clip lists
def pick_clips(ds):
    out = []
    for r in PICKS[ds]:
        D = f"{LB}/{ds}"
        if ds == "oxspires":
            seq, c = r.rsplit("_c", 1); n = int(c)
            for k in (n - 1, n, n + 1):
                d = f"{D}/{seq}_c{k:03d}"
                if os.path.exists(f"{d}/cameras.json"): out.append((r, d))
        elif os.path.isdir(f"{D}/{r}"):
            out.append((r, f"{D}/{r}"))
        else:
            cs = sorted(c for c in glob.glob(f"{D}/{r}_c*") if os.path.exists(f"{c}/cameras.json"))
            if not cs and ds == "ca1m":
                cs = sorted(glob.glob(f"{D}/_gold/{r}_c*"))
            out += [(r, c) for c in cs]
    return out


def full_clips(ds):
    '''every clip of the dataset that has objects / cameras / inst (Oxford full before/after table).'''
    D = f"{LB}/{ds}"
    cs = sorted(c for c in glob.glob(f"{D}/*") if not os.path.basename(c).startswith("_")
                and os.path.exists(f"{c}/objects.json") and os.path.exists(f"{c}/cameras.json") and os.path.isdir(f"{c}/inst"))
    return [(os.path.basename(c), c) for c in cs]


def sample_clips(ds, n, seed=1019):
    D = f"{LB}/{ds}"
    picked = {c for _, c in pick_clips(ds)}
    cs = sorted(c for c in glob.glob(f"{D}/*") if not os.path.basename(c).startswith("_") and c not in picked
                and os.path.exists(f"{c}/objects.json") and os.path.exists(f"{c}/cameras.json") and os.path.isdir(f"{c}/inst"))
    random.Random(seed + DATASETS.index(ds)).shuffle(cs)
    return [(os.path.basename(c), c) for c in cs[:n]]


# ---------------------------------------------------------------- helpers
PERSON_W = {"pedestrian", "person", "people", "human", "cyclist", "bicyclist", "motorcyclist", "rider", "child", "adult"}
VEHICLE_W = {"vehicle", "car", "truck", "bus", "motorcycle", "motorbike", "bicycle", "bike", "van", "trailer", "train", "boat", "scooter"}


def group_of(o):
    import re
    c = str(o.get("cls") or "").lower()
    toks = set(re.split(r"[^a-z]+", c))
    if not (c.startswith("static_object") or c.startswith("movable_object")):
        if toks & PERSON_W: return "person"
        if toks & VEHICLE_W: return "vehicle"
    dyn = (o.get("static") is False) or o.get("kind") in ("dyn", "dynamic", "human")
    return "other_dyn" if dyn else "static_obj"


def family(o):
    g = group_of(o)
    return g if g in ("person", "vehicle") else str(o.get("seg_family") or o.get("cls"))


def src_of(o, ds):
    b = o.get("box_src")
    if b in GT_BOX: return "gt"
    if ds in ("scannetpp", "ca1m"): return "gt"          # ScanNet++ inst is GT; CA-1M objects carry GT boxes (no box_src key)
    if b in (None, "none"): return "mask_only"
    return "fit"


def stats(x):
    import numpy as np
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not x: return None
    a = np.asarray(x, float)
    return dict(n=len(a), mean=float(a.mean()), p10=float(np.percentile(a, 10)), p50=float(np.median(a)),
                p90=float(np.percentile(a, 90)), max=float(a.max()))


def medfilt(a, k=5):
    import numpy as np
    n = len(a); h = k // 2; out = np.empty_like(a)
    for i in range(n):
        out[i] = np.median(a[max(0, i - h):i + h + 1], axis=0)
    return out


def box_dims(size, R):
    import numpy as np
    R = np.asarray(R, float); s = np.asarray(size, float)
    hk = int(np.argmax(np.abs(R[2])))
    hor = [k for k in range(3) if k != hk]
    l, w = (s[hor[0]], s[hor[1]]) if s[hor[0]] >= s[hor[1]] else (s[hor[1]], s[hor[0]])
    a0 = hor[0]                                  # heading axis = first horizontal axis (GT convention: x = length)
    yaw = math.atan2(R[1][a0], R[0][a0])
    kl = hor[0] if s[hor[0]] >= s[hor[1]] else hor[1]
    ax = math.atan2(R[1][kl], R[0][kl])          # long-axis direction (mod 180)
    return float(s[hk]), float(l), float(w), yaw, ax


def wrap(d, period):
    return (d + period / 2) % period - period / 2


# ---------------------------------------------------------------- per clip
def layer_files(d):
    """(objects file, inst dir, pose file) for the selected layer; falls back to the original file when the new layer is absent."""
    if LAYER != "tc_v17":
        return "objects.json", "inst", "humans_pose_v2.json"
    ob = "objects_tc_v17.json" if os.path.exists(f"{d}/objects_tc_v17.json") else "objects.json"
    inst = "inst"
    if os.path.exists(f"{d}/tc_v17_meta.json"):
        inst = json.load(open(f"{d}/tc_v17_meta.json")).get("inst_layer") or "inst"
    if not os.path.isdir(f"{d}/{inst}"): inst = "inst"
    pp = "humans_pose_v2_tc_v17.json" if os.path.exists(f"{d}/humans_pose_v2_tc_v17.json") else "humans_pose_v2.json"
    return ob, inst, pp


def audit_clip(job):
    import numpy as np
    from PIL import Image
    ds, scene, d, want_thumbs = job
    t0 = time.time()
    meta = json.load(open(f"{d}/meta.json"))
    cams = json.load(open(f"{d}/cameras.json"))
    F_OBJ, F_INST, F_POSE = layer_files(d)
    objs = json.load(open(f"{d}/{F_OBJ}"))
    if isinstance(objs, dict): objs = objs.get("objects", [])
    nF = len(cams)
    W0 = meta.get("W"); H0 = meta.get("H")
    fps = meta.get("fps")
    unit = 1.0; approx = False
    if meta.get("metric") is False:
        unit = float(meta.get("scale_to_metric_est") or 1.0); approx = True
    dscale = meta.get("depth_scale") or 0.001
    O = {o["id"]: o for o in objs}
    res = dict(ds=ds, scene=scene, clip=os.path.basename(d), n_frames=nF, fps=fps, unit_to_m=unit, approx_metric=approx)

    # ---------------- 1. box tracks
    btr = []
    for o in objs:
        tr = [t for t in (o.get("track") or []) if t.get("f", -1) >= 0]
        if len(tr) < 2: continue
        tr = sorted(tr, key=lambda t: t["f"])
        g = group_of(o); src = src_of(o, ds)
        f = np.array([t["f"] for t in tr]); C = np.array([t["center"] for t in tr], float) * unit
        dims = np.array([box_dims(t["size"], t["R"]) for t in tr], float)
        h, l, w, yaw, ax = (dims[:, i] for i in range(5)); h, l, w = h * unit, l * unit, w * unit
        rec = dict(id=o["id"], cls=o.get("cls"), group=g, src=src, box_src=o.get("box_src"), n=len(f),
                   obs_frac=len(f) / nF, span=int(f[-1] - f[0] + 1))
        df = np.diff(f); gaps = df[df > 1] - 1
        rec["n_gaps"] = int(len(gaps)); rec["max_gap"] = int(gaps.max()) if len(gaps) else 0
        for nm, a in (("h", h), ("l", l), ("w", w)):
            med = float(np.median(a))
            rec[f"{nm}_med"] = med
            rec[f"{nm}_cv"] = float(a.std() / max(a.mean(), 1e-6)) if len(a) >= 3 else None
            rec[f"{nm}_maxmed"] = float(a.max() / max(med, 1e-6)) if len(a) >= 3 else None
            rec[f"{nm}_minmed"] = float(a.min() / max(med, 1e-6)) if len(a) >= 3 else None
        # jitter vs median path
        if len(f) >= 5:
            r = np.linalg.norm(C - medfilt(C, 5), axis=1)
            rec["jit_med"] = float(np.median(r)); rec["jit_p90"] = float(np.percentile(r, 90)); rec["jit_max"] = float(r.max())
        consec = df == 1
        steps = np.linalg.norm(np.diff(C, axis=0), axis=1)
        dt = 1.0 / fps if fps else None
        thr = TELE.get(g, 1.0)
        if dt: thr = max(thr, VMAX.get(g, 5.0) * dt)
        rec["tele_thr"] = thr
        rec["n_steps"] = int(consec.sum())
        rec["n_tele"] = int(((steps > thr) & consec).sum()) if g != "static_obj" else int(((steps > 1.0) & consec).sum())
        rec["max_step"] = float(steps[consec].max()) if consec.any() else None
        # accel on runs of 3 consecutive frames
        if dt and g in ACC_LIM and len(f) >= 3:
            ok = (f[2:] - f[:-2]) == 2
            acc = np.linalg.norm(C[2:] - 2 * C[1:-1] + C[:-2], axis=1) / dt ** 2
            rec["n_acc_steps"] = int(ok.sum()); rec["n_acc_bad"] = int(((acc > ACC_LIM[g]) & ok).sum())
            rec["acc_p90"] = float(np.percentile(acc[ok], 90)) if ok.any() else None
            # same test on a ~0.3 s baseline (separates real manoeuvres from per-frame box noise / keyframe kinks)
            k = max(1, int(round(0.3 * fps)))
            fi = {int(x): j for j, x in enumerate(f)}
            trip = [(fi[x - k], fi[x], fi[x + k]) for x in f if (x - k) in fi and (x + k) in fi]
            if trip:
                a3 = np.array([np.linalg.norm(C[c] - 2 * C[b] + C[a]) for a, b, c in trip]) / (k * dt) ** 2
                rec["n_acc_steps_s"] = len(trip); rec["n_acc_bad_s"] = int((a3 > ACC_LIM[g]).sum())
        dy = np.abs(np.degrees(wrap(np.diff(yaw), 2 * math.pi)))
        da = np.abs(np.degrees(wrap(np.diff(ax), math.pi)))
        rec["n_yaw90"] = int(((dy > 90) & consec).sum()); rec["n_axis45"] = int(((da > 45) & consec).sum())
        rec["series"] = dict(f=f.tolist(), h=[round(float(v), 3) for v in h], cx=[round(float(v), 3) for v in C[:, 0]],
                             cy=[round(float(v), 3) for v in C[:, 1]], cz=[round(float(v), 3) for v in C[:, 2]])
        btr.append(rec)
    res["box_tracks"] = btr

    # ---------------- load inst / depth / conf at processing res
    fr = sorted(os.listdir(f"{d}/{F_INST}"))
    nI = min(len(fr), nF)
    ia = np.array(Image.open(f"{d}/{F_INST}/{fr[0]}"))
    dfiles = sorted(os.listdir(f"{d}/depth")) if os.path.isdir(f"{d}/depth") else []
    da0 = np.array(Image.open(f"{d}/depth/{dfiles[0]}")) if dfiles else ia
    Hd, Wd = da0.shape[:2]
    s = min(1.0, PROC_W / Wd); Hp, Wp = int(round(Hd * s)), int(round(Wd * s))
    def rs_idx(H, W):
        return (np.minimum((np.arange(Hp) + 0.5) * H / Hp, H - 1).astype(int)[:, None],
                np.minimum((np.arange(Wp) + 0.5) * W / Wp, W - 1).astype(int)[None, :])
    ri = rs_idx(*ia.shape[:2]); rd = rs_idx(Hd, Wd)
    INST = np.zeros((nI, Hp, Wp), np.uint16); DEP = np.zeros((nI, Hp, Wp), np.float32); CONF = np.zeros((nI, Hp, Wp), np.uint8)
    SEG = None
    seg_files = sorted(os.listdir(f"{d}/seg")) if os.path.isdir(f"{d}/seg") else []
    if len(seg_files) >= nI:
        SEG = np.zeros((nI, Hp, Wp), np.uint8)
        sa0 = np.array(Image.open(f"{d}/seg/{seg_files[0]}")); rsg = rs_idx(*sa0.shape[:2])
    for i in range(nI):
        INST[i] = np.array(Image.open(f"{d}/{F_INST}/{fr[i]}"))[ri]
        if dfiles:
            DEP[i] = np.array(Image.open(f"{d}/depth/{dfiles[i]}"))[rd].astype(np.float32) * dscale
            CONF[i] = np.array(Image.open(f"{d}/depth_conf/{dfiles[i]}"))[rd]
        if SEG is not None:
            a = np.array(Image.open(f"{d}/seg/{seg_files[i]}"))
            SEG[i] = (a if a.ndim == 2 else a[..., 0])[rsg]
    sx = Wp / W0; sy = Hp / H0
    Ks = []; c2w = []; w2c = []
    for c in cams[:nI]:
        K = np.array(c["K"], float).copy(); K[0] *= sx; K[1] *= sy; Ks.append(K)
        T = np.array(c["c2w"], float); c2w.append(T); w2c.append(np.linalg.inv(T))
    uu, vv = np.meshgrid(np.arange(Wp) + 0.5, np.arange(Hp) + 0.5)

    def world_pts(i):
        K = Ks[i]; z = DEP[i]
        x = (uu - K[0, 2]) / K[0, 0] * z; y = (vv - K[1, 2]) / K[1, 1] * z
        P = np.stack([x, y, z, np.ones_like(z)], -1) @ c2w[i].T
        return P[..., :3]

    WP = [world_pts(i) for i in range(nI)]
    gmap = {oid: group_of(o) for oid, o in O.items()}

    # ---------------- 5. depth conf by group
    dc = {g: np.zeros(5, np.int64) for g in GROUPS + ["background", "unmatched"]}
    # ---------------- 2. mask tracks
    per = defaultdict(dict)    # id -> f -> (area, c3d or None, depth_med, segmode)
    for i in range(nI):
        ins = INST[i].ravel(); cf = CONF[i].ravel(); P3 = WP[i].reshape(-1, 3); dz = DEP[i].ravel()
        sg = SEG[i].ravel() if SEG is not None else None
        order = np.argsort(ins, kind="stable"); si = ins[order]
        u, st, cnt = np.unique(si, return_index=True, return_counts=True)
        for oid, a0, n in zip(u, st, cnt):
            idx = order[a0:a0 + n]; oid = int(oid)
            g = gmap.get(oid, "background" if oid == 0 else "unmatched")
            if oid == 0 or g in ("unmatched",):
                dc["background" if oid == 0 else "unmatched"] += np.bincount(np.minimum(cf[idx], 4), minlength=5)
                if oid == 0: continue
                continue
            o = O[oid]
            if o.get("kind") in ("stuff", "region") or o.get("region"):
                dc["background"] += np.bincount(np.minimum(cf[idx], 4), minlength=5); continue
            dc[g] += np.bincount(np.minimum(cf[idx], 4), minlength=5)
            good = idx[cf[idx] >= 2]
            if len(good) < 10: good = idx[(cf[idx] >= 1) & (dz[idx] > 0)]
            c3 = dmed = None
            if len(good) >= 10 and n >= MIN_AREA:      # same depth gate as the box fitter: within +-25% of the mask median depth
                m0 = np.median(dz[good]); good = good[np.abs(dz[good] - m0) <= 0.25 * m0]
                if len(good) >= 10:
                    c3 = (np.median(P3[good], axis=0) * unit).tolist(); dmed = float(np.median(dz[good]) * unit)
            sm = int(np.bincount(sg[idx]).argmax()) if sg is not None else None
            rows = idx // Wp
            per[oid][i] = (int(n), c3, dmed, sm, float((rows.max() - rows.min() + 1) / sy))

    res["depth_conf_hist"] = {g: v.tolist() for g, v in dc.items()}

    def warp_prec(a, b, oid_a, oid_b):
        """fraction of id_a pixels at frame a (valid depth) that land on id_b at frame b (visible, depth within 15%)."""
        m = (INST[a] == oid_a) & (DEP[a] > 0)
        if m.sum() < 10: return None
        X = WP[a][m]; Xc = X @ w2c[b][:3, :3].T + w2c[b][:3, 3]
        z = Xc[:, 2]; ok = z > 0.05
        if ok.sum() < 10: return None
        K = Ks[b]; u = (K[0, 0] * Xc[ok, 0] / z[ok] + K[0, 2]).astype(int); v = (K[1, 1] * Xc[ok, 1] / z[ok] + K[1, 2]).astype(int)
        inb = (u >= 0) & (u < Wp) & (v >= 0) & (v < Hp)
        if inb.sum() < 10: return None
        u, v, zz = u[inb], v[inb], z[ok][inb]
        dd = DEP[b][v, u]; vis = (dd > 0) & (np.abs(dd - zz) < 0.15 * zz)
        if vis.sum() < 10: return None
        return float((INST[b][v[vis], u[vis]] == oid_b).mean())

    mtr = []
    for oid, fm in per.items():
        o = O[oid]; g = gmap[oid]; fs = sorted(fm)
        areas = np.array([fm[f][0] for f in fs], float)
        rec = dict(id=oid, cls=o.get("cls"), group=g, src=src_of(o, ds), n=len(fs), first=fs[0], last=fs[-1],
                   obs_frac=len(fs) / nI)
        dfs = np.diff(fs); gaps = dfs[dfs > 1] - 1
        rec["n_gaps"] = int(len(gaps)); rec["max_gap"] = int(gaps.max()) if len(gaps) else 0
        cons = [(fs[k], fs[k + 1]) for k in range(len(fs) - 1) if fs[k + 1] - fs[k] == 1]
        lr = [abs(math.log(fm[b][0] / fm[a][0])) for a, b in cons]
        rec["area_vol"] = float(np.median(lr)) if lr else None
        rec["area_jump2"] = int(sum(v > math.log(2) for v in lr))
        rec["area_cv"] = float(areas.std() / areas.mean()) if len(areas) >= 3 else None
        # centre jumps + merge/swap suspects
        jumps = []; merges = 0
        for a, b in cons:
            ca, cb = fm[a][1], fm[b][1]
            if ca is None or cb is None: continue
            j = float(np.linalg.norm(np.subtract(cb, ca))); jumps.append(j)
            dpt = fm[a][2] or 1.0
            thr = max(1.0, 0.1 * dpt) if g == "static_obj" else max(TELE.get(g, 1.0) if not fps else max(TELE.get(g, 1.0), VMAX.get(g, 5) / fps), 0.1 * dpt)
            if j > thr and abs(math.log(fm[b][0] / fm[a][0])) > math.log(2):
                # persistent (not a one-frame depth spike): frame b+1 must also stay away from frame a
                cn = fm.get(b + 1, (None, None))[1]
                if cn is None or float(np.linalg.norm(np.subtract(cn, ca))) > thr: merges += 1
        rec["n_steps"] = len(jumps); rec["c_jump_med"] = float(np.median(jumps)) if jumps else None
        rec["c_jump_p90"] = float(np.percentile(jumps, 90)) if jumps else None
        rec["n_merge"] = merges
        # warp agreement on a subsample of consecutive pairs (static objects only meaningful)
        wp = []
        for a, b in cons[:: max(1, len(cons) // 8)]:
            v = warp_prec(a, b, oid, oid)
            if v is not None: wp.append(v)
        rec["warp_agree"] = float(np.median(wp)) if wp else None
        # class consistency inside the mask track (seg majority per frame)
        if SEG is not None and len(fs) >= 3:
            sm = [fm[f][3] for f in fs]; mode = Counter(sm).most_common(1)[0][0]
            rec["seg_flip_frac"] = float(np.mean([x != mode for x in sm]))
        fv = o.get("family_votes") or {}
        if fv and sum(fv.values()) > 0:
            tot = sum(fv.values()); rec["family_minor_frac"] = 1 - max(fv.values()) / tot; rec["n_families"] = len(fv)
        # mask-depth centre vs GT box centre (only where a GT box track exists): how wrong a mask-fitted box would be
        gtc = {t["f"]: t["center"] for t in (o.get("track") or []) if t.get("f", -1) >= 0} if src_of(o, ds) == "gt" else {}
        if gtc:
            e = [float(np.linalg.norm(np.subtract(fm[f][1], np.asarray(gtc[f]) * unit))) for f in fs if f in gtc and fm[f][1] is not None]
            if e:
                rec["mc_err_p50"] = float(np.median(e)); rec["mc_err_p90"] = float(np.percentile(e, 90))
                rec["mc_err_rel_p50"] = float(np.median([x / max(fm[f][2] or 1, 1) for x, f in zip(e, [f for f in fs if f in gtc and fm[f][1] is not None])]))
        rec["series"] = dict(f=fs, area=areas.astype(int).tolist(),
                             c=[None if fm[f][1] is None else [round(x, 3) for x in fm[f][1]] for f in fs])
        mtr.append(rec)

    # fragmentation (new id born shortly after another died at the same place)
    byid = {r["id"]: r for r in mtr}
    frag = []
    for B in mtr:
        b = B["first"]
        if b == 0: continue
        G = 30 if B["group"] == "static_obj" else 3
        best = None
        for A in mtr:
            if A["id"] == B["id"] or A["last"] >= b or b - A["last"] > G: continue
            if A["group"] != B["group"] and not (A["group"] == "static_obj" and B["group"] == "static_obj"): pass
            same_cls = family(O[A["id"]]) == family(O[B["id"]])
            ca = per[A["id"]][A["last"]][1]; cb = per[B["id"]][b][1]
            dist = float(np.linalg.norm(np.subtract(ca, cb))) if ca is not None and cb is not None else None
            dpt = per[B["id"]][b][2] or 1.0
            gB = B["group"]
            tol = max(0.5, 0.05 * dpt) if gB == "static_obj" else max(0.5, 0.05 * dpt) + (VMAX.get(gB, 5) / fps if fps else 1.0) * (b - A["last"]) * 0.5
            close = dist is not None and dist <= tol
            if not close and dist is not None and dist > 3 * tol: continue
            wpv = warp_prec(A["last"], b, A["id"], B["id"])
            hit = (wpv is not None and wpv >= 0.5) or close
            if hit and (best is None or (wpv or 0) > (best["warp"] or 0)):
                best = dict(a=A["id"], b=B["id"], gap=b - A["last"], dist=dist, warp=wpv, same_cls=same_cls,
                            cls_a=O[A["id"]].get("cls"), cls_b=O[B["id"]].get("cls"), group=gB, src=B["src"],
                            strong=bool((wpv or 0) >= 0.6 and close))
        if best and (best["same_cls"] or best["strong"]):
            frag.append(best)
    res["frag"] = frag
    for r in mtr:
        r["births"] = int(r["first"] > 0); r["deaths"] = int(r["last"] < nI - 1)
    res["mask_tracks"] = mtr

    # ---------------- 4. pose v2
    pp = f"{d}/{F_POSE}"
    if os.path.exists(pp):
        H = json.load(open(pp)); u2m = float(H.get("metric_scale_used") or 1.0) if H.get("metric") is False else 1.0
        names = H.get("joint_names") or []
        prs = []; tiers = Counter(); pf_total = 0; pf_vis = 0; ab_vis_keys = set(); ab_vis = 0
        for o in objs:
            if group_of(o) != "person": continue
            trf = {t["f"] for t in (o.get("track") or []) if t.get("f", -1) >= 0} or set(per.get(o["id"], {}).keys())
            pf_total += len(trf)
            pv = per.get(o["id"], {})
            pf_vis += sum(1 for f in trf if f in pv and pv[f][4] >= 40)
            ab_vis_keys.update((o["id"], f) for f in trf if f in pv and pv[f][4] >= 40)
        for pr in H.get("persons", []):
            fr_ = sorted(pr.get("frames", []), key=lambda x: x["f"])
            hs = []; pel = []; ff = []
            for x in fr_:
                tiers[x.get("tier")] += 1
                if x.get("tier") in ("A", "B") and (pr.get("id"), x["f"]) in ab_vis_keys: ab_vis += 1
                ch = x.get("chosen")
                if not ch or not ch.get("kp3d_world"): continue
                k = np.array(ch["kp3d_world"], float) * u2m
                hs.append(float(k[:, 2].max() - k[:, 2].min())); pel.append(k[0]); ff.append(x["f"])
            r = dict(id=pr.get("id"), n_chosen=len(hs), person_tier=pr.get("person_tier"))
            if len(hs) >= 3:
                a = np.array(hs); r["bh_med"] = float(np.median(a)); r["bh_cv"] = float(a.std() / a.mean())
            if len(pel) >= 2:
                pel = np.array(pel); ffa = np.array(ff); cons = np.diff(ffa) == 1
                st = np.linalg.norm(np.diff(pel, axis=0), axis=1)
                thr = max(1.0, VMAX["person"] / fps) if fps else 1.0
                r["n_root_steps"] = int(cons.sum()); r["n_root_jump"] = int(((st > thr) & cons).sum())
                r["root_step_p90"] = float(np.percentile(st[cons], 90)) if cons.any() else None
            prs.append(r)
        res["pose"] = dict(person_frames=pf_total, person_frames_vis40=pf_vis, ab_vis40=ab_vis, tiers=dict(tiers), persons=prs, units_to_m=u2m)

    # ---------------- thumbnails for later worst-track page (only box tracks / mask tracks, cheap)
    res["thumb_ctx"] = dict(W=W0, H=H0)
    res["layers"] = dict(objects=F_OBJ, inst=F_INST, pose=F_POSE)
    res["sec"] = round(time.time() - t0, 1)
    if want_thumbs:
        res["_dir"] = d
    return res


# ---------------------------------------------------------------- thumbnails
def thumbs_for(d, ds, rec, kind, unit):
    import numpy as np
    from PIL import Image, ImageDraw
    cams = json.load(open(f"{d}/cameras.json")); meta = json.load(open(f"{d}/meta.json"))
    F_OBJ, F_INST, _ = layer_files(d)
    objs = json.load(open(f"{d}/{F_OBJ}")); o = next(x for x in objs if x["id"] == rec["id"])
    frs = sorted(os.listdir(f"{d}/frames")); out = []
    if kind == "box":
        h = rec["series"]["h"]; f = rec["series"]["f"]
        sel = sorted({f[int(np.argmin(h))], f[len(f) // 2], f[int(np.argmax(h))]})
        trk = {t["f"]: t for t in o["track"] if t.get("f", -1) >= 0}
    else:
        f = rec["series"]["f"]; a = rec["series"]["area"]
        sel = sorted({f[int(np.argmin(a))], f[len(f) // 2], f[int(np.argmax(a))]}); trk = {}
    for fi in sel:
        if fi >= len(frs): continue
        im = Image.open(f"{d}/frames/{frs[fi]}").convert("RGB")
        sc = im.width / meta["W"]; dr = ImageDraw.Draw(im)
        if fi in trk:
            t = trk[fi]; K = np.array(cams[fi]["K"], float); w2c = np.linalg.inv(np.array(cams[fi]["c2w"], float))
            R = np.array(t["R"], float); s = np.array(t["size"], float); c = np.array(t["center"], float)
            cr = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * s
            X = cr @ R.T + c; Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
            if (Xc[:, 2] > 0.1).all():
                uv = (Xc @ K.T); uv = uv[:, :2] / uv[:, 2:3] * sc
                for i in range(8):
                    for j in range(i + 1, 8):
                        if bin(i ^ j).count("1") == 1:
                            dr.line([tuple(uv[i]), tuple(uv[j])], fill=(255, 40, 40), width=max(2, int(im.width / 400)))
        # mask outline
        ip = f"{d}/{F_INST}/{sorted(os.listdir(f'{d}/{F_INST}'))[fi]}"
        m = (np.array(Image.open(ip)) == rec["id"])
        if m.any():
            mm = Image.fromarray((m * 255).astype("uint8")).resize(im.size, Image.NEAREST)
            ov = Image.new("RGB", im.size, (40, 220, 255)); im = Image.composite(Image.blend(im, ov, 0.45), im, mm)
        im.thumbnail((360, 240)); b = io.BytesIO(); im.save(b, "JPEG", quality=70)
        out.append(dict(f=fi, b64=base64.b64encode(b.getvalue()).decode()))
    return out


# ---------------------------------------------------------------- aggregation
def frac(x, thr):
    x = [v for v in x if v is not None]
    return (sum(v > thr for v in x) / len(x)) if x else None


def aggregate(results):
    import numpy as np
    A = {}
    for ds in DATASETS:
        R = [r for r in results if r["ds"] == ds and "err" not in r]
        if not R: continue
        D = dict(n_clips=len(R), approx_metric=R[0]["approx_metric"], fps=R[0]["fps"], box={}, mask={}, depth={}, pose={})
        # box tracks
        bt = [t for r in R for t in r["box_tracks"]]
        for src in ("gt", "fit"):
            for g in GROUPS:
                T = [t for t in bt if t["src"] == src and t["group"] == g]
                if not T: continue
                T3 = [t for t in T if t["n"] >= 3]
                st_ = sum(t["n_steps"] for t in T)
                acc_n = sum(t.get("n_acc_steps", 0) for t in T); acc_b = sum(t.get("n_acc_bad", 0) for t in T)
                D["box"][f"{src}/{g}"] = dict(
                    n_tracks=len(T), len=stats([t["n"] for t in T]), obs_frac=stats([t["obs_frac"] for t in T]),
                    n_gaps=stats([t["n_gaps"] for t in T]), max_gap=stats([t["max_gap"] for t in T]),
                    tracks_with_gap=sum(t["n_gaps"] > 0 for t in T) / len(T),
                    h_cv=stats([t["h_cv"] for t in T3]), l_cv=stats([t["l_cv"] for t in T3]), w_cv=stats([t["w_cv"] for t in T3]),
                    h_maxmed=stats([t["h_maxmed"] for t in T3]), l_maxmed=stats([t["l_maxmed"] for t in T3]), w_maxmed=stats([t["w_maxmed"] for t in T3]),
                    frac_hcv10=frac([t["h_cv"] for t in T3], 0.10), frac_hcv25=frac([t["h_cv"] for t in T3], 0.25),
                    jit_med=stats([t.get("jit_med") for t in T]), jit_p90=stats([t.get("jit_p90") for t in T]),
                    n_steps=st_, tele_per100=(100 * sum(t["n_tele"] for t in T) / st_) if st_ else None,
                    tracks_with_tele=sum(t["n_tele"] > 0 for t in T) / len(T),
                    acc_bad_frac=(acc_b / acc_n) if acc_n else None,
                    acc_bad_frac_s=(sum(t.get("n_acc_bad_s", 0) for t in T) / max(1, sum(t.get("n_acc_steps_s", 0) for t in T))) if any(t.get("n_acc_steps_s") for t in T) else None, acc_p90=stats([t.get("acc_p90") for t in T]),
                    yaw90_per100=(100 * sum(t["n_yaw90"] for t in T) / st_) if st_ else None,
                    axis45_per100=(100 * sum(t["n_axis45"] for t in T) / st_) if st_ else None)
        # mask tracks
        mt = [t for r in R for t in r["mask_tracks"]]
        fr = [x for r in R for x in r["frag"]]
        nfr = sum(r["n_frames"] for r in R)
        for src in ("gt", "fit", "mask_only"):
            for g in GROUPS:
                T = [t for t in mt if t["src"] == src and t["group"] == g]
                if not T: continue
                F = [x for x in fr if x["src"] == src and x["group"] == g]
                D["mask"][f"{src}/{g}"] = dict(
                    n_tracks=len(T), len=stats([t["n"] for t in T]), obs_frac=stats([t["obs_frac"] for t in T]),
                    short_tracks_lt5=sum(t["n"] < 5 for t in T) / len(T),
                    tracks_with_gap=sum(t["n_gaps"] > 0 for t in T) / len(T),
                    frag_per100=100 * len(F) / len(T), frag_cross_cls=sum(not x["same_cls"] for x in F),
                    merge_per100=100 * sum(t["n_merge"] for t in T) / len(T),
                    tracks_with_merge=sum(t["n_merge"] > 0 for t in T) / len(T),
                    area_vol=stats([t["area_vol"] for t in T]), area_cv=stats([t["area_cv"] for t in T]),
                    area_jump2_per100steps=100 * sum(t["area_jump2"] for t in T) / max(1, sum(max(0, t["n"] - 1) for t in T)),
                    c_jump_med=stats([t["c_jump_med"] for t in T]), warp_agree=stats([t["warp_agree"] for t in T]),
                    mc_err_p50=stats([t.get("mc_err_p50") for t in T]), mc_err_rel_p50=stats([t.get("mc_err_rel_p50") for t in T]),
                    births_per100f=100 * sum(t["births"] for t in T) / nfr, deaths_per100f=100 * sum(t["deaths"] for t in T) / nfr,
                    seg_flip=stats([t.get("seg_flip_frac") for t in T]), frac_seg_flip20=frac([t.get("seg_flip_frac") for t in T], 0.2),
                    multi_family=sum((t.get("family_minor_frac") or 0) >= 0.2 for t in T) / len(T))
        # depth conf
        H = defaultdict(lambda: np.zeros(5))
        for r in R:
            for g, v in r["depth_conf_hist"].items(): H[g] += np.array(v)
        for g, v in H.items():
            if v.sum() == 0: continue
            v = v / v.sum(); D["depth"][g] = dict(c4=float(v[4]), ge3=float(v[3] + v[4]), c2=float(v[2]), le1=float(v[1] + v[0]), c0=float(v[0]))
        sp = [H[g] for g in ("static_obj", "background")]; s = sum(sp)
        if s.sum(): D["depth"]["all_static"] = dict(ge3=float((s[3] + s[4]) / s.sum()), c2=float(s[2] / s.sum()), le1=float((s[0] + s[1]) / s.sum()), c4=float(s[4] / s.sum()), c0=float(s[0] / s.sum()))
        # pose
        PZ = [r["pose"] for r in R if "pose" in r]
        if PZ:
            ti = Counter()
            for p in PZ: ti.update(p["tiers"])
            pf = sum(p["person_frames"] for p in PZ); prs = [x for p in PZ for x in p["persons"]]
            rs = sum(x.get("n_root_steps", 0) for x in prs)
            pv = sum(p.get("person_frames_vis40", 0) for p in PZ); abv = sum(p.get("ab_vis40", 0) for p in PZ)
            D["pose"] = dict(n_clips=len(PZ), person_frames=pf, tiers=dict(ti), person_frames_vis40=pv,
                             cov_AB_vis40=abv / pv if pv else None,
                             cov_AB=(ti.get("A", 0) + ti.get("B", 0)) / pf if pf else None,
                             cov_chosen=(ti.get("A", 0) + ti.get("B", 0) + ti.get("C", 0) + ti.get("S_mh", 0)) / pf if pf else None,
                             bh_cv=stats([x.get("bh_cv") for x in prs]), frac_bhcv10=frac([x.get("bh_cv") for x in prs], 0.10),
                             root_jump_per100=(100 * sum(x.get("n_root_jump", 0) for x in prs) / rs) if rs else None,
                             root_step_p90=stats([x.get("root_step_p90") for x in prs]))
        A[ds] = D
    return A


def badness_box(t):
    return (t["h_cv"] or 0) + 0.5 * math.log(max(t["h_maxmed"] or 1, 1e-3)) - 0.5 * math.log(max(t["h_minmed"] or 1, 1e-3)) \
        + 0.15 * t["n_tele"] + 0.05 * t["n_axis45"]


def badness_mask(t):
    return (t["area_vol"] or 0) + 0.3 * t["n_merge"] + 0.5 * (1 - (t["warp_agree"] if t["warp_agree"] is not None else 1))


def cmd_run(a):
    from multiprocessing import Pool
    global LAYER, OUTD
    LAYER = a.layer
    if LAYER: OUTD = f"{OUTD}/{LAYER}"
    os.makedirs(OUTD, exist_ok=True)
    modes = ["picks", "sample"] if a.mode == "both" else [a.mode]
    dss = a.ds.split(",") if a.ds else DATASETS
    for mode in modes:
        jobs = []
        for ds in dss:
            cl = pick_clips(ds) if mode == "picks" else full_clips(ds) if mode == "full" else sample_clips(ds, a.n_sample)
            jobs += [(ds, s, c, mode == "picks") for s, c in cl]
        print(mode, len(jobs), "clips", flush=True)
        with Pool(a.workers) as pool:
            results = []
            for k, r in enumerate(pool.imap_unordered(_safe, jobs)):
                results.append(r)
                if k % 20 == 0: print(f"  {k + 1}/{len(jobs)} {r.get('clip')} {r.get('sec')}s {r.get('err', '')}", flush=True)
        errs = [r for r in results if "err" in r]
        agg = aggregate(results)
        out = dict(mode=mode, created=(time.strftime("%Y-%m-%d %H:%M") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), n_clips=len(results), errors=errs, agg=agg,
                   clips=[dict(ds=r["ds"], clip=r["clip"], scene=r["scene"], n_frames=r.get("n_frames"), sec=r.get("sec")) for r in results])
        tagm = f"full_{'_'.join(dss)}" if mode == "full" else mode     # full mode: audit_full_<ds>.json (Oxford full)
        json.dump(out, open(f"{OUTD}/audit_{tagm}.json", "w"), indent=1)
        # compact per-track tables (no series)
        rows = []
        for r in results:
            if "err" in r: continue
            for t in r["box_tracks"]:
                rows.append(dict(kind="box", ds=r["ds"], clip=r["clip"], **{k: v for k, v in t.items() if k != "series"}))
            for t in r["mask_tracks"]:
                rows.append(dict(kind="mask", ds=r["ds"], clip=r["clip"], **{k: v for k, v in t.items() if k != "series"}))
            for x in r["frag"]:
                rows.append(dict(kind="frag", ds=r["ds"], clip=r["clip"], **x))
        json.dump(rows, open(f"{OUTD}/tracks_{tagm}.json", "w"))
        if mode == "picks":
            worst = {}
            for ds in dss:
                R = [r for r in results if r["ds"] == ds and "err" not in r]
                cand = [("box", r, t) for r in R for t in r["box_tracks"] if t["n"] >= 3 and t["group"] != "static_obj"]
                if len(cand) < 10 or max(badness_box(x[2]) for x in cand) < 0.05:   # GT boxes are all perfect -> show mask tracks
                    cand = [x for x in cand if badness_box(x[2]) >= 0.05] + [("mask", r, t) for r in R for t in r["mask_tracks"] if t["n"] >= 3]
                cand.sort(key=lambda x: -(badness_box(x[2]) if x[0] == "box" else badness_mask(x[2])))
                W = []
                for kind, r, t in cand[:10]:
                    try:
                        th = thumbs_for(r["_dir"], ds, t, kind, r["unit_to_m"])
                    except Exception as e:
                        th = []; print("thumb fail", r["clip"], t["id"], e)
                    W.append(dict(kind=kind, clip=r["clip"], approx_metric=r["approx_metric"], fps=r["fps"],
                                  score=round(badness_box(t) if kind == "box" else badness_mask(t), 3),
                                  rec={k: v for k, v in t.items()}, thumbs=th))
                worst[ds] = W
            json.dump(worst, open(f"{OUTD}/worst.json", "w"))
        print(mode, "done; errors", len(errs), flush=True)


def _safe(j):
    try:
        return audit_clip(j)
    except Exception as e:
        import traceback
        return dict(ds=j[0], scene=j[1], clip=os.path.basename(j[2]), err=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-800:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "page"])
    ap.add_argument("--mode", default="both")
    ap.add_argument("--ds", default="")
    ap.add_argument("--n_sample", type=int, default=30)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--json_dir", default=OUTD)
    ap.add_argument("--layer", default="", help="'' (original) or tc_v17 (results under _audit_temporal_v17/tc_v17/)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from audit_temporal_page import build_page
        build_page(a.json_dir, a.out)

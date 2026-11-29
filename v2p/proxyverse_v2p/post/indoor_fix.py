#!/usr/bin/env python3
"""indoor scene rules on the model export (CPU only).
  fix --scene <export scene_r41.json> --dump <evald dump npz> --out <json> [--still_m 0.3]
    floor : ONE horizontal floor rectangle at z = median over clips of (camera z - head C camera height)   (= r50 rule a)
    people: tracks that barely move (r50 rule b test) are pinned; seen in >= --whole_frac (0.3) of the frames -> kept for the whole window (one box, frame -1),
            otherwise the pinned box is shown from first to last sighting only a person seen 22 frames must not stand there all window);
            all people boxes stand on the floor (bottom = floor z)
    things: static furniture tracks (and non-person movers that barely move) are pinned to their median box; whole window / first-to-last sighting as for people;
            duplicates of the same category at the same place are merged (longest track kept);
            floor standing classes with a bottom within 0.5 m of the floor are put on the floor
    walls : head D wall polygons rasterised at 5 cm; one room orientation (the angle that makes the occupancy histograms peakiest);
            greedy extraction of straight wall slabs along the two room axes (band +-0.3 m, length >= 1 m, >= 60 % filled, points not drifting > 10 deg across the band),
            leftover off-axis pieces that are long (>= 1.5 m) and thin become one straight slab along their own axis,
            collinear pieces merged, near parallel duplicates dropped, perpendicular ends snapped into corners;
            each slab = 0.15 m thick, from the floor to the median predicted wall top (2.2 - 3.0 m). Wall cells that fit no slab are dropped.
  stats -> <out>.stats.json"""
import argparse, json, sys
sys.dont_write_bytecode = True
import numpy as np, cv2

ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["fix"]); ap.add_argument("--scene", required=True); ap.add_argument("--dump", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--still_m", type=float, default=0.3); ap.add_argument("--res", type=float, default=0.05); ap.add_argument("--band", type=float, default=0.3); ap.add_argument("--min_len", type=float, default=1.0)
ap.add_argument("--min_fill", type=float, default=0.6); ap.add_argument("--whole_frac", type=float, default=0.3); ap.add_argument("--thick", type=float, default=0.15); ap.add_argument("--snap", type=float, default=0.7)
a = ap.parse_args()
FLOOR_CATS = ("seat", "chair", "sofa", "table", "desk", "storage", "cabinet", "shelf", "bed", "plant", "bicycle")


def is_person(o): return "boxes" in o and "poly" not in o and (o.get("kind") == "human" or "person" in str(o.get("category", "")))


def med_box(bs):
    P = np.array([b["center"] for b in bs], float); yaw = np.array([np.arctan2(b["R"][1][0], b["R"][0][0]) for b in bs])
    # yaw median on the doubled angle, boxes are symmetric under 180 degrees
    y2 = float(np.arctan2(np.median(np.sin(2 * yaw)), np.median(np.cos(2 * yaw)))) / 2
    R = [[np.cos(y2), -np.sin(y2), 0.0], [np.sin(y2), np.cos(y2), 0.0], [0.0, 0.0, 1.0]]
    return np.median(P, 0), np.median(np.array([b["size"] for b in bs], float), 0), R


def pin_boxes(bs, c, s_, R, fids):
    """seen in >= whole_frac of the frames -> one box for the whole window (frame -1); otherwise the same pinned box on every frame from first to last sighting (gaps filled, no extrapolation)"""
    if len(bs) >= a.whole_frac * len(fids): return [dict(frame=-1, center=c.tolist(), size=s_.tolist(), R=R)], "whole"
    f0, f1 = bs[0]["frame"], bs[-1]["frame"]; return [dict(frame=f, center=c.tolist(), size=s_.tolist(), R=R) for f in fids if f0 <= f <= f1], "span"


def still(bs, m):
    P = np.array([b["center"] for b in bs], float); med = np.median(P, 0); n3 = max(1, len(P) // 3)
    net = float(np.linalg.norm(np.median(P[:n3], 0)[:2] - np.median(P[-n3:], 0)[:2])); p90 = float(np.percentile(np.linalg.norm((P - med)[:, :2], axis=1), 90))
    return net < m and p90 < 2 * m, net, p90


def runs1d(occ, gap):
    """runs of True after closing gaps <= gap bins: list of (start, end_exclusive)"""
    idx = np.flatnonzero(occ); out = []
    if not len(idx): return out
    s = p = idx[0]
    for i in idx[1:]:
        if i - p - 1 > gap: out.append((s, p + 1)); s = i
        p = i
    out.append((s, p + 1)); return out


def walls_regular(walls, zf):
    r = a.res; polys = [np.array(o["poly"], float)[:, :2] for o in walls]
    if not polys: return [], dict(n_in=0)
    Q = np.concatenate(polys); lo = Q.min(0) - 0.5; hi = Q.max(0) + 0.5; W, H = int(np.ceil((hi[0] - lo[0]) / r)), int(np.ceil((hi[1] - lo[1]) / r)); m = np.zeros((H, W), np.uint8)
    for p in polys: cv2.fillPoly(m, [np.round((p - lo) / r).astype(np.int32)], 1)
    yy, xx = np.nonzero(m); P = np.stack([lo[0] + (xx + 0.5) * r, lo[1] + (yy + 0.5) * r], 1); n_in = len(P)
    best = (-1, 0.0)
    for th in np.arange(0, 90, 0.5):
        t = np.radians(th); U = P @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        sc = sum(float((np.bincount(((U[:, k] - U[:, k].min()) / 0.1).astype(int)).astype(float) ** 2).sum()) for k in (0, 1))
        if sc > best[0]: best = (sc, th)
    th = best[1]; t = np.radians(th); Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); U = P @ Rm; alive = np.ones(len(U), bool); slabs = []; bin_ = 0.1
    for it in range(60):
        cand = None
        for ax in (0, 1):
            V = U[alive]
            if len(V) < 20: break
            al = V[:, ax]; pe = V[:, 1 - ax]; a0 = al.min()
            for c in np.arange(pe.min(), pe.max() + bin_, bin_):
                sel = np.abs(pe - c) <= a.band
                if sel.sum() < 20: continue
                occ = np.zeros(int((al.max() - a0) / bin_) + 2, bool); bi = ((al[sel] - a0) / bin_).astype(int); occ[bi] = True
                for s, e in runs1d(occ, int(round(0.6 / bin_))):
                    L = (e - s) * bin_; fill = occ[s:e].mean()
                    if L < a.min_len or fill < a.min_fill: continue
                    inr = sel & (al >= a0 + s * bin_) & (al < a0 + e * bin_); sup = int(inr.sum())
                    if cand is not None and sup <= cand[0]: continue
                    # a slanted wall crossing the band reads as a run too: reject runs whose points drift across the band (> 10 degrees)
                    if abs(np.polyfit(al[inr], pe[inr], 1)[0]) > 0.18: continue
                    cand = (sup, ax, float(np.median(pe[inr])), a0 + s * bin_, a0 + e * bin_)
        if cand is None: break
        sup, ax, pos, s, e = cand; slabs.append(dict(ax=ax, pos=pos, s=s, e=e, sup=sup))
        al = U[:, ax]; pe = U[:, 1 - ax]; alive &= ~((np.abs(pe - pos) <= 0.6) & (al >= s - 0.2) & (al <= e + 0.2))
    n_raw = len(slabs)
    # leftovers: off-axis walls; each connected piece (30 cm links) that is long and thin becomes ONE straight slab along its own main axis
    off = []
    if alive.sum() >= 20:
        L_ = U[alive]; g = np.floor((L_ - L_.min(0)) / 0.3).astype(int); key = {tuple(v): i for i, v in enumerate(map(tuple, np.unique(g, axis=0)))}; par = list(range(len(key)))
        def fd(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        for (gx, gy), i in key.items():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    j = key.get((gx + dx, gy + dy))
                    if j is not None: par[fd(i)] = fd(j)
        lab = np.array([fd(key[tuple(v)]) for v in g])
        for l in np.unique(lab):
            X = L_[lab == l]
            if len(X) < 40: continue
            c = X.mean(0); w, v = np.linalg.eigh(np.cov((X - c).T)); d = v[:, 1]; t_ = (X - c) @ d; q = (X - c) @ v[:, 0]; ln = float(np.percentile(t_, 98) - np.percentile(t_, 2))
            if ln < 1.5 or ln < 3 * float(np.percentile(np.abs(q), 90)) * 2: continue
            off.append((c + d * np.percentile(t_, 2), c + d * np.percentile(t_, 98)))
    # merge collinear pieces
    ch = True
    while ch:
        ch = False
        for i in range(len(slabs)):
            for j in range(i + 1, len(slabs)):
                A, B = slabs[i], slabs[j]
                if A["ax"] == B["ax"] and abs(A["pos"] - B["pos"]) <= 0.3 and max(A["s"], B["s"]) - min(A["e"], B["e"]) <= 0.8:
                    la, lb = A["e"] - A["s"], B["e"] - B["s"]; slabs[i] = dict(ax=A["ax"], pos=(A["pos"] * la + B["pos"] * lb) / (la + lb), s=min(A["s"], B["s"]), e=max(A["e"], B["e"]), sup=A["sup"] + B["sup"]); del slabs[j]; ch = True; break
            if ch: break
    # drop near parallel duplicates (thick blobs read twice)
    keep = []
    for A in sorted(slabs, key=lambda x: -(x["e"] - x["s"])):
        dup = any(K["ax"] == A["ax"] and abs(K["pos"] - A["pos"]) < 0.8 and (min(K["e"], A["e"]) - max(K["s"], A["s"])) > 0.5 * (A["e"] - A["s"]) for K in keep)
        if not dup: keep.append(A)
    slabs = keep
    # snap ends into corners
    for A in slabs:
        for B in slabs:
            if A["ax"] == B["ax"]: continue
            if B["s"] - a.snap <= A["pos"] <= B["e"] + a.snap:
                for end in ("s", "e"):
                    if abs(A[end] - B["pos"]) <= a.snap:
                        A[end] = B["pos"]; B["s"] = min(B["s"], A["pos"]); B["e"] = max(B["e"], A["pos"])
    tops = [float(o.get("z1", zf + o.get("height", 2.5))) for o in walls]; Hh = float(np.clip(np.median(tops) - zf, 2.2, 3.0)); out = []; Ri = Rm.T; h = a.thick / 2
    for k, S in enumerate(slabs):
        if S["e"] - S["s"] < 0.3: continue
        if S["ax"] == 0: cr = np.array([[S["s"], S["pos"] - h], [S["e"], S["pos"] - h], [S["e"], S["pos"] + h], [S["s"], S["pos"] + h]])
        else: cr = np.array([[S["pos"] - h, S["s"]], [S["pos"] + h, S["s"]], [S["pos"] + h, S["e"]], [S["pos"] - h, S["e"]]])
        out.append(cr)
    for p0, p1 in off:
        d = (p1 - p0) / np.linalg.norm(p1 - p0); nrm = np.array([-d[1], d[0]]) * h; out.append(np.array([p0 - nrm, p1 - nrm, p1 + nrm, p0 + nrm]))
    rects = out; out = []
    for k, cr in enumerate(rects):
        wc = cr @ Ri; ln_ = float(max(np.linalg.norm(cr[1] - cr[0]), np.linalg.norm(cr[2] - cr[1])))
        out.append(dict(id="wall_r53_%02d" % k, category="wall", merged_class="wall", kind="static", static_whole_segment=True, source="r53 wall regularisation of head D walls",
                        poly=[[float(x), float(y), zf] for x, y in wc], height=Hh, z0=zf, z1=zf + Hh, length_m=round(ln_, 2)))
    lens = [o["length_m"] for o in out]
    return out, dict(n_in=len(walls), cells_5cm=int(n_in), room_angle_deg=float(th), slabs_found=n_raw, off_axis_slabs=len(off), slabs_out=len(out), slab_len_m=lens, wall_height_m=Hh, cells_fit_fraction=round(float(1 - alive.mean()), 3))


sc = json.load(open(a.scene)); z = np.load(a.dump); FIDS = [int(f["frame"]) for f in sc["frames"]]
fz = {int(f["frame"]): float(f["c2w"][2][3]) for f in sc["frames"]}; fr_ = np.asarray(z["frames"]); camh = z["camh"].astype(float); mid = z["fidx"][:, z["fidx"].shape[1] // 2]
fl = [fz[int(fr_[m])] - h for m, h in zip(mid, camh) if np.isfinite(h) and int(fr_[m]) in fz]; zf = float(np.median(fl))
st = dict(floor_z=zf, floor_clips=len(fl), people=[], things=[], merged=[])
walls = [o for o in sc["objects"] if o.get("category") == "wall" and "poly" in o]; rest = [o for o in sc["objects"] if not (o.get("category") == "wall" and "poly" in o) and o.get("category") not in ("floor", "ceiling")]
objs = []; things = []
for o in rest:
    if "boxes" not in o or "poly" in o: objs.append(o); continue
    bs = sorted([b for b in o["boxes"] if b["frame"] >= 0], key=lambda b: b["frame"])
    if not bs: objs.append(o); continue
    if is_person(o):
        ok, net, p90 = still(bs, a.still_m) if len(bs) >= 2 else (False, 0, 0)
        if ok:
            c, s_, R = med_box(bs); c[2] = zf + s_[2] / 2
            pb, mode = pin_boxes(bs, c, s_, R, FIDS); o = dict(o, kind="static" if mode == "whole" else o.get("kind"), boxes=pb, pinned_r53=dict(net_m=net, p90_m=p90, frames_seen=len(bs), mode=mode))
        else:
            o = dict(o, boxes=[dict(b, center=[b["center"][0], b["center"][1], zf + b["size"][2] / 2]) for b in bs])
        st["people"].append(dict(id=o["id"], pinned=ok, mode=o.get("pinned_r53", {}).get("mode"), frames_seen=len(bs), net_m=round(net, 3), p90_m=round(p90, 3))); objs.append(o); continue
    stat = o.get("kind") == "static"
    if not stat:
        ok, net, p90 = still(bs, a.still_m) if len(bs) >= 2 else (False, 0, 0)
        if not ok: objs.append(o); continue
    c, s_, R = med_box(bs); bot = c[2] - s_[2] / 2; cat = str(o.get("category", ""))
    if any(k in cat for k in FLOOR_CATS) and abs(bot - zf) < 0.5: c[2] = zf + s_[2] / 2
    pb, mode = pin_boxes(bs, c, s_, R, FIDS); things.append((len(bs), dict(o, kind="static" if mode == "whole" else "dynamic", boxes=pb, pinned_r53=dict(frames_seen=len(bs), mode=mode))))
things.sort(key=lambda x: -x[0]); kept = []
for n, o in things:
    c = np.array(o["boxes"][0]["center"]); s_ = np.array(o["boxes"][0]["size"])
    dup = None
    for m_, k in kept:
        ck = np.array(k["boxes"][0]["center"]); sk = np.array(k["boxes"][0]["size"])
        if k["category"] == o["category"] and np.linalg.norm((c - ck)[:2]) < 0.5 * max(s_[:2].max(), sk[:2].max()) + 0.3: dup = k; break
    if dup is not None: st["merged"].append([o["id"], dup["id"]]); continue
    kept.append((n, o)); st["things"].append(dict(id=o["id"], category=o["category"], frames_seen=n, mode=o["pinned_r53"]["mode"]))
objs += [o for _, o in kept]
nw, wst = walls_regular(walls, zf); st["walls"] = wst; objs += nw
P = [np.array(o["poly"], float)[:, :2] for o in objs if "poly" in o] + [np.array([b["center"][:2] for b in o["boxes"]], float) for o in objs if "boxes" in o] + [np.array([f["c2w"] for f in sc["frames"]], float)[:, :2, 3]]
P = np.concatenate(P); lo = P.min(0) - 1.0; hi = P.max(0) + 1.0
objs.append(dict(id="floor_r53", category="floor", kind="stuff", thickness=0.05, poly=[[lo[0], lo[1], zf], [hi[0], lo[1], zf], [hi[0], hi[1], zf], [lo[0], hi[1], zf]], source="r53 = r50 rule a: flat floor at the median head C floor height"))
sc["objects"] = objs; json.dump(sc, open(a.out, "w")); json.dump(st, open(a.out + ".stats.json", "w"), indent=1)
print("FIX53 floor_z %.3f | people pinned %d / %d | things kept %d merged %d | walls %d polys -> %d slabs (angle %.1f, %.0f%% of wall cells fit) h %.2f" % (
    zf, sum(p["pinned"] for p in st["people"]), len(st["people"]), len(kept), len(st["merged"]), wst["n_in"], wst.get("slabs_out", 0), wst.get("room_angle_deg", 0), 100 * wst.get("cells_fit_fraction", 0), wst.get("wall_height_m", 0)), flush=True)

#!/usr/bin/env python3
"""Inference of the clip-level trajectory head + stitching of clips into segment tracks + export.
  infer : cache (val_holdout / train clips; labels inside the cache are NOT read here) + trajectory checkpoint -> <out>/raw/<key>.pkl
          (per clip: world-frame trajectories of all queries with score >= 0.03)
  stitch: raw -> <out>/<name>/<key>/{pred.json, pred_tracked.json, scene_tracks.json}  (same format as the scorer input)
          Inside a clip the identity / trajectory is the network output (no post-processing). Between clips: queries of the next clip are
          matched (Hungarian, same class) to the live tracks on the frames the two clips share (half overlap); the last clip of a segment
          may not share exact frames, then the earlier trajectory is linearly interpolated at the new clip's frames.
          Frames between the knots of a clip (gap 3) are linearly interpolated.
"""
import argparse, json, math, os, pickle, sys, time
sys.dont_write_bytecode = True
import numpy as np
WORD = ["car", "person", "bicycle", "traffic cone", "barrier"]; A5 = ["vehicle", "person", "two_wheeler", "cone", "barrier"]
OFF = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])


def Rz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def cmd_infer(a):
    import torch, proxyverse_v2p.models.traj_head as TR
    ck = torch.load(a.ckpt, map_location="cpu"); ta = ck["args"]
    bks, cfg = TR.load_cache(a.cache); N = cfg["N"]
    model = TR.TrajHead(ncls=len(cfg["cls"]), mean_lwh=cfg["mean_lwh"], layers=ta["layers"], N=N, ev=ta.get("ev", 0), nsa=ta.get("nsa", 0)).cuda(); model.load_state_dict(ck["model"]); model.eval()
    A = argparse.Namespace(anchors=ta["anchors"], quota=ta["quota"])
    per = {}; t0 = time.time()
    with torch.no_grad():
        for bk in bks:
            for i0 in range(0, bk.n, a.B):
                idx = list(range(i0, min(bk.n, i0 + a.B)))
                T = bk.T[idx]; qd = TR.build_cand(bk, idx, A.anchors, A.quota); n_cand = qd["cls"].shape[1]; qd["pk"] = bk.pk[idx]
                o = model(qd, bk.mem[idx], bk.z[idx], bk.K[idx], T, bk.trel[idx], bk.hw_in, n_cand)[-1]
                sc = torch.sigmoid(o["logit"]).cpu().numpy(); P = o["P"].double().cpu().numpy(); vis = torch.sigmoid(o["vis"]).cpu().numpy()
                psi = (0.5 * torch.atan2(o["yaw2"][..., 0], o["yaw2"][..., 1])).cpu().numpy(); lwh = torch.exp(o["loglwh"]).cpu().numpy()
                cls = qd["cls"].cpu().numpy(); anc = qd["anc"].cpu().numpy(); P0 = qd["pos"].double().cpu().numpy()
                for b, i in enumerate(idx):
                    Tm2w = np.linalg.inv(bk.Tw2m[i]); yaw_m = math.atan2(Tm2w[1, 0], Tm2w[0, 0]); k = sc[b] >= a.min_score
                    cam = (Tm2w[:3, :3] @ T[b, :, :3, 3].double().cpu().numpy().T).T + Tm2w[:3, 3]
                    per.setdefault(bk.key[i], []).append(dict(ci=bk.ci[i], fr=bk.fidx[i].astype(int), cam=cam,
                        pos=P[b][k] @ Tm2w[:3, :3].T + Tm2w[:3, 3], pos0=P0[b][k] @ Tm2w[:3, :3].T + Tm2w[:3, 3], yaw=psi[b][k] + yaw_m, lwh=lwh[b][k],
                        score=sc[b][k], vis=vis[b][k], cls=cls[b][k], anc=anc[b][k]))
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    for key, cl in per.items():
        cl.sort(key=lambda c: c["fr"][0]); pickle.dump(cl, open(os.path.join(a.out, "raw", key + ".pkl"), "wb"))
    json.dump(dict(ckpt=os.path.abspath(a.ckpt), cache=os.path.abspath(a.cache), step=ck["step"], train_args=ta, cls=cfg["cls"], word=cfg["word"]), open(os.path.join(a.out, "raw", "_meta.json"), "w"))
    print("INFER_DONE segs", len(per), "clips", sum(len(v) for v in per.values()), f"{time.time() - t0:.0f}s", flush=True)


class Track:
    def __init__(self, tid, cls): self.tid = tid; self.cls = cls; self.knots = {}; self.rng = []; self.scores = []; self.lwh = []; self.last_k = -1; self.lfr = None; self.lpos = None

    def add(self, c, j, k):
        for n, f in enumerate(c["fr"]): self.knots.setdefault(int(f), []).append((c["pos"][j, n], c["yaw"][j, n], c["vis"][j, n]))
        self.scores.append(float(c["score"][j])); self.lwh.append(c["lwh"][j]); self.rng.append(float(np.linalg.norm(c["pos"][j] - c["cam"], axis=-1).mean())); self.last_k = k; self.lfr = c["fr"].astype(float); self.lpos = c["pos"][j]


def interp_ext(x, xp, fp):
    """linear interpolation with linear extrapolation beyond the ends; fp [n,3]"""
    out = np.stack([np.interp(x, xp, fp[:, d]) for d in range(3)], 1)
    if len(xp) >= 2:
        lo = x < xp[0]; hi = x > xp[-1]
        if lo.any(): out[lo] = fp[0] + (x[lo] - xp[0])[:, None] * (fp[1] - fp[0]) / (xp[1] - xp[0])
        if hi.any(): out[hi] = fp[-1] + (x[hi] - xp[-1])[:, None] * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return out


def stitch(clips, p):
    from scipy.optimize import linear_sum_assignment
    tracks = []; active = []
    th = lambda nm, cls: np.asarray(p[nm], float)[cls] if isinstance(p[nm], (list, tuple)) else p[nm]      # a threshold may be one value or one per class
    for k, c in enumerate(clips):
        sel = np.where(c["score"] >= th("in_thr", c["cls"]))[0]
        if np.max(p.get("nms", 0)) > 0 and len(sel):       # optional (off by default): drop a query whose whole trajectory coincides with a higher-scored one
            order = sel[np.argsort(-c["score"][sel])]; keep = []
            for j in order:
                if all(c["cls"][j] != c["cls"][i] or np.linalg.norm(c["pos"][j] - c["pos"][i], axis=-1).mean() > th("nms", int(c["cls"][j])) for i in keep): keep.append(j)
            sel = np.array(sorted(keep), int)
        fr = c["fr"].astype(float); used = set()
        if active and len(sel):
            cost = np.full((len(active), len(sel)), 1e6)
            for i, t in enumerate(active):
                m = (fr >= t.lfr[0]) & (fr <= t.lfr[-1])
                if not m.any(): m = np.zeros(len(fr), bool); m[:2] = True
                tp = interp_ext(fr[m], t.lfr, t.lpos)
                d = np.linalg.norm(c["pos"][sel][:, m] - tp[None], axis=-1).mean(1)
                rng = np.linalg.norm(tp.mean(0) - c["cam"][len(fr) // 2])
                ok = (c["cls"][sel] == t.cls) & (d <= p["g0"] + p["g1"] * rng)
                cost[i, ok] = d[ok]
            r, cc = linear_sum_assignment(cost)
            for i, j in zip(r, cc):
                if cost[i, j] < 1e5: active[i].add(c, sel[j], k); used.add(int(sel[j]))
        for j in sel:
            if int(j) in used or c["score"][j] < th("new_thr", int(c["cls"][j])): continue
            t = Track(len(tracks), int(c["cls"][j])); t.add(c, j, k); tracks.append(t)
        active = [t for t in tracks if k - t.last_k <= p.get("max_age", 0)]
    out = []
    for t in tracks:
        fs = np.array(sorted(t.knots)); pos = np.stack([np.mean([x[0] for x in t.knots[f]], 0) for f in fs])
        y2 = np.stack([np.mean([[math.sin(2 * x[1]), math.cos(2 * x[1])] for x in t.knots[f]], 0) for f in fs]); vis = np.array([np.mean([x[2] for x in t.knots[f]]) for f in fs])
        score = float(np.mean(t.scores)) if p.get("score_agg", "mean") == "mean" else float(np.max(t.scores))
        if score < th("out_thr", t.cls): continue
        static = False
        if t.cls in p.get("static_cls", []):      # static classes are zero-velocity trajectories by definition: one position for the whole track (median over its knots)
            pos = np.repeat(np.median(pos, 0)[None], len(fs), 0); y2 = np.repeat(y2.mean(0)[None], len(fs), 0); static = True
        if p.get("static_fuse", 0) > 0 and len(fs) >= 3:      # optional: a track whose knots stay within the tolerance is written as one fixed position (median over the track)
            med = np.median(pos, 0); dev = np.linalg.norm(pos - med, axis=1); tol = p["static_fuse"] + p.get("static_fuse_r", 0.03) * float(np.mean(t.rng))
            k3 = max(1, len(fs) // 3); drift = np.linalg.norm(pos[:k3].mean(0) - pos[-k3:].mean(0))
            if np.percentile(dev, 80) < tol and drift < tol:
                pos = np.repeat(med[None], len(fs), 0); y2 = np.repeat(y2.mean(0)[None], len(fs), 0); static = True
        fa = np.arange(fs[0], fs[-1] + 1); P = np.stack([np.interp(fa, fs, pos[:, d]) for d in range(3)], 1)
        yaw = 0.5 * np.arctan2(np.interp(fa, fs, y2[:, 0]), np.interp(fa, fs, y2[:, 1])); v = np.interp(fa, fs, vis)
        on = v >= p["vis_thr"]
        if on.sum() < p.get("min_len", 1): continue
        out.append(dict(tid=t.tid, cls=t.cls, score=score, size=np.median(np.stack(t.lwh), 0), frames=fa[on], pos=P[on], yaw=yaw[on],
                        static=bool(static or np.linalg.norm(P.max(0) - P.min(0)) < 0.5), nclips=len(t.scores)))
    return out


def box2d_of(cc, size, R, K, Wm, Hm):
    P = np.asarray(cc) + (OFF * np.asarray(size)) @ np.asarray(R).T
    P = P[P[:, 2] > 0.1]
    if not len(P): return None
    uv = P @ K.T; uv = uv[:, :2] / uv[:, 2:3]
    x1, y1, x2, y2 = max(0, uv[:, 0].min()), max(0, uv[:, 1].min()), min(Wm, uv[:, 0].max()), min(Hm, uv[:, 1].max())
    return [float(x1), float(y1), float(x2), float(y2)] if x2 > x1 and y2 > y1 else None


def write_seg(job):
    key, raw, labels, out_dir, p, CLSN, WORD = job
    clips = pickle.load(open(raw, "rb")); tr = stitch(clips, p)
    d = np.load(os.path.join(labels, key + ".npz")); frames = d["frames"]; K = d["K"]; c2w = d["c2w"]; Wm, Hm = map(int, d["wh"])      # images / calibration only
    by_f = {}
    for o in tr:
        for f, c, yaw in zip(o["frames"], o["pos"], o["yaw"]): by_f.setdefault(int(f), []).append((o, c, yaw))
    ofr = []
    for i in range(len(frames)):
        w2c = np.linalg.inv(c2w[i]); boxes = []
        for o, c, yaw in by_f.get(i, []):
            Rc = w2c[:3, :3] @ Rz(yaw); cc = w2c[:3, :3] @ c + w2c[:3, 3]; s = np.asarray(o["size"], float)
            b2 = box2d_of(cc, s, Rc, K[i], Wm, Hm)
            if b2 is None: continue
            boxes.append(dict(label=WORD[o["cls"]], score=round(o["score"], 4), box2d_xyxy=b2, center_cam=cc.tolist(), size_whl=s.tolist(), R_cam=Rc.tolist(),
                              track_id=int(o["tid"]), center_world=c.tolist(), yaw_world=float(yaw), static=o["static"]))
        ofr.append(dict(frame=int(frames[i]), W=Wm, H=Hm, K_used=K[i].tolist(), K_calib=K[i].tolist(), K_pred=None, c2w=c2w[i].tolist(), boxes=boxes))
    od = os.path.join(out_dir, key); os.makedirs(od, exist_ok=True)
    js = json.dumps(dict(meta=dict(method="v2p_traj_r21", key=key, stitch=p, n_tracks=len(tr)), frames=ofr))
    for nm in ("pred.json", "pred_tracked.json"):
        tmp = os.path.join(od, nm + ".tmp"); open(tmp, "w").write(js); os.replace(tmp, os.path.join(od, nm))
    objs = [dict(id=f"trk{o['tid']:05d}", category=WORD[o["cls"]].replace(" ", "_"), merged_class=CLSN[o["cls"]], kind="static" if o["static"] else "dynamic",
                 static_whole_segment=False, size=[float(x) for x in o["size"]], score=round(o["score"], 4), hits=int(len(o["frames"])),
                 frame_range=[int(frames[o["frames"][0]]), int(frames[o["frames"][-1]])],
                 boxes=[dict(frame=int(frames[f]), center=c.tolist(), size=[float(x) for x in o["size"]], R=Rz(y).tolist()) for f, c, y in zip(o["frames"], o["pos"], o["yaw"])]) for o in tr]
    scene = dict(dataset=key.split("_")[0], seq=key, width=Wm, height=Hm, up="z", camera_axes="opencv", outdoor=True, units="m",
                 frames=[dict(frame=int(frames[i]), K=K[i].tolist(), c2w=c2w[i].tolist(), image=None) for i in range(len(frames))], objects=objs,
                 converted_from=dict(tool="traj_infer_r21", stitch=p))
    tmp = os.path.join(od, "scene_tracks.json.tmp"); json.dump(scene, open(tmp, "w")); os.replace(tmp, os.path.join(od, "scene_tracks.json"))
    return key, len(tr), sum(len(f["boxes"]) for f in ofr)


def cmd_stitch(a):
    from multiprocessing import Pool
    p = dict(in_thr=0.2, new_thr=0.3, out_thr=0.3, vis_thr=0.5, g0=1.5, g1=0.05, max_age=0, min_len=1, nms=0.0, score_agg="mean")
    if a.set: p.update(json.loads(a.set))
    rd = os.path.join(a.run, "raw"); keys = sorted(f[:-4] for f in os.listdir(rd) if f.endswith(".pkl"))
    if a.keys: keys = [k for k in keys if k in set(a.keys.split(","))]
    mt = json.load(open(os.path.join(rd, "_meta.json")))
    jobs = [(k, os.path.join(rd, k + ".pkl"), a.labels, os.path.join(a.run, a.name), p, mt.get("cls", A5), mt.get("word", WORD)) for k in keys]
    with Pool(a.workers) as pool: res = pool.map(write_seg, jobs)
    print("STITCH_DONE", a.name, p, "segs", len(res), "tracks", sum(r[1] for r in res), "boxes", sum(r[2] for r in res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer"); i.add_argument("--cache", required=True); i.add_argument("--ckpt", required=True); i.add_argument("--out", required=True)
    i.add_argument("--B", type=int, default=8); i.add_argument("--min_score", type=float, default=0.03)
    s = sub.add_parser("stitch"); s.add_argument("--run", required=True); s.add_argument("--labels", required=True); s.add_argument("--name", required=True)
    s.add_argument("--set", default=""); s.add_argument("--keys", default=""); s.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); dict(infer=cmd_infer, stitch=cmd_stitch)[a.cmd](a)

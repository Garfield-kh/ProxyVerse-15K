#!/usr/bin/env python3
"""Segment-level de-duplication of the STATIC classes on top of traj_infer_r21.stitch (not modified).
A static object should be ONE entity for the whole segment. traj_infer_r21.stitch links clips only through consecutive overlaps, so the
same tree / building comes out as several tracks (link broken by a depth jump, or re-detected later). Post-processing step (reported as
such, it is NOT part of the network):
  smerge: for each static class, tracks (already one fixed position each) are clustered greedily in the world frame, strongest first
          (support = number of clips, then score); a track joins a cluster when its centre is within max(r_c, a * max(L, W) of the cluster)
          of the cluster centre. One entity per cluster: centre = clip-weighted mean, score = max, frames = union, support = sum of clips.
          A cluster is exported when support >= min_clips_c and score >= thr_c.
commands:
  sweep  : validation only. Stitch once per input threshold, then evaluate (in memory, same entity matching as the scorer) a grid of
           radius / min_clips / score threshold per class; pick per class the best F1 with exported / reference <= --max_ratio.
  stitch : traj_infer_r21 stitch + smerge -> pred.json / pred_tracked.json / scene_tracks.json (same writers as r21).
"""
import argparse, glob, itertools, json, os, pickle, sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import linear_sum_assignment
import proxyverse_v2p.post.stitch_core as TI
_stitch21 = TI.stitch


def merge_static(tr, cls, r, a, by_range=0.0):
    """tracks of ONE static class -> clusters [dict pos score sup members]"""
    order = sorted(tr, key=lambda o: (-o["nclips"], -o["score"])); cl = []
    for o in order:
        p = o["pos"][0]; best = None; bd = 1e9
        for c in cl:
            d = float(np.linalg.norm(p - c["pos"])); lim = max(r, a * c["len"])
            if d <= lim and d < bd: best = c; bd = d
        if best is None: cl.append(dict(pos=p.copy(), score=o["score"], sup=o["nclips"], len=float(max(o["size"][0], o["size"][1])), members=[o]))
        else:
            w = o["nclips"]; best["pos"] = (best["pos"] * best["sup"] + p * w) / (best["sup"] + w); best["sup"] += w; best["score"] = max(best["score"], o["score"]); best["members"].append(o)
    return cl


def cluster_out(c):
    m0 = c["members"][0]; fr = np.unique(np.concatenate([m["frames"] for m in c["members"]]))
    y2 = np.mean([[np.sin(2 * m["yaw"][0]), np.cos(2 * m["yaw"][0])] for m in c["members"]], 0); yaw = 0.5 * np.arctan2(y2[0], y2[1])
    return dict(tid=m0["tid"], cls=m0["cls"], score=float(c["score"]), size=np.median(np.stack([m["size"] for m in c["members"]]), 0), frames=fr,
                pos=np.repeat(c["pos"][None], len(fr), 0), yaw=np.full(len(fr), yaw), static=True, nclips=int(c["sup"]))


def stitch28(clips, p):
    sm = p.get("smerge")
    if not sm: return _stitch21(clips, p)
    sc = list(p["static_cls"]); p0 = dict(p); ot = list(p["out_thr"])
    for c in sc: ot[c] = 0.0                                  # the score threshold of the static classes is applied to the merged entity
    p0["out_thr"] = ot; p0.pop("smerge")
    tr = _stitch21(clips, p0); out = [o for o in tr if o["cls"] not in sc]
    for c in sc:
        al = sm.get("a", 0.0); al = al[c] if isinstance(al, list) else al
        for k in merge_static([o for o in tr if o["cls"] == c], c, sm["r"][c], al):
            if k["sup"] >= sm["min_clips"][c] and k["score"] >= sm["thr"][c]: out.append(cluster_out(k))
    return out


TI.stitch = stitch28                                           # write_seg of traj_infer_r21 calls the module-level name


def ref_entities(f, C):
    """per class (centres [n,3], length [n], kept [n])"""
    m = json.load(open(f[:-4] + ".json")); assert m["split"] in ("train", "val_holdout", "test_holdout"); names = m["cls_names"]
    d = np.load(f); box = d["box"]; c2w = d["c2w"]; fi = box[:, 0].astype(int)
    wc = np.einsum("rij,rj->ri", c2w[fi, :3, :3], box[:, 3:6]) + c2w[fi, :3, 3]; out = {}
    for c in range(len(names)):
        rows = box[:, 1] == c; ids = np.unique(box[rows, 23]); R = []; L = []; K = []
        for i in ids:
            r = rows & (box[:, 23] == i); kept = np.isin(box[r, 2], (0, 6) if c >= 5 else (0,)).any()
            R.append(np.median(wc[r], 0)); L.append(float(np.median(box[r, 6:9].max(1)))); K.append(bool(kept))
        out[c] = (np.array(R).reshape(-1, 3), np.array(L), np.array(K, bool))
    return names, out


def ent_match(E, ref):
    """exported centres [n,3] vs reference -> (ref kept, exported, matched, on_ignored)"""
    R, L, K = ref; n = len(E)
    if not n or not len(R): return int(K.sum()), n, 0, 0
    D = np.linalg.norm(E[:, None] - R[None], axis=-1); tol = np.maximum(2.0, 0.5 * L)[None]
    cost = np.where(D <= tol, D - 100.0 * K[None], 1e6); ri, ci = linear_sum_assignment(cost); ok = cost[ri, ci] < 1e5
    return int(K.sum()), n, int((ok & K[ci]).sum()), int((ok & ~K[ci]).sum())


def cmd_sweep(a):
    base = dict(vis_thr=0.5, g0=1.5, g1=0.05, max_age=0, min_len=1, nms=0.0, score_agg="mean"); base.update(json.loads(a.set)); sc = base["static_cls"]; rd = os.path.join(a.run, "raw"); keys = sorted(f[:-4] for f in os.listdir(rd) if f.endswith(".pkl"))
    mt = json.load(open(os.path.join(rd, "_meta.json"))); names = mt["cls"]; C = len(names)
    refs = {}
    for k in keys:
        nm, refs[k] = ref_entities(os.path.join(a.labels, k + ".npz"), C); assert nm == names
    tins = [float(x) for x in a.t_in.split(",")]; rs = [float(x) for x in a.r.split(",")]; mcs = [int(x) for x in a.min_clips.split(",")]; ths = [float(x) for x in a.thr.split(",")]; als = [float(x) for x in a.a.split(",")]
    from multiprocessing import Pool
    res = {}            # (c, t_in, r, alpha, mc, thr) -> [ref, exp, match, onign]
    resf = {}           # same, split into two folds of segments (even / odd index) for the cross-check
    base0 = {}          # c -> counts of the r21 export at each t_in (no merge, out_thr = t_in)
    for t in tins:
        p = dict(base); A = len(p["in_thr"]) - len(sc)
        for nm_ in ("in_thr", "new_thr", "out_thr"): p[nm_] = list(p[nm_][:A]) + [t] * len(sc)
        ot = list(p["out_thr"])
        for c in sc: ot[c] = 0.0
        p0 = dict(p); p0["out_thr"] = ot
        with Pool(a.workers) as pool: trs = pool.starmap(_stitch_one, [(os.path.join(rd, k + ".pkl"), p0) for k in keys])
        for ki, (k, tr) in enumerate(zip(keys, trs)):
            for c in sc:
                tc = [o for o in tr if o["cls"] == c]
                E = np.array([o["pos"][0] for o in tc if o["score"] >= t]).reshape(-1, 3)
                b = base0.setdefault((c, t), np.zeros(4)); b += ent_match(E, refs[k][c])
                for r, al in itertools.product(rs, als):
                    cl = merge_static(tc, c, r * a_scale(names[c]), al)
                    for mc, th in itertools.product(mcs, ths):
                        if th < t: continue
                        E = np.array([x["pos"] for x in cl if x["sup"] >= mc and x["score"] >= th]).reshape(-1, 3)
                        em = ent_match(E, refs[k][c]); v = res.setdefault((c, t, r, al, mc, th), np.zeros(4)); v += em
                        v = resf.setdefault((c, t, r, al, mc, th), np.zeros((2, 4))); v[ki % 2] += em
    f1 = lambda v: (lambda rc, pr: 2 * pr * rc / max(pr + rc, 1e-9))(v[2] / max(v[0], 1), v[2] / max(v[1] - v[3], 1))
    pick = {}; lines = []
    for c in sc:
        b_best = max(((f1(v), k) for k, v in base0.items() if k[0] == c)); bv = base0[b_best[1]]
        cand = [(f1(v), k) for k, v in res.items() if k[0] == c]
        okc = [x for x in cand if res[x[1]][1] <= a.max_ratio * max(res[x[1]][0], 1)]
        if a.objective == "match": best = max(okc, key=lambda x: (res[x[1]][2], x[0])) if okc else min(cand, key=lambda x: res[x[1]][1] / max(res[x[1]][0], 1))      # most matched entities inside the ratio limit
        else: best = max(okc) if okc else min(cand, key=lambda x: res[x[1]][1] / max(res[x[1]][0], 1))
        fb = max(cand); v = res[best[1]]; vf = res[fb[1]]; pick[c] = best[1]
        lines.append(f"{names[c]:14s} ref {int(v[0]):4d} | no merge best-F1 (t {b_best[1][1]}): exp {int(bv[1])} ({bv[1] / max(bv[0], 1):.2f}x) match {int(bv[2])} F1 {b_best[0]:.3f}"
                     f" | merge, ratio<={a.max_ratio}: t_in {best[1][1]} r {best[1][2]} a {best[1][3]} min_clips {best[1][4]} thr {best[1][5]} -> exp {int(v[1])} ({v[1] / max(v[0], 1):.2f}x) match {int(v[2])} F1 {best[0]:.3f}"
                     f" | merge, unconstrained best F1 {fb[0]:.3f} exp {int(vf[1])} match {int(vf[2])} {fb[1][1:]}")
    print("\n".join(lines))
    # cross-check: pick on one half of the segments, count on the other half (both directions summed)
    for c in sc:
        tot = np.zeros(4)
        for fo in (0, 1):
            cand = [(f1(v[fo]), k) for k, v in resf.items() if k[0] == c]; okc = [x for x in cand if resf[x[1]][fo][1] <= a.max_ratio * max(resf[x[1]][fo][0], 1)]
            best = max(okc) if okc else min(cand, key=lambda x: resf[x[1]][fo][1] / max(resf[x[1]][fo][0], 1)); tot += resf[best[1]][1 - fo]
        print(f"XCHECK {names[c]:14s} ref {int(tot[0]):4d} exp {int(tot[1])} ({tot[1] / max(tot[0], 1):.2f}x) match {int(tot[2])} F1 {f1(tot):.3f}")
    out = dict(pick={names[c]: dict(t_in=k[1], r=k[2] * a_scale(names[c]), a=k[3], min_clips=k[4], thr=k[5]) for c, k in pick.items()},
               table={f"{names[k[0]]}|t{k[1]}|r{k[2]}|a{k[3]}|mc{k[4]}|thr{k[5]}": v.tolist() for k, v in res.items()}, base={f"{names[k[0]]}|t{k[1]}": v.tolist() for k, v in base0.items()})
    if a.out: json.dump(out, open(a.out, "w"), indent=1)
    # the --set string of the picked configuration (one in_thr per class is allowed by traj_infer_r21.stitch)
    p = dict(base); A = len(p["in_thr"]) - len(sc); tin = [pick[c][1] for c in sc]
    for nm_ in ("in_thr", "new_thr", "out_thr"): p[nm_] = list(p[nm_][:A]) + tin
    p["smerge"] = dict(r=[0.0] * A + [pick[c][2] * a_scale(names[c]) for c in sc], a=[0.0] * A + [pick[c][3] for c in sc],
                       min_clips=[1] * A + [pick[c][4] for c in sc], thr=[0.0] * A + [pick[c][5] for c in sc])
    print("SET " + json.dumps(p))


BIG = {"building": 4.0, "fence": 2.0, "guardrail": 2.0, "railing": 2.0}


def a_scale(name): return BIG.get(name, 1.0)                   # the swept radius is multiplied for the long / large classes


def _stitch_one(raw, p): return _stitch21(pickle.load(open(raw, "rb")), p)


def cmd_stitch(a):
    from multiprocessing import Pool
    p = dict(in_thr=0.2, new_thr=0.3, out_thr=0.3, vis_thr=0.5, g0=1.5, g1=0.05, max_age=0, min_len=1, nms=0.0, score_agg="mean")
    if a.set: p.update(json.loads(a.set) if not os.path.isfile(a.set) else json.load(open(a.set)))
    rd = os.path.join(a.run, "raw"); keys = sorted(f[:-4] for f in os.listdir(rd) if f.endswith(".pkl"))
    if a.keys: keys = [k for k in keys if k in set(a.keys.split(","))]
    mt = json.load(open(os.path.join(rd, "_meta.json")))
    jobs = [(k, os.path.join(rd, k + ".pkl"), a.labels, os.path.join(a.run, a.name), p, mt.get("cls", TI.A5), mt.get("word", TI.WORD)) for k in keys]
    with Pool(a.workers) as pool: res = pool.map(TI.write_seg, jobs)
    print("STITCH_DONE", a.name, p, "segs", len(res), "tracks", sum(r[1] for r in res), "boxes", sum(r[2] for r in res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("sweep"); w.add_argument("--run", required=True); w.add_argument("--labels", required=True); w.add_argument("--set", required=True); w.add_argument("--out", default="")
    w.add_argument("--t_in", default="0.10,0.15,0.20,0.30"); w.add_argument("--r", default="1.0,2.0,3.0"); w.add_argument("--a", default="0.0,0.5"); w.add_argument("--min_clips", default="1,2,3,4")
    w.add_argument("--thr", default="0.10,0.15,0.20,0.25,0.30,0.40,0.50"); w.add_argument("--max_ratio", type=float, default=1.5); w.add_argument("--objective", default="f1"); w.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("stitch"); s.add_argument("--run", required=True); s.add_argument("--labels", required=True); s.add_argument("--name", required=True)
    s.add_argument("--set", default=""); s.add_argument("--keys", default=""); s.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); dict(sweep=cmd_sweep, stitch=cmd_stitch)[a.cmd](a)

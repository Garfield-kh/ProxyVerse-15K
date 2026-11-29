#!/usr/bin/env python3
"""fast re-scoring of per-frame predictions (A group, merged classes) + track-level metrics.

The reference side is computed ONCE per segment with the scorer's own functions (proxyverse_v2p/eval/eval3d.py imported as a
library, file not modified: load_reference, reference_frame, model-view rule, ignore regions, far rule, frame-0 skip,
oriented side table) and cached; scoring of a prediction directory then reuses the scorer's load_preds / score_class /
merge_acc / metrics, so per-frame numbers must equal the scorer's A-group merged rows (checked in the log by --check).
  build: python -B eval/fasteval.py build --items I --pairs P --ref_col scene_json --oriented_tsv T --far_ign ... --kpred <pred_dir> --cache C
  score: python -B eval/fasteval.py score --cache C --pred_dir D --out out.json [--file pred.json|pred_tracked.json] [--extra_dist 0.5]
"""
import argparse, csv, json, os, pickle, re, sys, time, hashlib
sys.dont_write_bytecode = True
import numpy as np
import proxyverse_v2p.eval.eval3d as E

CRITS = [("iou", 0.25), ("iou", 0.5), ("dist", 1.0), ("dist", 2.0), ("rdist", 0.2)]
TRACK_CRITS = ["dist2", "dist1"]          # criteria with a track summary; score --extra_dist adds its distances to both lists
EDGES = [0.0, 20.0, 40.0]
A_CLS = ["vehicle", "person", "two_wheeler", "cone", "barrier"]
DUP = re.compile(r"(_dup\d+|_d\d+)$")


def set_args(extra):
    a = E.get_args(["--items", "x", "--pred_dir", "x", "--out", "x"] + extra)
    E.ARGS = a; E.GROUPS = json.load(open(a.groups))
    return a


# ------------------------------------------------------------------ build reference cache
def build_seg(job):
    key, ref_path, sha_exp, item, kpred, cache, ext = job
    a = set_args(ext); G = E.GROUPS
    raw = open(ref_path, "rb").read(); sha = hashlib.sha1(raw).hexdigest()
    scene = json.loads(raw)
    if a.oriented_tsv: E.OB.apply(scene, key, sha, a.oriented_tsv)
    targets, ignore_only, occl = E.load_reference(scene, G)
    Wr, Hr = int(scene["width"]), int(scene["height"])
    sframes = {E.frame_index(fr, i): fr for i, fr in enumerate(scene["frames"])}
    lo, hi = int(item["start"]), int(item["start"]) + int(item["n"])
    fidx = [f for f in sorted(sframes) if lo <= f < hi][::a.every]
    if key in set(x for x in a.skip_frame0_keys.split(",") if x): fidx = [f for f in fidx if f != lo]
    far_thr = dict((x.split(":")[0], float(x.split(":")[1])) for x in a.far_ign.split(",") if x).get(key.split("_")[0])
    pf = {int(fr["frame"]): fr for fr in json.load(open(os.path.join(kpred, key, "pred.json")))["frames"]}
    out = dict(key=key, sha_ok=(sha == sha_exp) if sha_exp else None, Wr=Wr, Hr=Hr, far_thr=far_thr, frames=[])
    for f in fidx:
        fr = sframes[f]; K = np.array(fr["K"], float); c2w = np.array(fr["c2w"], float)
        recs, ign_only = E.reference_frame(targets, ignore_only, occl, f, K, c2w, Wr, Hr, a)
        pv = pf.get(f); mk = None
        if pv is not None and not a.no_model_view:
            Km = np.array(pv.get("K_calib") or pv["K_used"], float); Wm, Hm = int(pv["W"]), int(pv["H"]); mk = (Km.tolist(), Wm, Hm)
            M2 = Km @ np.linalg.inv(K)
            if not np.allclose(M2, np.eye(3), atol=1e-6) or (Wm, Hm) != (Wr, Hr):
                for r in recs:
                    if r["reason"] != "kept": continue
                    x1, y1, x2, y2 = r["xyxy"]
                    q = M2 @ np.array([[x1, x2], [y1, y2], [1, 1]], float); q = q[:2] / q[2:]
                    X1, X2 = sorted(q[0]); Y1, Y2 = sorted(q[1])
                    inA = max(0, min(Wm, X2) - max(0, X1)) * max(0, min(Hm, Y2) - max(0, Y1))
                    if inA / max((X2 - X1) * (Y2 - Y1), 1e-9) < a.min_inframe:
                        r["reason"] = "outside_model_view"
                        if inA <= 0: r["xyxy"] = None
        cls = {}
        for r in recs:
            c = E.class_of(r["word"], "merged", G)
            if c not in A_CLS: continue
            e = cls.setdefault(c, dict(G=[], I=[]))
            if r["reason"] == "kept":
                b = r["box"]; e["G"].append(dict(oid=r["oid"], c=b.c, s=b.s, R=b.R, depth=r["depth"]))
            elif r["xyxy"]:
                e["I"].append(list(r["xyxy"]) + [r["reason"]])
        for t in ign_only:
            c = E.class_of(t["word"], "merged", G)
            if c in A_CLS: cls.setdefault(c, dict(G=[], I=[]))["I"].append(list(t["xyxy"]) + ["poly_only_object"])
        out["frames"].append(dict(f=f, K=K, c2w=c2w, mk=mk, cls=cls))
    pickle.dump(out, open(os.path.join(cache, key + ".pkl.tmp"), "wb")); os.replace(os.path.join(cache, key + ".pkl.tmp"), os.path.join(cache, key + ".pkl"))
    return key, len(fidx)


# ------------------------------------------------------------------ score
def score_seg(job):
    key, cache, pred_path, ext = job
    a = set_args(ext); G = E.GROUPS
    C = pickle.load(open(os.path.join(cache, key + ".pkl"), "rb"))
    pf = {int(fr["frame"]): fr for fr in json.load(open(pred_path))["frames"]}
    crits = CRITS
    acc = {c: {E.crit_name(cr): E.new_acc(len(EDGES)) for cr in crits} for c in A_CLS}
    trk = {}      # crit -> cls -> oid -> [(f, tid)]
    ptrk = {}     # (cls, tid) -> dict(n=frames present, m={crit: matched frames})
    kchk = 0
    for fr in C["frames"]:
        f = fr["f"]; pfr = pf.get(f)
        if pfr is not None and fr["mk"] is not None:
            Km = np.array(pfr.get("K_calib") or pfr["K_used"], float)
            if not (np.allclose(Km, np.array(fr["mk"][0]), atol=1e-3) and (int(pfr["W"]), int(pfr["H"])) == (fr["mk"][1], fr["mk"][2])): kchk += 1
        P, _ = E.load_preds(pfr, fr["K"], fr["c2w"], C["Wr"], C["Hr"], G, a)
        if C["far_thr"] is not None:
            for p in P: p["far"] = bool(G["word_to_merged"].get(p["word"]) == "vehicle" and p["dist"] >= C["far_thr"])
        byc = {}
        for p in P:
            c = E.class_of(p["word"], "merged", G)
            if c in A_CLS: byc.setdefault(c, []).append(p)
        for c in A_CLS:
            e = fr["cls"].get(c, dict(G=[], I=[])); Pl = byc.get(c, [])
            Gl = []
            for g in e["G"]:
                b = E.Box3(g["c"], g["s"], g["R"]); Gl.append(dict(oid=g["oid"], word=c, box=b, depth=g["depth"], sem=E.semantic(b)))
            if not Gl and not Pl and not e["I"]: continue
            tl = {}
            sc = E.score_class(Gl, Pl, e["I"], crits, EDGES, tl)
            for n, x in sc.items(): E.merge_acc(acc[c][n], x)
            for p in Pl:
                tid = p.get("track_id")
                if tid is None: continue
                d = ptrk.setdefault((c, int(tid)), dict(n=0, m={}))
                d["n"] += 1
            for cr in crits:
                n = E.crit_name(cr); got = dict(tl.get(n, []))
                for g in Gl:
                    trk.setdefault(n, {}).setdefault(c, {}).setdefault(g["oid"], []).append((f, got.get(g["oid"])))
                for oid, tid in tl.get(n, []):
                    if tid is not None:
                        ptrk[(c, int(tid))]["m"][n] = ptrk[(c, int(tid))]["m"].get(n, 0) + 1
    return dict(key=key, acc=acc, trk=trk, ptrk={f"{c}|{t}": v for (c, t), v in ptrk.items()}, kmismatch=kchk)


def track_summary(results, crit, classes):
    """METRICS_DEF_r20: entities (dup-merged), coverage, switches, fragments, track recall/precision/F1, false tracks"""
    o = dict(entities_raw=0, entities=0, entities_ge10=0, kept=0, matched=0, switches=0, frag=0, n_matched_ent=0, ids_sum=0,
             rec_ok=0, rec_ok_ge10=0, ptracks=0, ptracks_ge10=0, prec_ok_ge10=0, false_tracks=0, false_tracks_ge10=0)
    for r in results:
        main_ids = set()
        for c in classes:
            ent = r["trk"].get(crit, {}).get(c, {})
            o["entities_raw"] += len(ent)
            merged = {}
            for oid, seq in ent.items():
                b = DUP.sub("", oid)
                for f, tid in seq:
                    m = merged.setdefault(b, {})
                    if f not in m or (m[f] is None and tid is not None): m[f] = tid
            for b, m in merged.items():
                seq = sorted(m.items()); nk = len(seq); ids = [t for _, t in seq if t is not None]
                o["entities"] += 1; o["kept"] += nk; o["matched"] += len(ids)
                o["entities_ge10"] += nk >= 10
                o["switches"] += sum(1 for x, y in zip(ids, ids[1:]) if x != y)
                if ids:
                    u = {}
                    for t in ids: u[t] = u.get(t, 0) + 1
                    mt = max(u, key=u.get)
                    o["n_matched_ent"] += 1; o["ids_sum"] += len(u); o["frag"] += len(u) - 1
                    if u[mt] >= 0.5 * nk:
                        o["rec_ok"] += 1; o["rec_ok_ge10"] += nk >= 10
                    main_ids.add((c, mt))
        for kk, v in r["ptrk"].items():
            c, t = kk.split("|"); t = int(t)
            if c not in classes: continue
            o["ptracks"] += 1; ge = v["n"] >= 10; o["ptracks_ge10"] += ge
            fm = v["m"].get(crit, 0) == 0
            o["false_tracks"] += fm; o["false_tracks_ge10"] += fm and ge
            if ge and (c, t) in main_ids: o["prec_ok_ge10"] += 1
    R = o["rec_ok"] / o["entities"] if o["entities"] else float("nan")
    P = o["prec_ok_ge10"] / o["ptracks_ge10"] if o["ptracks_ge10"] else float("nan")
    o.update(coverage=o["matched"] / o["kept"] if o["kept"] else float("nan"), track_recall=R, track_precision=P,
             track_F1=2 * P * R / (P + R) if (P == P and R == R and P + R > 0) else float("nan"),
             switches_per100=100 * o["switches"] / o["matched"] if o["matched"] else float("nan"),
             mean_ids_per_matched_entity=o["ids_sum"] / o["n_matched_ent"] if o["n_matched_ent"] else float("nan"))
    return o


def summarize(results):
    S = dict(per_frame={}, track={})
    for grp, classes in (("vehicle", ["vehicle"]), ("person", ["person"]), ("A", A_CLS)):
        tot = {E.crit_name(cr): E.new_acc(len(EDGES)) for cr in CRITS}
        for r in results:
            for c in classes:
                for n, x in r["acc"][c].items(): E.merge_acc(tot[n], x)
        d = {}
        for n, x in tot.items():
            m = E.metrics(x, EDGES)
            m["abs_depth_err_med"] = float(np.median(np.abs(x["err"]["depth"]))) if x["err"]["depth"] else float("nan")
            m["F1_noign"] = (lambda P, R: 2 * P * R / (P + R) if P + R > 0 else 0.0)(x["tp"] / max(x["pred"], 1), m["R"] if m["R"] == m["R"] else 0)
            d[n] = {k: v for k, v in m.items() if k != "recall_by_depth"}
        S["per_frame"][grp] = d
        S["track"][grp] = {cr: track_summary(results, cr, classes) for cr in TRACK_CRITS}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("--items", default=""); ap.add_argument("--pairs", default=""); ap.add_argument("--ref_col", default="scene_json")
    ap.add_argument("--oriented_tsv", default=""); ap.add_argument("--far_ign", default="waymo:60,nuscenes:40,physai:75")
    ap.add_argument("--skip_frame0_keys", default=""); ap.add_argument("--kpred", default="")
    ap.add_argument("--cache", required=True); ap.add_argument("--pred_dir", default=""); ap.add_argument("--file", default="pred.json")
    ap.add_argument("--out", default=""); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--keys", default="")
    ap.add_argument("--allow_test", action="store_true")
    ap.add_argument("--extra_dist", default="", help="score: extra centre-distance match thresholds in metres, comma separated (e.g. 0.5), added to the "
                    "per-frame criteria and the track summaries; default none = the original criteria (iou 0.25 / 0.5, dist 1 / 2 m, rdist 0.2)")
    a = ap.parse_args()
    global CRITS, TRACK_CRITS
    xd = sorted(set(float(v) for v in a.extra_dist.split(",") if v.strip()) - set(c[1] for c in CRITS if c[0] == "dist"))
    if xd:          # distance criteria kept in ascending order between the iou and the rdist criteria
        dd = sorted(set(c[1] for c in CRITS if c[0] == "dist") | set(xd))
        CRITS = [c for c in CRITS if c[0] == "iou"] + [("dist", x) for x in dd] + [c for c in CRITS if c[0] == "rdist"]
        TRACK_CRITS = TRACK_CRITS + [E.crit_name(("dist", x)) for x in sorted(xd, reverse=True)]
    os.makedirs(a.cache, exist_ok=True)
    cfgp = os.path.join(a.cache, "cache_cfg.json")
    import multiprocessing as mp
    if a.cmd == "build":
        ext = ["--far_ign", a.far_ign, "--skip_frame0_keys", a.skip_frame0_keys, "--oriented_tsv", a.oriented_tsv]
        pairs = {r["seg"]: r for r in csv.DictReader(open(a.pairs), delimiter="\t")}
        items = list(csv.DictReader(open(a.items), delimiter="\t"))
        ks = set(x for x in a.keys.split(",") if x)
        bad = [r["key"] for r in items if (r["split"] in ("test", "test_holdout") or pairs.get(r["key"], {}).get("is_gold") == "1")]
        if bad and not a.allow_test: sys.exit(f"REFUSE: {len(bad)} test entries")
        sha_col = {"gold_scene": "gold_scene_sha1", "scene_json": "scene_sha1"}.get(a.ref_col)
        jobs = [(r["key"], pairs[r["key"]][a.ref_col], pairs[r["key"]].get(sha_col, ""), r, a.kpred, a.cache, ext) for r in items
                if (not ks or r["key"] in ks) and r["key"] in pairs]
        json.dump(dict(ext=ext, items=a.items, pairs=a.pairs, ref_col=a.ref_col, kpred=a.kpred, keys=[j[0] for j in jobs]), open(cfgp, "w"), indent=1)
        with mp.get_context("fork").Pool(a.workers) as pool:
            for k, n in pool.imap_unordered(build_seg, jobs): print("CACHED", k, n, flush=True)
        print("BUILD_DONE", len(jobs), flush=True)
    else:
        cfg = json.load(open(cfgp)); ext = cfg["ext"]
        keys = cfg["keys"] if not a.keys else [k for k in cfg["keys"] if k in set(a.keys.split(","))]
        jobs = [(k, a.cache, os.path.join(a.pred_dir, k, a.file), ext) for k in keys if os.path.isfile(os.path.join(a.pred_dir, k, a.file))]
        miss = [k for k in keys if not os.path.isfile(os.path.join(a.pred_dir, k, a.file))]
        t0 = time.time()
        with mp.get_context("fork").Pool(a.workers) as pool:
            res = list(pool.imap_unordered(score_seg, jobs))
        res.sort(key=lambda r: r["key"])
        S = summarize(res)
        S["meta"] = dict(pred_dir=a.pred_dir, file=a.file, n_seg=len(res), missing=miss, kmismatch_frames=sum(r["kmismatch"] for r in res),
                         secs=round(time.time() - t0, 1), cache=a.cache)
        if a.out:
            json.dump(S, open(a.out, "w"), indent=1)
            pickle.dump(res, open(a.out + ".perseg.pkl", "wb"))
        pf = S["per_frame"]
        for g in ("vehicle", "person", "A"):
            x = pf[g]
            print(f"{g:8s} F1 iou.25 {x['iou0.25']['F1']:.3f} (R {x['iou0.25']['R']:.3f} P {x['iou0.25']['P']:.3f}) | dist1 P {x['dist1']['P']:.3f} R {x['dist1']['R']:.3f} F1 {x['dist1']['F1']:.3f}"
                  f" | rdist.2 F1 {x['rdist0.2']['F1']:.3f} |dz|med(rdist.2) {x['rdist0.2']['abs_depth_err_med']:.2f} (dist2) {x['dist2']['abs_depth_err_med']:.2f}")
        for g in ("vehicle", "person", "A"):
            t = S["track"][g]["dist2"]
            print(f"  track {g:8s} ent {t['entities']} (raw {t['entities_raw']}) cov {t['coverage']:.3f} IDsw {t['switches']} frag {t['frag']} "
                  f"tR {t['track_recall']:.3f} tP {t['track_precision']:.3f} tF1 {t['track_F1']:.3f} ptr {t['ptracks']} ge10 {t['ptracks_ge10']} false {t['false_tracks']}")
        print("SCORE_DONE", len(res), "missing", len(miss), "kmismatch", S["meta"]["kmismatch_frames"], flush=True)


if __name__ == "__main__":
    main()

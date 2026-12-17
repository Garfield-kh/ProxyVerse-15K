
"""eval_far.py (release copy; see the README)"""

import argparse, json, os, sys, time, importlib.util
import numpy as np
P = (__import__('os').environ['V2B_PROJ'])
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "step2"))
import fc_eval as FE
V2 = f"{P}/blockout/gold_seqrun_v20/v2far"
spec = importlib.util.spec_from_file_location("fba", f"{P}/labels/_seqrun_v19/IMPROVE5/item3/far_bld_audit.py"); FBA = importlib.util.module_from_spec(spec); spec.loader.exec_module(FBA)
BINS = [("0-30", 0, 30), ("30-60", 30, 60), ("0-60", 0, 60), ("60-100", 60, 100), ("100+", 100, 1e9)]

def adapter(key):
    import pkg_adapter as PA
    ds, seq = key.split("_", 1)
    PA.ST = f"{V2}/_staging"; PA.OUTDOOR = dict(PA.OUTDOOR, **FE.OUTDOOR)
    return type(f"A_{ds}", (PA.PkgAdapter,), {"ds": ds})(seq)

FE.adapter = adapter
FE.adref = lambda key: f"{V2}/_adref/{key}"

def coverage(key, scenes, stride):
    M = f"{V2}/_staging/{key}/materials"; inst, C, B = FBA.inst_points(M, stride); rows = []
    for u, d in inst.items():
        Xm = np.median(d["X"], 0); rows.append(dict(uid=u, dist=round(float(np.min(np.linalg.norm(C[:, :2] - Xm[:2], axis=1))), 1),
                                                   range_med=round(float(np.median(d["r"])), 1), has_box=d["has_box"], lidar_frac=round(d["lidar_frac"], 3), n_pts=len(d["X"])))
    for nm, S in scenes.items():
        so = FBA.solids(S); sb = [x for x in so if "build" in x[1] or "facade" in x[1] or "wall" in x[1]]
        for row in rows:
            d = inst[row["uid"]]; tol = 1.5 + 0.04 * d["r"]
            for tag, L in (("any", so), ("bld", sb)):
                row[f"{nm}_{tag}"] = round(float((np.min([FBA.dist_obj(d["X"], o) for o, _ in L], axis=0) <= tol).mean()), 3) if L else 0.0
    summ = {}
    for b, lo, hi in BINS:
        R = [r for r in rows if lo <= r["dist"] < hi]; s = dict(n=len(R), has_box=sum(r["has_box"] for r in R))
        for nm in scenes:
            for tag in ("any", "bld"):
                s[f"{nm}_{tag}"] = sum(r[f"{nm}_{tag}"] >= 0.5 for r in R)
        summ[b] = s
    return dict(n_building_label=len(B), n_with_points=len(rows), bins=summ, rows=rows)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--tags", default="old,far"); ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args(); key = a.key; ds = key.split("_")[0]; tags = a.tags.split(","); out = dict(key=key, tags=tags, stride=a.stride, rule=__doc__)
    scenes = {t: json.load(open(f"{V2}/{key}/init_{t}/init_old.json")) for t in tags}
    t0 = time.time(); out["coverage"] = coverage(key, scenes, a.stride); out["secs_cov"] = round(time.time() - t0, 1); print("cov", json.dumps(out["coverage"]["bins"]), flush=True)
    for t, sc in scenes.items():
        t0 = time.time(); r = dict(counts=FE.counts(sc, True)); r["counts"].pop("dup_detail", None)
        r["score"] = FE.score(key, sc, "cpu"); r["ad"] = FE.ad_check(key, sc); r["secs"] = round(time.time() - t0, 1); out[t] = r
        s = r["score"]["final_test"]; s2 = r["score"]["referee"]
        print(t, "final_test err_c %.4f hole %.4f | referee err_c %.4f hole %.4f" % (s["err_c"], s["hole"], s2["err_c"], s2["hole"]),
              {k: r["counts"][k] for k in ("objects", "frag_obj_5cm_1L", "frag_prim_5cm_1L", "dup_objects")}, r["ad"].get("line", ""), r["secs"], flush=True)
    json.dump(out, open(f"{V2}/{key}/eval.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    main()

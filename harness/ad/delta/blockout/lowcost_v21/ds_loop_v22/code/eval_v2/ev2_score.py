

import argparse, hashlib, json, os, sys
os.environ.setdefault("DSL_BLD_FACADE_ONLY", "1")
import numpy as np
D = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{D}/code")
import summ_r4 as SR
VER = "eval_v2.0"
CORE = ["laser", "ad", "photo", "object", "arm_miss"]
GROUND_T = ["gcov", "ghole", "gstack", "gfrag"]
GEOM_T = ["lampconn", "bldstrip", "float", "veg", "frag"]
TOP_T = ["top_iou", "top_dh", "road_break"]
DEF_T = GROUND_T + GEOM_T + TOP_T
ALL_T = CORE + DEF_T

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]

def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None

def arm_missing_matched(PG, PA, thr=2.0, arm=1.0):

    from scipy.optimize import linear_sum_assignment
    if not PG or not PA:
        return dict(n_missing=0, missing=[])
    G = np.array([p[:2] for p in PG], float); A = np.array([p[:2] for p in PA], float)
    Dm = np.linalg.norm(G[:, None] - A[None], axis=2); r, c = linear_sum_assignment(np.where(Dm <= thr, Dm, 1e6))
    miss = [dict(id=PG[i][3], xy=PG[i][:2], arm=PG[i][2], ds_arm=PA[j][2]) for i, j in zip(r, c) if Dm[i, j] <= thr and PG[i][2] >= arm and PA[j][2] < arm]
    return dict(n_missing=len(miss), missing=miss)

def x_of(raw, side, frag_ds, frag_g2):

    geo = raw["geo"] if side == "ds" else raw["geo_g2"]
    X = {}
    if side == "ds":
        X["gcov"] = 2.0 * raw["gcov"]["mean"] + 1.0 * raw["gcov"]["p95"]
        X["ghole"] = raw["ghole"]["area20_m2"]
        iou = [v if v is not None else 1.0 for v in raw["top_iou"].values()]
        X["top_iou"] = float(np.mean([1 - v for v in iou]))
        X["top_dh"] = raw["top_dh"]["frac_gt1"]
        X["road_break"] = raw["road_break"]["n"]
        X["arm_miss"] = arm_missing_matched(raw["geo_g2"]["poles"], raw["geo"]["poles"])["n_missing"]
    else:
        for k in ("gcov", "ghole", "top_iou", "top_dh", "road_break", "arm_miss"):
            X[k] = 0.0
    X["gstack"] = geo["gstack"]["area_m2"]; X["gfrag"] = geo["gfrag"]["n"]; X["lampconn"] = geo["lampconn"]["n"]
    X["bldstrip"] = geo["bldstrip"]["score"]; X["float"] = geo["float"]["n"]
    X["veg"] = 0.1 * geo["veg"]["n_untmpl"] + 0.25 * geo["veg"]["n_env"]
    X["frag"] = (frag_ds if side == "ds" else frag_g2) or 0
    return X

def ndef_of(raw, side, frag):
    geo = raw["geo"] if side == "ds" else raw["geo_g2"]; b = geo["bldstrip"]
    n = dict(gcov_bad=(raw["gcov"]["n_bad10"] if side == "ds" else 0), ghole=(raw["ghole"]["n20"] if side == "ds" else 0), gstack=geo["gstack"]["n"],
             gfrag=geo["gfrag"]["n"], lampconn=geo["lampconn"]["n"], bld=b["n_vstrip"] + b["n_hstrip"] + b.get("n_hband", 0) + b["n_comb"] + b["n_stair"], float=geo["float"]["n"],
             veg=geo["veg"]["n_untmpl"] + geo["veg"]["n_env"], frag=frag or 0, road_break=(raw["road_break"]["n"] if side == "ds" else 0))
    return n

def score_one(key, raw, ns, oldarm, W):
    SR.NS = "_g2"; G = SR.row(key, "gold")
    SR.NS = ns; r = SR.row(key, oldarm); SR.NS = "_g2"
    old = SR.gap(r, G) if r and G else None
    T = {}
    if old:
        for k in ("laser", "ad", "photo", "object"):
            T[k] = old.get(k, 0.0)
    fds, fg2 = (r or {}).get("frag"), (G or {}).get("frag")
    xd, xg = x_of(raw, "ds", fds, fg2), x_of(raw, "g2", fds, fg2)
    for k in DEF_T + ["arm_miss"]:
        w = W[k]; T[k] = round(min(w["cap"], w["w"] * max(0.0, xd[k] - xg[k]) / w["unit"]), 4)
    core = sum(T.get(k, 0.0) for k in CORE) if old else None
    gap2 = round(core + sum(T[k] for k in DEF_T), 4) if old else None
    nd, ng = ndef_of(raw, "ds", fds), ndef_of(raw, "g2", fg2)
    ex = {k: max(0, nd[k] - ng[k]) for k in nd}
    return dict(gap_old=(old or {}).get("total"), gap_old_terms=old, gap_v2=gap2, gap_core=(round(core, 4) if core is not None else None),
                def_ground=round(sum(T[k] for k in GROUND_T), 4), def_geom=round(sum(T[k] for k in GEOM_T), 4), def_top=round(sum(T[k] for k in TOP_T), 4),
                terms=T, x_ds=xd, x_g2=xg, ndef_ds=nd, ndef_g2=ng, ndef_excess=ex, n_def=int(sum(ex.values())), n_def_abs=int(sum(nd.values())))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--keys", required=True); ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--weights", default=f"{HERE}/weights_v2.0.json"); ap.add_argument("--out"); ap.add_argument("--md"); ap.add_argument("--write", action="store_true")
    a = ap.parse_args(); W = json.load(open(a.weights))["terms"]
    keys = open(a.keys).read().split(); arms = []
    for s in a.arm:
        lab, rest = s.split("=", 1); raw, ns, old = rest.split(":"); arms.append((lab, raw, ns, old))
    st = dict(eval_version=VER, sha_raw=sha(f"{HERE}/ev2_raw.py"), sha_score=sha(os.path.abspath(__file__)), sha_weights=sha(a.weights))
    res = {}
    for k in keys:
        res[k] = {}
        for lab, rawn, ns, old in arms:
            raw = jl(f"{D}/eval_v2/raw/{k}/{rawn}.json")
            if not raw:
                continue
            s = score_one(k, raw, ns, old, W)
            s.update(key=k, arm=lab, raw=rawn, ns=ns, old_arm=old, ds=raw["ds"], ds_mtime=raw["ds_mtime"], g2=raw["g2"], g2_mtime=raw["g2_mtime"],
                     gf_status=raw.get("gf_status"), raw_code_sha=raw.get("code_sha"), **st)
            res[k][lab] = s
            if a.write:
                os.makedirs(f"{D}/eval_v2/{k}", exist_ok=True); out = f"{D}/eval_v2/{k}/{lab}.json"
                if os.path.exists(out):
                    os.replace(out, out + ".prev")
                json.dump(s, open(out, "w"), indent=1, default=float)

    S = {}
    for lab, *_ in arms:
        for grp, pre in (("all", ""), ("waymo", "waymo"), ("nuscenes", "nuscenes")):
            R = [res[k][lab] for k in keys if lab in res[k] and res[k][lab]["gap_v2"] is not None and k.startswith(pre)]
            if not R:
                continue
            m = lambda f: round(float(np.mean([f(r) for r in R])), 4)
            S.setdefault(lab, {})[grp] = dict(n=len(R), gap_old=m(lambda r: r["gap_old"]), gap_v2=m(lambda r: r["gap_v2"]), gap_core=m(lambda r: r["gap_core"]),
                                             def_ground=m(lambda r: r["def_ground"]), def_geom=m(lambda r: r["def_geom"]), def_top=m(lambda r: r["def_top"]),
                                             terms={t: m(lambda r, t=t: r["terms"].get(t, 0.0)) for t in ALL_T}, n_def=int(sum(r["n_def"] for r in R)),
                                             n_def_abs=int(sum(r["n_def_abs"] for r in R)), keys=[r["key"] for r in R],
                                             ndef_items={i: int(sum(r["ndef_excess"][i] for r in R)) for i in R[0]["ndef_excess"]})
    out = dict(**st, arms=[x[0] for x in arms], keys=keys, agg=S, scenes=res)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, default=float)
    for lab in S:
        for grp, s in S[lab].items():
            print(f"{lab:10s} {grp:8s} n={s['n']:2d} old {s['gap_old']:.3f} v2 {s['gap_v2']:.3f} core {s['gap_core']:.3f} gnd {s['def_ground']:.3f} geom {s['def_geom']:.3f} top {s['def_top']:.3f} Ndef {s['n_def']}")
    return out

if __name__ == "__main__":
    main()

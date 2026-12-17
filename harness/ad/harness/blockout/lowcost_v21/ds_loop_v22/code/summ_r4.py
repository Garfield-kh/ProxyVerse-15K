

import argparse, json, os, sys
import numpy as np
D = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22")
NS = os.environ.get("DSL_NS", "")
FO = os.environ.get("DSL_BLD_FACADE_ONLY", "0") == "1"
FO_WARN = set()

def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None

def f1(r, p):
    return 0.0 if (r or 0) + (p or 0) == 0 else 2 * r * p / (r + p)

def row(key, arm):
    e = (jl(f"{D}/eval{NS}/{key}.json") or {}).get(arm); s = (jl(f"{D}/shape{NS}/{key}.json") or {}).get(arm)
    o = jl(f"{D}/obj{NS}/{key}/{arm}.json")
    if FO and o is not None and not o.get("bld_facade_only") and (key, arm) not in FO_WARN:
        FO_WARN.add((key, arm)); print(f"WARN DSL_BLD_FACADE_ONLY=1 but obj{NS}/{key}/{arm}.json was scored without it", file=sys.stderr)
    g = jl(f"{D}/regression15/{key}/{arm}.json") or jl(f"{D}/regression/{key}/{arm}.json")
    if e is None and o is None:
        return None
    r = dict(key=key, arm=arm)
    if e:
        ft = (e.get("score") or {}).get("final_test") or {}
        r.update(err_c=ft.get("err_c"), hole=ft.get("hole"), frag=(e.get("counts") or {}).get("frag_obj_5cm_1L"))
        ps = dict((e.get("ad") or {}).get("pass") or {}); ps["f"] = (e.get("flat") or {}).get("pass_", ps.get("f"))
        r["ad"] = {k: ps.get(k) for k in "abcdef"}
    if s:
        r.update({k: s.get(k) for k in ("sky_iou", "over_sky", "skyline_px", "pole_rec_nl", "veg_rec_nl", "bld_rec_nl")})
    if o:
        P, T, B, V = o["poles"], o["trees"], o["bld"], o.get("veg", {})
        r.update(pole_n=(P["n_gold"], P["n_cand"], P["n_match"]), pole_f1=round(f1(P["recall"], P["precision"]), 3), pole_dtop=P["dtop_med"],
                 arm=(P["gold_with_arm"], P["cand_with_arm"], P["arm_recall"]), tree_n=(T["n_gold"], T["n_cand"], T["n_match"]),
                 tree_f1=round(f1(T["recall"], T["precision"]), 3), tree_dtop=T["dtop_med"], crown=T["crown_ratio_med"], tree10=(T["n_gold_gt10m"], T["n_cand_gt10m"]),
                 bld_near_f1=round(f1(B["near"]["recall"], B["near"]["precision"]), 3), bld_far_f1=round(f1(B["far"]["recall"], B["far"]["precision"]), 3),
                 bld_cells=(B["near"]["cells_gold"], B["far"]["cells_gold"]), veg_prec=(V.get("near") or {}).get("precision"),
                 bld_near_dh=B["near"].get("dh_med"), tree_ratio=(round(T["n_cand"] / T["n_gold"], 3) if T["n_gold"] >= 3 else None))
    if g:
        ch = g.get("checks") or {}
        r["reg_fail"] = sorted(k for k, v in ch.items() if isinstance(v, dict) and v.get("status") == "fail")
    return r

def gap(r, G):
    if not r or not G or r.get("err_c") is None or G.get("err_c") is None:
        return None
    t = dict(laser=max(0, r["err_c"] / G["err_c"] - 1) + 0.5 * max(0, (r["hole"] or 0) - (G["hole"] or 0)) / 0.01)
    t["ad"] = 0.25 * sum(1 for k in "abcdef" if G["ad"].get(k) and not r["ad"].get(k))
    t["frag"] = 0.25 if (r.get("frag") or 0) > 0 else 0.0
    if r.get("sky_iou") is not None and G.get("sky_iou") is not None:
        t["photo"] = 2 * max(0, G["sky_iou"] - r["sky_iou"]) + 0.2 * max(0, (r["over_sky"] or 0) - (G["over_sky"] or 0)) +\
            float(np.mean([max(0, (G[k] or 0) - (r[k] or 0)) for k in ("pole_rec_nl", "veg_rec_nl", "bld_rec_nl")]))
    ob = []
    if "pole_n" in r:
        if r["pole_n"][0] >= 3: ob.append(1 - r["pole_f1"])
        if r["tree_n"][0] >= 3: ob.append(1 - r["tree_f1"])
        if r["bld_cells"][0] >= 20: ob.append(1 - r["bld_near_f1"])
        if r["bld_cells"][1] >= 20: ob.append(1 - r["bld_far_f1"])
    t["object"] = float(np.mean(ob)) if ob else 0.0
    t["total"] = round(sum(t.values()), 4)
    return {k: round(v, 4) for k, v in t.items()}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", required=True); ap.add_argument("--group", default="opt")
    ap.add_argument("--out"); ap.add_argument("--md"); ap.add_argument("--common", action="store_true"); a = ap.parse_args()
    keys = open(f"{D}/{a.group}_keys.txt").read().split() if os.path.exists(f"{D}/{a.group}_keys.txt") else open(a.group).read().split()
    arms = a.arms.split(","); res = {}; agg = {x: [] for x in arms}
    for k in keys:
        G = row(k, "gold"); res[k] = {"gold": G}
        for x in arms:
            if x == "gold":
                continue
            r = row(k, x)
            if r:
                r["gap"] = gap(r, G); res[k][x] = r
                if r["gap"]:
                    agg[x].append(r)
    if a.common:
        ks = set.intersection(*[{r["key"] for r in agg[x]} for x in arms if x != "gold" and agg.get(x)])
        agg = {x: [r for r in R if r["key"] in ks] for x, R in agg.items()}
    S = {}
    for x in arms:
        R = agg.get(x) or []
        if not R:
            continue
        keys_x = [r["key"] for r in R]
        def m(f, rows=R):
            v = [r[f] for r in rows if r.get(f) is not None]; return round(float(np.mean(v)), 4) if v else None
        G_ = [res[k]["gold"] for k in keys_x]
        S[x] = dict(n=len(R), gap_total=round(float(np.mean([r["gap"]["total"] for r in R])), 4),
                    gap_terms={t: round(float(np.mean([r["gap"].get(t, 0) for r in R])), 4) for t in ("laser", "ad", "frag", "photo", "object")},
                    err_c=m("err_c"), err_c_gold=m("err_c", G_), hole=m("hole"), hole_gold=m("hole", G_),
                    ad_allpass=sum(all(r["ad"].get(k) for k in "abcdef") for r in R), ad_allpass_gold=sum(all(g["ad"].get(k) for k in "abcdef") for g in G_),
                    frag_scenes=sum((r.get("frag") or 0) > 0 for r in R), sky_iou=m("sky_iou"), sky_iou_gold=m("sky_iou", G_), over_sky=m("over_sky"), over_sky_gold=m("over_sky", G_),
                    pole_f1=m("pole_f1"), tree_f1=m("tree_f1"), bld_near_f1=m("bld_near_f1"), bld_far_f1=m("bld_far_f1"),
                    pole_dtop=m("pole_dtop"), tree_dtop=m("tree_dtop"), crown=m("crown"), keys=keys_x,
                    frag_total=int(sum(r.get("frag") or 0 for r in R)), bld_near_dh=m("bld_near_dh"),
                    bld_near_absdh=(round(float(np.mean([abs(r["bld_near_dh"]) for r in R if r.get("bld_near_dh") is not None])), 3) if any(r.get("bld_near_dh") is not None for r in R) else None),
                    tree_ratio_med=(round(float(np.median([r["tree_ratio"] for r in R if r.get("tree_ratio")])), 3) if any(r.get("tree_ratio") for r in R) else None),
                    tree_ratio_gt2=sum(1 for r in R if (r.get("tree_ratio") or 0) > 2))
    out = dict(arms=arms, group=a.group, agg=S, scenes=res)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(f"{'arm':8s} {'n':>3s} {'GAP':>6s} {'laser':>6s} {'ad':>5s} {'frag':>5s} {'photo':>6s} {'obj':>5s} | {'err_c':>6s}/{'gold':<6s} AD-all {'sky':>5s}/{'gold':<5s} {'oversky':>7s} | poleF1 treeF1 bldN bldF dtopP dtopT crown")
    for x, s in S.items():
        t = s["gap_terms"]
        print(f"{x:8s} {s['n']:3d} {s['gap_total']:6.3f} {t['laser']:6.3f} {t['ad']:5.2f} {t['frag']:5.2f} {t['photo']:6.3f} {t['object']:5.3f} | {s['err_c']:.4f}/{s['err_c_gold']:.4f} "
              f"{s['ad_allpass']:2d}/{s['ad_allpass_gold']:<2d} {s['sky_iou'] or 0:.3f}/{s['sky_iou_gold'] or 0:.3f} {s['over_sky'] or 0:7.2f} | {s['pole_f1']} {s['tree_f1']} {s['bld_near_f1']} {s['bld_far_f1']} {s['pole_dtop']} {s['tree_dtop']} {s['crown']}")
    if a.md:
        L = ["| key | arm | GAP | err_c (gold) | hole | AD | frag | sky_iou (gold) | over_sky | pole n g/c/m | arm g/c/rec | tree n g/c/m | tree>10m g/c | crown | bld F1 near/far | reg fails |", "|" + "---|" * 16]
        for k in keys:
            G = res[k]["gold"]
            for x in arms:
                r = res[k].get(x) if x != "gold" else None
                if not r:
                    continue
                L.append(f"| {k[:24]} | {x} | {(r.get('gap') or {}).get('total')} | {r.get('err_c')} ({(G or {}).get('err_c')}) | {r.get('hole')} | "
                         f"{''.join(c if r['ad'].get(c) else '-' for c in 'abcdef') if r.get('ad') else ''} | {r.get('frag')} | {r.get('sky_iou')} ({(G or {}).get('sky_iou')}) | {r.get('over_sky')} | "
                         f"{r.get('pole_n')} | {r.get('arm')} | {r.get('tree_n')} | {r.get('tree10')} | {r.get('crown')} | {r.get('bld_near_f1')}/{r.get('bld_far_f1')} | {','.join(r.get('reg_fail') or [])} |")
        open(a.md, "w").write("\n".join(L) + "\n")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""test-set table (outdoor test60 / indoor unseen43, reference = gold) of one or more run dirs of scripts/test_oi_gpu.sh + scripts/test_oi_cpu.sh. Read only.
Columns as RESULT_R58.md table 2 (+ B):
  A rows_<dom>.tsv (valmix_r32 label_dist, 2 m: R = field 10, P = field 11), F1 = 2PR/(P+R) computed here, score thr 0.25
  B traj_ev_<dom>.json track[g]["dist2"] (fasteval_r20 track F1 / ID switches; reference cache from the test labels)
  C geval_<dom>.json summary.all (acc, IoU per class, median height error of the head)
  D evald_<dom>/evald.json rows <dom>:pred (IoU on valid cells, P / R with 1 cell tolerance)
usage: python -B scripts/tab_test_oi.py <S1> [<S2> ...]      -> prints JSON per run; writes <S>/TAB.json and <S>/TAB.md for each run"""
import json, os, sys
f1 = lambda r, p: round(2 * r * p / (r + p), 3) if r + p > 0 else 0.0
CLS = {"outdoor": ("vehicle", "person", "building", "tree"), "indoor": ("person", "wall", "storage", "seat", "table", "bed", "door", "window", "appliance")}


def rows(p):
    out = {}
    for l in open(p):
        f = l.rstrip("\n").split("\t")
        if f[3] == "0.25": out[f[5]] = f
    return out


def one(S):
    out = {"run_dir": S}
    for dom in ("outdoor", "indoor"):
        try:
            a = rows(S + "/rows_%s.tsv" % dom)
            out[dom + "_A"] = {c: dict(n_gt=int(a[c][6]), n_pred=int(a[c][7]), R=round(float(a[c][10]), 3), P=round(float(a[c][11]), 3), F1=f1(float(a[c][10]), float(a[c][11]))) for c in CLS[dom] if c in a}
            vm = json.load(open(S + "/valmix_%s.json" % dom)); out[dom + "_A_segments"] = vm["segments"]; out[dom + "_A_frames"] = vm["frames"]
        except Exception as ex: out[dom + "_A"] = "missing: %r" % ex
        try:
            t = json.load(open(S + "/traj_ev_%s.json" % dom))
            out[dom + "_B"] = {g: dict(track_F1=round(t["track"][g]["dist2"]["track_F1"], 3), track_R=round(t["track"][g]["dist2"]["track_recall"], 3), track_P=round(t["track"][g]["dist2"]["track_precision"], 3),
                                       IDsw=t["track"][g]["dist2"]["switches"], entities=t["track"][g]["dist2"]["entities"], ptracks=t["track"][g]["dist2"]["ptracks"])
                               for g in ("A", "vehicle", "person") if g in t["track"]}
            out[dom + "_B_segments"] = t["meta"]["n_seg"]; out[dom + "_B_missing"] = t["meta"]["missing"]
        except Exception as ex: out[dom + "_B"] = "missing: %r" % ex
        try:
            g = json.load(open(S + "/geval_%s.json" % dom)); s = g["summary"]["all"]
            out[dom + "_C"] = dict(acc=s["acc"], iou=s["iou"], h_med=s["h_abs_med_head"], h_p90=s["h_abs_p90_head"], segments=len(g.get("segments") or []))
        except Exception as ex: out[dom + "_C"] = "missing: %r" % ex
        try:
            e = json.load(open(S + "/evald_%s/evald.json" % dom)); pr = e["rows"][dom + ":pred"]
            out[dom + "_D"] = dict(step=e.get("step"), segments=e.get("segments"), clips=pr["clips"], **{c: dict(iou=round(pr[c]["iou"], 3), P=round(pr[c]["p_tol"], 2), R=round(pr[c]["r_tol"], 2), gt_cells=pr[c]["gt_cells"]) for c in ("building", "wall", "fence")})
        except Exception as ex: out[dom + "_D"] = "missing: %r" % ex
    return out


def md(o):
    g = lambda d, *k: (lambda x: x)(_get(o, d, *k))
    L = ["| domain / metric | value |", "|---|---|"]
    def A(dom, c, f1_=True):
        x = o.get(dom + "_A", {})
        if not isinstance(x, dict) or c not in x: return "-"
        x = x[c]; return "%.3f / %.3f%s (%d reference)" % (x["R"], x["P"], " (F1 %.3f)" % x["F1"] if f1_ else "", x["n_gt"])
    def B(dom, c):
        x = o.get(dom + "_B", {})
        if not isinstance(x, dict) or c not in x: return "-"
        x = x[c]; return "%.3f (ID switches %d; reference entities %d)" % (x["track_F1"], x["IDsw"], x["entities"])
    def C(dom, names):
        x = o.get(dom + "_C")
        if not isinstance(x, dict): return "-"
        return "%.3f; %s; %.3f m" % (x["acc"], " / ".join("%.3f" % x["iou"][n] for n in names), x["h_med"])
    def Dd(dom, c, pr=True):
        x = o.get(dom + "_D")
        if not isinstance(x, dict): return "-"
        y = x[c]; return "%.3f (%s)" % (y["iou"], ("%.2f / %.2f" % (y["P"], y["R"])) if pr else "%.2f" % y["R"])
    L += ["| outdoor A vehicle R / P (F1) | %s |" % A("outdoor", "vehicle"), "| outdoor A person R / P (F1) | %s |" % A("outdoor", "person"), "| outdoor A building R / P | %s |" % A("outdoor", "building", False),
          "| outdoor B track F1 all / vehicle / person | %s / %s / %s |" % (B("outdoor", "A"), B("outdoor", "vehicle"), B("outdoor", "person")),
          "| outdoor C accuracy; road / sidewalk / terrain IoU; median height error | %s |" % C("outdoor", ("road", "sidewalk", "terrain")),
          "| outdoor D building IoU (P / R); wall IoU (R); fence IoU (R) | %s; %s; %s |" % (Dd("outdoor", "building"), Dd("outdoor", "wall", False), Dd("outdoor", "fence", False))]
    L += ["| indoor A person R / P (F1) | %s |" % A("indoor", "person")] + ["| indoor A %s R / P | %s |" % (c, A("indoor", c, False)) for c in CLS["indoor"][1:]]
    L += ["| indoor B person track F1 | %s |" % B("indoor", "person"), "| indoor C accuracy; floor IoU; median height error | %s |" % C("indoor", ("floor",)), "| indoor D wall IoU (P / R) | %s |" % Dd("indoor", "wall")]
    return "\n".join(L) + "\n"


def _get(o, *k):
    for x in k: o = o[x]
    return o


if __name__ == "__main__":
    for S in sys.argv[1:]:
        o = one(S.rstrip("/")); json.dump(o, open(S + "/TAB.json", "w"), indent=1); open(S + "/TAB.md", "w").write(md(o)); print(json.dumps(o, ensure_ascii=False))

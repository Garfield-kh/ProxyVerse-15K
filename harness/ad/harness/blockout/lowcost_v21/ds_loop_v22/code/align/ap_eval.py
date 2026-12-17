#!/usr/bin/env python
"""align_post copy of fix_all_v2_v21/eval_v2.py: identical computation (eval_fa: counts, score err_c (cpu), AD a-g + t, people,
edge wobble), scene and output path are arguments.  Then the summarize_fa.g() row (err_c, ad_pass, side_iou_1m ...) is added as 'row'.
  python ap_eval.py --key KEY --scene SCENE --out JSON [--edges EDGES_JSON]"""
import argparse, json, os, sys, time
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/fix_all_v21'))
import eval_fa as EF
import gf_common as C
ITEMS = "abcdefgt"
src = open((os.environ["V2B_PROJ"] + '/code/blockout_gold/fix_all_v21/summarize_fa.py')).read()
ns = {"ITEMS": ITEMS}; exec(src[src.index("def g(r):"):src.index("rows = []")], ns); g = ns["g"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--edges"); a = ap.parse_args(); k = a.key; t0 = time.time(); p = a.scene
    sc = json.load(open(p)); EH, A2 = EF.EH, EF.A2
    r = dict(key=k, scene=p, counts=EH.FE.counts(sc, True)); r["counts"].pop("dup_detail", None)
    r["score"] = EH.FE.score(k, sc, "cpu")
    ad = A2.ADCheck(EH.FE.adref(k)); ad.set_init({"objects": []}); res, _ = ad.check(json.loads(json.dumps(sc)))
    r["ad_text"] = ad.text(res); r["ad_line"] = ad.line(res)
    keep = {kk: v for kk, v in res.items() if not isinstance(v, (list, dict)) or kk in ("pass", "gq")}
    keep["tree"] = {kk: v for kk, v in (res.get("tree") or {}).items() if not isinstance(v, (list, dict)) or kk in ("counts",)}
    r["ad"] = keep; r["people"] = EH.people_check(sc); r["people_all"] = EF.RL.measure(sc)
    E = C.jl(a.edges) if a.edges else None
    if E and E.get("edges"):
        r["edges"] = EF.gq_edges.check(sc, E["edges"], E["outward"], C.cam_path(sc)[:, :2])
    r["secs"] = round(time.time() - t0, 1)
    r = json.loads(json.dumps(r, default=float)); r["row"] = g(r)
    json.dump(r, open(a.out, "w"), indent=1, default=float)
    ft = r["score"]["final_test"]; print(k, "err_c", ft.get("err_c"), "hole", ft.get("hole"), r["ad_line"], r["secs"], "s", flush=True)


if __name__ == "__main__":
    main()

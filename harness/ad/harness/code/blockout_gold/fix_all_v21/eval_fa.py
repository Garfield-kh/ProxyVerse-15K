#!/usr/bin/env python
"""fix_all_v21 before / after evaluation, existing checks unchanged except the AD (a) sidewalk rule:
  metrics : eval_h (hd/eval_h.py, people drawn like the page): fc_eval.counts / score (err_c, absrel, hole; final_test + referee)
  blk ad  : ad_check2.ADCheck + ad_flat (f) + ad_ground (g, t, and (a) sidewalk with the 1 m error band; old plain-IoU (a) kept as a_old)
            = exactly what blk ad runs on the teacher server (blk_srv_far.py); the blk ad text is stored as ad_text
  people  : eval_h.people_check (posed people) + reland.measure (every person-frame: lowest point - topmost ground under it)
  edges   : gq_edges (sidewalk / curb outline wobble vs the road edge line, edges.json of stage g)
  python eval_fa.py --key KEY --tag before|after   -> fix_all_v21/<key>/eval_<tag>.json"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
HD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/v2far/hd')
GF = (os.environ["V2B_PROJ"] + '/code/blockout_gold/ground_fix_v21')
sys.path.insert(0, HD); sys.path.insert(0, GF); sys.path.insert(0, HERE)
import eval_h as EH
import ad_check2 as A2
import ad_flat, ad_ground
ad_flat.install(A2); ad_ground.install(A2)
import gf_common as C
import gq_edges
import reland as RL
O = f"{C.G0}/fix_all_v21"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--scene")
    a = ap.parse_args(); key = a.key; D = f"{O}/{key}"; t0 = time.time()
    p = a.scene or (C.delivered(key) if a.tag == "before" else f"{D}/scene.json"); sc = json.load(open(p))
    r = dict(key=key, tag=a.tag, scene=p, counts=EH.FE.counts(sc, True)); r["counts"].pop("dup_detail", None)
    r["score"] = EH.FE.score(key, sc, "cpu")
    ad = A2.ADCheck(EH.FE.adref(key)); ad.set_init({"objects": []}); res, _ = ad.check(json.loads(json.dumps(sc)))
    r["ad_text"] = ad.text(res); r["ad_line"] = ad.line(res)
    keep = {k: v for k, v in res.items() if not isinstance(v, (list, dict)) or k in ("pass", "gq")}
    keep["tree"] = {k: v for k, v in (res.get("tree") or {}).items() if not isinstance(v, (list, dict)) or k in ("counts",)}
    r["ad"] = keep
    r["people"] = EH.people_check(sc); r["people_all"] = RL.measure(sc)
    E = C.jl(f"{D}/g/edges.json")
    if E and E.get("edges"):
        r["edges"] = gq_edges.check(sc, E["edges"], E["outward"], C.cam_path(sc)[:, :2])
    r["secs"] = round(time.time() - t0, 1)
    json.dump(r, open(f"{D}/eval_{a.tag}.json", "w"), indent=1, default=float)
    ft = r["score"]["final_test"]
    print(key, a.tag, "err_c", ft.get("err_c"), "hole", ft.get("hole"), r["ad_line"], r["people_all"], r["secs"], "s", flush=True)


if __name__ == "__main__":
    main()

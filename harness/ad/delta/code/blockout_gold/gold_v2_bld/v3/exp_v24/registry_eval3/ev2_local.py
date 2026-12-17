

import json, os, sys, shutil
ROOT = sys.argv.pop(1)
D0 = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22")
sys.path.insert(0, f"{D0}/code/eval_v2"); sys.path.insert(0, f"{D0}/code")
os.makedirs(ROOT, exist_ok=True)
if not os.path.exists(f"{ROOT}/gold121_g2.json"):
    shutil.copy2(f"{D0}/gold121_g2.json", f"{ROOT}/gold121_g2.json")
import ev2_raw as E2
E2.D = ROOT
import ev2_score as ES
W = json.load(open(f"{D0}/code/eval_v2/weights_v2.0.json"))["terms"]

def score_raw(raw):
    xd, xg = ES.x_of(raw, "ds", 0, 0), ES.x_of(raw, "g2", 0, 0)
    T = {}
    for k in ES.DEF_T + ["arm_miss"]:
        w = W[k]; T[k] = round(min(w["cap"], w["w"] * max(0.0, xd[k] - xg[k]) / w["unit"]), 4)
    return dict(gap_v2_def=round(sum(T.values()), 4), terms=T, note="GAP_v2 defect part only (no GAP_core: laser/photo/AD/object)")

if __name__ == "__main__":
    if sys.argv[1:2] == ["--score"]:
        for f in sys.argv[2:]:
            r = json.load(open(f)); print(f, json.dumps(score_raw(r)))
    else:
        E2.main()

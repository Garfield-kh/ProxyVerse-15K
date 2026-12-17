#!/usr/bin/env python
"""lamp_x.py KEY SCENE -> one json line.  Lamp heads / arms must connect to the pole (USER_DEFECTS #15/#16/#31).
Source 1: gold FINAL121_v2 modules/m_lamp_attach.detect (MOUNT_FLOAT, lamp part of registry w3_vlt).
Source 2: object_tmpl/lightfix_v24/fix_lights.analyze_s (= same rule as lightfix scan.py: head/arm connected to the pole <= 0.10 m, pole base grounded <= 0.20 m, render template aliasing).
Imported unchanged; detectors not modified."""
import sys, json, os, collections
key, p = sys.argv[1:3]; sc = json.load(open(p)); out = dict(key=key)
W1 = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
LF = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/object_tmpl/lightfix_v24')
try:
    sys.path.insert(0, W1); cwd = os.getcwd(); os.chdir(W1)
    import m_lamp_attach as LA
    h, _ = LA.detect(sc); out["MOUNT_FLOAT"] = len(h); out["mount_items"] = [(x["id"], x["kind"]) for x in h][:20]
    os.chdir(cwd)
except Exception as e:
    out["MOUNT_FLOAT"] = None; out["mount_err"] = repr(e)[:300]
try:
    sys.path.insert(0, LF); os.chdir(LF)
    from fix_lights import analyze_s
    r = analyze_s(sc); k = collections.Counter(v["kind"] for v in r["viol"])
    out["LIGHTFIX"] = len(r["viol"]); out["LIGHTFIX_ent"] = len({v["id"] for v in r["viol"]}); out["lightfix_kinds"] = dict(k)
    out["LIGHTFIX_conn"] = sum(n for kk, n in k.items() if kk in ("floating_arm", "floating_head"))
    out["lightfix_items"] = [(v["id"], v["kind"]) for v in r["viol"]][:20]
except Exception as e:
    out["LIGHTFIX"] = None; out["lightfix_err"] = repr(e)[:300]
print(json.dumps(out, default=str))

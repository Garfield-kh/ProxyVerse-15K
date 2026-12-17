#!/usr/bin/env python
"""probe_gt2.py (GATE-DS GT2): registry probe on the scene's OWN frames / grid / Z (LiDAR ground, own ground fill) -- no gold
reference for any key -- with the gold-geometry detectors replaced by dsev_gt2 (DS evidence).  Frozen probe.py / detectors untouched.
  python probe_gt2.py --scene PATH --out OUT.json [--nosky] [--det a,b]"""
import argparse, json, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dsev_gt2 as EV
import probe as PR

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--det", default=""); ap.add_argument("--nosky", action="store_true"); ap.add_argument("--key", default="")
    a = ap.parse_args()
    dets = [d for d in a.det.split(",") if d] or None
    res, ctx, _ = PR.run(a.scene, dets, ref="none", nosky=a.nosky, key=a.key or None)
    for name, fn in EV.REPLACE.items():
        if dets and name not in dets:
            continue
        t1 = time.time()
        try:
            r = fn(ctx)
        except Exception as e:
            r = dict(n=None, error=repr(e), tb=traceback.format_exc()[-1500:])
        r["t"] = round(time.time() - t1, 1); r["gt2"] = EV.VERSION
        res["det"][name] = r
    res["gt2"] = EV.VERSION; res["ref"] = None
    json.dump(res, open(a.out, "w"), default=str)
    print(json.dumps(dict(scene=a.scene, n={k: v.get("n") for k, v in res["det"].items() if k in EV.REPLACE})))

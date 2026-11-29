#!/usr/bin/env python3
"""raw predictions (low threshold) -> one pred dir per score threshold (the scorer has no score threshold).
usage: python -B scripts/filter_pred.py <raw_dir> <out_prefix> thr1,thr2,...   -> <out_prefix>_t<thr>/<key>/pred.json"""
import glob, json, os, sys
raw, pre, thrs = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(",")]
for f in sorted(glob.glob(os.path.join(raw, "*", "pred.json"))):
    d = json.load(open(f)); key = os.path.basename(os.path.dirname(f))
    for t in thrs:
        o = dict(meta=dict(d["meta"], filter_thr=t), frames=[dict(fr, boxes=[b for b in fr["boxes"] if b["score"] >= t]) for fr in d["frames"]])
        od = os.path.join(f"{pre}_t{t:g}", key); os.makedirs(od, exist_ok=True)
        json.dump(o, open(os.path.join(od, "pred.json"), "w"))
print("filtered", raw, thrs)

#!/usr/bin/env python3
"""tc_v17 fix 6 helper (GPU): re-run weak_mh_infer (Multi-HMR, unchanged model / crop / det settings) on the tc_v17 identities
(objects_tc_v17.json + the inst layer named in tc_v17_meta.json), for clips whose person ids changed (Oxford after fix 3).
Output: labels/_tc_v17/pose/mh_raw/<ds>/<clip>.npz (the original weak/mh_raw is untouched).
CUDA_VISIBLE_DEVICES=g python mh_tc_v17.py --list LIST
"""
import os, sys, json
import numpy as np, cv2
P = (__import__("os").environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/labelpack/pose_v2"); sys.path.insert(0, f"{P}/code/labelpack/pose")
import weak_mh_infer as WM

WM.OUT = f"{P}/labels/_tc_v17/pose/mh_raw"
_jload = WM.jload


def jload_tc(p):
    if p.endswith("/objects.json") and os.path.exists(p[:-len("objects.json")] + "objects_tc_v17.json"):
        p = p[:-len("objects.json")] + "objects_tc_v17.json"
    return _jload(p)


def inst_boxes_tc(d, meta, pids):
    layer = "inst"
    if os.path.exists(f"{d}/tc_v17_meta.json"):
        layer = _jload(f"{d}/tc_v17_meta.json").get("inst_layer") or "inst"
    out = {}
    for fn in sorted(os.listdir(f"{d}/{layer}")):
        f = int(fn[:5]); I = cv2.imread(f"{d}/{layer}/{fn}", cv2.IMREAD_UNCHANGED)
        h, w = I.shape; sx, sy = meta["W"] / w, meta["H"] / h
        for oid in pids:
            m = I == oid
            if m.sum() < 4: continue
            ys, xs = np.where(m)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            tb = bool(x0 <= 1 or y0 <= 1 or x1 >= w - 1 or y1 >= h - 1)
            out.setdefault(f, []).append((oid, np.array([x0 * sx, y0 * sy, x1 * sx, y1 * sy]), float(m.sum() * sx * sy), tb))
    return out


WM.jload = jload_tc
WM.inst_boxes = inst_boxes_tc

if __name__ == "__main__":
    WM.main()

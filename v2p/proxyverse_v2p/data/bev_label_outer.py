#!/usr/bin/env python3
"""outer-contour boundary label for the joint training (proxyverse_v2p/data/bev_label.py is imported, never modified).
  bev_label45(key, fidx, flip, root, split, edge): = bev_label.bev_label(...) except lab["bnd"] = full outer contour of every instance
  (instance cells whose 4-neighbour belongs to another instance OR to the background; bev_label.boundary_of marks only cells between two instances).
  Cells on the grid border are not boundary by themselves. Used only with --bev_outer_bnd 1 of proxyverse_v2p/models/joint.py."""
import os, sys
sys.dont_write_bytecode = True
import numpy as np, cv2
import proxyverse_v2p.data.bev_label as BL
FLIP_KEYS = ("occ", "valid", "valid_noocc", "bnd", "zb", "zt", "zt_ok", "valid_occ")
BASE_KEYS = FLIP_KEYS + ("camh", "T", "dom", "key")


def boundary_outer(inst):
    b = np.zeros(inst.shape, bool)
    for ax in (0, 1):
        a = np.swapaxes(inst, 0, ax); d = a[1:] != a[:-1]; bb = np.swapaxes(b, 0, ax)
        bb[1:] |= d & (a[1:] > 0); bb[:-1] |= d & (a[:-1] > 0)
    return b


def bev_label45(key, fidx, flip=False, root=None, split=None, edge=0.0):
    cv2.setNumThreads(1)
    rec = BL.load_seg(key, root, split); fidx = np.asarray(fidx, int); assert fidx.min() >= 0 and fidx.max() < len(rec["frames"]), (key, fidx, len(rec["frames"]))
    full = BL.clip_labels(rec, fidx, True, full=True, edge=edge); lab = {k: full[k] for k in BASE_KEYS}
    lab["bnd"] = boundary_outer(full["inst"])
    if flip:
        for k in FLIP_KEYS: lab[k] = np.ascontiguousarray(lab[k][..., ::-1])
    return lab

"""W232 MID_OBJ_IN_FREE_SPACE (local_p1, ego_kitchen_gfloor_01 t=20 s: a big tan box right at the lower-left of
the lens).  The box is p1_counter_46_r1 (0.4 x 0.6 x 0.9 m, 1 m from the lens): the input depth sees THROUGH 55 % of its part volume, but W222
only judges objects >= 2 m3.  Same evidence and fix as W222 for the mid-size range.
tally (python p1_w232.py --cal): NO share threshold separates it from the golds - gold objects near the camera reach 0.63 (EgoBody
        h_tables divider) .. 1.0 (LaMAR reception desk, absent on the scan day), the kitchen box is 0.55.  So it is a LAYER RULE, not a
        gold-calibrated detector: every estimated static object of [MIN_VOL, 2 m3) with part FREE share >= RULE_SHARE (0.25) is fitted inside
        the observed free space; a box that matches the input depth has no free samples and is left unchanged; the lane is gated by err_c.
detect: estimated static object with envelope volume in [MIN_VOL, 2 m3) whose volume-weighted part FREE share (p1_w222.part_free: input depth sees
        through in >= 2 frames and sees a surface in < 1/4 of them; the wearer's head path is free) >= RULE_SHARE.
fix:    p1_w222.fix (up to 3 greedy axis cuts in the box frame that drop the free samples; < 12 % kept -> removed)."""
import sys, os, json, numpy as np
from tcommon import *
import p1_w222 as W222
MIN_VOL = 0.05; MAX_VOL = 2.0; CALF = f"{OUT}/_goldfp/w232_cal.json"
SKIPC = ("wall", "floor", "ceiling", "door", "window", "stairs")


def cands(sc, is_gt):
    for x in sc["objects"]:
        if x.get("kind") != "static" or not x.get("boxes") or x.get("poly") is not None: continue
        if str(x.get("category", "")) in SKIPC or is_gt(x): continue
        v = float(np.prod(x["boxes"][0]["size"]))
        if MIN_VOL <= v < MAX_VOL: yield x, v


def calibrate():
    import chk_in as CK
    keys = [l.strip() for l in open(f"{OUT}/_dev20.txt") if l.strip()]; mx = 0.0; where = None; per = {}
    for k in keys:
        pk = CK.Pkg(pkg(k)); fr = pk.vis[::2]; heads = W222.cam_heads(pk, fr); m = 0.0
        for x, v in cands(jload(gold_scene(k)), lambda x: x["id"].startswith("adt_")):
            sh = W222.part_free(pk, x, fr, heads); m = max(m, sh)
            if sh > mx: mx, where = sh, f"{k}:{x['id']}:{x.get('category')}"
        per[k] = round(m, 3); print(k, per[k], flush=True)
    r = dict(gold_max_share=round(mx, 4), where=where, share=round(min(mx + 0.05, 0.99), 3), per_segment=per); jdump(r, CALF); return r


RULE_SHARE = 0.25
def share(): return RULE_SHARE


def detect(sc, pk, is_gt, frames):
    th = share(); heads = W222.cam_heads(pk, frames); out = []
    for x, v in cands(sc, is_gt):
        sh = W222.part_free(pk, x, frames, heads)
        if sh >= th: out.append(dict(id=x["id"], category=x.get("category"), gt=False, free=round(sh, 3), vol=round(v, 3)))
    return out


if __name__ == "__main__":
    if "--cal" in sys.argv: r = calibrate(); print({k: v for k, v in r.items() if k != "per_segment"})
    else:
        import chk_in as CK
        for f in sys.argv[1:]:
            k = f.split("/")[-2]; pk = CK.Pkg(pkg(k)); r = detect(jload(f), pk, lambda x: x["id"].startswith("adt_"), pk.vis[::2]); print(k, len(r), r[:5])

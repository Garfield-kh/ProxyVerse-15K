#!/usr/bin/env python
"""gold_seqrun_v20 v2far tool server = step2 blk_srv_seq.py with the v2far roots: referee adapter pkg_adapter.PkgAdapter on
v2far/_staging/<key> (seqpack3 = seqpack2 package + far layers; frames / cameras / sensor depth / held-out sets identical in kind),
AD reference root v2far/_adref (adref3.py). Run from code/blockout_gold/gold_seqrun_v20/v2far.
batch30_v20: + hd renderer for teacher's views and AD item (f) road flatness (block at the end; V2B_HD=0 = old server)."""
import os, sys
P = os.environ["V2B_PROJ"]
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
import blk_srv_strictad2 as AD2      # installs strict adapters + AD patches into blk_srv_free
import blk_srv_free as S
import pkg_adapter as PA

V2 = f"{P}/blockout/gold_seqrun_v20/v2far"
PA.ST = f"{V2}/_staging"
PA.OUTDOOR = dict(PA.OUTDOOR, waymo=True, nuscenes=True)
for ds in ("waymo", "nuscenes"):
    S.C.ADAPTERS[ds] = PA.make(ds)
AD2.REF = f"{V2}/_adref"

# ---------------- batch30_v20: what teacher sees = the page renderer (hd), plus AD item (f) road flatness
#   1. renders go to hd/gpu_render_hd_serve.py (people_patch + hd_patch, shade=True): depth / idx unchanged except people (posed on
#      frames with joints, neutral mannequin otherwise -- no pose copying); its rgb replaces the flat grey shading of the blockout
#      panel in blk view / compare images (by_id colouring for "ids" views unchanged).
#   2. ad_check2.ADCheck gets item (f) (hd/ad_flat.py -> road_flat.py): blk ad / blk metrics AD line / ad_eval.
#   3. + items (g) ground quality and (t) trees (hd/ad_ground.py -> ground_quality.py, tree_check.py).
#   V2B_HD=0 disables both (old behaviour).
if os.environ.get("V2B_HD", "1") == "1":
    import json as _json, subprocess as _sp, tempfile as _tf, threading as _th
    import numpy as _np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "hd"))
    import ad_flat
    ad_flat.install(AD2.AD)
    # AD items (g) ground quality (ground_quality.py; N/A where the scene has no map / sidewalk reference) and (t) trees
    # (tree_check.py: one trunk + one ell / cone crown, no floating) -- hd/ad_ground.py
    import ad_ground
    ad_ground.install(AD2.AD)
    C = S.C; _HD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hd", "gpu_render_hd_serve.py")
    _W = {"p": None, "lock": _th.Lock()}; _RGB = {}

    def _hd_render(sc, frames, scale, nproc=1, threads=8, tag="r"):
        frames = sorted(set(int(f) for f in frames))
        if not frames:
            return {}
        tmp = _tf.mkdtemp(prefix=f"hg_{tag}_", dir="/tmp"); sp = f"{tmp}/scene.json"; _json.dump(sc, open(sp, "w"))
        with _W["lock"]:
            p = _W["p"]
            if p is None or p.poll() is not None:
                gl = [g for g in os.environ.get("HG_TORCH_GPUS", "0").split(",") if g.strip()]
                e = dict(os.environ, CUDA_VISIBLE_DEVICES=gl[os.getpid() % len(gl)], OMP_NUM_THREADS="2")
                p = _W["p"] = _sp.Popen([C.TORCH_PY, _HD], stdin=_sp.PIPE, stdout=_sp.PIPE, stderr=open(f"{(os.environ.get('PV_LOCAL_DIR') or '/tmp')}/hg_hd_{os.getpid()}.log", "a"), text=True, env=e)
            p.stdin.write(_json.dumps(dict(scene=sp, out=tmp, scale=scale, frames=frames)) + "\n"); p.stdin.flush()
            r = p.stdout.readline().strip()
        if r != "ok":
            raise RuntimeError(f"hd render worker failed: {r[:400]}")
        out = {}
        for f in frames:
            z = _np.load(f"{tmp}/{f:04d}.npz"); d = _np.abs(z["depth"]); out[f] = (d, z["idx"])
            _RGB[id(d)] = (d, z["rgb"][..., ::-1].copy())          # RGB -> BGR (cv2 panels)
        while len(_RGB) > 48:
            _RGB.pop(next(iter(_RGB)))
        _sp.run(["rm", "-rf", tmp])
        return out

    C.render_passes = _hd_render
    _shade0 = S.Server.shade

    def _shade(self, dep, idx, fr, scale, by_id=False):
        hit = _RGB.get(id(dep))
        if not by_id and hit is not None and hit[0] is dep and hit[1].shape[:2] == dep.shape:
            return hit[1].copy()
        return _shade0(self, dep, idx, fr, scale, by_id)

    S.Server.shade = _shade

if __name__ == "__main__":
    S.main()

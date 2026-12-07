

import json, os, sys
P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/common/scripts"); sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import gpu_render as GR, people_patch, hd_patch
people_patch.install(GR); hd_patch.install(GR)
_fp = GR.find_poses

def find_poses(sc, scene_dir):
    if any(o.get("poses") for o in sc.get("objects", []) if "poly" not in o):
        return None
    return _fp(sc, scene_dir)

GR.find_poses = find_poses

def serve():
    import traceback
    raster = GR.Raster("cuda")
    for line in sys.stdin:
        try:
            q = json.loads(line); sc = json.load(open(q["scene"]))
            res = GR.passes(sc, q["frames"], q["scale"], q.get("mode", "L1"), q.get("min_size", 0.12), raster=raster, scene_dir=q.get("scene_dir"), shade=True)
            for f, (d, i, rgb) in res.items():
                np.savez(os.path.join(q["out"], f"{f:04d}.npz"), depth=d, idx=i, rgb=rgb)
            print("ok", flush=True)
        except Exception:
            print("err " + traceback.format_exc().replace("\n", " | "), flush=True)

if __name__ == "__main__":
    serve()

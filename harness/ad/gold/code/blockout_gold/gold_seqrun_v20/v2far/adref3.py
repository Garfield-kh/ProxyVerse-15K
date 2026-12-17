

import argparse, json, os, sys, time
import numpy as np
P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
import prep_adref as PAD, vol_check as VC
V2 = f"{P}/blockout/gold_seqrun_v20/v2far"; OUT = f"{V2}/_adref"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); key = ap.parse_args().key; ds = key.split("_")[0]
    st = f"{V2}/_staging/{key}"; out = f"{OUT}/{key}"; t0 = time.time()
    assert json.load(open(f"{st}/bridge/LABELS_TO_SCENE.json"))["kind"] == "identity"
    if not os.path.exists(f"{out}/adref.json"):
        src = open(PAD.__file__).read()
        a1 = 'st = f"{R19}/_staging/{key}"'; a2 = 'f"{R19}_strict1/{ds}/scenes/{key}/materials/'
        a3 = 'glob.glob(f"{M}/labels/*_c0/meta.json")[0]'
        assert src.count(a1) == 1 and src.count(a2) == 2 and src.count(a3) == 1
        src = src.replace(a1, f'st = "{st}"').replace(a2, 'f"{M}/').replace(a3, '[q for q in sorted(glob.glob(f"{M}/labels/*_seq/meta.json"))][0]')
        ns = {"__name__": "adref3_v20"}; exec(compile(src, PAD.__file__, "exec"), ns)
        ns["OUT"] = OUT; sys.argv = [sys.argv[0], "--key", key]; ns["main"]()
    if not os.path.exists(f"{out}/lidar_rays.npz"):
        Ov, X, FI = VC.make_rays(f"{st}/materials", np.eye(4), ds)
        Pp = np.load(f"{st}/materials/points.npz")["P"].astype(np.float32)
        np.savez_compressed(f"{out}/lidar_rays.npz", O=Ov.astype(np.float32), X=X, fi=FI, P=Pp)
    print("adref ok", key, sorted(os.listdir(out)), round(time.time() - t0), "s", flush=True)

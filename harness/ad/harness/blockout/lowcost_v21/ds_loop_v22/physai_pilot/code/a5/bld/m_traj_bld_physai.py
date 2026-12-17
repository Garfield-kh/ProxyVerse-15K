

import sys, json, os
W1 = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules")
sys.path.insert(0, W1); os.chdir(W1)
import m_traj_bld as T
key = sys.argv[sys.argv.index("--key") + 1]
if key.startswith("physai_"):
    ch = json.load(open(__import__('os').environ.get('PV_CAM_HEIGHT') or __import__('sys').exit('set PV_CAM_HEIGHT (camera-height JSON, see ad/README.md)')))
    T.TR.EGO["physai"] = dict(size=(4.68, 1.89, 1.56), cx=1.50, cam=(1.70, 0.0, float(ch.get(key[7:], 1.33))))
T.main()

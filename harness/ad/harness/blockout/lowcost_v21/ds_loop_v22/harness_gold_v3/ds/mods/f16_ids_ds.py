

import sys, json, os
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
import ds_generator_boundary as _b
_b.activate()
F16 = (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
sys.path.insert(0, F16); os.chdir(F16)
import f16_detect as F
d = F.detect(sys.argv[1], sys.argv[2])
print('F16IDS' + json.dumps(d['ids']))

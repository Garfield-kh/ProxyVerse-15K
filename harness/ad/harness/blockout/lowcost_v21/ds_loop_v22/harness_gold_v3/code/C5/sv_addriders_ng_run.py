

import os, sys, runpy
SV = (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/sv_v25')
sys.path.insert(0, SV)
import sv_common as C
C.MV = os.environ.get('MV_ROOT') or C.MV
try:
    import sv_bldyield as BY
    BY.TIERS = []
    BY.CACHE = os.environ.get('RIDER_OCC_CACHE') or (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/val64/rider_occ_cache')
except Exception:
    pass
sys.argv = [f'{SV}/sv_addriders.py'] + sys.argv[1:]
runpy.run_path(f'{SV}/sv_addriders.py', run_name='__main__')

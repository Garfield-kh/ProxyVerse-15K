

import os, sys
SRV = (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/outdoor_gold_v27/srv_og2")
sys.path.insert(0, SRV); os.chdir(SRV)
import blk_srv_og2 as G2
import blk_srv_o6 as M
D = f"{M.P}/data/indoor_v30/gold"
M.O6 = D
G2.X.PA.ST = f"{D}/_staging"; M.PA.ST = f"{D}/_staging"
assert M.PA.ST.endswith("indoor_v30/gold/_staging")

if __name__ == "__main__":
    G2.S.main()

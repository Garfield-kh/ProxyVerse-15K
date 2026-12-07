

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import blk_srv_o6 as M
PA, S, OC = M.PA, M.S, M.OC
D = f"{M.P}/blockout/gold_seqrun_v20/teacher_init_v22"
M.O6 = D
PA.ST = f"{D}/_staging"
PA.OUTDOOR = dict(PA.OUTDOOR, oxspires=True)
M.DS = tuple(M.DS) + ("oxspires",)
S.C.ADAPTERS["oxspires"] = type("O6_oxspires", (PA.PkgAdapter,), dict(ds="oxspires"))
OC.HARD.setdefault("oxspires", list(OC.HARD["spatialvid"]))

if __name__ == "__main__":
    S.main()

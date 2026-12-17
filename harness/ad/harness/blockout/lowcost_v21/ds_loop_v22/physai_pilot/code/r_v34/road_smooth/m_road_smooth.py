

import os,sys
import numpy as np
sys.path.insert(0,(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/road45'))
import road_reg2 as R2
R2.CMAX=float(os.environ.get('RS_CMAX','6'))
CL=float(os.environ.get('RS_CLOSE','5')); ENDS=os.environ.get('RS_ENDS','1')=='1'; ENDM=float(os.environ.get('RS_ENDM','60'))
_S=R2._smooth
def smooth(e,step):
    es,ok=_S(e,step)
    if not ENDS or ok.sum()<3: return es,ok
    idx=np.where(ok)[0]; med=np.median(np.abs(es[idx]))
    if med<=0: return es,ok
    n=int(ENDM/step); es=es.copy()
    for rng in (idx[:n],idx[::-1][:n]):
        good=None
        for i in rng[::-1]:
            if abs(es[i])>=.7*med: good=es[i]
            elif good is not None: es[i]=good
    return es,ok
R2._smooth=smooth
_R=R2.regularize
import m_road_regpoly as M
M.R2.regularize=lambda U,ref:_R(U,ref,close_s=CL)
M.main()

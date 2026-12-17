"""gguard.py KEY SCENE [OUT.json] (GATE-RELAND): ground-vs-LiDAR consistency guard for ground-lane variant selection.
LiDAR = AD LiDAR ground returns (_adref ground.npz, sensor data), sampled within 40 m of the camera path.  above04 = share of LiDAR
ground returns lying > 0.4 m BELOW the scene ground surface (surface too high).  Rule: a variant with above04 > 5 % is rejected when a
variant of the same key with above04 <= 5 % exists (GS_NOOLD H variants -> gold-exact G)."""
import os
import json, sys, numpy as np
from scipy.spatial import cKDTree
MOD=(os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
F16=(os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix')
sys.path.insert(0,MOD); sys.path.insert(0,F16)
import _w1_ground as W, f16_ground as FG
key, sp = sys.argv[1:3]
L=np.load(f'{os.environ["V2B_PROJ"]}/blockout/gold_seqrun_v20/v2far/_adref/{key}/ground.npz')['G'][:,:3]
S=json.load(open(sp)); R=FG.G.Raster(dict(S,objects=[o for o in S['objects'] if W.is_ground(o)]),res=0.25)
cam=np.array([[f['c2w'][0][3],f['c2w'][1][3]] for f in S['frames']]); d,_=cKDTree(cam).query(L[:,:2])
sel=L[d<40][::5]; z=R.ground_z(sel[:,:2]); ok=np.isfinite(z); e=z[ok]-sel[ok,2]
r=dict(key=key, scene=sp, n=int(ok.sum()), med=float(np.median(e)), above04=float((e>0.4).mean()), below04=float((e<-0.4).mean()), p95=float(np.percentile(abs(e),95)))
r['pass']=r['above04']<=0.05
if len(sys.argv)>3: json.dump(r,open(sys.argv[3],'w'))
print(json.dumps(r))

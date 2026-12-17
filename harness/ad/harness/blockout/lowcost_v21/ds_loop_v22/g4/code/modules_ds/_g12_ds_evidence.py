
from pathlib import Path
import types
import numpy as np
from scipy.spatial import cKDTree
from _ds_input_policy import default_ds_staging, is_allowed_ds_input
GROUND=('road','sidewalk','terrain','ground','parking','other_ground','lane_marking','crosswalk','curb')

def bind_evidence(ctx, audit, key, registry_lib):
    if Path(key).name != key or key in ('.','..'):
        raise ValueError('invalid evidence key')
    source=Path(default_ds_staging())/key/'materials/points_static_sem.npz'
    if not is_allowed_ds_input(source):
        raise ValueError('unapproved semantic evidence')
    with np.load(source,allow_pickle=False) as data:
        xyz=np.asarray(data['xyz'],float)
        sem=np.asarray(data['sem'])
        classes=[str(x) for x in data['seg_classes']]
    if xyz.ndim!=2 or xyz.shape[1]!=3 or sem.shape!=(len(xyz),):
        raise ValueError('invalid semantic cloud')
    valid=np.isfinite(xyz).all(axis=1)
    ground=xyz[valid & np.isin(sem,[i for i,c in enumerate(classes) if c in GROUND])]
    if len(ground)<=100:
        raise ValueError('insufficient approved ground evidence')
    points=xyz[valid]
    if len(points)>1500000:
        points=points[np.random.default_rng(0).choice(len(points),1500000,replace=False)]
    pair=(cKDTree(points[:,:2]),points)
    root=Path(audit)/'ds_evidence'
    target=root/'_adref'/key/'ground.npz'
    target.parent.mkdir(parents=True,exist_ok=False)
    np.savez(target,G=ground)

    original=registry_lib.E2.ground_map
    ns=dict(original.__globals__,V2=str(root))
    ground_map=types.FunctionType(original.__code__,ns,original.__name__,original.__defaults__,original.__closure__)
    bev=ctx.bev()
    ctx._Z,ctx.zsrc=ground_map(key,ctx.grid,bev['gnd'],bev['gz'])
    ctx._lidar_try=False
    ctx._lidar=pair
    return pair,dict(semantic_source=str(source),ground_points=len(ground),geometry_points=len(points),ground_algorithm='unchanged ev2_raw.ground_map; DS evidence root',reference='DS input scene')

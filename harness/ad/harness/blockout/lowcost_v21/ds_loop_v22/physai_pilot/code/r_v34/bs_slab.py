

import json,os,sys
PP=(__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
if PP+'/code/gate9b' not in sys.path: sys.path.insert(0,PP+'/code/gate9b')
import scene_metrics as SM
from shapely.ops import unary_union
def _blocks(S):
    fps=[]; own=[]
    for o in S['objects']:
        if str(o.get('category')) in SM.BLD:
            for g in SM._obj_fp(o): fps.append(g); own.append(str(o['id']))
    U=unary_union(fps) if fps else None
    bl=[] if U is None or U.is_empty else (list(U.geoms) if U.geom_type=='MultiPolygon' else [U])
    return bl,fps,own
def _sig(b): return (round(b.area,1),round(b.centroid.x,1),round(b.centroid.y,1))
def _height(o):
    z=[]
    for p in o.get('parts') or []:
        s=p.get('size')
        if s is not None and len(s)>=3: z.append(abs(float(s[2])))
    return round(max(z),2) if z else None
def attrib(A,B):
    ba,_,_=_blocks(A); bb,fb,ob=_blocks(B)
    sa={_sig(x) for x in ba if x.area<SM.SMALL}
    idA={str(o['id']):o for o in A['objects']}; idB={str(o['id']):o for o in B['objects']}
    def changed(i): return i not in idA or json.dumps(idA[i].get('parts'),sort_keys=True)!=json.dumps(idB[i].get('parts'),sort_keys=True) or json.dumps(idA[i].get('poly'),sort_keys=True)!=json.dumps(idB[i].get('poly'),sort_keys=True)
    C=[];E=[]
    for g in bb:
        if g.area>=SM.SMALL or _sig(g) in sa: continue
        own=sorted({ob[j] for j,f in enumerate(fb) if f.intersects(g) and f.intersection(g).area>=0.01*max(g.area,1e-9)})
        r=dict(area=round(g.area,3),x=round(g.centroid.x,1),y=round(g.centroid.y,1),owners=own,h=[_height(idB[i]) for i in own])
        (C if (not own or any(changed(i) for i in own)) else E).append(r)
    net=sum(x.area<SM.SMALL for x in bb)-sum(x.area<SM.SMALL for x in ba)
    return dict(net=int(net),n_new_small=len(C)+len(E),counted=C,exempt=E,fail=bool(net>0 and len(C)>0))
if __name__=='__main__':
    print(json.dumps(attrib(json.load(open(sys.argv[1])),json.load(open(sys.argv[2])))))

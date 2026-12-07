
import numpy as np
from scipy.spatial import cKDTree,Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import cv2

def complement(points,reference_slabs):
                                                                                             
                                                                 
    from run_pipeline import polyworld,ground_at
    refs=[]
    for _,g in reference_slabs:
        w=polyworld(g);refs.extend(w.tolist());refs.append(np.mean(w,axis=0).tolist())
    refs=np.array(refs);tree=cKDTree(refs[:,:2]);p=points[::2].astype(float)
    dist,idx=tree.query(p[:,:2]);p=p[(dist<12)&(np.abs(p[:,2]-refs[idx,2])<1.2)]
    cells=np.floor(p[:,:2]/1.5).astype(int);uniq,inv=np.unique(cells,axis=0,return_inverse=True)
    order=np.argsort(inv,kind='stable');edges=np.r_[0,np.flatnonzero(np.diff(inv[order]))+1,len(order)]
    samples=[]
    for a,b in zip(edges[:-1],edges[1:]):
        q=p[order[a:b]]
        if len(q)<6:continue
        z=np.quantile(q[:,2],.12);q=q[(q[:,2]>=z-.12)&(q[:,2]<=z+.15)]
        if len(q)<4:continue
        samples.append(np.median(q,axis=0))
    v=np.array(samples)
    if len(v)<3:return []
    tri=Delaunay(v[:,:2]).simplices
    delta=v[tri]-np.roll(v[tri],1,axis=1);length=np.linalg.norm(delta[:,:,:2],axis=2)
    good=(length.max(1)<4)&(np.max(np.abs(delta[:,:,2])/(length+.001),axis=1)<.35)
    tri=tri[good];cent=v[tri].mean(1)
                                                                                      
    inside=np.zeros(len(tri),bool)
    for _,g in reference_slabs:
        w=polyworld(g);lo=w[:,:2].min(0);hi=w[:,:2].max(0)
        ids=np.where(((cent[:,:2]>=lo)&(cent[:,:2]<=hi)).all(1))[0]
        contour=w[:,:2].astype(np.float32)
        for i in ids:
            if cv2.pointPolygonTest(contour,tuple(cent[i,:2]),True)>.5:inside[i]=True
    tri=tri[~inside]
    if not len(tri):return []
    row=tri.ravel();col=np.roll(tri,1,axis=1).ravel();n,lab=connected_components(coo_matrix((np.ones(len(row)),(row,col)),shape=(len(v),len(v))).tocsr(),directed=False)
    result=[]
    for k in sorted(set(lab[tri[:,0]])):
        faces=tri[lab[tri[:,0]]==k]
        area=np.abs(np.cross(v[faces[:,1],:2]-v[faces[:,0],:2],v[faces[:,2],:2]-v[faces[:,0],:2]))/2
        if area.sum()<6:continue
        ids=np.unique(faces);lookup=np.full(len(v),-1);lookup[ids]=np.arange(len(ids));fs=lookup[faces];vv=v[ids]
        cross=np.cross(vv[fs[:,1]]-vv[fs[:,0]],vv[fs[:,2]]-vv[fs[:,0]])[:,2];fs[cross<0]=fs[cross<0][:,[0,2,1]]
        result.append(({'type':'surface_patch','vertices':vv.tolist(),'faces':fs.tolist()},float(area.sum())))
    return result

def explicit_car(e):

    c=np.array(e['pose']['center']);R=np.array(e['pose']['R']);s=np.array(e['size_xyz'])
    def part(shape,center,size,**extra):return dict(shape=shape,center=(c+R@(s*np.array(center))).tolist(),size_xyz=(s*np.array(size)).tolist(),R=R.tolist(),**extra)
                                                                                        
    e['parts']={'body':[part('box',[0,0,-.10],[.96,.94,.42])], 'cabin':[part('box',[-.06,0,.25],[.53,.80,.50])], 'wheel':[part('cyl',[x,y,-.32],[.36*s[2]/s[0],.12,.36],axis=1) for x in [-.30,.30] for y in [-.44,.44]]}
    e['provenance'].update({'parts.body':'template','parts.cabin':'template','parts.wheel':'template'})

def support_candidates(xy,entities):
    from run_pipeline import ground_at
    out=[]
    for e in entities:
        g=e.get('geom',{})
        if e.get('class') not in ('ground','road','sidewalk','terrain','floor'):continue
        if g.get('type')=='slab_chain':out+=ground_at(np.array(xy),[(e['id'],p) for p in g['parts']])
        elif g.get('type')=='surface_patch':
            v=np.array(g['vertices']);fs=np.array(g['faces']);t=v[fs]
            sel=((t[:,:,:2].min(1)<=xy)&(t[:,:,:2].max(1)>=xy)).all(1)
            for tri in t[sel]:
                A=(tri[1:,:2]-tri[0,:2]).T
                if abs(np.linalg.det(A))<1e-8:continue
                uv=np.linalg.solve(A,np.array(xy)-tri[0,:2])
                if min(uv)>=-1e-6 and sum(uv)<=1.000001:out.append((float(tri[0,2]+uv@(tri[1:,2]-tri[0,2])),e['id']))
    return out

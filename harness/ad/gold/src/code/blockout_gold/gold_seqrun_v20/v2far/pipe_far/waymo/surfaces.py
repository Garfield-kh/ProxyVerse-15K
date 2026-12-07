
import numpy as np
import cv2
from scipy.spatial import cKDTree,Delaunay
from scipy import ndimage


def world_polygon(g):
 f=g['frame'];return np.asarray(f['origin'])+np.asarray(g['outer_uv'])@np.stack([f['u'],f['v']])

def mesh_ground(st,P,seg):
 result=[];crossings=[]
 for cls,codes in [('road',[18,19]),('sidewalk',[22]),('ground',[20,21])]:
  slabs=[]
  for e in st['entities']:
   if e['cls']==cls:
    slabs.extend(e['geometry'].get('parts',[e['geometry']]))
   elif e['cls']=='crosswalk' and cls=='road':crossings.append({'id':e['id'],'geometry':e['geometry'],'source':'official map crossing extent; paint stripes unspecified'})
  Q=P[np.isin(seg,codes)].astype(float)
  if len(Q)<30:continue
  grid=.25
                                                                               
  polys=[world_polygon(s) for s in slabs]
  allxy=np.concatenate([p[:,:2] for p in polys],axis=0) if polys else Q[:,:2]
  lo=np.floor(allxy.min(0)/grid)*grid-1;shape=np.ceil((allxy.max(0)-lo+1)/grid).astype(int)
  if np.prod(shape)>10_000_000:continue
  mask=np.zeros((shape[1],shape[0]),np.uint8)
  if polys:
   for s,poly in zip(slabs,polys):
    pix=np.round((poly[:,:2]-lo)/grid).astype(np.int32);cv2.fillPoly(mask,[pix],1)
    for hole in s.get('holes_uv',[]):
     f=s['frame'];h=np.asarray(f['origin'])+np.asarray(hole)@np.stack([f['u'],f['v']]);cv2.fillPoly(mask,[np.round((h[:,:2]-lo)/grid).astype(np.int32)],0)
  else:
   pix=np.round((Q[:,:2]-lo)/grid).astype(int);mask[pix[:,1],pix[:,0]]=1
   mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
   mask=cv2.dilate(mask,np.ones((3,3),np.uint8))
  if cls=='ground':
                                                                                            
   for se in st['entities']:
    if se['cls'] not in ['road','sidewalk']:continue
    for ss in se['geometry'].get('parts',[se['geometry']]):
     pp=world_polygon(ss);cv2.fillPoly(mask,[np.round((pp[:,:2]-lo)/grid).astype(np.int32)],0)
                                                                                       
  mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
  recovered_count=0
  if cls in ['road','sidewalk']:
                                                                               
                                                                                
   holes=ndimage.binary_fill_holes(mask).astype(np.uint8)-mask
   if holes.any():
    pool=P[np.isin(seg,[-1,0,18,19,20,21,22])].astype(float)
    pix=np.round((pool[:,:2]-lo)/grid).astype(int);valid=(pix[:,0]>=0)&(pix[:,0]<shape[0])&(pix[:,1]>=0)&(pix[:,1]<shape[1])
    ids=np.flatnonzero(valid);ids=ids[holes[pix[ids,1],pix[ids,0]]>0]
    hp=pool[ids]
    if len(hp):
     near=cKDTree(Q[:,:2]);ds,ind=near.query(hp[:,:2],k=min(6,len(Q)))
     zz=Q[ind,2];pred=np.median(zz,axis=1)
     keep=(ds[:,0]<8)&(abs(hp[:,2]-pred)<.20)&(np.ptp(zz,axis=1)<.3)
     hp=hp[keep];recovered_count=len(hp)
     if len(hp)>=10:
      pp=np.round((hp[:,:2]-lo)/grid).astype(int);support=np.zeros_like(mask);support[pp[:,1],pp[:,0]]=1
      support=cv2.dilate(support,np.ones((3,3),np.uint8))&holes
      mask|=support;Q=np.r_[Q,hp]
  n,lab,stats,_=cv2.connectedComponentsWithStats(mask,8)
  tree=cKDTree(Q[:,:2])
  for ix in range(1,n):
   if stats[ix,cv2.CC_STAT_AREA]*grid*grid<1:continue
   cm=(lab==ix).astype(np.uint8);contours,hier=cv2.findContours(cm,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
   contours=[cv2.approxPolyDP(c,.65,True).reshape(-1,2)*grid+lo for c in contours if len(c)>=3]
   if not contours:continue
   boundary=np.concatenate(contours)
                                                                               
   ii=np.round((Q[:,:2]-lo)/grid).astype(int);ok=(ii[:,0]>=0)&(ii[:,0]<shape[0])&(ii[:,1]>=0)&(ii[:,1]<shape[1]);inside=np.zeros(len(Q),bool);inside[ok]=cm[ii[ok,1],ii[ok,0]]>0
   support=Q[inside]
   if len(support)<20:continue
   cells=np.floor(support[:,:2]/2).astype(int);_,idx=np.unique(cells,axis=0,return_index=True)
   seeds=support[idx,:2]
   def heights(xy):
    ds,inds=tree.query(xy,k=min(20,len(Q)))
    zz=[]
    for x,d,inds_i in zip(xy,ds,inds):
     qq=Q[inds_i];near=d<max(.75,d[0]+.5);qq=qq[near]
     A=np.c_[qq[:,:2]-x,np.ones(len(qq))];v=np.linalg.lstsq(A,qq[:,2],rcond=None)[0]
     zz.append(v[2] if len(qq)>=5 and np.linalg.norm(v[:2])<.6 else np.median(qq[:,2]))
    return np.asarray(zz)
   xy=np.unique(np.round(np.concatenate([boundary,seeds]),5),axis=0)
   reference=support[::max(1,len(support)//15000)]
   residual=np.array([])
   for iteration in range(5):
    z=heights(xy);tri=Delaunay(xy)
    si=tri.find_simplex(reference[:,:2]);valid=si>=0
    T=tri.transform[si[valid]];bc=np.einsum('nij,nj->ni',T[:,:2],reference[valid,:2]-T[:,2]);bary=np.c_[bc,1-bc.sum(1)]
    predicted=np.sum(z[tri.simplices[si[valid]]]*bary,axis=1);residual=np.abs(predicted-reference[valid,2]);bad=np.flatnonzero(residual>.12)
    if len(bad)<10 or np.quantile(residual,.9)<.075 or len(xy)>2600:break
    chosen=reference[valid][bad[np.argsort(-residual[bad],kind='stable')[:min(160,len(bad))]],:2]
                                                         
    _,ii=np.unique(np.floor(chosen/.75).astype(int),axis=0,return_index=True);xy=np.unique(np.round(np.concatenate([xy,chosen[ii]]),5),axis=0)
   z=heights(xy);tri=Delaunay(xy)
   faces=tri.simplices
   a=xy[faces];cent=a.mean(1);mid=np.stack([(a[:,0]+a[:,1])/2,(a[:,1]+a[:,2])/2,(a[:,2]+a[:,0])/2],axis=1)
   checks=np.concatenate([cent[:,None,:],mid],axis=1);pix=np.round((checks-lo)/grid).astype(int)
   good=(pix[:,:,0]>=0)&(pix[:,:,0]<shape[0])&(pix[:,:,1]>=0)&(pix[:,:,1]<shape[1]);pix[:,:,0]=pix[:,:,0].clip(0,shape[0]-1);pix[:,:,1]=pix[:,:,1].clip(0,shape[1]-1);good&=cm[pix[:,:,1],pix[:,:,0]]>0;faces=faces[good.all(1)]
   if not len(faces):continue
                                                            
   a=xy[faces];flip=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])<0;faces[flip]=faces[flip][:,[0,2,1]]
   used=np.unique(faces);remap=np.full(len(xy),-1);remap[used]=np.arange(len(used));faces=remap[faces];V=np.c_[xy,z][used]
   edge=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1);uu,counts=np.unique(edge,axis=0,return_counts=True)
   result.append({'id':f'str_{cls}_surface_{ix:03d}','class':cls,'geom':{'type':'surface_patch','vertices':V.tolist(),'faces':faces.tolist()},'discontinuity_edges':[{'vertices':x.tolist(),'kind':'observation_boundary_or_class_boundary'} for x in uu[counts==1]],'fit':{'reference_points':len(reference),'source_support_points':len(support),'recovered_unlabelled_ground_points':recovered_count,'residual_p90_m':float(np.quantile(residual,.9)) if len(residual) else None,'residual_max_m':float(np.max(residual)) if len(residual) else None,'measurement':'vertical residual on bounded source semantic support; not independent holdout','tolerance_unmet':bool(len(residual) and np.quantile(residual,.9)>.075),'iterations':iteration+1}})
 return result,crossings

def refine_facades(entities,P,seg,pseudo,pframes,sources):

 fac=[e for e in entities if e['template']=='facade_plane'];others=[e for e in entities if e['template']!='facade_plane']
 used=set();out=[];B=P[seg==14]
 for i,seed in enumerate(fac):
  if i in used:continue
  g=seed['geom'];fr=g['frame'];O=np.array(fr['origin']);u=np.array(fr['u']);v=np.array(fr['v']);w=np.array(fr['w']);A=np.stack([u,v,w],axis=1)
  members=[i];used.add(i);poly=(world_polygon(g)-O)@A;uv=poly[:,:2];low=uv.min(0);high=uv.max(0)
  changed=True
  while changed:
   changed=False
   for j,e in enumerate(fac):
    if j in used:continue
    gg=e['geom'];nw=np.array(gg['frame']['w'])
    if abs(nw@w)<np.cos(np.deg2rad(7)):continue
    pp=(world_polygon(gg)-O)@A
    if np.max(np.abs(pp[:,2]))>.45:continue
    mn=pp[:,:2].min(0);mx=pp[:,:2].max(0)
    gap=np.maximum(0,np.maximum(mn-high,low-mx))
    if gap[0]>1.2 or gap[1]>.7:continue
    used.add(j);members.append(j);uv=np.r_[uv,pp[:,:2]];low=uv.min(0);high=uv.max(0);changed=True
                                                                                               
  pp=(pseudo-O)@A
  near=(abs(pp[:,2])<.35)&(pp[:,0]>low[0]-.3)&(pp[:,0]<high[0]+.3)
  qp=pp[near,:2];ff=pframes[near]
  if len(qp):
   cells=np.floor(qp/.5).astype(int);un,inv=np.unique(cells,axis=0,return_inverse=True)
   pairs=np.unique(np.c_[inv,ff],axis=0);cnt=np.bincount(pairs[:,0],minlength=len(un));keep=cnt[inv]>=2;qp=qp[keep]
                                                                                               
  uv=np.r_[uv,qp] if len(qp) else uv
                                                                               
  ix=np.floor(uv[:,0]).astype(int);xs=[];bottom=[];top=[]
  for cell in range(ix.min(),ix.max()+1):
   q=uv[ix==cell]
   if len(q):xs.append(float(np.median(q[:,0])));bottom.append(float(np.min(q[:,1])));top.append(float(np.max(q[:,1])))
  if len(xs)<2:
   for j in members:out.append(fac[j])
   continue
  xy=np.array(list(zip(xs,bottom))+list(zip(xs[::-1],top[::-1])),np.float32)
  xy=cv2.approxPolyDP(xy,.3,True).reshape(-1,2)
  if len(xy)<3:
   out.extend(fac[j] for j in members);continue
  seed=__import__('copy').deepcopy(seed);seed['geom']['outer_uv']=xy.astype(float).tolist()
  seed['geom']['holes_uv']=g.get('holes_uv',[]);seed['extent']={'scope':'observed_only'}
  sid='facade_'+seed['id'];sources[sid]={'kind':'fitted','ref':'Sensor plane with repeated conf>=3 semantic depth height support','inputs':['labels/structure.json','labels/depth','labels/depth_conf','labels/seg'],'source_entities':[fac[j]['id'] for j in members],'pseudo_support_points':len(qp),'plane_unchanged':True,'plane_distance_gate_m':.35,'min_distinct_frames_per_cell':2}
  seed['provenance']['geom']=sid;seed['missing']['openings']='not_observed';seed['missing']['building_depth']='not_observed'
  seed['fit']={'candidates':[{'template':'facade_plane','status':'selected','score':None,'reason':'Single observed plane; silhouette from repeated depth support'},{'template':'building_extrusion','status':'not_supported','score':None,'reason':'No rear boundary or footprint evidence'}],'gate':'partial_observation','merged_source_entities':[fac[j]['id'] for j in members]}
  out.append(seed)
 return others+out


import numpy as np
import cv2

def sample_depth(pack,cams,objects,width,height):
 lookup={};clouds={};facades=[];facade_frames=[]
 for o in objects:
  if o['box_src']!='gt' or o['src_cls']!='vehicle':continue
  for t in o['track']:
   if t['frame']>=0:lookup[(t['frame'],o['id'])]=(o,t)
 for c in cams:
  f=c['frame']
  if f%5:continue
  seg=pack.png(f'labels/seg/{f:05d}.png');ins=pack.png(f'labels/inst/{f:05d}.png')
  dep=pack.png(f'labels/depth/{f:05d}.png');conf=pack.png(f'labels/depth_conf/{f:05d}.png')
  if dep is None:continue
  meta=pack.js(f'labels/{c["clip"]}/meta.json') or {};scale=meta.get('depth_scale',.004)
  h,w=dep.shape;K=np.array(c['K'],float);K[0]*=w/width;K[1]*=h/height;C=np.array(c['c2w'])
  seg=cv2.resize(seg,(w,h),interpolation=cv2.INTER_NEAREST);ins=cv2.resize(ins,(w,h),interpolation=cv2.INTER_NEAREST)
                                                                                               
  valid=(dep>0)&(conf>=3);y,x=np.where(valid);z=dep[y,x]*scale
  X=np.stack([(x-K[0,2])/K[0,0]*z,(y-K[1,2])/K[1,1]*z,z],1)@C[:3,:3].T+C[:3,3]
  labels=seg[y,x];ids=ins[y,x];cf=conf[y,x]
  m=labels==2
  if m.sum():
   Q=X[m][::3];facades.append(Q);facade_frames.extend([f]*len(Q))
  for oid in np.unique(ids[cf==4]):
   item=lookup.get((f,int(oid)))
   if not item:continue
   o,t=item;mask=(ids==oid)&(cf==4);points=X[mask]
   R=np.array(t['R']);local=(points-t['center'])@R/np.array(t['size'])
   local=local[np.max(np.abs(local),axis=1)<.58]
   if len(local)<20:continue
   key=o['phys_id'];clouds.setdefault(key,[]).append(local)
 return {k:np.concatenate(v) for k,v in clouds.items()},np.concatenate(facades) if facades else np.zeros((0,3)),np.array(facade_frames)

def measured_vehicle_parts(e,Q,sources):

 if e['template']!='car' or Q is None or len(Q)<100:return
 z=np.median([t['size_xyz'] for t in e['track']],axis=0)
 low=Q[(Q[:,2]>-.28)&(Q[:,2]<.08)];high=Q[(Q[:,2]>.18)&(Q[:,2]<.48)]
 if len(low)<40 or len(high)<40:return
                                                                                       
 def width(points):
  lo,hi=np.quantile(points[:,1],[.02,.98]);return max(abs(lo),abs(hi))*2 if lo<-.15 and hi>.15 else None
 wb=width(low);wc=width(high)
 if wb is None or wc is None:return
 wb=float(wb);wc=float(wc);top=float(np.quantile(Q[:,2],.99))
                                                                             
                                                                         
 sid='shape_'+e['id']
 sources[sid]={'kind':'fitted','ref':'conf=4 sensor-agreeing depth in GT instance masks','inputs':['labels/depth','labels/depth_conf','labels/inst'],'support_points':len(Q),'measured':{'body_width_ratio':wb,'cabin_width_ratio':wc,'roof_z_ratio':top},'limitations':'Body/cabin longitudinal extent and axle geometry unobserved; frozen template glyph retained.'}
 e['observed_shape']={'body_width_m':wb*z[1],'upper_width_m':wc*z[1],'roof_z_local_m':top*z[2],'source':sid}
 e['fit']['sensor_shape_support']=len(Q)
 e.setdefault('notes',{})['shape_limit']='Only partial transverse profiles measured; no invented longitudinal subdivision or axle positions. Renderer uses frozen tmpl-0.2a schematic glyph.'

def facility_panels(objects,P,seg,existing,sources):

 panels=[];audit={}
 for o in objects:
  if o['box_src']=='gt' or o['src_cls'] not in ['traffic_light','traffic_sign','fence']:continue
  bc=o.get('boxcheck',{});tier=bc.get('conf_tier','U');rec=bc.get('recommended');tr=o.get('track',[])
  if not tr:continue
  if rec=='drop':audit[o['uid']]={'status':'rejected','reason':'boxcheck recommends drop'};continue
  box=bc.get('alt_boxes',{}).get('sensor') if rec=='sensor' else tr[0]
  if box is None:box=tr[0]
  c=np.array(box['center']);s=np.array(box['size']);R=np.array(box['R']);code=9 if o['src_cls']=='traffic_light' else 8
  Q=P[seg==code];local=(Q-c)@R;inside=np.all(abs(local)<s/2+.2,axis=1);local=local[inside]
  if tier not in ['A','B'] and len(local)<12:
   audit[o['uid']]={'status':'unresolved','reason':'C/U extent lacks matching sensor points','sensor_points':len(local)};continue
  if o['src_cls']=='fence':continue                                                              
  if len(local)>=12:
   lo=np.quantile(local,.02,axis=0);hi=np.quantile(local,.98,axis=0);c=c+(lo+hi)/2@R.T;s=np.maximum(hi-lo,.015)
                                                                                            
  duplicate=None
  for e in existing+panels:
   sem=e.get('semantic_class',e['class'])
   if sem!=o['src_cls'] or 'pose' not in e:continue
   ce=np.array(e['pose']['center']);se=np.array(e['size_xyz']);Re=np.array(e['pose'].get('R',np.eye(3)))
   if np.all(abs((c-ce)@Re)<se/2+.15) and np.linalg.norm(c-ce)<max(.4,min(np.linalg.norm(s),np.linalg.norm(se))*.6):duplicate=e['id'];break
  if duplicate:audit[o['uid']]={'status':'duplicate_observation','entity':duplicate};continue
  import hashlib
  uid='panel_'+hashlib.sha256(o['uid'].encode()).hexdigest()[:12];sid='src_'+uid
  sources[sid]={'kind':'fitted','ref':o['uid'],'inputs':['labels/objects_merged.json','points.npz:lidar_seg'],'boxcheck_tier':tier,'sensor_points':len(local),'method':'sensor 2/98 percentiles inside candidate OBB' if len(local)>=12 else 'A/B independently rechecked pseudo box'}
  role={'shape':'box','center':c.tolist(),'size_xyz':s.tolist(),'R':R.tolist()}
  panels.append({'id':uid,'layer':'object','class':'other_object','semantic_class':o['src_cls'],'subtype':o['src_cls']+'_head_or_board','src_cls':o['src_cls'],'template':'small_object','motion':'S','pose':{'center':c.tolist(),'R':R.tolist()},'size_xyz':s.tolist(),'parts':{'body':[role]},'presence':'present','visibility':'visible','extent':{'scope':'observed_only'},'state':'unknown','missing':{'mount':'not_observed'},'verification':'unverified','provenance':{'class':sid,'pose':sid,'size_xyz':sid,'parts.body':sid},'render_status':{'status':'rendered','reason':'A/B source or sensor-supported local facility component'},'label_uids':[o['uid']],'fit':{'candidates':[{'template':'small_object','score':None,'status':'selected','reason':'Observed board/head only; no support dimensions'}],'gate':'partial_observation'}})
  audit[o['uid']]={'status':'represented','entity':uid,'sensor_points':len(local),'tier':tier}
 return panels,audit

                      

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,hashlib,copy,collections
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial import cKDTree, ConvexHull
from scipy import ndimage
from surfaces import mesh_ground, refine_facades
from measurements import sample_depth, measured_vehicle_parts, facility_panels
sys.path.insert(0,str(Path(__file__).resolve().parent.parent));import common_far as CF              

VERSION='waymo-label-pipeline-1.0-final+v2far_v20'
np.random.seed(0)
cv2.setNumThreads(1)

class Pack:
 def __init__(self,path): self.path=Path(path); self.hashes={}
 def read(self,rel):
  assert rel=='cameras.json' or rel=='points.npz' or rel.startswith('labels/')
  assert not any(s in ('frames','frames_all') for s in Path(rel).parts)
  p=self.path/rel
  if not p.exists():return None
  b=p.read_bytes();self.hashes[rel]=hashlib.sha256(b).hexdigest();return b
 def js(self,rel):
  b=self.read(rel);return json.loads(b) if b else None
 def png(self,rel):
  b=self.read(rel);return cv2.imdecode(np.frombuffer(b,np.uint8),-1) if b else None

def rot(R):
 original=np.array(R,float)
 assert original.shape==(3,3) and np.isfinite(original).all()
 assert np.linalg.norm(original.T@original-np.eye(3))<.02 and np.linalg.det(original)>0, 'source pose is not a rigid right-handed rotation'
 u,_,v=np.linalg.svd(original);r=u@v
 if np.linalg.det(r)<0:u[:,-1]*=-1;r=u@v
 return r

def base(eid,cls,template,layer='object'):
 return dict(id=eid,layer=layer,**{'class':cls},template=template,motion='S',presence='present',visibility='visible',state='unknown',extent={'scope':'observed_only'},render_only=False,render_status={'status':'rendered','reason':'supported geometry'},missing={},provenance={},observations=[])

def candidate(template,reason,status='selected'):
 return {'template':template,'status':status,'score':None,'reason':reason}

def obs(f,cam,source):
 return {'frame':int(f),'t':cam[f]['t'],'camera_id':'FRONT','clip':cam[f]['clip'],'source_frame':cam[f]['clip_frame'],'source':source}

def normalize_geom(g):
 g=copy.deepcopy(g)
 if g['type']=='slab_chain':g['parts']=[normalize_geom(x) for x in g['parts']]
 if g['type']=='extruded_polygon':
                                                                    
  for key in ['outer_uv']:
   a=np.array(g[key],np.float32)
   b=cv2.approxPolyDP(a,.12,True).reshape(-1,2)
   if len(b)>=3:g[key]=b.astype(float).tolist()
  g['thickness']=None
  g['render_thickness']={'value':.015,'source':'display_default'}
 return g

def structure_entities(st,sources):
 es=[]
 for se in st['entities']:
  cls=se['cls'];g=normalize_geom(se['geometry'])
  tmpl={'slab_chain':'surface_region','swept_profile':'curb_sweep','extruded_polygon':'facade_plane'}[g['type']]
  e=base('str_'+se['id'],cls,tmpl,'structure');e['geom']=g
  e['provenance']={'class':'lidar_semantic','geom':'structure_fit','geom.render_thickness':'display'}
  e['src_cls']=se.get('src_cls',cls);e['subtype']=se.get('subtype',cls)
  e['missing']=se.get('missing',{});e['extent']=se.get('extent',{'scope':'observed_only'})
  e['verification']='unverified';e['verification_detail']={'source_qc':st.get('qc',{}).get(cls),'independent_of_holdout':False}
  e['fit']={'candidates':[candidate(tmpl,'Source geometric structure; no back depth completion')],'gate':'partial_observation'}
  if cls=='building':e['missing']['building_depth']='not_observed';e['blocks_motion']='unknown'
  es.append(e)
 return es

def semantic_votes(pack,cameras,objects):
 counts=collections.defaultdict(lambda:np.zeros(19,np.int64)); observations=collections.defaultdict(list)
                                                                                   
 for f,c in enumerate(cameras):
  if f%5:continue
  ins=pack.png(f'labels/inst/{f:05d}.png');seg=pack.png(f'labels/seg/{f:05d}.png')
  if ins is None or seg is None:continue
  if ins.shape!=seg.shape:seg=cv2.resize(seg,(ins.shape[1],ins.shape[0]),interpolation=cv2.INTER_NEAREST)
  for oid in np.unique(ins):
   if oid==0:continue
   mask=ins==oid;n=int(mask.sum());uid=f'{c["clip"]}:{oid}'
   votes=np.bincount(seg[mask].clip(0,18),minlength=19);counts[uid]+=votes
   observations[uid].append({'frame':f,'pixels':n,'mode_seg':int(votes.argmax())})
 return counts,observations

def pose_data(pack,cameras):
 poses={};skeleton=None;stats=collections.Counter();gt={}
 for clip in dict.fromkeys(c['clip'] for c in cameras):
  cc=[c for c in cameras if c['clip']==clip];offset=cc[0]['frame']
  meta=pack.js(f'labels/{clip}/meta.json') or {};T=np.array(meta.get('structure',{}).get('T_clip_to_structure',np.eye(4)))
  d=pack.js(f'labels/{clip}/humans_pose_v2.json')
  if d:
   skeleton={'names':d['joint_names'],'parents':d['parents']}
   for h in d['persons']:
    for f in h['frames']:
     stats[f['tier']]+=1
     if f['tier'] not in ['A','B'] or not f.get('chosen'):continue
     if f.get('physical',{}).get('chosen',{}).get('flag') not in (None,'ok'):continue
     xyz=np.array(f['chosen']['kp3d_world'],float)@T[:3,:3].T+T[:3,3]
     if not np.isfinite(xyz).all():continue
     poses[(clip,h['id'],offset+f['f'])]=(xyz,f['tier'])
  d=pack.js(f'labels/{clip}/humans.json') or []
  for h in d:
   sk=h.get('skeleton',{})
   for f in sk.get('frames',[]):
    if 'kp3d_world' in f:
     gt[(clip,h['id'],offset+f['f'])]={'names':sk['joints'],'xyz':[(T[:3,:3]@np.array(x)+T[:3,3]).tolist() if x is not None else None for x in f['kp3d_world']]}
 return poses,skeleton,stats,gt

def object_entities(objects,cameras,votes,observations,poses,skeleton,gt,sources):
 groups=collections.defaultdict(list);es=[]
 for o in objects:
  if o['box_src']=='gt':groups[o.get('phys_id') or o['uid']].append(o)
 for pid,gg in sorted(groups.items()):
  raw=gg[0]['src_cls'];uid='gt_'+hashlib.sha256(pid.encode()).hexdigest()[:14]
  source='src_'+uid;sources[source]={'kind':'annotation','ref':'labels/objects_merged.json','inputs':[o['uid'] for o in gg],'physical_id':pid}
  tracks={}
  for o in gg:
   for t in o['track']:
    tr={'center':t['center'],'size_xyz':t['size'],'R':rot(t['R']).tolist()}
    if t['frame']>=0:tr.update(frame=t['frame'],t=cameras[t['frame']]['t'])
    tracks[t['frame']]=tr
  if not tracks:continue
  cls={'vehicle':'vehicle','pedestrian':'person','cyclist':'rider_vehicle','sign':'traffic_sign'}.get(raw,'unknown_object')
  template={'person':'person_mannequin','rider_vehicle':'person_mannequin','traffic_sign':'pole_assembly'}.get(cls,'obb')
  evidence=sum((votes[o['uid']] for o in gg if o['uid'] in votes),start=np.zeros(19,np.int64))
  cand=[]
  if cls=='vehicle':
   auto=evidence[13:16];n=int(auto.sum());winner=int(auto.argmax())
   if n>=100 and auto[winner]/n>=.7:
    cls=['car','truck','bus'][winner];template=cls
   cand=[candidate(x,'instance semantic vote '+str(auto.tolist()),'selected' if x==template else 'not_supported') for x in ['car','truck','bus','obb']]
  e=base(uid,cls,template);e['src_id']=pid;e['label_uids']=[o['uid'] for o in gg];e['src_cls']=raw
  e['extent']={'scope':'full'};e['provenance']={'class':source if cls not in ['car','truck','bus'] else 'semantic','size_xyz':source,'parts':'template_glyph'}
  e['fit']={'candidates':cand or [candidate(template,'GT class and extent')],'gate':'not_testable_from_box','coverage':'GT envelope only; unobserved parts schematic'}
  if template in ['car','truck','bus']:e['variant']='full';e['front_axis']='+x';e['yaw_source']='annotation'
  if -1 in tracks:
   tr=tracks[-1];e['pose']={'center':tr['center'],'R':tr['R']};e['size_xyz']=tr['size_xyz'];e['provenance']['pose']=source
  else:
   e['motion']='R';e['track']=[tracks[f] for f in sorted(tracks)];e['provenance']['track']=source
   e['valid']=[]
   fs=sorted(tracks);start=last=fs[0]
   for f in fs[1:]:
    if f>last+1:e['valid'].append([cameras[start]['t'],cameras[last]['t']]);start=f
    last=f
   e['valid'].append([cameras[start]['t'],cameras[last]['t']]);e['missing']['track']='not_annotated'
  for o in gg:
   for v in observations.get(o['uid'],[]):e['observations'].append(obs(v['frame'],cameras,'instance_pseudo'))
  if template=='pole_assembly':
   e['parts']={'sign_board':[{'shape':'box','center':e['pose']['center'],'size_xyz':e['size_xyz'],'R':e['pose']['R']}]}
   e['provenance']['parts.sign_board']=source;e['plate_axis']=int(np.argmin(e['size_xyz']));e['extent']={'scope':'partial'};e['missing']['mount']='not_observed';e['source_anomaly']={'type':'partial_annotation','evidence':'GT sign OBB annotates board only, not its support; sign board is not a standing object','excluded_checks':['grounding'],'geometry_preserved':True}
  if template=='person_mannequin':
   e['body_pose']='unknown';e['synthetic_glyph']=True
   jf=[];gobs=[]
   if cls=='person' and e['motion']=='R':
    for o in gg:
     for t in o['track']:
      f=t['frame'];p=poses.get((o['clip'],o['id'],f));gp=gt.get((o['clip'],o['id'],f))
      if gp:gobs.append({'frame':f,'t':cameras[f]['t'],**gp})
      if p is None:continue
      xyz,tier=p; local=(xyz-np.array(t['center']))@rot(t['R']); sz=np.array(t['size'])
      if np.mean(np.all(np.abs(local)<sz*.5+.15,axis=1))<.9:continue
      jf.append({'frame':f,'t':cameras[f]['t'],'xyz':xyz.tolist(),'tier':tier})
   if jf:
    jf=sorted({f['frame']:f for f in jf}.values(),key=lambda x:x['frame'])
                                                                     
    keep=[];prev=None
    for f in jf:
     a=np.array(f['xyz']);root=a[0];shape=a-root
     if prev and f['frame']==prev[0]+1 and np.median(np.linalg.norm(shape-prev[1],axis=1))>.25:continue
     keep.append(f);prev=(f['frame'],shape)
    e['template']='person_skeleton';e['motion']='H';e['joints']={**skeleton,'frames':keep};e['provenance']['joints']='pose_v2';e['body_pose']='measured_partial';e['synthetic_glyph']=False
    e['missing']['joints']='not_observed';e['notes']={'fallback':'Frames without accepted joints use GT envelope, never interpolate pose.'}
   if gobs:
    e['gt_joint_observations']=gobs
    if e['template']=='person_mannequin':
     names=['head_center','left_shoulder','left_elbow','left_wrist','left_hip','left_knee','left_ankle','right_shoulder','right_elbow','right_wrist','right_hip','right_knee','right_ankle']
     frames=[]
     for f in gobs:
      indices=[f['names'].index(n) for n in names]
      if all(f['xyz'][j] is not None for j in indices):frames.append({'frame':f['frame'],'t':f['t'],'xyz':[f['xyz'][j] for j in indices],'source':'gt_joints'})
     if frames:
      e['template']='person_skeleton';e['motion']='H';e['body_pose']='gt_sparse';e['synthetic_glyph']=False
      e['joints']={'names':['head']+names[1:],'parents':[-1,0,1,2,1,4,5,0,7,8,7,10,11],'frames':sorted(frames,key=lambda f:f['frame'])}
      e['provenance']['joints']='gt_joints';e['provenance']['joints.parents']='template_glyph';e['missing']['joints']='not_annotated'
      e['fit']={'candidates':[candidate('person_skeleton','All 13 rendered joints directly annotated in source frames')],'gate':'sparse_gt_no_interpolation'}
  es.append(e)
 return es

def point_components(P,spacing,min_points=12):
 if not len(P):return []
                                                                      
 q=np.floor(P[:,:2]/spacing).astype(int);q0=q.min(0);q-=q0;shape=q.max(0)+3
 if np.prod(shape)>10_000_000:return []
 grid=np.zeros(tuple(shape),np.uint8);grid[q[:,0],q[:,1]]=1
 labs,n=ndimage.label(grid,np.ones((3,3)));ids=labs[q[:,0],q[:,1]]
 return [P[ids==i] for i in range(1,n+1) if np.count_nonzero(ids==i)>=min_points]

def fitted_box(P):
 xy=P[:,:2];r=cv2.minAreaRect(xy.astype(np.float32));a=np.deg2rad(r[2]);R=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
 z=P@R;lo=np.quantile(z,.01,axis=0);hi=np.quantile(z,.99,axis=0)
 return (lo+hi)/2@R.T,np.maximum(hi-lo,.01),R

def sensor_objects(P,seg,sources):
 es=[]
 for code,cls in [(10,'pole'),(16,'tree_trunk'),(15,'vegetation')]:
  pts=P[seg==code]; comps=point_components(pts,.45 if code!=15 else .7,20 if code!=15 else 60)
  for i,Q in enumerate(comps):
   c,s,R=fitted_box(Q)
   if code!=15 and (s[2]<.5 or max(s[:2])>.9):continue
   if code==15 and (s.min()<.15 or s[2]<.5):continue
   uid=f'lidar_{cls}_{i:03d}';src='src_'+uid
   sources[src]={'kind':'fitted','ref':'points.npz','inputs':['P','lidar_seg'],'n_points':len(Q),'range':{'min':Q.min(0).tolist(),'max':Q.max(0).tolist()},'method':'connected semantic support; robust 1/99 percentiles'}
   e=base(uid,'vegetation' if code==15 else 'pole','vegetation_mass' if code==15 else 'pole')
   e['pose']={'center':c.tolist(),'R':R.tolist()};e['size_xyz']=s.tolist();e['provenance']={'class':'lidar_semantic','pose':src,'size_xyz':src}
   if code==15:
    local=(Q-c)@R/(s/2);scale=float(np.min(s)/2)
    distances={'ell':abs(np.linalg.norm(local,axis=1)-1)*scale,'box':abs(np.max(abs(local),axis=1)-1)*scale,'cyl':np.minimum(abs(np.linalg.norm(local[:,:2],axis=1)-1)*min(s[:2])/2,abs(abs(local[:,2])-1)*s[2]/2),'cone':np.minimum(abs(np.linalg.norm(local[:,:2],axis=1)-(1-local[:,2])/2)*min(s[:2])/2,abs(local[:,2]+1)*s[2]/2)}
    scores={k:float(np.quantile(d,.75)) for k,d in distances.items()};chosen=min(scores,key=scores.get)
    e['parts']={'mass':[{'shape':chosen,'center':c.tolist(),'size_xyz':s.tolist(),'R':R.tolist()}]};e['provenance']['parts.mass']=src;e['blocks_motion']='unknown';e['see_through']='unknown';e['subtype']='observed_canopy';e['missing']['trunk']='not_observed'
   else:
    norm=(Q-c)@R/(s/2);distance_box=abs(np.max(abs(norm),axis=1)-1)*min(s)/2;distance_cyl=np.minimum(abs(np.linalg.norm(norm[:,:2],axis=1)-1)*min(s[:2])/2,abs(abs(norm[:,2])-1)*s[2]/2)
    shaft_scores={'box':float(np.quantile(distance_box,.75)),'cyl':float(np.quantile(distance_cyl,.75))};shaft_shape=min(shaft_scores,key=shaft_scores.get)
    e['parts']={'pole':[{'shape':shaft_shape,'axis':2,'center':c.tolist(),'size_xyz':s.tolist(),'R':R.tolist()}]};e['provenance']['parts.pole']=src
    e['subtype']='observed_tree_trunk' if code==16 else 'observed_shaft'
    e['source_anomaly']={'type':'partial_sensor_extent','evidence':'Semantic point component records visible shaft, not full grounded extent; bottom contact is unobserved','excluded_checks':['grounding'],'geometry_preserved':True};e['missing']['contact']='not_observed'
   e['verification']='unverified';e['verification_detail']={'support_points':len(Q),'not_independent_of_labels':True}
   e['fit']={'candidates':[candidate(e['template'],'Semantic connected component, observed extent only')],'gate':'partial_observation'}
   if code!=15:e['fit']['candidates']=[{'template':'column','shape':k,'score_m':v,'status':'selected' if k==shaft_shape else 'higher_observed_surface_residual','reason':'p75 observed point-to-surface residual'} for k,v in shaft_scores.items()]
   if code==15:e['fit']['candidates']=[{'template':'vegetation_mass','shape':k,'score_m':val,'status':'selected' if k==chosen else 'higher_observed_surface_residual','reason':'p75 one-sided distance; cannot assess hidden side silhouette'} for k,val in scores.items()]
   es.append(e)
 return es

def main(path,out):
 pack=Pack(path);cams=pack.js('cameras.json');objects=pack.js('labels/objects_merged.json')['objects'];st=pack.js('labels/structure.json')
 assert cams.get('units')=='m' and cams.get('up')=='z'
 cameras=cams['frames'];assert all(c['frame']==i for i,c in enumerate(cameras))
 sources={'lidar_semantic':{'kind':'annotation','ref':'Waymo lidar_segmentation','inputs':['points.npz:lidar_seg']},'structure_fit':{'kind':'fitted','ref':'labels/structure.json','inputs':['Waymo LiDAR + map'],'range':st.get('qc')},'display':{'kind':'prior','ref':'15 mm numerical rendering backing; not measured wall thickness','inputs':[]},'semantic':{'kind':'inferred','ref':'SegFormer instance-conditioned multi-frame votes','inputs':['labels/seg','labels/inst']},'template_glyph':{'kind':'prior','ref':'tmpl-0.2a frozen schematic parts within measured GT envelope; not measurements','inputs':['docs/templates.json']},'gt_joints':{'kind':'annotation','ref':'Waymo lidar_hkp 3D joints; incomplete source frames preserved separately','inputs':['labels/*/humans.json']},'pose_v2':{'kind':'fitted','ref':'A/B fused GT-box-anchored pose v2; no Human3R raw root','inputs':['labels/*/humans_pose_v2.json']}}
 sources['component_mapping']={'kind':'inferred','ref':'A-4 partial component compatibility mapping; original category retained in semantic_class','inputs':['docs/templates.json']}
 for o in objects:
  for t in o.get('track',[]):
   assert np.isfinite(t['center']).all() and np.all(np.asarray(t['size'])>0)
   assert t['frame']==-1 or 0<=t['frame']<len(cameras)
 es=structure_entities(st,sources)
 votes,observations=semantic_votes(pack,cameras,objects)
 poses,sk,stats,gt=pose_data(pack,cameras)
 es+=object_entities(objects,cameras,votes,observations,poses,sk,gt,sources)
 import io
 data=np.load(io.BytesIO(pack.read('points.npz')));P=data['P'];seg=data['lidar_seg']
 es+=sensor_objects(P,seg,sources)
 clouds,facade_points,facade_frames=sample_depth(pack,cameras,objects,cams["width"],cams["height"])
 for e in es:
  if e['template']=='car' and e['motion']=='R':measured_vehicle_parts(e,clouds.get(e.get('src_id')),sources)
  if e['template']=='pole':
   e['semantic_class']='tree_trunk' if e['subtype']=='observed_tree_trunk' else 'pole';e['class']='other_structure';e['template']='column';e['parts']['shaft']=e['parts'].pop('pole');e['provenance']['parts.shaft']=e['provenance'].pop('parts.pole');e.pop('source_anomaly',None)
  if e['class']=='traffic_sign':
   e['semantic_class']='traffic_sign';e['class']='other_object';e['subtype']='traffic_sign_board';e['template']='small_object';e['parts']['body']=e['parts'].pop('sign_board');e['provenance']['parts.body']=e['provenance'].pop('parts.sign_board');e.pop('source_anomaly',None)
 panels,panel_audit=facility_panels(objects,P,seg,es,sources);es+=panels
 es=refine_facades(es,P,seg,facade_points,facade_frames,sources)
                                                                                                                    
 far_status={}
 if CF.enabled():
  cand=CF.far_candidates(objects)
  scale_of=lambda clip:(pack.js(f'labels/{clip}/meta.json') or {}).get('depth_scale',.004)
  pts=CF.collect(pack.png,cameras,cams['width'],cams['height'],scale_of,cand,5)
  fjs=pack.js('labels/objects_farbld_v2.json');farbld=CF.load_farbld(fjs)
  geoms=[e['geom'] for e in es if e['template']=='facade_plane']
  emitted,far_status=CF.far_facades(cand,pts,farbld,geoms,np.random.default_rng([0,1022]),None)
  sources['far_pseudo']={'kind':'fitted','ref':'labels/depth conf>=3 inside the instance mask','inputs':['labels/depth','labels/depth_conf','labels/inst','labels/objects_merged.json'],'method':'vertical RANSAC plane, inlier band max(0.18 m, 0.04 x range)'}
  sources['far_farbld']={'kind':'fitted','ref':'labels/objects_farbld_v2.json facade (box_src far_facade_fit)','inputs':['labels/objects_farbld_v2.json'],'present':fjs is not None}
  sources['far_boxface']={'kind':'fitted','ref':'labels/objects_merged.json box_src fit box, face towards the mean observing camera','inputs':['labels/objects_merged.json']}
  for o,g,src,qual,cov in emitted:
   e=base('far_'+hashlib.sha256(o['uid'].encode()).hexdigest()[:12],CF.cls_of(o),'facade_plane','structure');e['geom']=g
   sk={'pseudo_conf3':'far_pseudo','far_facade_fit':'far_farbld','fit_box_face':'far_boxface'}[src]
   e['provenance']={'class':'semantic','geom':sk,'geom.render_thickness':'display'};e['src_cls']=o.get('src_cls');e['label_uids']=[o['uid']]
   e['missing']={'building_depth':'not_observed','openings':'not_observed'};e['extent']={'scope':'observed_only'};e['verification']='unverified'
   e['fit']={'candidates':[candidate('facade_plane','far-building branch: '+src)],'gate':'partial_observation','far_source':src,'quality':qual,'coverage_by_existing_facades':cov}
   e['far_v2']=True;es.append(e)
 ground,crossings=mesh_ground(st,P,seg)
 es=[e for e in es if e['class'] not in ['road','sidewalk','crosswalk']]
 for item in ground:
  e=base(item.pop('id'),item.pop('class'),'surface_region','structure');e.update(item);e['provenance']={'class':'ground_class','geom':'ground_fit'};e['verification']='unverified';es.append(e)
 sources['ground_class']={'kind':'inferred','ref':'Source map/semantic region class, extended inside enclosed sampling holes only where actual LiDAR agrees with the surrounding surface','inputs':['points.npz','labels/structure.json']}
 sources['ground_fit']={'kind':'fitted','ref':'Continuous triangulation on semantic LiDAR and bounded source structure footprints','inputs':['points.npz','labels/structure.json'],'method':'local robust planes, shared vertices; adaptive residual-driven refinement'}
 for e in es:
  if e.get('semantic_class'):
   e['provenance']['semantic_class']=e['provenance']['class'];e['provenance']['class']='component_mapping'
   e['compatibility']={'standard':'A-4','meaning':'Observed component only; semantic_class is authoritative original category','contact_status':'not_observed','legacy_class':e['class']}
  if e['id'].startswith('gt_'):
   e['geometry_authority']='source_box_and_accepted_joint_samples';e.setdefault('verification','unverified')
  if e['template']=='person_skeleton':
   e['fit']['candidates']=[candidate('person_skeleton','Reliable joints on explicitly sampled frames'),candidate('person_mannequin','Fallback only where accepted joints unavailable','fallback')]
  if e['template'] in ['car','truck','bus','person_mannequin']:
   e['display_geometry']={'source':'template_glyph','library':'tmpl-0.2a','unmeasured_parts':'schematic only; do not infer contact or fine shape accuracy'}
 rejected=[]
 for o in objects:
  if o['box_src']!='gt' and far_status.get(o['uid'],{}).get('status')=='emitted':rejected.append({'uid':o['uid'],'class':o['src_cls'],'box_src':o['box_src'],'status':'represented_far_facade','far':far_status[o['uid']]});continue
  if o['box_src']!='gt':rejected.append({'uid':o['uid'],'class':o['src_cls'],'box_src':o['box_src'],'tier':o.get('boxcheck',{}).get('conf_tier'),'recommended':o.get('boxcheck',{}).get('recommended'),'status':'candidate_only','reason':'Not emitted as a separate solid. Sensor/structure representation is independent of pseudo instance boundaries; correspondence is not claimed. See facility_disposition for accepted panels.'})
 scene={'format':'v2b-blockout-0.3','template_lib_version':'tmpl-0.2a','classes_version':'classes-0.2','scene_id':st.get('scene',Path(path).name),'dataset':'waymo','clips':cams['clips'],'scale_mode':'metric','source_to_scene':np.eye(4).tolist(),'cameras':'cameras.json','outdoor':True,'sources':sources,'entities':es,'modelled_scope':{'kind':'observed_sensor_support','all_clips':True,'unobserved':'unknown; no infinite ground or building back completion'},'notes':{'pipeline_version':VERSION,'crossing_regions':crossings,'pose_input_tiers':dict(stats),'label_disposition':rejected,'far_v2_v20':{'enabled':CF.enabled(),'status':far_status},'facility_disposition':panel_audit,'input_sha256':dict(sorted(pack.hashes.items())),'random_seed':0}}
 Path(out).write_text(json.dumps(scene,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'entities':len(es),'classes':dict(collections.Counter(e['class'] for e in es)),'output':str(out)},ensure_ascii=False))
if __name__=='__main__':
 if len(sys.argv)!=3:raise SystemExit('usage: python pipeline/run_pipeline.py <labelpack_dir> <out_scene.json>')
 main(*sys.argv[1:])

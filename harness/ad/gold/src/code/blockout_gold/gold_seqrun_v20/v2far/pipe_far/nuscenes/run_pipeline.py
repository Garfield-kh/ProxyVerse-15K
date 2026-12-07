                      

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,hashlib,copy,re,math
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import cv2
from scipy.spatial import cKDTree,ConvexHull
from ground import complement,explicit_car
sys.path.insert(0,str(Path(__file__).resolve().parent.parent));import common_far as CF              

VERSION='nuscenes-label-pipeline-1.0+mf+v2far_v20'
SEED=1018

def read(p):
    with open(p,encoding='utf8') as f:return json.load(f)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def plain(x):
    if isinstance(x,np.ndarray):return plain(x.tolist())
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x

def voxel(p,step=.10):
    if len(p)==0:return p
    _,ii=np.unique(np.floor(p/step).astype(np.int64),axis=0,return_index=True)
    return p[np.sort(ii)]

def box(p):
                                                                                 
    xy=p[:,:2];v=np.linalg.eigh(np.cov(xy.T))[1][:,-1]
    if v[0]<0:v=-v
    R=np.array([[v[0],-v[1],0],[v[1],v[0],0],[0,0,1.]])
    q=p@R;lo,hi=np.quantile(q,[.015,.985],axis=0)
    return (lo+hi)/2@R.T,np.maximum(hi-lo,.01),R

def polyworld(g):
    f=g['frame'];return np.array(f['origin'])+np.array(g['outer_uv'])@np.array([f['u'],f['v']])
def ground_at(xy,slabs):
    out=[]
    for sid,g in slabs:
        w=polyworld(g);mn=w[:,:2].min(0);mx=w[:,:2].max(0)
        if np.any(xy<mn-.01) or np.any(xy>mx+.01):continue
        f=g['frame'];n=np.array(f['w']);org=np.array(f['origin'])
        if abs(n[2])<.5:continue
        z=org[2]-np.dot(n[:2],xy-org[:2])/n[2]
        p=np.r_[xy,z]-org;uv=(float(p@np.array(f['u'])),float(p@np.array(f['v'])))
        if cv2.pointPolygonTest(np.array(g['outer_uv'],np.float32),uv,False)<0:continue
        if any(cv2.pointPolygonTest(np.array(h,np.float32),uv,False)>=0 for h in g.get('holes_uv',[])):continue
        out.append((z,sid))
    return out

def common(i,cls,template,layer='object'):
    return dict(id=i,layer=layer,**{'class':cls},template=template,motion='S',presence='present',visibility='visible',state='unknown',front_axis='unknown',extent={'scope':'observed_only'},provenance={},render_status={'status':'rendered','reason':'label-supported geometry'})

def source(scene,key,kind,ref,**kw):
    scene['sources'][key]=dict(kind=kind,ref=ref,inputs=[ref],**kw);return key

def observations(o,cams,stats):
    out=[]
    for a in o:
        rows=stats[a['clip']].get('gt' if a['box_src']=='gt' else 'static',{}).get(str(a['id']),[])
        offset=next(c['first_frame'] for c in cams['clips'] if c['clip']==a['clip'])
        if rows:
            for r in rows:
                out.append(dict(clip=a['clip'],camera_id='CAM_FRONT',frame_range=[offset+r[0],offset+r[0]],presence='present',visibility='visible',**{'proj_area_px@720':round(r[4]*(720/450)**2,2)},source='instance_mask_pseudo',inst_conf=r[1]))
    return out

def collect_sensor(root,cams,objects):



    ids=defaultdict(dict)
    for o in objects:
        if o['box_src']!='gt':ids[o['clip']][o['id']]=o['uid']
    pp=defaultdict(list);ff=defaultdict(list);allp=[]
    for ca in cams['frames']:
        g=ca['frame']
        if g%3:continue
        p=root/'sensor_depth'/f'{g:05d}.png'
        if not p.exists():continue
        d=cv2.imread(str(p),-1)
        ins=cv2.imread(str(root/'labels/inst'/f'{g:05d}.png'),-1)
        seg=cv2.imread(str(root/'labels/seg'/f'{g:05d}.png'),-1)
        if ins is None:continue
        ins=cv2.resize(ins,(d.shape[1],d.shape[0]),interpolation=cv2.INTER_NEAREST)
        v,u=np.where(d>0);z=d[v,u].astype(float)*.001
        K=np.array(ca['K']);K[0]*=d.shape[1]/cams['width'];K[1]*=d.shape[0]/cams['height']
        pc=np.c_[(u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z]
        T=np.array(ca['c2w']);pw=pc@T[:3,:3].T+T[:3,3]; lab=ins[v,u]
        allp.append(pw)
        for k in np.unique(lab):
            if int(k) not in ids[ca['clip']]:continue
            uid=ids[ca['clip']][int(k)];q=pw[lab==k]
            if len(q)>=3:pp[uid].append(q);ff[uid].append(g)
    return {k:voxel(np.concatenate(v)) for k,v in pp.items()},ff

MAX_FACADES=int(__import__('os').environ.get('V2B_MAX_FACADES','3'))
def fit_plane(p,rng):
                                                                                 
    if len(p)<40:return None
    q=p[::max(1,len(p)//5000)];xy=q[:,:2];best=None
    for _ in range(120):
        i,j=rng.choice(len(q),2,replace=False);v=xy[j]-xy[i];norm=np.linalg.norm(v)
        if norm<1:continue
        n=np.array([-v[1],v[0]])/norm;dist=np.abs((xy-xy[i])@n);mask=dist<.18
        score=int(mask.sum())
        if best is None or score>best[0]:best=(score,mask)
    if best is None or best[0]<40 or best[0]/len(q)<.35:return None
    fitq=q[best[1]];c=fitq[:,:2].mean(0);n=np.linalg.eigh(np.cov(fitq[:,:2].T))[1][:,0]
    mask=np.abs((p[:,:2]-c)@n)<.22;p=p[mask]
    u=np.array([-n[1],n[0],0]);v=np.array([0,0,1.]);w=np.cross(u,v)
    org=np.r_[c,0.];uv=(p-org)@np.array([u,v]).T;lo,hi=np.quantile(uv,[.01,.99],axis=0)
    if hi[0]-lo[0]<1.5 or hi[1]-lo[1]<1:return None
    uv=uv[(uv[:,0]>=lo[0])&(uv[:,0]<=hi[0])&(uv[:,1]>=lo[1])&(uv[:,1]<=hi[1])]
    hull=ConvexHull(uv);poly=uv[hull.vertices]
    poly=cv2.approxPolyDP(poly.astype(np.float32),.12,True)[:,0,:]
    resid=np.abs((p-org)@w)
    return dict(type='extruded_polygon',frame=dict(origin=org.tolist(),u=u.tolist(),v=v.tolist(),w=w.tolist()),outer_uv=poly.tolist(),holes_uv=[],extrude='-w',thickness=None,render_thickness=dict(value=.03,source='display_default')),dict(n_points=len(p),inlier_fraction=round(best[0]/len(q),4),residual_p90_m=float(np.quantile(resid,.9)),observed_range=np.ptp(p,axis=0).tolist())

def main(root,out):
    rng=np.random.default_rng(SEED);root=Path(root);cams=read(root/'cameras.json');structure=read(root/'labels/structure.json');objects=read(root/'labels/objects_merged.json')['objects']
    scene=dict(format='v2b-blockout-0.3',template_lib_version='tmpl-0.2a',classes_version='classes-0.2',scene_id=structure['scene'],dataset='nuscenes',clips=cams['clips'],scale_mode='metric',source_to_scene=np.eye(4).tolist(),cameras='cameras.json',outdoor=True,sources={},entities=[],backdrop=[],notes=dict(pipeline=VERSION,seed=SEED,zfix='zfix-v16b already applied; no coordinate correction',limitations=[]),modelled_scope=dict(type='label_supported_observed_extent',frame_range=[cams['frames'][0]['frame'],cams['frames'][-1]['frame']],unobserved='unknown; no inferred buildings or ground outside measured extent'))
    source(scene,'map','annotation','labels/structure.json',note='Official map class and XY boundary; observed footprint clipping is fitted')
    source(scene,'ground_fit','fitted','labels/structure.json',upstream_qc=structure['qc'],note='LiDAR-ground height fits, not independent of structure QC')
    source(scene,'display','prior','tmpl-0.2a',note='Display extrusion thickness only; not measured')
    source(scene,'gt_box','annotation','labels/objects_merged.json',note='GT boxes already lwh in this labelpack, R columns local axes, zfix applied')
    source(scene,'template','prior','tmpl-0.2a',note='Registered fixed vehicle parts / neutral mannequin, approved box-only completion')
    source(scene,'pseudo_class','inferred','labels/objects_merged.json',note='Pseudo segmentation family; not sensor semantics')
    source(scene,'pose_pseudo','inferred','labels/*/humans_pose_v2.json',note='Box-anchored poses, correlated models; insufficient temporal coverage for articulated output')
    hashes={str(p.relative_to(root)):digest(p) for p in [root/'cameras.json',root/'labels/objects_merged.json',root/'labels/structure.json',root/'points.npz']}
    stats={};raw={};pose_summary={}
    for c in cams['clips']:
        cp=root/'labels'/c['clip'];meta=read(cp/'meta.json');zfix=read(cp/'zfix_clip_v16.json')
        assert meta.get('structure',{}).get('z_corrected') is True,'requires corrected clip labels'
        assert zfix['version']=='zfix-v16b-clip'
        for fname in ['meta.json','zfix_clip_v16.json','objects.json','inst_stats.json','humans_pose_v2.json']:
            if (cp/fname).exists():hashes[str((cp/fname).relative_to(root))]=digest(cp/fname)
        stats[c['clip']]=read(cp/'inst_stats.json')
        raw[c['clip']]={x['id']:x for x in read(cp/'objects.json')}
        if (cp/'humans_pose_v2.json').exists():pose_summary[c['clip']]=read(cp/'humans_pose_v2.json')['summary']
    scene['notes']['input_sha256']=hashes;scene['notes']['pose_layer_audit']=pose_summary
                                                                                       
    groups=defaultdict(list)
    for e in structure['entities']:
        gid=re.sub(r'_(\d{3})_\d+$',r'_\1',e['id']);groups[gid].append(e)
    slabs=[]
    for gid,es in sorted(groups.items()):
        a=es[0];cl=a['cls'];cls='ground' if cl=='parking' else ('road' if cl=='crosswalk' else cl)
        e=common('map_'+gid,cls,'surface_region','structure');e['src_cls']=cl
        if cl in ('parking','crosswalk'):e['subtype']=cl+'_surface'
        parts=[]
        for x in es:
            g=x['geometry'];parts.extend(copy.deepcopy(g.get('parts',[g])))
                                                                                       
        for g in parts:
            for key in ['outer_uv']:
                p=np.array(g[key],np.float32);p=cv2.approxPolyDP(p,.06,True)[:,0,:]
                if len(p)>=3:g[key]=p.tolist()
            slabs.append((e['id'],g))
        e['geom']={'type':'slab_chain','parts':parts};e['provenance']={'class':'map','geom':'ground_fit','geom.outer_uv':'map','geom.render_thickness':'display'}
        e['src_ids']=[x['id'] for x in es];e['missing']={'thickness':'not_observed'}
        e['verification']={'status':'unverified','note':'map / ground-layer QC is not an independent sensor test; borders preserved'}
        scene['entities'].append(e)
                                                                                         
    global_points=np.load(root/'points.npz')['P']
    for i,(geom,area) in enumerate(complement(global_points,slabs)):
        e=common('sensor_ground_'+str(i),'ground','surface_region','structure')
        e['geom']=geom;e['provenance']={'class':'ground_fit','geom':'ground_fit'}
        e['notes']={'simplified':'Connected coarse triangulation of lower LiDAR returns near map ground; maximum edge 4m, no extrapolation across larger gaps.'}
        e['observed_area_m2']=area;e['verification']='unverified';scene['entities'].append(e)
                                                         
    gt=defaultdict(list)
    for o in objects:
        if o['box_src']=='gt':gt[o.get('phys_id') or o['uid']].append(o)
    for pid,os_ in sorted(gt.items()):
        o=os_[0];cls=o['cls_v02'];template={'car':'car','truck':'truck','bus':'bus','trailer':'truck','bicycle':'two_wheeler','motorcycle':'two_wheeler','person':'person_mannequin','traffic_cone':'cone'}.get(cls,'obb')
        e=common(pid,cls,template);e['src_ids']=[a['uid'] for a in os_];e['src_cls']=o['src_cls'];e['extent']={'scope':'full'};e['provenance']={'class':'gt_box','parts':'template'}
        entries={}
        for a in os_:
            for t in a['track']:
                if t['frame']<0:continue
                entries[t['frame']]={**{k:t[k] for k in ('frame','t','center','R')},'size_xyz':t['size'],'key':t.get('key',False),'interp':t.get('interp',False)}
        ts=[entries[k] for k in sorted(entries)];assert ts
        for t in ts:
            assert np.all(np.array(t['size_xyz'])>0)
            assert np.linalg.det(t['R'])>.99
            assert abs(t['t']-cams['frames'][t['frame']]['t'])<1e-7
        static=all(a.get('moving') is False for a in os_) and cls!='person'
        if static:
            cen=np.median([t['center'] for t in ts],axis=0);sizes=np.median([t['size_xyz'] for t in ts],axis=0)
            R=np.mean([t['R'] for t in ts],axis=0);u,_,v=np.linalg.svd(R);R=u@v
            residual=np.linalg.norm(np.array([t['center'] for t in ts])-cen,axis=1)
            sid=source(scene,'static_'+str(len(scene['sources'])),'fitted','labels/objects_merged.json',residual_m=float(np.quantile(residual,.9)),range=[ts[0]['frame'],ts[-1]['frame']],note='Robust aggregation of annotated stationary identity, no ground snapping')
            e.update(pose=dict(center=cen.tolist(),R=R.tolist()),size_xyz=sizes.tolist());e['provenance'].update(pose=sid,size_xyz='gt_box')
            if template=='car':explicit_car(e)
            e['static_fit']={'n_frames':len(ts),'residual_p90_m':float(np.quantile(residual,.9)),'max_m':float(residual.max())}
        else:
            e['motion']='R';e['track']=ts;e['provenance']['track']='gt_box';e['missing']={'track':'not_annotated'}
            breaks=[0]+[i for i in range(1,len(ts)) if ts[i]['frame']!=ts[i-1]['frame']+1]+[len(ts)]
            e['valid']=[[ts[a]['t'],ts[b-1]['t']] for a,b in zip(breaks[:-1],breaks[1:])]
        if template in ('car','truck','bus','two_wheeler'):e['variant']='full';e['front_axis']='+x';e['provenance']['front_axis']='gt_box'
        if cls=='person':e.update(body_pose='unknown',synthetic_glyph=True);e.setdefault('missing',{})['joints']='not_observed';e['notes']={'simplified':'Unreliable / intermittent pseudo pose; retain neutral glyph and all GT root samples.'}
        e['observations']=observations(os_,cams,stats)
                                                                             
        checks=[]
        for t in (ts if not static else [{'frame':ts[0]['frame'],'center':e['pose']['center'],'R':e['pose']['R'],'size_xyz':e['size_xyz']}]):
            c=np.array(t['center']);r=np.array(t['R']);s=np.array(t['size_xyz']);bottom=c[2]-np.abs(r[2])@s/2
            hits=ground_at(c[:2],slabs)
            if hits:
                z,sid=min(hits,key=lambda a:abs(a[0]-bottom));gap=bottom-z
                if abs(gap)>.15:checks.append({'frame':t['frame'],'gap_m':float(gap),'ground_entity':sid})
        if checks:e['source_anomaly']={'type':'gt_penetrates' if checks[0]['gap_m']<0 else 'gt_floats','evidence':{'layers':['GT box','LiDAR-fitted map ground'],'checks':checks},'note':'GT geometry preserved; ground and annotation disagree, cause not assigned'}
        scene['entities'].append(e)
    pts,frames=collect_sensor(root,cams,objects)
    for ca in cams['frames']:
        if ca['frame']%3==0 and (root/'sensor_depth'/f"{ca['frame']:05d}.png").exists():
            for layer in ['sensor_depth','labels/inst','labels/seg']:
                path=root/layer/f"{ca['frame']:05d}.png"
                hashes[str(path.relative_to(root))]=digest(path)
                                                                                            
    candidates=[];far_defer=[]               
    for o in sorted(objects,key=lambda a:a['uid']):
        if o['box_src']=='gt':continue
        cls=o['cls_v02'];p=pts.get(o['uid'],np.empty((0,3)));fs=frames.get(o['uid'],[]);tier=o.get('boxcheck',{}).get('conf_tier','none')
        e=common(o['uid'],cls,'obb');e['src_cls']=o['src_cls'];e['src_ids']=[o['uid']];e['observations']=observations([o],cams,stats)
        e['provenance']={'class':'pseudo_class'};e['label_evidence']={'box_src':o['box_src'],'boxcheck_tier':tier,'recommended':o.get('boxcheck',{}).get('recommended'),'sensor_points':len(p),'sensor_frames':fs}
        e['verification']={'status':'unverified','note':'Sensor depth locates returns; pseudo identity/class not ground truth'}
        if o.get('kind')=='stuff':
            e['render_status']={'status':'omitted','reason':'stuff mask only; map surface used where available, no independent instance'};e['missing']={'geom':'not_observed'};scene['entities'].append(e);continue
        if len(p)<35 or len(fs)<2:
            e['render_status']={'status':'omitted','reason':'insufficient multi-frame sensor support for metric geometry; label retained'};e['missing']={'geom':'not_observed'};scene['entities'].append(e)
            if cls in CF.CLASSES:far_defer.append((o,e,'lidar_insufficient'))               
            continue
        if o.get('track'):
            b=o['track'][0];c=np.array(b['center']);s=np.array(b['size']);R=np.array(b['R']);q=(p-c)@R
            keep=(np.abs(q)<s/2+np.maximum(.5,s*.15)).all(1)
            if keep.sum()>=35:p=p[keep]
        p=voxel(p,.1)
        if len(p)<35:
            e['render_status']={'status':'omitted','reason':'too few unique sensor returns'};e['missing']={'geom':'fit_failed'};scene['entities'].append(e)
            if cls in CF.CLASSES:far_defer.append((o,e,'lidar_too_few_unique'))               
            continue
        sid=source(scene,'sensor_'+str(len(scene['sources'])),'fitted','sensor_depth/',range=fs,n_points=len(p),note='LiDAR metric returns with pseudo instance association; 1.5-98.5% robust envelope, not complete object',observed_range=np.ptp(p,axis=0).tolist())
        if cls in ('building','wall'):
            fit=fit_plane(p,rng)
            if fit:
                geom,quality=fit;e.update(layer='structure',template='facade_plane',geom=geom);e['provenance'].update(geom=sid,**{'geom.render_thickness':'display'});e['fit']=quality;e['missing']={'back_depth':'not_observed','openings':'not_observed'};scene['sources'][sid].update(quality)
            else:e['render_status']={'status':'omitted','reason':'no coherent sensor-supported facade plane'};e['missing']={'geom':'fit_failed'};far_defer.append((o,e,'lidar_plane_failed'))               
            if fit:                                                      
                pr=p.copy();g0=geom
                for kf in range(MAX_FACADES-1):
                    fr_=g0['frame'];pr=pr[np.abs((pr-np.array(fr_['origin']))@np.array(fr_['w']))>=.22]
                    f2=fit_plane(pr,rng) if len(pr)>=40 else None
                    if not f2:break
                    g0,q2=f2;e2=copy.deepcopy(e);e2['id']=e['id']+'#face%d'%(kf+1);e2['geom']=g0;e2['fit']=q2;e2['tuned_v20']='extra facade plane of the same uid'
                    scene['entities'].append(e2)
        elif cls=='vegetation':
            c,s,R=box(p)
            normalized=((p-c)@R)/(s/2)
            radial=np.linalg.norm(normalized,axis=1)
            envelope_residual=np.abs(radial-1)*np.min(s)/2
            scene['sources'][sid]['residual_m']=float(np.quantile(envelope_residual,.9))
            scene['sources'][sid]['residual_definition']='p90 approximate radial distance to observed ellipsoid envelope; not a complete-object shape error'
            e.update(template='vegetation_mass',pose=dict(center=c.tolist(),R=R.tolist()),size_xyz=s.tolist(),parts={'mass':[dict(shape='ell',center=c.tolist(),size_xyz=s.tolist(),R=R.tolist())]},blocks_motion='unknown',see_through='unknown')
            e['provenance'].update(pose=sid,size_xyz=sid,**{'parts.mass':sid});e['missing']={'trunk':'not_observed','leaf_type':'not_observed'};e['notes']={'simplified':'Observed vegetation envelope only. No invented trunk, root or crown ratio. Internal free space unresolved.'}
            e['fit']={'candidates':[{'shape':'ell','status':'selected','reason':'smooth observed foliage envelope'},{'shape':'box','status':'rejected','reason':'unobserved solid corners'},{'shape':'cone','status':'unverified','reason':'no leaf-type / taper evidence'},{'shape':'cyl','status':'unverified','reason':'no constant cross-section evidence'}],'gate':'not_evaluable_partial_returns'}
            candidates.append((e,p))
        elif cls in ('pole','traffic_sign','traffic_light','fence'):
            c,s,R=box(p)
            if cls=='pole' and max(s[:2])<1.0 and s[2]>1.0:
                e.update(template='pole',pose=dict(center=c.tolist(),R=R.tolist()),size_xyz=s.tolist(),parts={'pole':[dict(shape='cyl',axis=2,center=c.tolist(),size_xyz=s.tolist(),R=R.tolist())]});e['provenance'].update(pose=sid,size_xyz=sid,**{'parts.pole':sid})
            elif cls in ('traffic_sign','traffic_light') and min(s[:2])<.65 and max(s[:2])<3:
                role='sign_board' if cls=='traffic_sign' else 'signal_head';e.update(template='pole_assembly',pose=dict(center=c.tolist(),R=R.tolist()),size_xyz=s.tolist(),parts={role:[dict(shape='box',center=c.tolist(),size_xyz=s.tolist(),R=R.tolist())]});e['provenance'].update(pose=sid,size_xyz=sid,**{'parts.'+role:sid});e['missing']={'mount':'not_observed'}
            else:e['render_status']={'status':'omitted','reason':'mask mixes branches, arms or backgrounds; insufficient structural evidence'};e['missing']={'geom':'fit_failed'}
        else:
            e['render_status']={'status':'omitted','reason':'no supported primitive for this pseudo instance'};e['missing']={'geom':'fit_failed'}
        scene['entities'].append(e)
                                                                                                                        
    far_status={}
    if CF.enabled() and far_defer:
        why={o['uid']:w for o,_,w in far_defer};ent={o['uid']:e for o,e,_ in far_defer};cand=[o for o,_,_ in far_defer]
        scale_of=lambda clip:read(root/'labels'/clip/'meta.json').get('depth_scale',.004)
        rp=lambda rel:cv2.imread(str(root/rel),-1) if (root/rel).exists() else None
        pts_far=CF.collect(rp,cams['frames'],cams['width'],cams['height'],scale_of,cand,3)
        fp=root/'labels'/'objects_farbld_v2.json';farbld=CF.load_farbld(read(fp)) if fp.exists() else {}
        if fp.exists():hashes['labels/objects_farbld_v2.json']=digest(fp)
        geoms=[x['geom'] for x in scene['entities'] if x.get('template')=='facade_plane' and x['render_status']['status']=='rendered']
        emitted,far_status=CF.far_facades(cand,pts_far,farbld,geoms,np.random.default_rng([SEED,1022]),None)
        source(scene,'far_pseudo','fitted','labels/depth',note='conf>=3 depth inside the instance mask; vertical RANSAC plane, inlier band max(0.18 m, 0.04 x range)')
        source(scene,'far_farbld','fitted','labels/objects_farbld_v2.json',note='labels-side far facade (box_src far_facade_fit)',present=fp.exists())
        source(scene,'far_boxface','fitted','labels/objects_merged.json',note='box_src fit box, vertical face towards the mean observing camera')
        for o,g,src,qual,cov in emitted:
            e=ent[o['uid']];sk={'pseudo_conf3':'far_pseudo','far_facade_fit':'far_farbld','fit_box_face':'far_boxface'}[src]
            e.update(layer='structure',template='facade_plane',geom=g);e['render_status']={'status':'rendered','reason':'far-building branch ('+src+'); LiDAR path: '+why[o['uid']]}
            e['provenance'].update(geom=sk,**{'geom.render_thickness':'display'});e['fit']=dict(qual,far_source=src,coverage_by_existing_facades=cov);e['missing']={'back_depth':'not_observed','openings':'not_observed'};e['far_v2']=True
        for u,st_ in far_status.items():
            if st_.get('status')!='emitted':ent[u].setdefault('far_v2_status',st_)
    scene['notes']['far_v2_v20']={'enabled':CF.enabled(),'deferred':len(far_defer),'status':far_status}
                                                                                   
    used=set()
    for i,(e,p) in enumerate(candidates):
        if e['id'] in used:continue
        tree=cKDTree(p);group=[]
        for f,q in candidates[i+1:]:
            if f['id'] in used:continue
            if np.linalg.norm(np.array(e['pose']['center'])-np.array(f['pose']['center']))>max(e['size_xyz']):continue
            frac=float(np.mean(tree.query(q,k=1)[0]<.35))
            if frac>.65:
                                                                                    
                if len(p)>=len(q):group.append(f)
        for f in group:
            used.add(f['id']);f['render_status']={'status':'omitted','reason':'duplicate observed vegetation support; represented by '+e['id']};f['duplicate_of']=e['id'];e['src_ids']+=f['src_ids'];e['observations']+=f['observations']
    scene['unmodelled_labels']=[e for e in scene['entities'] if e['render_status']['status']=='omitted']
    scene['entities']=[e for e in scene['entities'] if e['render_status']['status']=='rendered']
    for e in scene['entities']:
        if isinstance(e.get('verification'),dict):
            e['verification_details']=e['verification'];e['verification']=e['verification_details']['status']
    scene['notes']['counts']={'entities':len(scene['entities']),'rendered':sum(e['render_status']['status']=='rendered' for e in scene['entities']),'omitted':len(scene['unmodelled_labels'])}
                                                                                 
    for e in scene['unmodelled_labels']:
        if e['render_status']['status']=='omitted':
            for k in ['pose','size_xyz','parts','geom']:e.pop(k,None)
            e['provenance']={k:v for k,v in e['provenance'].items() if k=='class'}
    Path(out).write_text(json.dumps(plain(scene),ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(scene['notes']['counts']))
if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('usage: python pipeline/run_pipeline.py <labelpack_dir> <out_scene.json>')
    main(sys.argv[1],sys.argv[2])

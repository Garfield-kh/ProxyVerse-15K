

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import Polygon, LineString, box
from shapely.ops import unary_union, linemerge
from shapely.strtree import STRtree

P=Path((__import__("os").environ["V2B_PROJ"]))
R=P/'blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2'
O=R/'GM/C7'
ST=Path((__import__("os").environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging'))
MOD=P/'code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'
sys.path.insert(0,str(MOD))
import _w1_ground as W
import m_ground_tri as TRI

GROUND={'terrain','road','sidewalk','ground','drivable_area','grass','carpark','parking','path','walkway','lane','curb'}
ROAD={'road','drivable_area','lane','carpark','parking'}
WALK={'sidewalk','walkway','path'}
HALFWIDTH=1.5

def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(d,f,indent=1,allow_nan=False)

def ground(o):return o.get('kind')=='stuff' and bool(o.get('poly')) and o.get('category','').lower() in GROUND

def parts(g,kind):
    if g.is_empty:return []
    if g.geom_type==kind:return [g]
    return [p for x in getattr(g,'geoms',[]) for p in parts(x,kind)]

def smooth(line):

    if line.length<5:return None
    s=np.linspace(0,line.length,max(3,int(np.ceil(line.length/.4))+1))
    q=np.array([line.interpolate(t).coords[0][:2] for t in s])
    z=gaussian_filter1d(q,1.2,axis=0,mode='nearest')
    delta=z-q;z=q+delta*np.minimum(1,.10/np.maximum(np.linalg.norm(delta,axis=1),1e-9))[:,None]
    z[0]=q[0];z[-1]=q[-1]
    out=LineString(z).simplify(.035)
    if not out.is_simple or out.hausdorff_distance(line)>.15:return None
    return out

def split_corners(line):

    q=np.asarray(line.coords)[:,:2]
    if len(q)<3:return [line]
    d=np.diff(q,axis=0);n=np.linalg.norm(d,axis=1)
    cs=(d[:-1]*d[1:]).sum(1)/np.maximum(n[:-1]*n[1:],1e-9)
    cuts=[0]+(np.flatnonzero(cs<np.cos(np.deg2rad(40)))+1).tolist()+[len(q)-1]
    return [LineString(q[a:b+1]) for a,b in zip(cuts,cuts[1:]) if b>a]

def load_map(key,scene):
    meta=json.loads(next((ST/key/'materials/labels').glob('*/meta.json')).read_text())
    off=np.asarray(meta['world_origin_offset'],float)
    allxy=np.vstack([np.asarray(o['poly'])[:,:2] for o in scene['objects'] if ground(o)])
    roi=box(*(allxy.min(0)-2),*(allxy.max(0)+2))
    evidence={'world_origin_offset':off.tolist(),'boundary_sources':[],'lane_lines':0}
    edges=[]
    if key.startswith('waymo_'):
        path=P/'data/waymo/map_v143'/(meta['seq']+'.map.json')
        d=json.loads(path.read_text());evidence['source']=str(path)

        for x in d.get('road_edge',[]):
            q=np.asarray(x['pts'],float)[:,:2]-off[:2]
            if len(q)>1:edges+=parts(LineString(q).intersection(roi),'LineString')
        evidence['lane_lines']=sum(LineString(np.asarray(x['pts'])[:,:2]-off[:2]).intersects(roi) for x in d.get('road_line',[]) if len(x.get('pts',[]))>1)
        evidence['boundary_sources']=['official road_edge'];evidence['map_pose_offset']=d.get('map_pose_offset')
    elif key.startswith('nuscenes_'):
        root=P/'data/nuscenes/trainval'
        sc=next(x for x in json.loads((root/'v1.0-trainval/scene.json').read_text()) if x['name']==meta['seq'])
        loc=next(x['location'] for x in json.loads((root/'v1.0-trainval/log.json').read_text()) if x['token']==sc['log_token'])
        path=root/'maps/expansion'/(loc+'.json');d=json.loads(path.read_text());evidence['source']=str(path)
        nodes={x['token']:np.array([x['x'],x['y']])-off[:2] for x in d['node']}
        polygons={x['token']:x for x in d['polygon']}
        def polygon(t):
            p=polygons[t]
            return Polygon([nodes[n] for n in p['exterior_node_tokens']],[[nodes[n] for n in h['node_tokens']] for h in p.get('holes',[])])
        roads=[]
        for row in d['drivable_area']:
            for token in row['polygon_tokens']:
                p=polygon(token)
                if p.is_valid and p.intersects(roi):roads.append(p)

        union=unary_union(roads)
        edges=parts(union.boundary.intersection(roi),'LineString')
        lines={x['token']:x for x in d['line']}
        evidence['lane_lines']=sum(LineString([nodes[n] for n in lines[x['line_token']]['node_tokens']]).intersects(roi) for x in d.get('lane_divider',[]) if len(lines[x['line_token']]['node_tokens'])>1)
        evidence['boundary_sources']=['official drivable_area union exterior']
    else:return [],dict(error='dataset has no supported official road boundary loader')

    evidence['labelpack_lane_marks']=sum(o.get('category') in {'marking','lane_marking'} for o in scene['objects'])
    evidence['raw_boundaries']=len(edges)
    merged=linemerge(unary_union(edges)) if len(edges)>1 else (edges[0] if edges else LineString())
    out=[z for whole in parts(merged,'LineString') for e in split_corners(whole) if (z:=smooth(e)) is not None]
    evidence['smooth_boundaries']=len(out)
    return out,evidence

def plane(v):

    v=np.unique(np.round(v,5),axis=0)
    if len(v)<8:return None
    origin=np.median(v[:,:2],axis=0);A=np.c_[v[:,:2]-origin,np.ones(len(v))]
    w=np.ones(len(v))
    for _ in range(5):
        coef=np.linalg.lstsq(A*w[:,None],v[:,2]*w,rcond=None)[0]
        err=np.abs(A@coef-v[:,2]);w=np.minimum(1,.08/np.maximum(err,1e-6))
    if np.linalg.norm(coef[:2])>.35 or np.percentile(err,80)>.20:return None
    return lambda xy:np.c_[np.asarray(xy)-origin,np.ones(len(xy))]@coef

def template(poly,field,category,oid):
    if poly.geom_type!='Polygon' or poly.interiors or not poly.is_valid or poly.area<.02:return None
    poly=poly.simplify(.015,preserve_topology=True)
    xy=np.asarray(poly.exterior.coords)[:-1]
    if len(xy)>350:return None
    obj=dict(id=oid,kind='stuff',category=category,poly=np.c_[xy,field(xy)].round(6).tolist(),thickness=.06,
             provenance={'method':'official_map_continuous_curb','template':'connected_boundary_corridor','gt_boundary':True})
    if TRI.classify(obj):return None
    return obj

def fix(scene,edges):
    original=scene['objects'];objs=copy.deepcopy(original);evidence=[]
    for side,line in enumerate(edges):
        rec={'boundary':side,'length':round(line.length,3)};evidence.append(rec)
        corridor=line.buffer(HALFWIDTH,cap_style=2,join_style=2)
        if corridor.geom_type!='Polygon' or corridor.interiors:rec['skip']='corridor_topology';continue
        gs=[(i,o,Polygon(np.asarray(o['poly'])[:,:2])) for i,o in enumerate(objs) if ground(o)]
        selected=[(i,o,p) for i,o,p in gs if p.is_valid and p.intersection(corridor).area>.001]
        rv=[np.asarray(o['poly']) for _,o,p in selected if o['category'] in ROAD]
        sv=[np.asarray(o['poly']) for _,o,p in selected if o['category'] in WALK]
        if not rv or not sv:rec['skip']='road_and_sidewalk_evidence_required';continue
        field=plane(np.vstack(rv));sf=plane(np.vstack(sv))
        if field is None or sf is None:rec['skip']='nonplanar_or_sparse_grade';continue
        q=np.array([line.interpolate(t,normalized=True).coords[0] for t in np.linspace(.1,.9,9)])
        dz=sf(q)-field(q);step=float(np.median(dz))
        if not .04<=step<=.30 or np.ptp(dz)>.15:rec['skip']='curb_height_not_supported';continue
        left=line.buffer(HALFWIDTH,single_sided=True,cap_style=2,join_style=2)
        right=line.buffer(-HALFWIDTH,single_sided=True,cap_style=2,join_style=2)
        road=unary_union([p for _,o,p in selected if o['category'] in ROAD])
        walk=unary_union([p for _,o,p in selected if o['category'] in WALK])
        scoreL=left.intersection(road).area+right.intersection(walk).area
        scoreR=right.intersection(road).area+left.intersection(walk).area
        if max(scoreL,scoreR)<2 or abs(scoreL-scoreR)<.5*max(scoreL,scoreR):rec['skip']='ambiguous_road_side';continue
        walkside=right if scoreL>scoreR else left
        roadside=left if scoreL>scoreR else right
        covered=unary_union([p for _,_,p in selected])
        if covered.intersection(corridor).area<.97*corridor.area:rec['skip']='incomplete_existing_ground_support';continue
        curb=line.buffer(-.14 if scoreL>scoreR else .14,single_sided=True,cap_style=2,join_style=2)
        regions=[(roadside,'road',field),(curb,'curb',lambda xy:field(xy)+step),(walkside.difference(curb),'sidewalk',lambda xy:field(xy)+step)]
        made=[]
        for part,(reg,cat,fn) in enumerate(regions):
            x=template(reg,fn,cat,f'map_curb_{side}_{part}')
            if x is None:break
            made.append(x)
        if len(made)!=3:rec['skip']='fragment_or_invalid_new_template';continue
        replacements={};bad=False
        for i,o,p in selected:
            rest=p.difference(corridor)
            if rest.is_empty or rest.area<.002:replacements[i]=None;continue
            if rest.geom_type!='Polygon' or rest.interiors:bad=True;break
            oldv=np.asarray(o['poly']);bz=W.BoundaryZ(oldv)
            xy=np.asarray(rest.exterior.coords)[:-1]
            zz,_=bz(xy)
            new=dict(o,poly=np.c_[xy,zz].round(6).tolist())
            if TRI.classify(new):bad=True;break
            replacements[i]=new
        if bad:rec['skip']='cut_would_split_existing_entity_or_invalidate_cap';continue
        objs=[replacements.get(i,o) for i,o in enumerate(objs) if replacements.get(i,o) is not None]+made
        rec.update(changed=True,ground_entities_replaced=len(selected),templates=3,curb_step=step,road_left=scoreL>scoreR)
    result=dict(scene,objects=objs)
    assert [o for o in objs if not ground(o)]==[o for o in original if not ground(o)]
    return result,evidence

def run(job):
    key,tag=job;rd=O/'MAP'/tag/key
    ready=json.loads((O/'AB_CURB/ready'/(key+'.current.json')).read_text())
    raw=Path(ready['scene']).read_bytes();scene=json.loads(raw)
    edges,source=load_map(key,scene);result,log=fix(scene,edges)
    save(rd/'detector.json',dict(source=source,boundaries=[list(x.coords) for x in edges],sides=log))
    save(rd/'base/scene.json',scene);save(rd/'map_boundary/scene.json',result)
    checks=dict(key=key,base_sha256=hashlib.sha256(raw).hexdigest(),changed=sum(bool(x.get('changed')) for x in log),
        source=source,non_ground_identical=True,before_D74=TRI.detect(scene),after_D74=TRI.detect(result),sides=log)
    save(rd/'checks.json',checks)
    if checks['changed']:
        save(O/'AB_CURB/ready'/(key+'.map_boundary.json'),dict(key=key,label='map_boundary',scene=str(rd/'map_boundary/scene.json')))
    return dict(key=key,changed=checks['changed'],skips=[x.get('skip') for x in log if x.get('skip')])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--keys',required=True);ap.add_argument('--workers',type=int,default=5);ap.add_argument('--tag',default='pilot');a=ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(run,[(k,a.tag) for k in Path(a.keys).read_text().split()]):print(json.dumps(r),flush=True)

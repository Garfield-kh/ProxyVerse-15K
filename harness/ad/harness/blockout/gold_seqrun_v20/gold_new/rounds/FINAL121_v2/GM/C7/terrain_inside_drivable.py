"""D77: non-road ground footprint in official GT drivable, irrespective of height.
No material/height tests. Original entity categories prevent mere relabeling.
Geometry is the exact XY union of renderer cap triangles for invalid rings.
"""
import os
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
ROOT=Path(os.environ["V2B_PROJ"])
CODE=ROOT/'code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2'
R=ROOT/'blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2'
O=R/'GM/C7'
sys.path.insert(0,str(CODE/'modules'))
from _w1_ground import earclip
CATEGORIES={'terrain','grass','ground','sidewalk','walkway','path','flat.terrain','flat.sidewalk','other_ground'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def semantics(o):
    vals={str(o.get('category','')).lower()}
    def walk(p):
        if isinstance(p,dict):
            for k,v in p.items():
                if k in {'category','source_category','original_category','role'} and isinstance(v,str):vals.add(v.lower())
                elif isinstance(v,(dict,list)):walk(v)
        elif isinstance(p,list):
            for v in p:walk(v)
    walk(o.get('provenance'));return vals

def coverage(o):
    v=np.asarray(o['poly'],float)
    if v.ndim!=2 or len(v)<3 or v.shape[1]<2 or not np.isfinite(v).all():raise ValueError('invalid vertices')
    p=Polygon(v[:,:2])
    if p.is_valid:return p,False
    tris,fan=earclip(v[:,:2])
    return unary_union([Polygon(v[list(t),:2]) for t in tris if Polygon(v[list(t),:2]).area>0]),bool(fan)

def detect(scene,gt,source_scene=None,allow_derived=False):
    if gt.get('source_kind')!='official_dataset_map' and not (allow_derived and gt.get('source_kind')=='derived_official_GT_paired_road_edges'):raise ValueError('GT source is not official dataset map or verified paired-edge mask')
    mask=shape(gt['regions']['drivable_area'])
    if mask.is_empty or not mask.is_valid:raise ValueError('empty or invalid GT drivable polygon')
    sources={str(o.get('id')):o for o in (source_scene or scene)['objects']}
    items=[];errors=[];overlaps=[];tested=0
    for obj in scene['objects']:
        if obj.get('kind')!='stuff' or not obj.get('poly'):continue
        provenance=obj.get('provenance') or {}
        source_id=provenance.get('source_entity') if isinstance(provenance,dict) else None
        cats=semantics(obj)|semantics(sources.get(str(source_id or obj.get('id')),{}))
        if not cats&CATEGORIES:continue
        tested+=1
        try:
            p,fan=coverage(obj);q=p.intersection(mask)
            # Only floating point geometric noise is excluded; there is no DZ.
            if q.area<=1e-9:continue
            pt=q.representative_point();v=np.asarray(obj['poly'],float)
            items.append(dict(id=obj.get('id'),category=obj.get('category'),semantic_categories=sorted(cats),at=[pt.x,pt.y],area_m2=q.area,
                              footprint_area_m2=p.area,z_min=float(v[:,2].min()) if v.shape[1]>2 else None,z_max=float(v[:,2].max()) if v.shape[1]>2 else None,
                              renderer_fan_fallback=fan))
            overlaps.append(q)
        except Exception as e:errors.append(dict(id=obj.get('id'),error=repr(e)))
    area=float(unary_union(overlaps).area) if overlaps else 0.
    return dict(n=None if errors else len(items),TERRAIN_INSIDE_DRIVABLE=len(items),area_m2=area,summed_entity_area_m2=sum(x['area_m2'] for x in items),items=items,errors=errors,
                tested_entities=tested,height_filter=None,coverage_status='GT_ROI_ONLY',gt_area_m2=mask.area,gt_roi=gt.get('roi'),gt_coverage=gt.get('coverage',{}).get('drivable_area'),world_origin_offset=gt.get('world_origin_offset'))

def run(scene_path,key,gt_path=None,source_path=None):
    p=Path(gt_path) if gt_path else O/'MAP/gt_footprints_nullfixed'/(key+'.json')
    if not p.exists():return dict(n=None,items=[],coverage_status='MISSING_GT_POLYGON',error='official drivable polygon unavailable',gt_path=str(p))
    gt=json.loads(p.read_text())
    if gt.get('key')!=key:raise ValueError('GT key mismatch')
    derived_proof=None
    if not gt.get('regions',{}).get('drivable_area'):
        manifest=O/'D77/derived_active.json'
        record=json.loads(manifest.read_text()).get(key) if manifest.exists() else None
        if not record:return dict(n=None,items=[],coverage_status='MISSING_GT_POLYGON',error='official map contains polylines but no validated paired-edge coverage',gt_path=str(p),gt_sha256=sha(p))
        proof_path=Path(record['validation_path']);derived_proof=json.loads(proof_path.read_text())
        if sha(proof_path)!=record['validation_sha256'] or derived_proof.get('status')!='PASS':raise ValueError('derived coverage validation missing or changed')
        p=Path(derived_proof['mask_path'])
        if sha(p)!=derived_proof['mask_sha256']:raise ValueError('derived mask changed after validation')
        gt=json.loads(p.read_text())
        if gt.get('key')!=key:raise ValueError('derived GT key mismatch')
    source=Path(source_path) if source_path else R/'GM/C6'/key/'base/scene.json'
    d=detect(json.loads(Path(scene_path).read_text()),gt,json.loads(source.read_text()) if source.exists() else None,allow_derived=derived_proof is not None)
    if derived_proof is not None:d.update(coverage_status='DERIVED_GT_PAIRED_EDGES',outside_coverage_unknown=True,official_complete_polygon=False,derived_validation=derived_proof,camera_roi_status='UNKNOWN_NO_DERIVED_COVERAGE' if derived_proof.get('camera_path_coverage',0)==0 else 'PARTIAL_DERIVED_COVERAGE',visual_status='NOT_ASSESSED')
    else:d.update(outside_coverage_unknown=True,official_polygon_within_ROI=True)
    d.update(scene=str(scene_path),scene_sha256=sha(scene_path),gt_path=str(p),gt_sha256=sha(p),source_category_scene=str(source) if source.exists() else None,source_category_sha256=sha(source) if source.exists() else None)
    return d
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--key',required=True);ap.add_argument('--gt');ap.add_argument('--out');a=ap.parse_args();d=run(a.scene,a.key,a.gt)
    if a.out:
        with open(a.out,'x') as f:json.dump(d,f,indent=1)
    else:print(json.dumps(d))

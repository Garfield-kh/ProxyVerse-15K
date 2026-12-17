import sys; sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/GM/C7/MAP"))

import argparse
import json
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon,MultiPoint,mapping
from shapely.ops import unary_union
from concurrent.futures import ProcessPoolExecutor
from map_curbs import P,O,ST,save
from gt_refs import polygon_tokens

def export(key):
    meta=json.loads(next((ST/key/'materials/labels').glob('*/meta.json')).read_text())
    off=np.asarray(meta['world_origin_offset'],float)
    cameras=json.loads((ST/key/'materials/cameras.json').read_text())
    if isinstance(cameras,dict):cameras=cameras.get('frames',cameras.get('cameras'))
    xy=np.array([np.array(x['c2w'])[:2,3] for x in cameras])
    roi=MultiPoint(xy).convex_hull.buffer(80)
    out=dict(key=key,world_origin_offset=off.tolist(),source_kind='official_dataset_map',roi='camera trajectory convex hull buffered 80m',regions={},lines={})
    if key.startswith('nuscenes_'):
        root=P/'data/nuscenes/trainval'
        sc=next(x for x in json.loads((root/'v1.0-trainval/scene.json').read_text()) if x['name']==meta['seq'])
        loc=next(x['location'] for x in json.loads((root/'v1.0-trainval/log.json').read_text()) if x['token']==sc['log_token'])
        source=root/'maps/expansion'/(loc+'.json');d=json.loads(source.read_text());out['source']=str(source)
        nodes={x['token']:np.array([x['x'],x['y']])-off[:2] for x in d['node']}
        polys={x['token']:x for x in d['polygon']}
        assert sum(x['token'] is None for x in d['polygon'])<=1,'ambiguous null polygon token'
        def polygon(token):
            p=polys[token]
            return Polygon([nodes[n] for n in p['exterior_node_tokens']],[[nodes[n] for n in h['node_tokens']] for h in p.get('holes',[])])
        for cat in ['drivable_area','walkway','carpark_area','ped_crossing']:
            picked=[]
            for row in d.get(cat,[]):
                for token in polygon_tokens(row):
                    if token not in polys:continue
                    p=polygon(token)
                    if p.is_valid and p.intersects(roi):picked.append(p)
            out['regions'][cat]=mapping(unary_union(picked).intersection(roi))
        line_by={x['token']:x for x in d['line']}
        for cat in ['road_divider','lane_divider']:
            rows=[]
            for row in d.get(cat,[]):
                pts=[nodes[t].tolist() for t in line_by[row['line_token']]['node_tokens']]
                if len(pts)>1:rows.append(pts)
            out['lines'][cat]=rows
    elif key.startswith('waymo_'):
        source=P/'data/waymo/map_v143'/(meta['seq']+'.map.json');d=json.loads(source.read_text());out['source']=str(source)
        for cat in ['road_edge','road_line','lane']:
            out['lines'][cat]=[(np.asarray(x['pts'])[:,:2]-off[:2]).tolist() for x in d.get(cat,[]) if len(x.get('pts',[]))>1]
    else:out['error']='unsupported dataset'
    save(Path((__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/g4/full/map/gt_footprints_nullfixed"))/(key+".json"),out)
    return dict(key=key,regions=list(out['regions']))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--keys',required=True);a=ap.parse_args()
    with ProcessPoolExecutor(5) as pool:
        for row in pool.map(export,Path(a.keys).read_text().split()):print(json.dumps(row),flush=True)

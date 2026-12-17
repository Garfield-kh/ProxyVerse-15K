

import argparse, json, os, sys
import numpy as np
from shapely.geometry import Polygon
from shapely import STRtree
sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/ds/sheet'))
import m_sheet_filter_ds as SF
POST_W = 0.08

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True)
    GB = {'road', 'sidewalk', 'terrain', 'curb', 'parking', 'ground', 'walkway'}
    caps = [(np.asarray(o['poly'], float), Polygon(np.asarray(o['poly'], float)[:, :2]).buffer(0)) for o in s['objects']
            if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and str(o.get('category', '')).lower() in GB and len(o['poly']) >= 3]
    if caps:
        SF.GZ[0] = (caps, STRtree([c[1] for c in caps]), {})
    B = [g for g in (SF.fp(o) for o in s['objects'] if o.get('category') == 'building') if g is not None and not g.is_empty]
    T = STRtree(B) if B else None
    MO = [o for o in s['objects'] if str(o.get('category', '')).lower() in SF.MOUNT and SF.fp(o) is not None and not SF.fp(o).is_empty]
    MF = [SF.fp(o) for o in MO]; M = STRtree(MF) if MF else None
    out = []; conv = []; posts = []; has_post = {str(o.get('id')) for o in s['objects'] if str(o.get('id', '')).endswith('~post')}
    for o in s['objects']:
        if not (o.get('category') == 'wall' and o.get('poly') and 'sheet' in str(o.get('depth_src', '')) and (o.get('height') or 0) <= SF.RAIL_MAX):
            out.append(o); continue
        g = SF.fp(o)
        if g is None or M is None:
            out.append(o); continue
        near = T is not None and any(B[j].distance(g) <= SF.ADJ for j in T.query(g.buffer(SF.ADJ)))
        carried = [j for j in M.query(g.buffer(SF.SUP)) if MF[j].distance(g) <= SF.SUP]
        if near or not carried:
            out.append(o); continue
        out.append(SF.railing(o)); rec = dict(id=o['id'], h=o.get('height'), posts=[])
        for j in carried:
            m = MO[j]; mid = str(m.get('id'))
            if mid + '~post' in has_post:
                continue
            x, y = MF[j].centroid.coords[0]; zb = SF.bot(m); zg = SF.ground_z(x, y, None)
            if zg is None or zb - zg < 0.1:
                continue
            h = zb - zg; bx = SF.box([x, y, zg + h / 2], [POST_W, POST_W, h], 0.0)
            posts.append(dict(id=mid + '~post', category='pole', kind='static', parts=[bx],
                              boxes=[dict(frame=-1, center=bx['center'], size=bx['size'], R=bx['R'])],
                              provenance=dict(src='m_sheet_mount_ds: post for an entity mounted on a low sheet that became a railing',
                                              mounted=mid, sheet=o['id'], h=round(h, 2))))
            has_post.add(mid + '~post'); rec['posts'].append(dict(id=mid, h=round(h, 2)))
        conv.append(rec)
    s['objects'] = out + posts
    log = dict(module='m_sheet_mount_ds', n_fix=len(conv), n_posts=len(posts), conv=conv)
    json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_sheet_mount_log.json', 'w'), indent=1)
    print(json.dumps(dict(module='m_sheet_mount_ds', n_fix=len(conv), n_posts=len(posts))))

if __name__ == '__main__':
    main()

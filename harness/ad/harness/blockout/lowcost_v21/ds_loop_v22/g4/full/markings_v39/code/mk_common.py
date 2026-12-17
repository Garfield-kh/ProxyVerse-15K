"""markings_v39 shared functions: read the scene / dataset map GT (converted to scene coordinates) / road surface height. Read-only."""
import json, os, re
import numpy as np
from shapely.geometry import Polygon, LineString, Point, MultiPoint
from shapely.strtree import STRtree
from shapely.ops import unary_union
import shapely

FULL = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full')
FP = f'{FULL}/map/gt_footprints_nullfixed'
WMAP = (os.environ["V2B_PROJ"] + '/data/waymo/map_v143')
NUSDIR = (os.environ["V2B_PROJ"] + '/data/nuscenes/trainval')
_NUSLOC = None
YELLOW = (0.92, 0.80, 0.12); WHITE = (0.96, 0.96, 0.96)


def nus_loc(key):
    global _NUSLOC
    if _NUSLOC is None:
        logs = {l['token']: l['location'] for l in json.load(open(f'{NUSDIR}/v1.0-trainval/log.json'))}
        _NUSLOC = {s['name']: logs[s['log_token']] for s in json.load(open(f'{NUSDIR}/v1.0-trainval/scene.json'))}
    return _NUSLOC.get(key.split('_', 1)[1])


def cam_xy(sc):
    return np.array([[f['c2w'][0][3], f['c2w'][1][3]] for f in sc['frames']])


def roi_of(sc, r=50.0):
    c = cam_xy(sc)
    return LineString(c).buffer(r) if len(c) > 1 else Point(c[0]).buffer(r)


def is_yellow(col):
    return col is not None and len(col) >= 3 and col[0] > 0.6 and col[2] < 0.45 and col[1] > 0.5


ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
_NUSMAP = {}


def _offset(key):
    import glob
    m = glob.glob(f'{ST}/{key}/materials/labels/*/meta.json')
    if m:
        return np.array(json.load(open(m[0]))['world_origin_offset'], float)
    f = f'{FP}/{key}.json'
    if os.path.exists(f):
        return np.array(json.load(open(f))['world_origin_offset'], float)
    return None


def _nusmap(loc):
    if loc not in _NUSMAP:
        d = json.load(open(f'{NUSDIR}/maps/expansion/{loc}.json'))
        nodes = {x['token']: (x['x'], x['y']) for x in d['node']}
        polys = {x['token']: x for x in d['polygon']}; lines = {x['token']: x for x in d['line']}
        _NUSMAP[loc] = (d, nodes, polys, lines)
    return _NUSMAP[loc]


def gt_map(key):
    """-> dict(lines=[(LineString2d, kind, yellow:bool)], cross=[Polygon], edges=[LineString]) in scene coordinates (official map - world_origin_offset). None = no map.
    nuScenes: road_divider counts as yellow in Boston (US center double yellow), not in Singapore; ped_crossing one polygon each (not merged). Waymo: road_line type names containing YELLOW count as yellow."""
    off = _offset(key)
    if off is None:
        return None
    out = dict(lines=[], cross=[], edges=[])
    if key.startswith('waymo'):
        f = f"{WMAP}/{key.split('_', 1)[1]}.map.json"
        if not os.path.exists(f): return None
        m = json.load(open(f)); out['src'] = f
        for l in m['road_line']:
            p = np.array(l['pts'], float)[:, :2] - off[:2]
            if len(p) >= 2:
                out['lines'].append((LineString(p), l['type'], 'YELLOW' in l['type']))
        for c in m['crosswalk']:
            p = np.array(c['poly'], float)[:, :2] - off[:2]
            if len(p) >= 3:
                q = Polygon(p).buffer(0)
                if q.area > 0.5: out['cross'].append(q)
        for e in m['road_edge']:
            p = np.array(e['pts'], float)[:, :2] - off[:2]
            if len(p) >= 2: out['edges'].append(LineString(p))
    else:
        loc = nus_loc(key)
        if loc is None: return None
        d, nodes, polys, lines = _nusmap(loc); bos = loc == 'boston-seaport'; out['loc'] = loc
        P = lambda toks: np.array([nodes[t] for t in toks], float) - off[:2]
        for kind in ('road_divider', 'lane_divider'):
            for row in d[kind]:
                p = P(lines[row['line_token']]['node_tokens'])
                if len(p) >= 2:
                    out['lines'].append((LineString(p), kind, bool(bos and kind == 'road_divider')))
        for row in d['ped_crossing']:
            pp = polys.get(row['polygon_token'])
            if pp is None: continue
            q = Polygon(P(pp['exterior_node_tokens'])).buffer(0)
            if q.area > 0.5: out['cross'].append(q)
        for row in d['drivable_area']:
            for t in row.get('polygon_tokens', []):
                pp = polys.get(t)
                if pp is None: continue
                out['edges'].append(LineString(np.vstack([P(pp['exterior_node_tokens'])] * 1)))
                for h in pp.get('holes', []):
                    out['edges'].append(LineString(P(h['node_tokens'])))
    return out


class Surf:
    """Road surface height: small road polygons (sidewalk/curb where there is no road under a crosswalk), planar interpolation."""
    def __init__(self, sc, cats=('road',)):
        self.polys, self.planes = [], []
        for o in sc['objects']:
            if o.get('category') in cats and o.get('poly') and len(o['poly']) >= 3:
                P = np.array(o['poly'], float)
                try:
                    q = Polygon(P[:, :2]).buffer(0)
                except Exception:
                    continue
                if q.is_empty: continue
                A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
                pl = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
                self.polys.append(q); self.planes.append(pl)
        self.tree = STRtree(self.polys) if self.polys else None
        self.union = None

    def z(self, xy, tol=0.15):
        """xy [n,2] -> z [n] (not on the road = nan)"""
        xy = np.asarray(xy, float); z = np.full(len(xy), np.nan)
        if self.tree is None: return z
        pts = shapely.points(xy)
        ii, jj = self.tree.query(pts, predicate='dwithin', distance=tol)
        best = np.full(len(xy), np.inf)
        for i, j in zip(ii, jj):
            d = self.polys[j].distance(pts[i])
            if d < best[i]:
                best[i] = d; a, b, c = self.planes[j]; z[i] = a * xy[i, 0] + b * xy[i, 1] + c
        return z

    def area_union(self):
        if self.union is None:
            self.union = unary_union(self.polys) if self.polys else Polygon()
        return self.union


def paint_objs(sc, cats=('marking', 'crosswalk')):
    return [o for o in sc['objects'] if o.get('category') in cats and o.get('poly') and len(o['poly']) >= 3]


def obj_poly(o):
    P = np.array(o['poly'], float)
    return Polygon(P[:, :2]).buffer(0), P

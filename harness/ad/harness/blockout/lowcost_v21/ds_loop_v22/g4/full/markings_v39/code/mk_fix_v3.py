"""markings_v39 generic fix m_paint_gt (new file, original scripts unchanged): rebuild the whole road paint layer (markings + crosswalks) from dataset map GT only.
- delete every category=marking/crosswalk object in the input scene;
  exception: paint not based on the map (photo arrows, LiDAR stop lines, ...) is kept as is if it is > 0.6 m from every GT marking and not inside a GT crosswalk.
- markings: Waymo road_line by type (solid/dashed, single/double, white/yellow); nuScenes lane_divider by per-segment segment_type,
  road_divider Boston = double solid yellow, Singapore = double solid white (the map has no type; follows local traffic rules; Singapore drives on the left with white center lines).
- crosswalks: orientation of each GT polygon from its minimum bounding rectangle, stripes 0.5 m wide with 0.6 m spacing along the short side; overlapping polygons drawn later subtract earlier ones (no crossing grid).
- drawn only on the road: clipped to the road union + 0.2 m, following the input scene road height + 13 mm; road/terrain/curb/vehicles/buildings/trees untouched.
- lane lines / center lines are broken at GT crosswalks (dilated by 0.3 m).
- crosswalk style from photos (mk_cwstyle.py): stripes inside = stripes; asphalt inside = only two edge lines (US solid, Singapore dashed); unclear = stripes (as before).
- ROI: within 80 m of the camera trajectory; where the road layer is missing paint lies on the terrain; nothing is drawn where there is no surface at all (the old version had floating paint).
Usage: mk_fix.py KEY IN_scene.json OUT_scene.json [--report R.json]"""
import argparse, json, os, sys, math, copy
import numpy as np, shapely, shapely.ops
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union
from shapely import affinity
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mk_common import *
from mk_common import _nusmap, _offset
import mk_cwstyle, mk_linecolor

DZ = 0.013; TH = 0.01; LW = 0.12; DGAP = 0.10; STEPL = 1.0
BAR_W, BAR_GAP = 0.5, 0.6
VER = 'm_paint_gt v3 (markings_v39)'
ROI_M = 150.0      # v3: replacement range 80 -> 150 m (old crosswalk fragments left beyond 80 m accounted for CW_FRAG in 394 segments)
NEAR_ROAD = 3.0    # v3: terrain/ground directly under GT paint and within 3 m of the road can also be painted (gold/v6 have crosswalks on terrain)


def nus_segtypes(key):
    """nuScenes: lane_divider per-node segment_type -> [(LineString, [type per segment])]"""
    loc = nus_loc(key); d, nodes, polys, lines = _nusmap(loc); off = _offset(key)
    out = []
    for row in d['lane_divider']:
        toks = lines[row['line_token']]['node_tokens']
        st = {s['node_token']: s['segment_type'] for s in row.get('lane_divider_segments', [])}
        p = np.array([nodes[t] for t in toks], float) - off[:2]
        if len(p) >= 2:
            out.append((p, [st.get(t, 'NIL') for t in toks[:-1]]))
    rd = []
    for row in d['road_divider']:
        p = np.array([nodes[t] for t in lines[row['line_token']]['node_tokens']], float) - off[:2]
        if len(p) >= 2: rd.append(p)
    return loc, out, rd


def style_waymo(t):
    """-> (yellow, double, dashed) or None (not drawn)"""
    if t in ('TYPE_UNKNOWN', 'UNKNOWN') or not t: return None          # unknown type: do not infer, do not draw
    y = 'YELLOW' in t; dbl = 'DOUBLE' in t; dash = 'BROKEN' in t
    if 'PASSING' in t: return (y, True, False, True)    # one side solid, one side dashed (the map does not say which side may pass; fixed left solid, right dashed)
    return (y, dbl, dash, None)


def style_nus(t):
    if t == 'SINGLE_SOLID_WHITE': return (False, False, False)
    if t == 'DOUBLE_SOLID_WHITE': return (False, True, False)
    if t == 'SINGLE_SOLID_YELLOW': return (True, False, False)
    if t == 'SINGLE_ZIGZAG_WHITE': return (False, False, False)
    return (False, False, True)        # DOUBLE_DASHED_WHITE / NIL -> single dashed white


class Builder:
    def __init__(self, sc, key):
        self.sc = sc; self.key = key; self.surf = Surf(sc, ('road',)); self.tsurf = Surf(sc, ('terrain', 'ground'))
        self.roi = roi_of(sc, ROI_M)
        self.road = self.surf.area_union().buffer(0.2)
        sw = paint_objs(sc, ('sidewalk', 'curb'))
        self.side = unary_union([obj_poly(o)[0] for o in sw]) if sw else Polygon()
        self.paint_area = self.road.difference(self.side.buffer(0.05)).intersection(self.roi)   # set_gt() also unions the near-road terrain under GT paint
        self.objs = []; self.n = 0; self.nodrop = 0; self.nunknown = 0
        self.us = key.startswith('waymo') or (key.startswith('nuscenes') and nus_loc(key) == 'boston-seaport')
        self.dash = (3.0, 9.0) if self.us else (2.0, 4.0)

    def set_gt(self, gt_lines, gt_cross):
        """v3: paintable area = road union (GT markings 0.5 m / GT crosswalks 0.3 m buffer, intersected with the area within 3 m of road and with terrain/ground), minus sidewalks/curbs"""
        foot = unary_union([x[0].buffer(0.5) for x in gt_lines] + [q.buffer(0.3) for q in gt_cross]) if (gt_lines or gt_cross) else Polygon()
        near = foot.intersection(self.surf.area_union().buffer(NEAR_ROAD)).intersection(self.roi)
        if near.is_empty or not self.tsurf.polys:
            return
        cand = [q for q in self.tsurf.polys if q.intersects(near)]
        terr = unary_union(cand).intersection(near) if cand else Polygon()
        self.paint_area = self.road.union(terr).difference(self.side.buffer(0.05)).intersection(self.roi)

    def zfill(self, xy):
        z = self.surf.z(xy, 0.4)
        if np.isnan(z).any():
            m = np.isnan(z); z[m] = self.tsurf.z(xy[m], 0.4)
        return z

    def add_poly(self, q, cat, col, mt, prov):
        """q: shapely Polygon 2D (already inside the road) -> one stuff object, top face = road z + DZ"""
        if q.is_empty or q.area < 0.02: return
        gs = []
        for g in getattr(q, 'geoms', [q]):
            if g.geom_type != 'Polygon': continue
            if g.interiors:                                 # with holes: cut into 0.5 m cells (slab only knows the outer ring)
                x0, y0, x1, y1 = g.bounds
                for xa in np.arange(x0, x1, 0.5):
                    for ya in np.arange(y0, y1, 0.5):
                        h = g.intersection(box(xa, ya, xa + 0.5, ya + 0.5))
                        gs += [t for t in getattr(h, 'geoms', [h]) if t.geom_type == 'Polygon' and not t.interiors]
            else:
                gs.append(g)
        for g in gs:
            if g.area < 0.02 or g.area / max(g.length, 1e-6) < 0.012: continue      # drop fragments / thin slivers
            g = g.simplify(0.005)
            xy = np.array(g.exterior.coords)[:-1]
            if len(xy) < 3: continue
            z = self.zfill(xy)
            if np.isnan(z).any(): self.nodrop += 1; continue                       # vertices without ground support -> not drawn (no extrapolation)
            if z.max() - z.min() > 0.3 + 0.2 * np.ptp(xy, axis=0).max(): self.nodrop += 1; continue   # crosses layers / abrupt change

            self.n += 1
            self.objs.append(dict(id=f'pgt_{cat[:2]}_{self.n}', category=cat, kind='stuff',
                                  poly=[[round(float(a), 4), round(float(b), 4), round(float(c + DZ), 4)] for (a, b), c in zip(xy, z)],
                                  thickness=TH, color=list(col), map_type=mt, provenance=dict(module=VER, note=prov)))

    def line(self, p, yellow, double, dashed, mt, prov, dashed2=None):
        """Dash phase follows the arc length of the whole GT polyline (dash first, then clip); both lines of a double line share the phase; dashed2 = whether the right line of a double line is dashed (PASSING)"""
        full = LineString(p); col = YELLOW if yellow else WHITE
        offs = [(-(LW + DGAP) / 2, dashed), ((LW + DGAP) / 2, dashed if dashed2 is None else dashed2)] if double else [(0.0, dashed)]
        for o, dsh in offs:
            base0 = full.offset_curve(o) if o else full
            for b0 in getattr(base0, 'geoms', [base0]):
                if b0.geom_type != 'LineString' or b0.length < 0.3: continue
                if dsh:
                    on, offl = self.dash; segs = []; t = 0.0
                    while t < b0.length:
                        segs.append(shapely.ops.substring(b0, t, min(t + on, b0.length))); t += on + offl
                else:
                    segs = [b0]
                for sg in segs:
                    cl = sg.intersection(self.line_area)
                    self._emit(cl, col, mt, prov)

    def _emit(self, cl, col, mt, prov):
        for pc in getattr(cl, 'geoms', [cl]):
                if pc.geom_type != 'LineString' or pc.length < 0.2: continue
                for o in [0.0]:
                    bb = pc
                    for base in getattr(bb, 'geoms', [bb]):
                        if base.is_empty or base.geom_type != 'LineString' or base.length < 0.1: continue
                        L = base.length; n = max(1, int(math.ceil(L / STEPL)))
                        for k in range(n):
                            s = shapely.ops.substring(base, k * L / n, (k + 1) * L / n)
                            q = s.buffer(LW / 2, cap_style='flat', join_style='mitre')
                            self.add_poly(q.intersection(self.line_area), 'marking', col, mt, prov)

    def crosswalks(self, polys, styles=None):
        done = Polygon(); kept = 0; self.cw_styles = []
        for qi, q0 in enumerate(polys):
            st = (styles[qi].get('style') if styles else 'unknown')
            q = q0.difference(done).intersection(self.paint_area)
            done = done.union(q0)
            if q.area < 1.0: continue
            r = q0.minimum_rotated_rectangle; xy = np.array(r.exterior.coords)[:4]
            e1, e2 = xy[1] - xy[0], xy[2] - xy[1]
            longv = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
            u = longv / np.linalg.norm(longv); v = np.array([-u[1], u[0]])
            c = np.array(r.centroid.coords[0]); P = np.array(q0.exterior.coords)
            su = (P - c) @ u; sv = (P - c) @ v
            kept += 1; self.cw_styles.append(st)
            if st == 'lines':
                # asphalt inside in the photo: only draw the two long edge lines (US 0.3 m solid; Singapore 0.3 m wide 0.5/0.5 dashed)
                hw = (sv.max() - sv.min()) / 2; vc = (sv.max() + sv.min()) / 2
                for side in (-1, 1):
                    vv = vc + side * (hw - 0.15)
                    p = np.array([c + u * (su.min() - 0.5) + v * vv, c + u * (su.max() + 0.5) + v * vv])
                    ls = LineString(p).intersection(q.buffer(0.05))
                    for g in getattr(ls, 'geoms', [ls]):
                        if g.geom_type != 'LineString' or g.length < 0.3: continue
                        pcs = [g]
                        if not self.us:
                            pcs = []; t = 0.0
                            while t < g.length:
                                pcs.append(shapely.ops.substring(g, t, min(t + 0.5, g.length))); t += 1.0
                        for pc in pcs:
                            L = pc.length; n = max(1, int(math.ceil(L / STEPL)))
                            for k in range(n):
                                s = shapely.ops.substring(pc, k * L / n, (k + 1) * L / n)
                                self.add_poly(s.buffer(0.15, cap_style='flat').intersection(q).intersection(self.paint_area), 'crosswalk', WHITE, 'crosswalk_lines',
                                              'official crosswalk polygon; photo shows no bars inside -> two edge lines' + ('' if self.us else ' (dashed, SG)'))
                continue
            # stripes: laid out along u, each spanning the full v extent
            t = su.min() + 0.25
            while t + BAR_W <= su.max() + 1e-6:
                vmin, vmax = sv.min() - 0.5, sv.max() + 0.5
                # stripes further cut into 1 m pieces (to follow the height)
                nv = max(1, int(math.ceil((vmax - vmin) / STEPL)))
                for k in range(nv):
                    a, b = vmin + k * (vmax - vmin) / nv, vmin + (k + 1) * (vmax - vmin) / nv
                    bar = Polygon([c + u * t + v * a, c + u * (t + BAR_W) + v * a, c + u * (t + BAR_W) + v * b, c + u * t + v * b])
                    self.add_poly(bar.intersection(q), 'crosswalk', WHITE, 'crosswalk', 'official crosswalk polygon; bars 0.5/0.6 m along short side; overlap painted once')
                t += BAR_W + BAR_GAP
        return kept


def run(key, sc):
    sc = copy.deepcopy(sc); gt = gt_map(key)
    if gt is None:
        return sc, dict(key=key, skipped='no map')
    B = Builder(sc, key)
    gt_lines = [x for x in gt['lines'] if x[0].intersects(B.roi)]
    gt_cross = [q for q in gt['cross'] if q.intersects(B.roi)]
    gt_cross.sort(key=lambda q: -q.area)
    B.set_gt(gt_lines, gt_cross)
    near = unary_union([x[0].buffer(0.6) for x in gt_lines] + [q.buffer(0.3) for q in gt_cross]) if (gt_lines or gt_cross) else Polygon()
    if not gt_lines and not gt_cross:
        return sc, dict(key=key, skipped='map has no lines/crosswalks in ROI')
    keep, drop = [], 0
    kept_extra = 0
    for o in sc['objects']:
        if o.get('category') in ('marking', 'crosswalk'):
            if o.get('poly') and len(o['poly']) >= 3:
                q = Polygon(np.array(o['poly'])[:, :2]).buffer(0)
                if not q.is_empty and not B.roi.contains(q.centroid):       # old paint outside the replacement range (80 m from the camera) is kept as is
                    keep.append(o); kept_extra += 1; continue
                if not q.is_empty and not q.intersects(near) and 'map' not in str(o.get('provenance', '')).lower() and o.get('category') == 'marking':
                    keep.append(o); kept_extra += 1; continue
            drop += 1; continue
        keep.append(o)
    # lane lines / center lines stop before crosswalks (do not cross pedestrian crossings)
    B.line_area = B.paint_area.buffer(-0.05).difference(unary_union(gt_cross).buffer(0.3)) if gt_cross else B.paint_area.buffer(-0.05)
    # color conflict rule: clear yellow in the photos (>= 3 frames, >= 70% agreement) -> draw yellow (even if map/prior says white); "looks white" in photos never turns yellow into white --
    # rain reflections, dusk and 0.5 m map-photo misalignment all make yellow lines look white (0456 rain: 6 double-yellow lines judged white; 10876 dusk); white is not reliable evidence.
    photo_yellow = set()
    if os.environ.get('MK_LINE_PHOTO', '1') == '1' and key.startswith('waymo'):   # on by default in v3   # nuScenes lines drawn per nus_segtypes, not wired in yet
        cand = [(i, np.array(ls.coords)) for i, (ls, t, yl) in enumerate(gt_lines) if not yl and ls.intersects(roi_of(sc, 40))]
        if cand:
            R = mk_linecolor.line_colors(sc, [c[1] for c in cand], lambda xy: B.zfill(xy))
            photo_yellow = {i for (i, _), r in zip(cand, R) if r.get('color') == 'yellow'}
    B.photo_yellow_n = len(photo_yellow)
    if key.startswith('waymo'):
        for li, (ls, t, yl) in enumerate(gt_lines):
            stl = style_waymo(t)
            if stl is None: B.nunknown += 1; continue
            y, d, dash, d2 = stl
            if li in photo_yellow: y = True
            B.line(np.array(ls.coords), y, d, dash, t + (' +photo_yellow' if li in photo_yellow else ''), f'official map road_line {t}' + ('; colour from photo (clear yellow)' if li in photo_yellow else ''), dashed2=d2)
    else:
        loc, lds, rds = nus_segtypes(key); bos = loc == 'boston-seaport'
        for p, sts in lds:
            if not LineString(p).intersects(B.roi): continue
            # merge adjacent segments of the same type into one polyline
            i = 0
            while i < len(sts):
                j = i
                while j + 1 < len(sts) and sts[j + 1] == sts[i]: j += 1
                y, d, dash = style_nus(sts[i]); B.line(p[i:j + 2], y, d, dash, f'lane_divider {sts[i]}', f'official map lane_divider {sts[i]}')
                i = j + 1
        for p in rds:
            if not LineString(p).intersects(B.roi): continue
            B.line(p, bos, True, False, 'road_divider ' + ('DOUBLE_SOLID_YELLOW(us)' if bos else 'DOUBLE_SOLID_WHITE(sg)'),
                   'official map road_divider; ' + ('Boston: US centre line double yellow' if bos else 'Singapore: centre line white'))
    styles = None
    if os.environ.get('MK_CW_STYLE', '1') == '1' and gt_cross:
        styles = mk_cwstyle.classify(key, sc, gt_cross, lambda xy: B.zfill(xy))
    ncw = B.crosswalks(gt_cross, styles)
    import collections
    cst = dict(collections.Counter(B.cw_styles))
    sc['objects'] = keep + B.objs
    fl0 = sc.get("fix_log"); sc["fix_log"] = fl0 if isinstance(fl0, list) else ([] if fl0 is None else [fl0])   # fix_log in the ground r4 output is a dict
    sc["fix_log"].append(dict(module=VER, dropped_paint=drop, kept_nonmap_paint=kept_extra, new_paint=len(B.objs), gt_lines=len(gt_lines), gt_crosswalks=ncw, cw_styles=cst, no_support_dropped=B.nodrop, unknown_type_lines=B.nunknown, photo_yellow_lines=B.photo_yellow_n))
    return sc, dict(key=key, dropped=drop, kept_extra=kept_extra, new=len(B.objs), gt_lines=len(gt_lines), gt_cross=ncw, cw_styles=cst, nodrop=B.nodrop, unknown_type=B.nunknown, photo_yellow=B.photo_yellow_n)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('key'); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--report')
    a = ap.parse_args()
    sc = json.load(open(a.inp)); sc2, rep = run(a.key, sc)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(sc2, open(a.out + '.tmp', 'w')); os.replace(a.out + '.tmp', a.out)
    print(json.dumps(rep))
    if a.report: json.dump(rep, open(a.report, 'w'))

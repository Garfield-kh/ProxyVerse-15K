#!/usr/bin/env python
"""m_gr5_mark (GR5; generic, no scene ids).  Class 'buried marking': paint caps (crosswalk / marking / lane_marking / ped_crossing)
re-draped onto the rebuilt road only at their own vertices sink under (or float over) the new surface between them, because the road
under them is not one plane (stripes broken / hidden in the camera view).  Fix: every paint cap that touches a rebuilt ground piece
(gr1_*) is cut along the renderer triangles of the ground caps under it (W.earclip of each cap, the triangles the renderer draws); every
piece vertex = the rendered ground top there (max over overlapping caps) + MARK_UP, so each piece lies on one ground triangle plane and
follows the road everywhere; the cut is the overlay of all ground triangles under it and every cell sits on the cap drawn on top (also
where the paint runs onto kerb / sidewalk / terrain: drawn under those it read as 'light ground over the crosswalk'; area logged).  Paint away from rebuilt ground is untouched.  Pieces <id>~gm<j> keep every other field.
  python m_gr5_mark.py --in SCENE --out OUTDIR
"""
import argparse, json, os, sys
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely import STRtree
MOD = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules')
sys.path.insert(0, MOD); sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/GM/GR1'))
import _w1_ground as W
import m_ground_rebuild_w as RB
PAINT = {"crosswalk", "ped_crossing", "marking", "lane_marking"}
ROADC = {"road", "parking", "carpark", "drivable_area", "lane"}
BASE = {"road", "sidewalk", "terrain", "curb", "parking", "carpark", "drivable_area", "lane", "ground", "grass", "walkway", "path"}
MARK_UP = 0.02; AMIN = 2e-4; MINE_ONLY = False   # all paint re-draped (old patchwork ground buries paint too)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    S = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True); log = dict(paint_draped=0, pieces=0, kept=0)
    flat = lambda o: o.get('kind') == 'stuff' and o.get('poly') is not None and not o.get('height')
    tris, planes, mineT, cats = [], [], [], []
    for o in S['objects']:
        if not (flat(o) and str(o.get('category', '')).lower() in BASE):
            continue
        P = RB.poly3(o)
        if P.ndim != 2 or len(P) < 3:
            continue
        for t in W.earclip(P[:, :2])[0]:
            T = P[list(t)]
            g = Polygon(T[:, :2])
            if g.area < 1e-8:
                continue
            A = np.c_[T[:, :2], np.ones(3)]
            try:
                c = np.linalg.solve(A, T[:, 2])
            except np.linalg.LinAlgError:
                continue
            tris.append(g); planes.append(c); mineT.append(str(o.get('id', '')).startswith('gr1_')); cats.append(str(o.get('category', '')).lower())
    tree = STRtree(tris); planes = np.array(planes); mineT = np.array(mineT)

    def top(xy):
        xy = np.atleast_2d(xy); z = np.full(len(xy), -np.inf)
        for i, (x, y) in enumerate(xy):
            for j in tree.query(shapely.Point(x, y).buffer(1e-6)):
                if tris[j].buffer(1e-6).contains(shapely.Point(x, y)):
                    z[i] = max(z[i], planes[j] @ [x, y, 1.0])
        return z
    out = []
    for o in S['objects']:
        if not (flat(o) and str(o.get('category', '')).lower() in PAINT):
            out.append(o); continue
        P = RB.poly3(o); g = Polygon(P[:, :2]).buffer(0) if P.ndim == 2 and len(P) >= 3 else None
        if g is None or g.is_empty:
            out.append(o); continue
        idx = tree.query(g)
        if not len(idx) or (MINE_ONLY and not mineT[idx].any()):
            out.append(o); log['kept'] += 1; continue
        # overlay (arrangement) of every ground triangle under the paint: each cell lies inside one fixed set of triangles, so the rendered
        # top over it is one plane (max of that set); cells whose top cap is not road-class are dropped (paint does not run onto kerb /
        # sidewalk / terrain: drawn under them it reads as 'light ground over the crosswalk')
        cells = [(g, frozenset())]
        for j in idx:
            t = tris[j]; nxt = []
            for p, ss in cells:
                if not p.intersects(t):
                    nxt.append((p, ss)); continue
                a_ = p.intersection(t); b_ = p.difference(t)
                for q in RB.polys(a_, AMIN):
                    nxt.append((q, ss | {j}))
                for q in RB.polys(b_, AMIN):
                    nxt.append((q, ss))
            cells = nxt
        rings = []; dropped = 0.0
        for p, ss in cells:
            if not ss:
                continue
            c = shapely.centroid(p); cx, cy = c.x, c.y
            jt = max(ss, key=lambda j: planes[j] @ [cx, cy, 1.0])
            if cats[jt] not in ROADC:
                dropped += p.area                    # logged only: paint is kept and draped on the cap drawn on top (no paint lost)
            for cp in (RB.convex_pieces(shapely.set_precision(p, 1e-4)) if not RB.is_convex(p) else [p]):
                if cp.is_empty or cp.area < AMIN:
                    continue
                xy = np.asarray(cp.exterior.coords)[:-1]
                if not cp.exterior.is_ccw:
                    xy = xy[::-1]
                z = np.array([max(planes[j] @ [x, y, 1.0] for j in ss) for x, y in xy])
                r = W.valid_ring(xy, z + MARK_UP)
                if r is not None:
                    rings.append(r)
        log['paint_on_nonroad_m2'] = round(log.get('paint_on_nonroad_m2', 0) + dropped, 2)
        if not rings:                                # nothing under it: left exactly as it was (no paint is ever removed)
            out.append(o); log['kept_no_ground'] = log.get('kept_no_ground', 0) + 1; continue
        for k, r in enumerate(rings):
            q = dict(o); q['id'] = f"{o['id']}~gm{k}"; q['poly'] = r; out.append(q)
        log['paint_draped'] += 1; log['pieces'] += len(rings)
    S['objects'] = out
    json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_gr5_mark_log.json', 'w'), indent=1)
    print(json.dumps(log))


if __name__ == '__main__':
    main()

#!/usr/bin/env python
"""m_ground_spike_g2.py (GROUND-2, DS, generic; lane GSPIKE): two ground-fit classes after the ground lane, before GDEBRIS.
  SPIKE  : terrain vertices deviating > SPIKE_DZ (1.5 m) from the robust local field, or terrain vertices with no ground support
           (no staging LiDAR ground return within 3 m and no non-terrain ground vertex within 10 m) that lie > SPIKE_DZ from the field
           -> clamped onto the field; terrain tiles with vertical span > SPAN_MAX (3 m, VAL64 TS1 tents) -> whole tile onto the field.  Field = staging LiDAR ground p25 within 2 m (>= 5 returns), else median z of the road/sidewalk/curb
           vertices within 10 m, else median of all ground vertices within 15 m.
  ISLAND : small sidewalk pieces (area < ISL_AMAX m2) and curb/plinth pieces that are not next to a road (> 0.5 m from road) and
           sit > ISL_DZ (5 cm) above the surrounding terrain (median terrain vertex z within 3 m of the piece), or that are tilted
           (vertex z range > 0.15 m over a piece < 2 m across) -> vertices re-draped onto the surrounding terrain (IDW of terrain vertices).
  ISLAND is opt-in (GSPIKE_ISLAND=1): on 3711 / 0016 it raised D46 / D33 (objects on lowered islands) -> needs RELAND after it.
  Only vertex z changes; no piece is added or removed (polygons unchanged in plan -> no new holes / pokes).
  python m_ground_spike_g2.py --in scene.json --key KEY --out OUTDIR   -> OUTDIR/scene.json + spike_log.json"""
import argparse, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds'))
from _ds_input_policy import default_ds_staging
SPIKE_DZ = float(os.environ.get('GSPIKE_DZ', '1.5')); ISL_AMAX = float(os.environ.get('GSPIKE_ISL_AMAX', '40')); ISL_DZ = 0.05; SPAN_MAX = float(os.environ.get('GSPIKE_SPAN', '3.0'))
GCAT = ('road', 'sidewalk', 'terrain', 'curb', 'parking', 'ground', 'other_ground')
LG = ("road", "sidewalk", "terrain", "ground", "parking", "other_ground", "lane_marking", "crosswalk", "curb")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    s = json.load(open(a.inp)); log = dict(module='m_ground_spike_g2', spike_dz=SPIKE_DZ)
    G = [o for o in s['objects'] if o.get('kind') == 'stuff' and str(o.get('category', '')).lower() in GCAT and o.get('poly') and not o.get('height') and len(o['poly']) >= 3]
    V = np.vstack([np.asarray(o['poly'], float)[:, :3] for o in G]); cat = np.concatenate([[str(o['category']).lower()] * len(o['poly']) for o in G])
    f = f"{default_ds_staging()}/{a.key}/materials/points_static_sem.npz"
    L = None
    if os.path.exists(f):
        d = np.load(f); cls = [str(x) for x in d['seg_classes']]; ids = [i for i, c in enumerate(cls) if c in LG]
        L = d['xyz'][np.isin(d['sem'], ids)].astype(float)
    kdL = cKDTree(L[:, :2]) if L is not None and len(L) else None
    nt = cat != 'terrain'; kdN = cKDTree(V[nt, :2]) if nt.any() else None; kdA = cKDTree(V[:, :2])

    def field(xy):
        out = np.full(len(xy), np.nan); sup = np.zeros(len(xy), bool)
        if kdL is not None:
            for i, idx in enumerate(kdL.query_ball_point(xy, 2.0)):
                if len(idx) >= 5: out[i] = np.percentile(L[idx, 2], 25); sup[i] = True
        m = ~np.isfinite(out)
        if kdN is not None and m.any():
            for i, idx in zip(np.flatnonzero(m), kdN.query_ball_point(xy[m], 10.0)):
                if len(idx) >= 3: out[i] = np.median(V[nt][idx, 2]); sup[i] = True
        m = ~np.isfinite(out)
        for i, idx in zip(np.flatnonzero(m), kdA.query_ball_point(xy[m], 15.0) if m.any() else []):
            if idx: out[i] = np.median(V[idx, 2])
        return out, sup

    # SPIKE
    nsp = 0; nsp_obj = set()
    for o in G:
        if str(o['category']).lower() != 'terrain': continue
        P = np.asarray(o['poly'], float); z, sup = field(P[:, :2]); bad = np.isfinite(z) & (np.abs(P[:, 2] - z) > SPIKE_DZ)
        if np.ptp(P[:, 2]) > SPAN_MAX: bad |= np.isfinite(z)            # tent / spike tile (vertical span > 3 m): whole tile onto the field
        if bad.any():
            P[bad, 2] = z[bad]; o['poly'] = P.round(4).tolist(); nsp += int(bad.sum()); nsp_obj.add(o['id'])
    log['spike_vertices'] = nsp; log['spike_pieces'] = len(nsp_obj)
    # ISLAND (sidewalk islands / curb-plinth pieces off the road, raised or tilted vs the surrounding terrain)
    T = np.vstack([np.asarray(o['poly'], float) for o in G if str(o['category']).lower() == 'terrain']) if any(str(o['category']).lower() == 'terrain' for o in G) else None
    R = [Polygon(np.asarray(o['poly'])[:, :2]).buffer(0) for o in G if str(o['category']).lower() == 'road']
    kdR = cKDTree(np.vstack([np.asarray(p.exterior.coords) for p in R if p.geom_type == 'Polygon'])) if R else None
    nis = []
    if T is not None and os.environ.get('GSPIKE_ISLAND', '0') == '1':
        kdT = cKDTree(T[:, :2])
        for o in G:
            c = str(o['category']).lower()
            if c != 'sidewalk' and not (c == 'curb' and 'plinth' in str(o['id'])): continue
            P = np.asarray(o['poly'], float); pg = Polygon(P[:, :2]).buffer(0)
            if pg.area <= 0 or (c == 'sidewalk' and pg.area > ISL_AMAX): continue
            if kdR is not None and kdR.query(P[:, :2])[0].min() < 0.5: continue
            idx = sorted({j for l in kdT.query_ball_point(P[:, :2], 3.0) for j in l})
            if len(idx) < 3: continue
            zt = np.median(T[idx, 2]); span = np.sqrt(pg.minimum_rotated_rectangle.area)
            raised = np.median(P[:, 2]) - zt > ISL_DZ; tilt = np.ptp(P[:, 2]) > 0.15 and span < 2.0
            if raised or tilt:
                dd, ii = kdT.query(P[:, :2], k=min(4, len(T))); w = 1 / np.maximum(dd, 0.05); P[:, 2] = (T[ii, 2] * w).sum(1) / w.sum(1)
                o['poly'] = P.round(4).tolist(); nis.append((o['id'], 'raised' if raised else 'tilt'))
    log['island_pieces'] = len(nis); log['island_ids'] = nis[:60]
    os.makedirs(f'{a.out}/gspike', exist_ok=True); json.dump(s, open(f'{a.out}/gspike/scene.json', 'w')); open(f'{a.out}/variants.txt', 'w').write('gspike\n')
    json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/spike_log.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != 'island_ids'}))


if __name__ == '__main__':
    main()

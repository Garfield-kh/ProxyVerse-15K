#!/usr/bin/env python3
"""zf_fix.py SCENE_IN SCENE_OUT KEY [--log LOG.json] (fix_day_v42 class 4: facade noise / zebra striping = z-fighting)
Diagnosis (r2/zf_detect.py scanned 441 segments): roofs added by step m_bldrebuild_ds of the nine-step chain (category=canopy, id bldrb_*_roof_*) carry a "skirt" (skirt_a5: thickness 0.1 -> about building height),
  the vertical side of the skirt lies exactly on the building block's exterior wall plane, the two faces at the same depth -> they interleave into noise / zebra striping when rendered. 135/441 segments have this "roof skirt x building wall" coplanarity. The three fix classes above do not create coplanarity,
  but crown deletion/shrinking exposes such walls that were previously hidden by tree crowns (e.g. n4fd0a85d frame 180).
Fix: only touch canopies whose side face coplanar overlap with a building block face is >= MINA: inset the horizontal outline by ZF_INSET(0.05 m) (mitered), recompute vertex z by least squares on the original roof plane; thickness unchanged.
  If the inset outline area is < 80% of the original or invalid -> leave unchanged. Effect: the skirt recedes 5 cm behind the wall, the wall face wins the depth test, the roof shape looks unchanged. Nothing is deleted or added. Gold segments are left unchanged.
Re-check: recompute the number of canopy x building coplanar pairs. Write .new then mv; reject output = input."""
import json, os, sys, shutil, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fixlib import skip_reason, wjson, add_prov, parse_args
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/r2'); import zf_detect as Z
from shapely.geometry import Polygon
INSET = float(os.environ.get('ZF_INSET', 0.05))
def cb_pairs(S):
    F = Z.faces_of(S); P = Z.pairs(F); out = []
    for a, b, ar in P:
        ca, cb = F[a][2], F[b][2]
        if {ca, cb} == {'canopy', 'building'}:
            ci = F[a][0] if ca == 'canopy' else F[b][0]; out.append((ci, ar))
    return out
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    log = dict(key=key, tool='zf_fix', params=dict(inset=INSET, tol=Z.TOL, mina=Z.MINA))
    def wl():
        if logp: wjson(log, logp, indent=1)
    def same(why):
        log['skip'] = why; shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, why)
    sk = skip_reason(key, photo=False)
    if sk: return same(sk)
    import warnings; warnings.filterwarnings('ignore')
    S = json.load(open(sin)); P0 = cb_pairs(S); log['pairs_before'] = len(P0); log['area_before'] = round(sum(a for _, a in P0), 1)
    tgt = sorted(set(ci for ci, _ in P0))
    if not tgt: return same('none')
    rows = []
    for ci in tgt:
        o = S['objects'][ci]; Q = np.asarray(o['poly'], float); pg = Polygon(Q[:, :2]).buffer(0)
        ng = pg.buffer(-INSET, join_style=2)
        if ng.is_empty or ng.geom_type != 'Polygon' or ng.area < 0.8 * pg.area: rows.append(dict(id=o['id'], act='skip_small')); continue
        A = np.c_[Q[:, :2], np.ones(len(Q))]; coef = np.linalg.lstsq(A, Q[:, 2], rcond=None)[0]
        xy = np.asarray(ng.exterior.coords)[:-1]
        if Polygon(Q[:, :2]).exterior.is_ccw != ng.exterior.is_ccw: xy = xy[::-1]
        o['poly'] = [[float(x), float(y), float(x * coef[0] + y * coef[1] + coef[2])] for x, y in xy]
        add_prov(o, 'zf_fix_v42', 'roof skirt side faces coplanar with building walls (z-fighting): footprint inset %.2f m' % INSET)
        rows.append(dict(id=o['id'], act='inset', area0=round(pg.area, 1), area1=round(ng.area, 1)))
    P1 = cb_pairs(S); log['canopies'] = rows; log['recheck'] = dict(pairs_after=len(P1), area_after=round(sum(a for _, a in P1), 1))
    if not any(r['act'] == 'inset' for r in rows): return same('none_actionable')
    S.setdefault('fix_day_v42', {})['zf'] = dict(inset=sum(r['act'] == 'inset' for r in rows), pairs_before=len(P0), pairs_after=len(P1))
    wjson(S, sout); wl(); print(key, 'zf', len(P0), '->', len(P1))
if __name__ == '__main__':
    a, lg, _ = parse_args(sys.argv[1:]); main(a[0], a[1], a[2], lg)

"""BLD-R building detectors (eval only, any scene incl. gold):  python eval_bld.py KEY LABEL SCENE >> out.jsonl
 sheet = BLDV C6 sheets (every footprint component < 1.5 m wide, > 2 m tall); open_sheet = sheet with no closed volume behind;
 gap = adjacent sheets of one street front that do not touch (disconnected pieces); overlap = building pairs intersecting > max(1 m2, 10 %);
 float = building base > 0.3 m above scene ground; tilt; miss_m2 / miss_n = LiDAR building evidence (>= 2.5 m above ground, 1 m cells
 >= 3 pts, off the road) farther than 2 m from every building / wall footprint (area, components >= 20 m2)."""
import os
import sys, json, numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/bldr'))
import m_bldr_ds as M
from m_bldr_ds import BV, G, L7, W, cat
import shapely, cv2
from shapely.ops import unary_union
key, lab, scn = sys.argv[1:4]
S = json.load(open(scn))
pre = BV.analyse(S, key); Ld, GR, SC, E = pre
d = BV.detect(S, key, pre)
Xb, Xg, src = M.load_evidence(key, Ld); GG = M.GGrid(Xg); hz = Xb[:, 2] - GG(Xb[:, :2])
road_no = unary_union([SC.road, SC.lroad, SC.camz]).buffer(0)
ok = (hz >= 2.5) & (hz <= 80) & ~shapely.contains_xy(road_no.buffer(-0.5), Xb[:, 0], Xb[:, 1]); X = Xb[ok][:, :2]
fps = [e['fp'] for e in E.values()]
B = unary_union(fps).buffer(2.0) if fps else None
lo = X.min(0) - 2; ij = ((X - lo) / 1.0).astype(int); g = np.zeros(ij.max(0) + 3, np.int32); np.add.at(g, (ij[:, 0], ij[:, 1]), 1)
I, J = np.nonzero(g >= 3); cx = lo[0] + I + 0.5; cy = lo[1] + J + 0.5
inb = shapely.contains_xy(B, cx, cy) if B is not None else np.zeros(len(cx), bool)
Mm = np.zeros_like(g, np.uint8); Mm[I[~inb], J[~inb]] = 1
n, labm, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(Mm, np.ones((3, 3), np.uint8)), connectivity=8)
big = 0
for c in range(1, n):
    if (Mm[labm == c]).sum() >= 20: big += 1
ev = int(len(cx)); cov = int(inb.sum())
out = dict(key=key, label=lab, n_bld=d['n_bld'], sheet=d['n_sheet'], open_sheet=d['C6_sheet'], gap=d['C6_gap'], overlap=d['C6b_overlap'],
           float=d['C6_float'], tilt=d['C6b_tilt'], yaw=d['C6b_yaw'], ev_cells=ev, ev_cov=round(cov / max(ev, 1), 3), miss_m2=int(ev - cov), miss_n=big)
print(json.dumps(out))

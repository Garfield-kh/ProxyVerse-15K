

import json, sys
import numpy as np, cv2
out, cx, cy, half, npz = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
pairs = list(zip(sys.argv[6::2], sys.argv[7::2])); S = 40; W = int(2 * half * S)
COL = dict(road=(90, 90, 90), parking=(90, 90, 90), lane=(90, 90, 90), drivable_area=(90, 90, 90), curb=(0, 220, 255), sidewalk=(200, 200, 200),
           walkway=(200, 200, 200), terrain=(80, 160, 80), grass=(80, 160, 80), ground=(80, 160, 80), crosswalk=(255, 255, 255), marking=(255, 255, 255),
           lane_marking=(255, 255, 255), ped_crossing=(255, 255, 255))
d = np.load(npz); cls = [str(c) for c in d['seg_classes']]; X = d['xyz']; lab = np.array(cls)[d['sem']]
m = (np.abs(X[:, 0] - cx) < half) & (np.abs(X[:, 1] - cy) < half) & np.isin(lab, ['road', 'sidewalk', 'terrain', 'parking', 'lane_marking', 'crosswalk', 'curb', 'other_ground'])
P = X[m]; ref = np.percentile(P[:, 2], 20) if len(P) else 0
hi = P[P[:, 2] > ref + 0.05] if len(P) else P
px = lambda x, y: (int((x - cx + half) * S), int((cy + half - y) * S))
tiles = []
for name, sp in pairs:
    sc = json.load(open(sp)); img = np.zeros((W, W, 3), np.uint8)
    obs = [o for o in sc['objects'] if o.get('kind') == 'stuff' and o.get('poly') and not o.get('height')]
    order = sorted(obs, key=lambda o: str(o.get('category', '')).lower() in COL and list(COL).index(str(o.get('category', '')).lower()))
    for o in obs:
        c = str(o.get('category', '')).lower(); pl = o['poly']; pl = json.loads(pl) if isinstance(pl, str) else pl
        A = np.array(pl, float)
        if A[:, 0].max() < cx - half or A[:, 0].min() > cx + half or A[:, 1].max() < cy - half or A[:, 1].min() > cy + half:
            continue
        pts = np.array([px(x, y) for x, y in A[:, :2]], np.int32)
        if c in ('crosswalk', 'marking', 'lane_marking', 'ped_crossing'):
            continue
        cv2.fillPoly(img, [pts], COL.get(c, (160, 60, 160))); cv2.polylines(img, [pts], True, (40, 40, 40), 1)
    for o in obs:
        c = str(o.get('category', '')).lower()
        if c in ('crosswalk', 'marking', 'lane_marking', 'ped_crossing'):
            pl = o['poly']; A = np.array(json.loads(pl) if isinstance(pl, str) else pl, float)
            cv2.fillPoly(img, [np.array([px(x, y) for x, y in A[:, :2]], np.int32)], (255, 255, 255))
    for x, y, z in hi:
        cv2.circle(img, px(x, y), 2, (0, 0, 255), -1)
    cv2.putText(img, name, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    tiles.append(img)
leg = np.zeros((40, W * len(tiles), 3), np.uint8)
cv2.putText(leg, 'grey road  yellow curb  light sidewalk  green terrain  red: LiDAR ground >5cm above local P20   %.0f m box' % (2 * half), (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.imwrite(out, np.vstack([np.hstack(tiles), leg]))
print(out)

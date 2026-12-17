"""Pure ground geometry extracted from _w1_ground; no data access."""
import numpy as np
GROUND_CATS = {'terrain', 'road', 'sidewalk', 'ground', 'drivable_area', 'grass', 'carpark', 'parking', 'path', 'walkway', 'lane'}

OVERLAY_CATS = {'crosswalk', 'ped_crossing', 'marking', 'curb'}

def is_ground(o):
    return o.get('kind') == 'stuff' and 'poly' in o and (str(o.get('category', '')).lower() in GROUND_CATS) and (not o.get('height'))

def poly3(o):
    return np.asarray(o['poly'], float)

def earclip(xy):
    n = len(xy)
    if n == 3:
        return ([(0, 1, 2)], False)
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    tris = []
    guard = 0
    fb = False

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        m = len(idx)
        ok = False
        for k in range(m):
            i0, i1, i2 = (idx[(k - 1) % m], idx[k], idx[(k + 1) % m])
            a, b, c = (xy[i0], xy[i1], xy[i2])
            if cross(a, b, c) <= 1e-12:
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = xy[j]
                if cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and (cross(c, a, p) >= 0):
                    inside = True
                    break
            if inside:
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            ok = True
            break
        if not ok:
            fb = True
            tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]
            idx = idx[:3]
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return (tris, fb)

def ring_xy(q):
    c = np.asarray(q.exterior.coords)[:-1, :2]
    a = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    return c if a > 0 else c[::-1]

def valid_ring(xy, z):
    from shapely.geometry import Polygon
    pl = [[round(float(a), 4), round(float(b), 4), round(float(c), 4)] for (a, b), c in zip(xy, z)]
    P = np.array(pl)
    keep = []
    n = len(P)
    for i in range(n):
        a, b, c = (P[i - 1, :2], P[i, :2], P[(i + 1) % n, :2])
        if np.hypot(*b - a) < 0.0001:
            continue
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-08:
            continue
        keep.append(i)
    if len(keep) < 3:
        return None
    pl = [pl[i] for i in keep]
    g = Polygon([p[:2] for p in pl])
    if not g.is_valid or g.area < 0.001:
        return None
    return pl

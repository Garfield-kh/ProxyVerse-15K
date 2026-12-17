#!/usr/bin/env python3
"""idbuf.py: per-pixel ID raster for building/wall/fence objects (painter's algorithm + near-plane clipping). Read-only tool for wall_v40 development diagnostics.
Usage: python idbuf.py SCENE FRAME [region=L|R|C|all]  → print objects in that region sorted by pixel fraction (id, category, representation, height, pixel fraction, projected top v)."""
import json, sys, numpy as np, cv2
CATS = ('wall', 'building', 'house', 'fence')

def obj_faces(o):
    """Return [(4x3 quad)]: poly facades (side faces) + the six faces of a box."""
    F = []
    if o.get('poly'):
        q = np.asarray(o['poly'], float); h = float(o.get('height') or 0)
        if q.ndim != 2 or len(q) < 2: return F
        n = len(q)
        for i in range(n):
            a, b = q[i], q[(i + 1) % n]
            F.append(np.array([a, b, b + [0, 0, h], a + [0, 0, h]]))
        return F
    for p in o.get('parts') or []:
        if p.get('center') is None or p.get('size') is None: continue
        c = np.asarray(p['center'], float); s = np.asarray(p['size'], float) / 2; R = np.asarray(p.get('R') or np.eye(3), float)
        V = {(x, y, z): c + R @ (np.array([x, y, z]) * s) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)}
        for ax in range(3):
            for sg in (-1, 1):
                cs = []
                for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    k = [0, 0, 0]; k[ax] = sg; o2 = [i for i in range(3) if i != ax]; k[o2[0]] = u; k[o2[1]] = v
                    cs.append(V[tuple(k)])
                F.append(np.array(cs))
    return F

def clip_near(P, zn=0.3):
    out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        ina, inb = a[2] >= zn, b[2] >= zn
        if ina: out.append(a)
        if ina != inb:
            t = (zn - a[2]) / (b[2] - a[2]); out.append(a + t * (b - a))
    return np.array(out)

def render(S, f, objs, scale=0.25):
    Fr = S['frames'][f]; K = np.asarray(Fr['K'], float).copy(); K[:2] *= scale
    w2c = np.linalg.inv(np.asarray(Fr['c2w'], float))
    W, H = int(S['width'] * scale), int(S['height'] * scale)
    faces = []
    for oi, o in enumerate(objs):
        for q in obj_faces(o):
            Y = q @ w2c[:3, :3].T + w2c[:3, 3]
            if (Y[:, 2] < 0.3).all(): continue
            Y = clip_near(Y)
            if len(Y) < 3: continue
            faces.append((float(np.linalg.norm(Y, axis=1).mean()), oi, Y))
    ID = np.full((H, W), -1, np.int32); DZ = np.full((H, W), np.inf, np.float32)
    for d, oi, Y in sorted(faces, key=lambda x: -x[0]):
        uv = np.c_[K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2], K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]]
        uv = np.clip(uv, -4 * W, 5 * W)
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(uv * 8).astype(np.int32)], 1, shift=3)
        mm = m > 0; ID[mm] = oi; DZ[mm] = d
    return ID, DZ

if __name__ == '__main__':
    S = json.load(open(sys.argv[1])); f = int(sys.argv[2]); reg = sys.argv[3] if len(sys.argv) > 3 else 'all'
    objs = [o for o in S['objects'] if str(o.get('category')) in CATS]
    ID, DZ = render(S, f, objs); H, W = ID.shape
    sl = {'L': slice(0, W // 3), 'C': slice(W // 3, 2 * W // 3), 'R': slice(2 * W // 3, W), 'all': slice(0, W)}[reg]
    sub = ID[:, sl]; ids, cnt = np.unique(sub[sub >= 0], return_counts=True)
    for i, c in sorted(zip(ids, cnt), key=lambda x: -x[1])[:10]:
        o = objs[i]; vs = np.nonzero((ID == i).any(1))[0]
        pv = o.get('provenance'); src = pv.get('src') if isinstance(pv, dict) else pv
        print(o['id'], o['category'], 'poly' if o.get('poly') else 'parts', 'frac=%.2f' % (c / sub.size), 'vtop=%.2f' % (vs.min() / H), str(src)[:70])

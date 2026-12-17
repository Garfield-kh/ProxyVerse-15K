"""tvlib.py (tvghost): geometry helpers to tell 'person seen on a screen / in a mirror / in a picture or behind a wall' from a real person.
Generic: no window/recording names. Reads one window scene (final.json)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_LOCAL = _v2b_os.environ["V2B_LOCAL"]
V2B_PUB = _v2b_os.environ["V2B_PUB"]
import os, json, numpy as np
PANEL = ("screen", "mirror", "picture", "window", "tv", "monitor", "television", "painting", "artwork")
def fix(p):
    return p if os.path.exists((V2B_LOCAL)) else p.replace((V2B_LOCAL), (V2B_PUB))
def jl(p): return json.load(open(fix(p)))
def parts_of(o):
    P = o.get("parts") or []
    if not P: P = [dict(shape="box", center=b["center"], size=b["size"], R=b.get("R", np.eye(3).tolist())) for b in (o.get("boxes") or [])[:1]]
    return [p for p in P if p.get("shape", "box") == "box" and "center" in p and "size" in p]
def seg_box(a, b, p):
    """slab test: parameter interval [t0,t1] (0..1 on segment a->b) inside oriented box p, or None."""
    R = np.array(p.get("R", np.eye(3)), float); c = np.array(p["center"], float); h = np.array(p["size"], float) / 2
    A = (np.asarray(a) - c) @ R; B = (np.asarray(b) - c) @ R; d = B - A; t0, t1 = 0.0, 1.0
    for k in range(3):
        if abs(d[k]) < 1e-9:
            if abs(A[k]) > h[k]: return None
            continue
        u, v = (-h[k] - A[k]) / d[k], (h[k] - A[k]) / d[k]
        if u > v: u, v = v, u
        t0, t1 = max(t0, u), min(t1, v)
        if t0 > t1: return None
    return t0, t1
def corners(p):
    R = np.array(p.get("R", np.eye(3)), float); c = np.array(p["center"], float); h = np.array(p["size"], float) / 2
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * h
    return s @ R.T + c
def proj(F, X, W, H):
    K = np.array(F["K"], float); c = np.array(F["c2w"], float)
    pc = (np.atleast_2d(X)[:, :3] - c[:3, 3]) @ c[:3, :3]
    z = pc[:, 2]; u = K[0, 0] * pc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]; v = K[1, 1] * pc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    return u, v, z
def box2d(F, X, W, H, minfront=4):
    u, v, z = proj(F, X, W, H); m = z > 0.1
    if m.sum() < minfront: return None
    b = [max(0, u[m].min()), max(0, v[m].min()), min(W, u[m].max()), min(H, v[m].max())]
    return b if b[2] - b[0] > 1 and b[3] - b[1] > 1 else None
def area(b): return 0.0 if b is None else max(0, b[2] - b[0]) * max(0, b[3] - b[1])
def inter(a, b):
    if a is None or b is None: return 0.0
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
def iou(a, b):
    i = inter(a, b); return i / (area(a) + area(b) - i + 1e-9) if i > 0 else 0.0
def sam_boxes(s, img0):
    d = os.path.dirname(fix(img0)).rsplit("/frames", 1)[0] + "/sam/" + s["seq"] + ".json"
    SB = {}
    if os.path.exists(d):
        for x in jl(d)["dets"]:
            if x["prompt"] == "person" and x["score"] >= 0.5: SB.setdefault(int(x["frame"]), []).append(x["box"])
    return SB

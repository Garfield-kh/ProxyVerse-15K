"""W222 OBJ_IN_FREE_SPACE (local_p1): an estimated static object fills space that the input depth (materials/sensor_depth) sees through
(the box sits in front of the observed surface) -> the "big box in front of the camera" class (ego_kitchen counter block, nym sofa slab, lamar stair slab).
detect: 7x7x7 sample points inside the object box (boxes[0], the object envelope); a sample is FREE when the input depth sees through it in >= 2 frames
        and sees a surface at it in fewer than 1/4 of those; item = BIG object (>= 2 m3) with part-volume FREE share >= 0.70 (parts, not the envelope); thresholds from the 20-segment gold tally
        (small objects: LaMAR scan / Nymeria estimated depth disagree with the video furniture too often -> not judged) and box volume >= 0.03 m3 (GT objects -> report only).
        Samples on the camera wearer's head path (0.25 m radius, head -0.35 .. +0.2 m) are FREE too.
fix: up to 3 greedy axis cuts in the box frame (each removes free samples, a kept sample costs 3), parts mapped with the same per-axis affine (template shape kept);
     if < 12 % of the samples stay (>= 2 frames of evidence for every free sample) the object is removed."""
import numpy as np

G = 7


def _grid():
    t = (np.arange(G) + 0.5) / G - 0.5; a, b, c = np.meshgrid(t, t, t, indexing="ij"); return np.c_[a.ravel(), b.ravel(), c.ravel()]


def cam_heads(pk, frames):
    return np.array([pk.cam[f][1][:3, 3] for f in frames if f in pk.cam])


def free_share(pk, b, frames, heads=None):
    c = np.asarray(b["center"], float); R = np.asarray(b.get("R", np.eye(3)), float); s = np.asarray(b["size"], float)
    L = _grid() * s; X = c + L @ R.T
    pr = pk.probe(X, frames)
    see = (pr == 2).sum(1); sup = (pr == 1).sum(1)
    free = (see >= 2) & (sup * 4 < see)
    if heads is not None and len(heads):      # the camera wearer's head path is free space (0.25 m radius, head -0.35 m .. +0.2 m)
        d = np.linalg.norm(X[:, None, :2] - heads[None, :, :2], axis=2); dz = X[:, None, 2] - heads[None, :, 2]
        free |= ((d < 0.25) & (dz > -0.35) & (dz < 0.2)).sum(1) >= 2
    return free, L, int(see.max() if len(see) else 0)


def best_cuts(L, free, s, max_cuts=3):
    """greedy axis-aligned cuts (box frame) that remove free samples while keeping occupied ones; returns lo, hi"""
    lo, hi = -s / 2, s / 2; t = (np.arange(G + 1) / G - 0.5)
    for _ in range(max_cuts):
        inb = np.all((L >= lo - 1e-9) & (L <= hi + 1e-9), axis=1); best = (0, None)
        for a in range(3):
            for side in (0, 1):
                for q in t[1:-1] * s[a]:
                    if not (lo[a] < q < hi[a]): continue
                    rem = inb & ((L[:, a] < q) if side == 0 else (L[:, a] > q))
                    sc_ = (free & rem).sum() - 3 * (~free & rem).sum()
                    if sc_ > best[0]: best = (sc_, (a, side, q))
        if best[1] is None or best[0] < 0.08 * inb.sum(): break
        a, side, q = best[1]
        if side == 0: lo = lo.copy(); lo[a] = q
        else: hi = hi.copy(); hi[a] = q
    return lo, hi


def part_free(pk, x, frames, heads):
    """volume-weighted FREE share over the object's parts (open furniture: legs + top are tested, not the empty envelope)"""
    fs, ws = [], []
    for p in (x.get("parts") or x.get("boxes") or []):
        if "center" not in p or "size" not in p: continue
        f_, _, _ = free_share(pk, p, frames, heads); fs.append(f_.mean()); ws.append(float(np.prod(p["size"])))
    return float(np.average(fs, weights=ws)) if fs and sum(ws) > 0 else 0.0


def detect(sc, pk, is_gt, frames, min_share=0.70, min_vol=2.0, exc=None):   # gold tally: among gold objects >= 2 m3 max share 0.69
    out = []; heads = cam_heads(pk, frames)
    for x in sc["objects"]:
        if x.get("kind") != "static" or not x.get("boxes"): continue
        if str(x.get("category", "")) in ("wall", "floor", "ceiling", "door", "window", "stairs") or x.get("poly") is not None: continue
        if exc is not None and exc.search(f"{x.get('category', '')} {x['id']}"): continue
        b = x["boxes"][0]; v = float(np.prod(b["size"]))
        if v < min_vol: continue
        sh = part_free(pk, x, frames, heads)
        if sh >= min_share: out.append(dict(id=x["id"], category=x.get("category"), gt=bool(is_gt(x)), free=round(sh, 3), vol=round(v, 3)))
    return out


def fix(sc, items, pk, frames):
    byid = {x["id"]: x for x in sc["objects"]}; n = 0; drop = []; heads = cam_heads(pk, frames)
    for it in items:
        if it["gt"] or it["id"] not in byid: continue
        x = byid[it["id"]]; b = x["boxes"][0]
        free, L, _ = free_share(pk, b, frames, heads); keep = ~free
        if keep.mean() < 0.12: drop.append(x["id"]); n += 1; continue
        s = np.asarray(b["size"], float)
        lo, hi = best_cuts(L, free, s)
        if np.all(hi - lo > 0.97 * s): continue
        c = np.asarray(b["center"], float); R = np.asarray(b.get("R", np.eye(3)), float)
        mid = (lo + hi) / 2; k = (hi - lo) / s          # local affine: p_l -> mid + k * p_l
        def mp(p):
            pc = np.asarray(p["center"], float); pl = R.T @ (pc - c); p["center"] = (c + R @ (mid + k * pl)).tolist()
            if "size" in p:
                Rp = np.asarray(p.get("R", R), float); M = np.abs(Rp.T @ R)      # part axes in box axes
                p["size"] = (np.asarray(p["size"], float) * (M @ k) / np.maximum(M.sum(1), 1e-6)).tolist()
            if "size_xyz" in p:
                p["size_xyz"] = (np.asarray(p["size_xyz"], float) * (np.abs(np.asarray(p.get("R", R), float).T @ R) @ k)).tolist()
        for bb in x["boxes"]: mp(bb)
        for p in x.get("parts") or []: mp(p)
        x.setdefault("fixed_by", []).append(dict(det="W222", free_share=it["free"], scale=np.round(k, 3).tolist())) if isinstance(x.get("fixed_by", []), list) else None
        n += 1
    if drop:
        sc["objects"] = [x for x in sc["objects"] if x["id"] not in set(drop)]
    return n

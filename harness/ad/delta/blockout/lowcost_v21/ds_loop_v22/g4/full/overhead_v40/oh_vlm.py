#!/usr/bin/env python3
"""oh_vlm.py SCENE DET.json OUT.json [--crops DIR] -- targeted Qwen question for overhead candidates (overhead_v40)
Only candidates that passed the LiDAR rules (empty rej) are asked. The candidate deck box (lateral d range x along-road depth x bottom..bottom+1.5 m) is projected onto 2 different frames,
red box = bounding box of the projection, each image asked separately as a 1-of-9 choice; counts only if both answer bridge/footbridge; if the two types differ -> recorded as footbridge (the thin template).
Only 1 usable view -> not added. The production path uses Qwen only (qwen3.8, non-thinking)."""
import json, os, sys, argparse, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor as E
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pole_v39"))
from pole_vlm import call
Q = ("The red box marks a region ABOVE the road ahead. What is inside the red box? Answer with exactly one word:\n"
     "bridge = a road bridge, highway overpass, flyover, elevated road or railway bridge that passes OVER the road\n"
     "footbridge = a pedestrian bridge, skywalk or covered walkway that passes OVER the road\n"
     "gantry = a metal sign gantry or frame spanning the road that only carries signs or lights\n"
     "signal_arm = a traffic light pole arm reaching over the road\n"
     "canopy = a roof, awning or canopy of a building, station or gas station\n"
     "building = a building facade or wall that does NOT pass over the road\n"
     "tree = tree branches or foliage\n"
     "sky = only sky, wires or nothing\n"
     "unclear = too dark, too small or blocked\n"
     "One word only.")
OPT = ("bridge", "footbridge", "gantry", "signal_arm", "canopy", "building", "tree", "sky", "unclear")
OK = ("bridge", "footbridge")
ACC = ("bridge", "footbridge", "bridge_unsure")


def deck_corners(c, top_extra=1.5):
    dk = c["deck"]; ctr = np.array(dk["center_xy"]); sp = np.array(dk["span_dir"]); al = np.array(dk["along_dir"])
    half_s = dk["span"] / 2; half_a = max(dk["depth"], 2.0) / 2; z0 = dk["z_bottom"]; z1 = z0 + top_extra
    P = []
    for a in (-1, 1):
        for b in (-1, 1):
            for zz in (z0, z1): P.append([*(ctr + a * half_s * sp + b * half_a * al), zz])
    return np.array(P)


def project(Fr, X):
    w2c = np.linalg.inv(np.asarray(Fr["c2w"], float)); Y = X @ w2c[:3, :3].T + w2c[:3, 3]
    K = np.asarray(Fr["K"], float)
    return K[0, 0] * Y[:, 0] / np.maximum(Y[:, 2], 1e-3) + K[0, 2], K[1, 1] * Y[:, 1] / np.maximum(Y[:, 2], 1e-3) + K[1, 2], Y[:, 2]


def best_frames(S, c, k=2):
    W, H = S["width"], S["height"]; X = deck_corners(c); ctr = X.mean(0)
    cand = []
    for i, Fr in enumerate(S["frames"]):
        u, v, z = project(Fr, X)
        if (z < 4).any(): continue
        dist = float(np.linalg.norm(np.asarray(Fr["c2w"], float)[:2, 3] - ctr[:2]))
        if dist > 90: continue
        u0, u1, v0, v1 = u.min(), u.max(), v.min(), v.max()
        if v1 < 0.02 * H or v0 > 0.7 * H: continue
        vis = (min(u1, W) - max(u0, 0)) / max(u1 - u0, 1)          # fraction of the lateral extent inside the image
        if vis < 0.35 or (min(u1, W) - max(u0, 0)) < 0.2 * W: continue
        if v1 - v0 < 10: continue
        cand.append((dist, i, (u0, u1, v0, v1)))
    if not cand: return []
    cand.sort(key=lambda t: t[1])
    # keep the two views apart: take the 30% / 85% percentiles of usable frames (nearer is clearer)
    if len(cand) == 1: return [cand[0]]
    j = [int(round(q * (len(cand) - 1))) for q in (0.3, 0.85)]
    if j[0] == j[1]: j = [0, len(cand) - 1]
    # the two views must come from different positions (cameras >= 5 m apart); two views from a stopped vehicle are not two pieces of evidence
    pos = lambda t: np.asarray(S["frames"][t[1]]["c2w"], float)[:2, 3]
    a, b = cand[j[0]], cand[j[1]]
    if np.linalg.norm(pos(a) - pos(b)) < 5.0:
        far = [t for t in cand if np.linalg.norm(pos(t) - pos(a)) >= 5.0]
        if not far: return [a]
        b = far[-1]
    return [a, b]


def crop(img, box, H, W):
    u0, u1, v0, v1 = box
    u0c, u1c, v0c, v1c = max(u0, 0), min(u1, W - 1), max(v0, 0), min(v1, H - 1)
    mw = max(0.35 * (u1c - u0c), 60); mh = max(1.2 * (v1c - v0c), 80)
    a, b = int(max(u0c - mw, 0)), int(min(u1c + mw, W)); cc, dd = int(max(v0c - mh, 0)), int(min(v1c + mh, H))
    im = img.copy()
    cv2.rectangle(im, (int(u0c), int(v0c)), (int(u1c), int(v1c)), (0, 0, 255), 3)
    im = im[cc:dd, a:b]
    s = 768 / max(im.shape[:2]); im = cv2.resize(im, None, fx=s, fy=s) if s < 1 else im
    return im


def main():
    a = argparse.ArgumentParser(); a.add_argument("scene"); a.add_argument("det"); a.add_argument("out"); a.add_argument("--crops", default=""); A = a.parse_args()
    S = json.load(open(A.scene)); R = json.load(open(A.det)); W, H = S["width"], S["height"]
    C = [(n, c) for n, c in enumerate(R["cands"]) if not c["rej"] and c["deck"]["span"] >= 10]   # spans < 10 m are not asked
    if A.crops: os.makedirs(A.crops, exist_ok=True)
    def job(t):
        n, c = t
        F = best_frames(S, c); ims = []
        for _, i, box in F:
            img = cv2.imread(S["frames"][i]["image"])
            if img is not None: ims.append((i, crop(img, box, H, W)))
        r = dict(n=n, s=c["s"], frames=[i for i, _ in ims])
        if len(ims) < 2: r["ans"] = "no_view"; return r
        per = [call([im], Q, OPT)[0] for _, im in ims]; r["per"] = per
        if all(p in OK for p in per): r["ans"] = per[0] if len(set(per)) == 1 else "bridge_unsure"   # subtype conflict: do not decide on the thin bridge on our own
        else: r["ans"] = "reject"
        if A.crops:
            for i, im in ims: cv2.imwrite(f"{A.crops}/{R['key'][:24]}_c{n:02d}_f{i}_{r['ans']}_{'-'.join(per)}.jpg", im)
        return r
    with E(int(os.environ.get("VLM_PAR", "4"))) as ex: out = list(ex.map(job, C))
    json.dump(out, open(A.out + ".new", "w"), indent=1); os.replace(A.out + ".new", A.out)
    print(R["key"], [(r["s"], r["ans"], r.get("per")) for r in out])


if __name__ == "__main__": main()

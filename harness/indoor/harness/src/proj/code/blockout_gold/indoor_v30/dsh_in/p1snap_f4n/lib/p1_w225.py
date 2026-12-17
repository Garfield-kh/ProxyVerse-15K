"""W225 BIG_BOX_AT_LENS (local_p1): an estimated static object that fills a large part of the view in many frames although
the photo / input depth there shows something else (ego_kitchen 3.5 m counter, nym_Loc32 3.4 m sofa slab). W222 needs the input depth to see
THROUGH the box; Nymeria's estimated depth is empty right in front of the lens, so W222 cannot judge -> this detector uses evidence that does not
need depth: what the photo labels (Mask2Former panoptic) under the pixels where the object is the front-most blockout surface, plus the input
depth where it exists.
stats per object, over input frames (every 2nd): pixels where the object is front-most in the render; frames with coverage >= COV of the image are
"big" frames; in big frames: self = share of covered pixels whose photo label is a class compatible with the object's own (M2F family),
dsup = share of covered pixels with input depth at the box surface (|d - render| <= max(0.15, 5 %)), dthru = share where input depth is farther.
item: dthru >= 0.30 and big-frames x dthru >= 35 (the box stands in front of the observed surface in many frames; gold max 28.4).
cause found: L3 / L1 used the top-view PCA axis as the object frame; for an L-shaped counter / sectional sofa that axis is diagonal and
the box fills the empty corner, which is where the camera stands. Base fix: min-area-rectangle frame in p1_l1.footprint_split and p1_l3.
fix (p1_regen.py, rgbd env): regenerate the object and all pieces L7 merged into it from the L1 voxels (footprint split, fill 0.85) through the
L3 template fitter, then each regenerated box is fitted inside the observed free space (W222 axis carving on the input depth +
the wearer's head path); GT objects are report-only."""
import os, sys, json, numpy as np, cv2, torch

FAM = {  # scene category / subtype words -> Mask2Former COCO panoptic labels that count as photo support
    "seat": {"chair", "couch", "bench", "bed", "dining table", "pillow", "towel", "blanket"},
    "sofa": {"couch", "chair", "bench", "bed", "pillow", "blanket"}, "couch": {"couch", "chair", "bench", "bed", "pillow", "blanket"},
    "chair": {"chair", "couch", "bench"}, "bench": {"bench", "chair", "couch", "dining table"}, "stool": {"chair", "bench"},
    "table": {"dining table", "table", "desk-stuff", "counter", "cabinet", "shelf"}, "desk": {"dining table", "table", "desk-stuff", "counter"},
    "counter": {"counter", "cabinet", "dining table", "table", "sink", "oven", "microwave", "refrigerator", "shelf", "desk-stuff"},
    "cabinet": {"cabinet", "counter", "shelf", "refrigerator", "oven", "sink", "dining table", "table", "desk-stuff", "door-stuff"},
    "bed": {"bed", "couch", "pillow", "blanket", "towel"}, "shelf": {"shelf", "cabinet", "book", "counter"},
}


def fam(x):
    t = f"{x.get('category', '')} {x.get('subtype', '')} {x.get('id', '')}".lower(); s = set()
    for k, v in FAM.items():
        if k in t: s |= v
    return s


def render(GR, raster, sc, frames, scale, scene_dir, pk):
    S2 = json.loads(json.dumps(sc)); byid = {int(f["frame"]): f for f in S2["frames"]}
    n = max(max(byid), max(frames)) + 1; lst = []
    for i in range(n):
        f = dict(byid.get(i) or byid[min(byid, key=lambda k: abs(k - i))]); f["frame"] = i
        if i in pk.cam:
            K, c2w = pk.cam[i]; f["K"] = K.tolist(); f["c2w"] = c2w.tolist()
        lst.append(f)
    S2["frames"] = lst
    res = GR.passes(S2, frames, scale, raster=raster, scene_dir=scene_dir); out = {}
    for f in frames:
        d, idx = res[f]
        out[f] = ((d.cpu().numpy() if torch.is_tensor(d) else np.asarray(d)), (idx.cpu().numpy() if torch.is_tensor(idx) else np.asarray(idx)))
    return out


def stats(GR, raster, sc, scene_dir, pk, pan, segs, id2l, frames, cov=0.10, scale=0.5):
    R = render(GR, raster, sc, frames, scale, scene_dir, pk); acc = {}
    for f in frames:
        dr, idx = R[f]; H, W = idx.shape; tot = H * W
        d = pk.depth(f); g = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST) if d is not None else np.zeros((H, W), np.float32)
        lab = None
        if f < len(segs):
            lm = np.full(pan[f].shape, -1, np.int32)
            for sg in segs[f]: lm[pan[f] == sg["id"]] = sg["label"]
            lab = cv2.resize(lm, (W, H), interpolation=cv2.INTER_NEAREST)
        ids, cnt = np.unique(idx[idx > 0], return_counts=True)
        for i, c in zip(ids, cnt):
            if c / tot < cov: continue
            x = sc["objects"][int(i) - 1]
            if x.get("category") in ("wall", "floor", "ceiling") or "poly" in x: continue
            m = idx == i; a = acc.setdefault(x["id"], dict(big=0, cov=[], self=[], dval=[], dsup=[], dthru=[], labs={}))
            a["big"] += 1; a["cov"].append(c / tot)
            v = m & (g > 0.05); tol = np.maximum(0.15, 0.05 * dr)
            a["dval"].append(v.sum() / c); a["dsup"].append((v & (np.abs(g - dr) <= tol)).sum() / c); a["dthru"].append((v & (g > dr + tol)).sum() / c)
            if lab is not None:
                F = fam(x); L = lab[m]; u, k = np.unique(L, return_counts=True)
                a["self"].append(sum(kk for uu, kk in zip(u, k) if id2l.get(int(uu), "?") in F) / c)
                for uu, kk in zip(u, k): a["labs"][id2l.get(int(uu), "none")] = a["labs"].get(id2l.get(int(uu), "none"), 0) + int(kk)
    out = {}
    for k, a in acc.items():
        L = sorted(a["labs"].items(), key=lambda t: -t[1])[:4]; s = sum(a["labs"].values()) or 1
        out[k] = dict(big=a["big"], cov=round(float(np.mean(a["cov"])), 3), self=round(float(np.mean(a["self"])), 3) if a["self"] else None,
                      dval=round(float(np.mean(a["dval"])), 3), dsup=round(float(np.mean(a["dsup"])), 3), dthru=round(float(np.mean(a["dthru"])), 3),
                      top=[(n, round(c / s, 2)) for n, c in L])
    return out


import re
SKIP = re.compile(r"door|window|glass|glaz|curtain|blind|opening|mirror|person|smpl|human|wall|floor|ceiling", re.I)
THRU, MASS = 0.30, 35.0      # gold tally (20 gold scenes, every 2nd frame): max big x dthru = 28.4 (ego_seminar calibration board 44 x 0.645)


def detect(GR, raster, sc, scene_dir, pk, pan, segs, id2l, frames, is_gt):
    st = stats(GR, raster, sc, scene_dir, pk, pan, segs, id2l, frames); byid = {x["id"]: x for x in sc["objects"]}; out = []
    for k, v in st.items():
        x = byid.get(k)
        if x is None or x.get("kind") != "static" or SKIP.search(f"{x.get('category', '')} {k} {x.get('material', '')}"): continue
        if v["dthru"] >= THRU and v["big"] * v["dthru"] >= MASS:
            out.append(dict(id=k, category=x.get("category"), gt=bool(is_gt(x)), **v))
    return out

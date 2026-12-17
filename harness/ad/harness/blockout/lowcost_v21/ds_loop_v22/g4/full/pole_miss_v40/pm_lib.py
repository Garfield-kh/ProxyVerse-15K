#!/usr/bin/env python3
"""pm_lib.py —— photo-segmentation pole height measurement (pole_miss_v40).
Rule-based, no large model: project the pole axis (ground→+20 m) into multi-frame SegFormer Cityscapes segmentation (staging labels/seg, pseudo-labels),
from the lidar-visible pole segment upward, find consecutive pole/traffic light/traffic sign pixels (classes 5/6/7, gaps ≤0.6 m allowed); the highest point = the pole top in that frame.
Multi-frame median; a value is given only if valid frames ≥3 and interquartile range <1.5 m. Frames whose top leaves the image are censored (lower bound only): if there are not enough valid frames, use the median of censored lower bounds (conservative). Otherwise None (unchanged)."""
import os, json, numpy as np, cv2
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging/')
POLECLS = (5, 6, 7)
_cache = {}
def seg(key, fi):
    k = (key, fi)
    if k not in _cache:
        if len(_cache) > 400: _cache.clear()
        _cache[k] = cv2.imread(f"{ST}{key}/materials/labels/seg/{fi:05d}.png", -1)
    return _cache[k]

def seg_height(S, key, xy, g, lidar_top_hag, max_frames=14, return_detail=False):
    W, H = S["width"], S["height"]; hs = np.arange(0.3, 20.0, 0.1)
    X = np.stack([np.full_like(hs, xy[0]), np.full_like(hs, xy[1]), g + hs], 1)
    cand = []
    for i, Fr in enumerate(S["frames"]):
        c2w = np.asarray(Fr["c2w"], float); w2c = np.linalg.inv(c2w)
        Y = X @ w2c[:3, :3].T + w2c[:3, 3]
        d = Y[0, 2]
        if d < 4 or d > 40: continue
        K = np.asarray(Fr["K"], float); u = K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2]; v = K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]
        if not (0.03 * W < u[0] < 0.97 * W) or v[0] > H: continue
        u = np.where(Y[:, 2] > 0.5, u, np.nan); v = np.where(Y[:, 2] > 0.5, v, np.nan)   # every sample point must have positive depth
        cand.append((i, u, v, d, K[0, 0]))
    if len(cand) > max_frames:
        idx = np.linspace(0, len(cand) - 1, max_frames).round().astype(int); cand = [cand[j] for j in idx]
    tops = []; det = []; cams = []
    h0 = min(max(lidar_top_hag, 1.0), 4.0)
    for i, u, v, d, f in cand:
        sg = seg(key, i)
        if sg is None: continue
        sh, sw = sg.shape[:2]; su = sw / W; sv = sh / H
        w = max(1.5, 0.2 * f / d * su)
        hit = np.zeros(len(hs), bool); inside = np.zeros(len(hs), bool)
        for j in range(len(hs)):
            if not (np.isfinite(u[j]) and np.isfinite(v[j])): continue
            x = u[j] * su; y = int(v[j] * sv)
            if y < 0 or y >= sh or x < 0 or x >= sw: continue
            inside[j] = True
            a = int(max(x - w, 0)); b = int(min(x + w + 1, sw))
            hit[j] = np.isin(sg[y, a:b], POLECLS).any()
        # the start must recognize the original pole body: segmentation hit rate ≥60% within the lidar-visible pole segment (h0-2 .. h0)
        seen = (hs >= max(0.5, h0 - 2.0)) & (hs <= h0) & inside
        if seen.sum() < 5 or hit[seen].mean() < 0.6: det.append((i, None, "no_anchor")); continue
        last = np.where(seen & hit)[0][-1]; j = last; gap = 0   # count the gap starting from the last hit
        while j + 1 < len(hs) and inside[j + 1]:
            j += 1
            if hit[j]: last = j; gap = 0
            else:
                gap += 1
                if gap > 6: break
        # leaving the image or reaching the 20 m upper limit is only a lower bound (censored), not a measured pole top
        if gap <= 6: det.append((i, round(float(hs[last]), 1), "censored")); continue
        # the extension must stay close to the projection axis: hit rate ≥70% within the extension (gaps only sporadic)
        ext = (hs > max(h0, lidar_top_hag)) & (hs <= hs[last])   # the new segment starts from the actual lidar top
        if ext.sum() >= 5 and hit[ext].mean() < 0.7: det.append((i, round(float(hs[last]), 1), "gappy")); continue
        tops.append(float(hs[last])); cams.append(np.asarray(S["frames"][i]["c2w"], float)[:2, 3]); det.append((i, round(float(hs[last]), 1), "ok"))
    res = None
    if len(tops) >= 3:
        T_ = np.array(tops); med = float(np.median(T_)); sup = np.abs(T_ - med) <= 0.75
        # first find height-consistent support frames (median ±0.75 m, ≥3 frames and ≥60%); parallax is computed only on these frames.
        # parallax criterion: camera-to-pole horizontal azimuth span θ ≥ 1.2/D (an object twice as far as the pole shifts ≈fθ/2 between two views, must be ≥3× the strip half-width 0.2f/D; about 3.4° at 20 m).
        # the stationary/no-parallax case is no longer accepted (when stationary, background poles can also hit every frame).
        if sup.sum() >= 3 and sup.mean() >= 0.6:
            C = np.array(cams)[sup]
            az = np.unwrap(np.arctan2(C[:, 1] - xy[1], C[:, 0] - xy[0])); D = float(np.median(np.linalg.norm(C - np.asarray(xy[:2]), axis=1)))
            if float(az.max() - az.min()) >= 1.2 / max(D, 1.0): res = float(np.median(T_[sup]))
    # censored lower-bound fallback is disabled (the original implementation also fell back when full frames disagreed, which was a bug)
    return (res, tops, det) if return_detail else res

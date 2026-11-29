#!/usr/bin/env python3
"""Options: --no_region_ign switch; counters pred_ign_reg / pred_far_all / pred_ign_reason; oriented side table loader
(eval/gold_side.py: all rule* methods, all kinds). Rules on top of the base scorer:
  (1) --far_ign "waymo:60,nuscenes:40": a predicted VEHICLE box (merged class vehicle = car/truck/bus/trailer) that is not matched
      to any reference target under the criterion being scored and whose centre is >= the subset threshold (m, Euclidean distance
      camera centre -> box centre) is ignored (not a false positive). Subset = key prefix; physai has no threshold.
      Counted as pred_ignored_far (boxes ignored ONLY by this rule; pred_ignored = region ignore OR far).
  (2) --skip_frame0_keys k1,k2: the first frame of these segments is not scored at all (neither side).
  (3) --oriented_tsv <gold_oriented_boxes.tsv>: gold objects with kind=static and method=rule get boxes[0] replaced by the
      side table's oriented box (center, size [L,W,H], R = Rz(yaw)); gold_scene_sha1 must match, a missing key is an error
      (eval/gold_side.py). Empty string = original boxes.
Score per-frame 3D boxes (DetAny3D pred.json / pred_tracked.json format) against the 3D instance boxes
of a reference scene.json (gold blockout scene by default).

Reference side (scene.json, world frame, z up, OpenCV camera axes):
  * targets = objects whose category maps to one of the 24 words (configs/category_groups.json gold_to_word) and that have
    `boxes` (dynamic: box with frame==f, else the frame==-1 box); buildings given only as poly+height prisms become an
    oriented box from the footprint (cv2.minAreaRect) x height. Other poly-only objects of a target category (vegetation,
    hedge, fence sheets ...) are not scored; their projected 2D box is an ignore region.
  * each target box is moved to the camera frame with the scene's per-frame c2w and K (frames aligned by frame INDEX,
    never by timestamp). Visibility filter = the one of the p2v object-recall metric (p2v/eval/p2v/object_recall.py; same order,
    same defaults):
      behind   box completely behind the near plane (0.1 m)
      outframe projected 2D box has < --min_inframe (0.5) of its area inside the image
      occluded per-pixel z-buffer of all non-stuff objects (box faces; static parts as oriented boxes, ell x0.8, cyl x0.9;
               building prisms); the fraction of the object's own silhouette that is front-most is < --min_visible (0.3)
               (objpos uses the convex hull of the box as the silhouette; here the silhouette is the object's own faces
               rendered alone, identical for a box, tighter for multi-part trees/lamps)
      tiny     clipped 2D box short side < --min_side (12 px) or area < --min_area (300 px^2); both are given at 480 px image
               height (objpos' evaluation resolution) and scaled by H/480 (side) and (H/480)^2 (area)
      kept     scored
    A filtered box that still has part of its 2D box inside the image is an ignore region: an unmatched prediction of the
    same class whose 2D box has IoU >= 0.5 with it or lies >= 50% inside it is not a false positive.
  * B1/B2 area rule (on by default): a gold box whose clipped 2D box covers >= --area_max (25%) of
    the image becomes ignore; a predicted box above the same threshold is dropped. Results without the rule are always
    written as well (variant "noarea").
Prediction side: center_cam / size_whl / R_cam (corners = c + R (+-w/2, +-h/2, +-l/2), OpenCV camera, metres) are moved to
  the reference world with the REFERENCE c2w of that frame (both describe the same physical camera; the per-segment max
  |c2w_pred - c2w_ref| is reported). The 2D box is mapped into the reference image with K_ref K_calib^-1 (handles crops /
  resizes between the model's frames and the scene camera); predictions whose mapped 2D box is < --min_inframe inside the
  reference image are dropped as outside the reference view (counted). Conversely a kept reference box whose 2D box mapped into
  the model's image (K_calib, W, H of the prediction frame) is < --min_inframe inside it becomes ignore (reason
  outside_model_view; e.g. 10 physai gold scenes use a wider/cropped camera than the 1024x576 frames the model sees).
Classes: --classes merged (default: vehicle = car+truck+bus+trailer, person, two_wheeler = bicycle+motorcycle(+gold
  rider_vehicle), cone, barrier; B words unchanged) and fine (9 A words; gold rider_vehicle = ignore region for bicycle and
  motorcycle). Both are always computed; the summary lists both.
Matching: per frame, per class, Hungarian, separately for every criterion:
  iou:T   oriented 3D IoU >= T (exact convex intersection; default T = 0.25, 0.5)
  dist:T  3D centre distance <= T m (default 1, 2, 4)
  rdist:T centre distance / reference depth (camera z) <= T (default 0.05, 0.1, 0.2)
  For matched pairs: centre error, depth error and ratio (pred z / ref z), size error per semantic dimension (height = the
  local axis closest to world up, length = longer horizontal axis, width = shorter), 1 - aligned-size IoU, and yaw error of
  the length axis (mod 180 and mod 360; the 360 version relies on the + direction of the length axis, which gold does not
  define consistently (axis-aligned physai boxes), so it is indicative only). Recall per reference-depth bin
  (--depth_bins 0,20,40 -> 0-20, , 40+ m; depth = camera z of the box centre).
Tracking (only for pred_tracked.json, --tracked): for every reference instance (scene object id) over the frames where it is
  kept: coverage = frames matched / frames kept, ID switches = changes of the matched prediction's track_id between
  consecutive matched frames. This scores the greedy tracker WE added (2 m gate, 3-frame gap), not DetAny3D itself.
Test protection: the item table (--items) is refused as a whole if any entry is a test entry (split test/test_holdout,
  is_gold true, or is_gold=1 in the pairs table) unless --allow_test is given.
Usage (Python 3.8 environment of requirements-eval-ad.txt, CPU only):
  $PY -B scripts/eval_dense_ad.py --items items.tsv --pred_dir <pred dir> --out <out_dir> [--tracked]
      [--pairs <table.tsv>] [--ref_col gold_scene|scene_json] [--workers 8] [--every 1] [--allow_test]
"""
import argparse, csv, hashlib, json, os, sys, time, datetime
sys.dont_write_bytecode = True
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull

import proxyverse_v2p.eval.eval3d_common as C
import proxyverse_v2p.eval.gold_side as OB

EXPORT = os.environ.get("PV_PAIRS_EXPORT", "")          # only used when --pairs is not given
TZ = datetime.datetime.now().astimezone().tzinfo   # local time zone, only for the 'written' stamp


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True, help="item table (key, split, ...); every key must be in --pairs")
    ap.add_argument("--pred_dir", required=True, help="<pred_dir>/<key>/pred.json (+ pred_tracked.json)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--tracked", action="store_true", help="also score pred_tracked.json (per-frame + tracking)")
    ap.add_argument("--allow_test", action="store_true")
    ap.add_argument("--pairs", default="", help="pairs table; default = the table named in export/CURRENT_TABLE.txt")
    ap.add_argument("--ref_col", default="gold_scene", help="pairs column with the reference scene (gold_scene; scene_json = "
                    "automated scene, only for pipeline checks, never citable)")
    ap.add_argument("--groups", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "configs", "category_groups.json"))
    ap.add_argument("--every", type=int, default=1, help="score every k-th frame (v2p: all frames, k=1)")
    ap.add_argument("--min_inframe", type=float, default=0.5)
    ap.add_argument("--min_visible", type=float, default=0.3)
    ap.add_argument("--min_side", type=float, default=12.0, help="px at 480 px image height")
    ap.add_argument("--min_area", type=float, default=300.0, help="px^2 at 480 px image height")
    ap.add_argument("--near", type=float, default=0.1)
    ap.add_argument("--no_occlusion", action="store_true")
    ap.add_argument("--no_model_view", action="store_true", help="do not ignore reference boxes outside the model's image")
    ap.add_argument("--area_max", type=float, default=0.25, help="B1/B2 area rule: fraction of the image")
    ap.add_argument("--no_area_rule", action="store_true", help="make the no-area-rule variant the primary one in the summary")
    ap.add_argument("--iou_thr", default="0.25,0.5")
    ap.add_argument("--dist_thr", default="1,2,4")
    ap.add_argument("--rdist_thr", default="0.05,0.1,0.2")
    ap.add_argument("--depth_bins", default="0,20,40")
    ap.add_argument("--ign_iou", type=float, default=0.5)
    ap.add_argument("--ign_ioa", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--keys", default="", help="comma list: only these keys of the item table")
    ap.add_argument("--note", default="", help="free text copied into the outputs")
    ap.add_argument("--far_ign", default="waymo:60,nuscenes:40")
    ap.add_argument("--skip_frame0_keys", default="")
    ap.add_argument("--oriented_tsv", default="")
    ap.add_argument("--no_region_ign", action="store_true", help="do not apply the 2D ignore regions to unmatched predictions")
    ap.add_argument("--force", action="store_true", help="recompute segments whose per-segment output exists")
    return ap.parse_args(argv)


# ---------------------------------------------------------------- geometry
EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
BOX_FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
OFF = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
SHAPE_SCALE = {"box": 1.0, "cyl": 0.9, "ell": 0.8}   # same as the object-recall metric


def box_corners(c, s, R):
    return np.asarray(c, float) + (OFF * np.asarray(s, float)) @ np.asarray(R, float).T


def box_faces(c, s, R, scale=1.0):
    Cn = box_corners(c, np.asarray(s, float) * scale, R)
    return [Cn[list(f)] for f in BOX_FACES]


def prism_faces(poly, height):
    p = np.array(poly, float)
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    top = p.copy(); top[:, 2] += float(height)
    fs = [p, top]
    for i in range(len(p)):
        j = (i + 1) % len(p); fs.append(np.array([p[i], p[j], top[j], top[i]]))
    return fs


def prism_obb(poly, height):
    p = np.array(poly, float)
    (cx, cy), (w, l), ang = cv2.minAreaRect(p[:, :2].astype(np.float32))
    a = np.deg2rad(ang); ca, sa = np.cos(a), np.sin(a)
    R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]])
    z0 = p[:, 2].min()
    return [float(cx), float(cy), float(z0 + height / 2)], [max(w, 0.05), max(l, 0.05), float(height)], R


def clip_near(P, near):
    out = []
    for i in range(len(P)):
        A, Bq = P[i], P[(i + 1) % len(P)]
        ia, ib = A[2] > near, Bq[2] > near
        if ia: out.append(A)
        if ia != ib:
            t = (near - A[2]) / (Bq[2] - A[2]); out.append(A + t * (Bq - A))
    return np.array(out)


def project_pts(Pw, w2c, K, near, edges=EDGES):
    """project_pts: convex point set -> pixel points after near-plane clipping (None if all behind)."""
    Pc = Pw @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]
    if (z <= near).all():
        return None
    pts = [p for p in Pc if p[2] > near]
    E = edges if edges is not None else [(i, j) for i in range(len(Pc)) for j in range(i + 1, len(Pc))]
    for i, j in E:
        if (z[i] > near) != (z[j] > near):
            t = (near - z[i]) / (z[j] - z[i]); pts.append(Pc[i] + t * (Pc[j] - Pc[i]))
    pts = np.array(pts); uv = pts @ K.T
    return uv[:, :2] / uv[:, 2:3]


def zraster(faces, oid, zbuf, idbuf, K, Kinv, w2c, near, silhouette=None):
    """zraster (+ optional own-silhouette mask)."""
    H, W = zbuf.shape
    for F in faces:
        Pc = F @ w2c[:3, :3].T + w2c[:3, 3]
        if (Pc[:, 2] <= near).all(): continue
        if (Pc[:, 2] <= near).any(): Pc = clip_near(Pc, near)
        if len(Pc) < 3: continue
        uv = Pc @ K.T; uv = uv[:, :2] / uv[:, 2:3]
        x0, y0 = int(max(0, np.floor(uv[:, 0].min()))), int(max(0, np.floor(uv[:, 1].min())))
        x1, y1 = int(min(W, np.ceil(uv[:, 0].max()) + 1)), int(min(H, np.ceil(uv[:, 1].max()) + 1))
        if x1 <= x0 or y1 <= y0: continue
        nrm = np.cross(Pc[1] - Pc[0], Pc[2] - Pc[0])
        if np.linalg.norm(nrm) < 1e-9 and len(Pc) > 3: nrm = np.cross(Pc[2] - Pc[0], Pc[3] - Pc[0])
        if np.linalg.norm(nrm) < 1e-9: continue
        c = float(nrm @ Pc[0])
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round(np.clip(uv - [x0, y0], -1e5, 1e5)).astype(np.int32)], 1)
        ys, xs = np.nonzero(m)
        if not len(ys): continue
        if silhouette is not None: silhouette[ys + y0, xs + x0] = True
        d = np.stack([xs + x0, ys + y0, np.ones_like(xs)], 0).astype(float)
        d = Kinv @ d; nd = nrm @ d
        with np.errstate(divide="ignore", invalid="ignore"): z = c / nd
        z = np.where(np.isfinite(z) & (z > 0), z, np.inf)
        Y, X = ys + y0, xs + x0
        closer = z < zbuf[Y, X]
        zbuf[Y[closer], X[closer]] = z[closer]; idbuf[Y[closer], X[closer]] = oid


def iou2d(A, Bm):
    A = np.asarray(A, float).reshape(-1, 4); Bm = np.asarray(Bm, float).reshape(-1, 4)
    x1 = np.maximum(A[:, None, 0], Bm[None, :, 0]); y1 = np.maximum(A[:, None, 1], Bm[None, :, 1])
    x2 = np.minimum(A[:, None, 2], Bm[None, :, 2]); y2 = np.minimum(A[:, None, 3], Bm[None, :, 3])
    I = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aA = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); aB = (Bm[:, 2] - Bm[:, 0]) * (Bm[:, 3] - Bm[:, 1])
    return I / np.maximum(aA[:, None] + aB[None] - I, 1e-9), I / np.maximum(aB[None], 1e-9)  # IoU, IoA (over B)


class Box3:
    __slots__ = ("c", "R", "s", "P", "vol", "rad")

    def __init__(self, c, s, R):
        self.c = np.asarray(c, float); self.s = np.maximum(np.asarray(s, float), 1e-4)
        U, _, Vt = np.linalg.svd(np.asarray(R, float))   # nearest rotation (scene R are orthonormal only to ~1e-7)
        Rm = U @ Vt
        if np.linalg.det(Rm) < 0: Rm = U @ np.diag([1, 1, -1]) @ Vt
        self.R = Rm
        self.P = box_corners(self.c, self.s, self.R); self.vol = float(np.prod(self.s)); self.rad = 0.5 * float(np.linalg.norm(self.s))


def _inside(P, b, tol=1e-5):
    L = (P - b.c) @ b.R
    return np.all(np.abs(L) <= b.s / 2 + tol, axis=1)


def _edge_hits(a, b):
    """points where edges of box a cross the faces of box b (and lie inside b)"""
    P0 = a.P[[e[0] for e in EDGES]]; P1 = a.P[[e[1] for e in EDGES]]
    L0 = (P0 - b.c) @ b.R; L1 = (P1 - b.c) @ b.R; dL = L1 - L0
    out = []
    for k in range(3):
        for sg in (-1, 1):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (sg * b.s[k] / 2 - L0[:, k]) / dL[:, k]
            ok = np.isfinite(t) & (t >= 0) & (t <= 1)
            if ok.any():
                Q = P0[ok] + t[ok, None] * (P1[ok] - P0[ok]); out.append(Q[_inside(Q, b)])
    return np.vstack(out) if out else np.zeros((0, 3))


def iou3d(a, b):
    """exact IoU of two oriented boxes: the intersection is convex; its vertices are corners of one box inside the other
    plus edge/face crossings; volume = convex hull volume."""
    if np.linalg.norm(a.c - b.c) > a.rad + b.rad:
        return 0.0
    pts = np.vstack([a.P[_inside(a.P, b)], b.P[_inside(b.P, a)], _edge_hits(a, b), _edge_hits(b, a)])
    if len(pts) < 4:
        return 0.0
    pts = pts - pts.mean(0)
    try:
        v = ConvexHull(pts).volume
    except Exception:
        try:
            v = ConvexHull(pts, qhull_options="QJ").volume
        except Exception:
            return 0.0
    v = min(v, a.vol, b.vol)
    return float(v / (a.vol + b.vol - v))


def semantic(b):
    """(length, width, height, yaw of the length axis) with world z up"""
    k_up = int(np.argmax(np.abs(b.R[2, :])))
    hor = [k for k in range(3) if k != k_up]
    kl = hor[0] if b.s[hor[0]] >= b.s[hor[1]] else hor[1]; kw = hor[1] if kl == hor[0] else hor[0]
    ax = b.R[:, kl]
    return float(b.s[kl]), float(b.s[kw]), float(b.s[k_up]), float(np.arctan2(ax[1], ax[0]))


def angdiff(a, b, period):
    d = (a - b) % period
    return float(min(d, period - d))


# ---------------------------------------------------------------- reference scene
def frame_index(fr, i):
    return int(fr["frame"]) if "frame" in fr else i


def load_reference(scene, G):
    g2w = G["gold_to_word"]
    targets, ignore_only, occl = [], [], []
    for o in scene["objects"]:
        cat = o.get("category"); word = g2w.get(cat); kind = o.get("kind")
        boxes = o.get("boxes") or []
        if word is not None and boxes:
            fb = {}
            for b in boxes:
                fb[int(b.get("frame", -1))] = (b["center"], b["size"], b["R"])
            parts = [(p["center"], p["size"], p["R"], SHAPE_SCALE.get(p.get("shape"), 1.0)) for p in (o.get("parts") or [])
                     if all(k in p for k in ("center", "size", "R"))]
            static_faces = None
            if parts and set(fb) == {-1}:
                static_faces = [f for (c, s, R, sc) in parts for f in box_faces(c, s, R, sc)]
            targets.append(dict(oid=str(o.get("id")), word=word, cat=cat, kind=kind, fb=fb, faces=static_faces, prism=None))
        elif word is not None and o.get("poly") and o.get("height"):
            if word == "building":
                c, s, R = prism_obb(o["poly"], float(o["height"]))
                targets.append(dict(oid=str(o.get("id")), word=word, cat=cat, kind=kind, fb={-1: (c, s, R)},
                                    faces=prism_faces(o["poly"], o["height"]), prism=True))
            else:
                ignore_only.append(dict(oid=str(o.get("id")), word=word, pts=np.vstack(prism_faces(o["poly"], o["height"])[:2])))
        elif word is not None and o.get("poly"):
            ignore_only.append(dict(oid=str(o.get("id")), word=word, pts=np.array(o["poly"], float)))
        elif kind != "stuff":   # non-target objects: occluders only (same rule as objpos)
            if o.get("parts"):
                fs = []
                for p in o["parts"]:
                    if all(k in p for k in ("center", "size", "R")):
                        fs += box_faces(p["center"], p["size"], p["R"], SHAPE_SCALE.get(p.get("shape"), 1.0))
                if fs: occl.append(dict(fb=None, faces=fs))
            elif boxes:
                fb = {int(b.get("frame", -1)): (b["center"], b["size"], b["R"]) for b in boxes}
                occl.append(dict(fb=fb, faces=None))
        elif kind == "stuff" and cat == "building" and o.get("poly") and o.get("height"):
            occl.append(dict(fb=None, faces=prism_faces(o["poly"], o["height"])))
    # bounding spheres of static occluders for culling
    for oc in occl:
        if oc["faces"] is not None:
            P = np.vstack(oc["faces"]); c = P.mean(0); oc["sph"] = (c, float(np.linalg.norm(P - c, axis=1).max()))
    return targets, ignore_only, occl


def frame_box(fb, f):
    """box of frame f, else the static (frame -1) box, else None (object absent in this frame)"""
    return fb[f] if f in fb else fb.get(-1)


def visible_cull(c, r, w2c, K, W, H, near):
    pc = w2c[:3, :3] @ c + w2c[:3, 3]
    if pc[2] + r <= near: return False
    if pc[2] <= r + near: return True
    u = K[0, 0] * pc[0] / pc[2] + K[0, 2]; v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
    m = r * max(K[0, 0], K[1, 1]) / (pc[2] - r)
    return -m <= u <= W + m and -m <= v <= H + m


def reference_frame(targets, ignore_only, occl, f, K, c2w, W, H, a):
    """records for every target present in frame f (objpos order: behind, outframe, occluded, tiny, kept)"""
    w2c = np.linalg.inv(c2w); Kinv = np.linalg.inv(K); near = a.near
    sc = H / 480.0; min_side = a.min_side * sc; min_area = a.min_area * sc * sc
    zbuf = np.full((H, W), np.inf); idbuf = np.full((H, W), -1, np.int32)
    recs = []; tid = 0
    for t in targets:
        bx = frame_box(t["fb"], f)
        if bx is None: continue
        b3 = Box3(*bx)
        uv = project_pts(b3.P, w2c, K, near)
        rec = dict(oid=t["oid"], word=t["word"], box=b3, uv=uv, rid=tid)
        rec["depth"] = float((w2c[:3, :3] @ b3.c + w2c[:3, 3])[2])
        tid += 1
        recs.append(rec)
        if uv is not None and not a.no_occlusion:
            faces = t["faces"] if t["faces"] is not None else box_faces(b3.c, b3.s, b3.R)
            rec["faces"] = faces
            if t.get("prism") or visible_cull(b3.c, b3.rad, w2c, K, W, H, near):
                zraster(faces, rec["rid"], zbuf, idbuf, K, Kinv, w2c, near)
    if not a.no_occlusion:
        oid = tid
        for oc in occl:
            if oc["faces"] is not None:
                if not visible_cull(oc["sph"][0], oc["sph"][1], w2c, K, W, H, near): oid += 1; continue
                faces = oc["faces"]
            else:
                bx = frame_box(oc["fb"], f)
                if bx is None: oid += 1; continue
                b3 = Box3(*bx)
                if not visible_cull(b3.c, b3.rad, w2c, K, W, H, near): oid += 1; continue
                faces = box_faces(b3.c, b3.s, b3.R)
            zraster(faces, oid, zbuf, idbuf, K, Kinv, w2c, near); oid += 1
    for rec in recs:
        uv = rec.pop("uv")
        if uv is None:
            rec.update(reason="behind", xyxy=None, area_frac=0.0); continue
        x1, y1, x2, y2 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
        full = max((x2 - x1) * (y2 - y1), 1e-9)
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        inA = max(0, cx2 - cx1) * max(0, cy2 - cy1)
        rec["xyxy"] = [float(cx1), float(cy1), float(cx2), float(cy2)] if inA > 0 else None
        rec["area_frac"] = float(inA / (W * H))
        if inA <= 0 or inA / full < a.min_inframe:
            rec["reason"] = "outframe"; rec.pop("faces", None); continue
        if not a.no_occlusion:
            X0, Y0, X1, Y1 = int(np.floor(cx1)), int(np.floor(cy1)), int(min(W, np.ceil(cx2) + 1)), int(min(H, np.ceil(cy2) + 1))
            sil = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
            for F in rec["faces"]:
                _sil_face(F, sil, X0, Y0, K, w2c, near)
            sil = sil.astype(bool); tot = int(sil.sum())
            vis = float((idbuf[Y0:Y1, X0:X1][sil] == rec["rid"]).sum() / max(tot, 1)); rec["visible"] = vis
            rec.pop("faces", None)
            if vis < a.min_visible:
                rec["reason"] = "occluded"; continue
        bw, bh = cx2 - cx1, cy2 - cy1
        if min(bw, bh) < min_side or bw * bh < min_area:
            rec["reason"] = "tiny"; continue
        rec["reason"] = "kept"
    ign = []
    for t in ignore_only:
        uv = project_pts(t["pts"], w2c, K, near, edges=None)
        if uv is None: continue
        x1, y1, x2, y2 = max(0, uv[:, 0].min()), max(0, uv[:, 1].min()), min(W, uv[:, 0].max()), min(H, uv[:, 1].max())
        if x2 > x1 and y2 > y1: ign.append(dict(word=t["word"], xyxy=[x1, y1, x2, y2], oid=t["oid"]))
    return recs, ign


def _sil_face(F, sil, X0, Y0, K, w2c, near):
    """own silhouette inside the ROI [Y0:, X0:] (same polygon rasterisation as zraster)"""
    h, w = sil.shape
    Pc = F @ w2c[:3, :3].T + w2c[:3, 3]
    if (Pc[:, 2] <= near).all(): return
    if (Pc[:, 2] <= near).any(): Pc = clip_near(Pc, near)
    if len(Pc) < 3: return
    uv = Pc @ K.T; uv = uv[:, :2] / uv[:, 2:3] - [X0, Y0]
    cv2.fillPoly(sil, [np.round(np.clip(uv, -1e5, 1e5)).astype(np.int32)], 1)


# ---------------------------------------------------------------- scoring
def class_of(word, mode, G):
    if word == "rider_vehicle":
        return "two_wheeler" if mode == "merged" else None
    return G["word_to_merged"][word] if mode == "merged" else word


def group_of(word, G):
    g = G["groups"]
    if word in g["A_movable"] or word == "rider_vehicle": return "A"
    if word in g["B1_static_in_detany3d_table"]: return "B1"
    return "B2"


def parse_crits(a):
    cr = [("iou", float(x)) for x in a.iou_thr.split(",") if x]
    cr += [("dist", float(x)) for x in a.dist_thr.split(",") if x]
    cr += [("rdist", float(x)) for x in a.rdist_thr.split(",") if x]
    return cr


def crit_name(c):
    return f"{c[0]}{c[1]:g}"


def new_acc(nbins):
    return dict(gt=0, tp=0, pred=0, pred_ign=0, pred_ign_far=0, pred_ign_reg=0, pred_far_all=0, pred_ign_reason={}, gt_bin=[0] * nbins, tp_bin=[0] * nbins,
                err=dict(center=[], depth=[], depth_ratio=[], ref_depth=[], dl=[], dw=[], dh=[], ase=[], yaw180=[], yaw360=[], iou=[]))


def bin_of(z, edges):
    k = 0
    for i, e in enumerate(edges):
        if z >= e: k = i
    return k


def score_class(G_, P_, I_, crits, edges, track):
    """G_: kept refs [(rec)], P_: preds [(dict)], I_: ignore xyxy list. returns {crit: partial acc} and track pairs"""
    out = {}
    nb = len(edges)
    if G_ and P_:
        M_iou = np.array([[iou3d(g["box"], p["box"]) for p in P_] for g in G_])
        Cg = np.array([g["box"].c for g in G_]); Cp = np.array([p["box"].c for p in P_])
        M_d = np.linalg.norm(Cg[:, None] - Cp[None], axis=2)
        zr = np.array([max(g["depth"], 1e-3) for g in G_])
        M_rd = M_d / zr[:, None]
    for cr in crits:
        acc = new_acc(nb); name = crit_name(cr)
        acc["gt"] = len(G_); acc["pred"] = len(P_)
        for g in G_: acc["gt_bin"][bin_of(g["depth"], edges)] += 1
        matched_p = set(); pairs = []
        if G_ and P_:
            if cr[0] == "iou":
                ok = M_iou >= cr[1]; cost = np.where(ok, -M_iou, 1e6)
            else:
                M = M_d if cr[0] == "dist" else M_rd
                ok = M <= cr[1]; cost = np.where(ok, M, 1e6)
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if ok[i, j]:
                    pairs.append((i, j)); matched_p.add(j)
        for i, j in pairs:
            g, p = G_[i], P_[j]
            acc["tp"] += 1; acc["tp_bin"][bin_of(g["depth"], edges)] += 1
            e = acc["err"]
            e["center"].append(float(M_d[i, j])); e["iou"].append(float(M_iou[i, j]))
            e["depth"].append(p["depth"] - g["depth"]); e["depth_ratio"].append(p["depth"] / max(g["depth"], 1e-3))
            e["ref_depth"].append(g["depth"])
            lg, wg, hg, yg = g["sem"]; lp, wp, hp, yp = p["sem"]
            e["dl"].append(abs(lp - lg) / lg); e["dw"].append(abs(wp - wg) / wg); e["dh"].append(abs(hp - hg) / hg)
            inter = min(lg, lp) * min(wg, wp) * min(hg, hp)
            e["ase"].append(1 - inter / (lg * wg * hg + lp * wp * hp - inter))
            e["yaw180"].append(np.degrees(angdiff(yp, yg, np.pi))); e["yaw360"].append(np.degrees(angdiff(yp, yg, 2 * np.pi)))
            if track is not None:
                track.setdefault(name, []).append((g["oid"], p.get("track_id", -1)))
        if P_:
            un = [j for j in range(len(P_)) if j not in matched_p]
            if un:
                ig = np.zeros(len(un), bool)
                if I_ and not ARGS.no_region_ign:
                    Mi, IoA = iou2d([q[:4] for q in I_], [P_[j]["xyxy"] for j in un])
                    okr = (Mi >= ARGS.ign_iou) | (IoA >= ARGS.ign_ioa)
                    ig = okr.any(0)
                    best = np.where(okr, IoA, -1.0).argmax(0)
                    for n_ in np.nonzero(ig)[0]:
                        rs = I_[int(best[n_])][4]; acc["pred_ign_reason"][rs] = acc["pred_ign_reason"].get(rs, 0) + 1
                far = np.array([bool(P_[j].get("far")) for j in un])
                acc["pred_ign"] = int((ig | far).sum()); acc["pred_ign_far"] = int((far & ~ig).sum())
                acc["pred_ign_reg"] = int(ig.sum()); acc["pred_far_all"] = int(far.sum())
        out[name] = acc
    return out


def merge_acc(dst, src):
    for k in ("gt", "tp", "pred", "pred_ign", "pred_ign_far", "pred_ign_reg", "pred_far_all"): dst[k] += src.get(k, 0)
    for k, v in (src.get("pred_ign_reason") or {}).items(): dst["pred_ign_reason"][k] = dst["pred_ign_reason"].get(k, 0) + v
    for k in ("gt_bin", "tp_bin"): dst[k] = [x + y for x, y in zip(dst[k], src[k])]
    for k, v in src["err"].items(): dst["err"][k] += v


def load_preds(fr, Kref, c2w_ref, Wr, Hr, G, a):
    """prediction boxes of one frame -> list of dicts in the reference world/image"""
    out, drop = [], dict(outside_ref_view=0, unknown_label=0)
    if fr is None: return out, drop
    Kc = np.array(fr.get("K_calib") or fr["K_used"], float)
    Mmap = Kref @ np.linalg.inv(Kc)
    Rcw = c2w_ref[:3, :3]; tcw = c2w_ref[:3, 3]
    for b in fr["boxes"]:
        w = b["label"]
        if w not in G["word_to_merged"]:
            drop["unknown_label"] += 1; continue
        x1, y1, x2, y2 = b["box2d_xyxy"]
        q = Mmap @ np.array([[x1, x2], [y1, y2], [1, 1]], float); q = q[:2] / q[2:]
        X1, X2 = sorted(q[0]); Y1, Y2 = sorted(q[1])
        full = max((X2 - X1) * (Y2 - Y1), 1e-9)
        cx1, cy1, cx2, cy2 = max(0, X1), max(0, Y1), min(Wr, X2), min(Hr, Y2)
        inA = max(0, cx2 - cx1) * max(0, cy2 - cy1)
        if inA <= 0 or inA / full < a.min_inframe:
            drop["outside_ref_view"] += 1; continue
        cc = np.array(b["center_cam"], float); Rc = np.array(b["R_cam"], float)
        bx = Box3(Rcw @ cc + tcw, b["size_whl"], Rcw @ Rc)
        out.append(dict(word=w, box=bx, depth=float(cc[2]), xyxy=[cx1, cy1, cx2, cy2], area_frac=float(inA / (Wr * Hr)),
                        sem=semantic(bx), track_id=b.get("track_id"), score=b.get("score"), dist=float(np.linalg.norm(cc))))
    return out, drop


def eval_segment(job):
    a = ARGS
    key, ref_path, ref_sha_expect, item, files = job
    t0 = time.time()
    raw = open(ref_path, "rb").read()
    ref_sha = hashlib.sha1(raw).hexdigest()
    scene = json.loads(raw)
    assert scene.get("up", "z") == "z", "reference world must be z-up"
    obox_stats = OB.apply(scene, key, ref_sha, a.oriented_tsv) if a.oriented_tsv else None
    G = GROUPS
    targets, ignore_only, occl = load_reference(scene, G)
    Wr, Hr = int(scene["width"]), int(scene["height"])
    sframes = {frame_index(fr, i): fr for i, fr in enumerate(scene["frames"])}
    lo, hi = item["start"], item["start"] + item["n"]
    fidx = [f for f in sorted(sframes) if lo <= f < hi][::a.every]
    skip0 = key in set(x for x in a.skip_frame0_keys.split(",") if x)
    if skip0: fidx = [f for f in fidx if f != lo]
    far_thr = dict((x.split(":")[0], float(x.split(":")[1])) for x in a.far_ign.split(",") if x).get(key.split("_")[0])
    crits = parse_crits(a); edges = [float(x) for x in a.depth_bins.split(",")]
    preds = {}
    for var, path in files.items():
        d = json.load(open(path))
        preds[var] = ({int(fr["frame"]): fr for fr in d["frames"]}, d.get("meta", {}))
    res = dict(key=key, ref_scene=ref_path, ref_sha1=ref_sha, ref_sha1_expected=ref_sha_expect,
               ref_sha1_ok=(ref_sha == ref_sha_expect) if ref_sha_expect else None,
               ref_wh=[Wr, Hr], n_targets=len(targets), n_ignore_only=len(ignore_only), n_occluders=len(occl),
               frames_scored=len(fidx), frame0_skipped=skip0, far_thr=far_thr, obox=obox_stats, reasons={}, variants={})
    for var in preds:
        pf = preds[var][0]
        res["variants"][var] = dict(file=files[var], frames_missing_in_pred=[f for f in fidx if f not in pf][:20],
                                    n_frames_missing_in_pred=sum(1 for f in fidx if f not in pf),
                                    pred_frames_outside_ref=sum(1 for f in pf if f not in sframes or not (lo <= f < hi)),
                                    drops=dict(outside_ref_view=0, unknown_label=0, B_large=0), max_abs_dc2w=0.0,
                                    acc={}, track={})
    for f in fidx:
        fr = sframes[f]
        K = np.array(fr["K"], float); c2w = np.array(fr["c2w"], float)
        recs, ign_only = reference_frame(targets, ignore_only, occl, f, K, c2w, Wr, Hr, a)
        # the model's own view (its frames may be a different crop / FOV than the reference camera): a kept reference box whose
        # 2D box, mapped into the model image with K_model K_ref^-1, is < --min_inframe inside that image becomes ignore
        pv = next((preds[v][0][f] for v in preds if f in preds[v][0]), None)
        if pv is not None and not a.no_model_view:
            Km = np.array(pv.get("K_calib") or pv["K_used"], float); Wm, Hm = int(pv["W"]), int(pv["H"])
            M2 = Km @ np.linalg.inv(K)
            if not np.allclose(M2, np.eye(3), atol=1e-6) or (Wm, Hm) != (Wr, Hr):
                for r in recs:
                    if r["reason"] != "kept": continue
                    x1, y1, x2, y2 = r["xyxy"]
                    q = M2 @ np.array([[x1, x2], [y1, y2], [1, 1]], float); q = q[:2] / q[2:]
                    X1, X2 = sorted(q[0]); Y1, Y2 = sorted(q[1])
                    inA = max(0, min(Wm, X2) - max(0, X1)) * max(0, min(Hm, Y2) - max(0, Y1))
                    if inA / max((X2 - X1) * (Y2 - Y1), 1e-9) < a.min_inframe:
                        r["reason"] = "outside_model_view"
                        if inA <= 0: r["xyxy"] = None
        for r in recs:
            res["reasons"].setdefault(r["word"], {}).setdefault(r["reason"], 0); res["reasons"][r["word"]][r["reason"]] += 1
            r["sem"] = semantic(r["box"])
        for var in preds:
            V = res["variants"][var]
            pfr = preds[var][0].get(f)
            if pfr is not None and pfr.get("c2w") is not None:
                V["max_abs_dc2w"] = max(V["max_abs_dc2w"], float(np.abs(np.array(pfr["c2w"], float) - c2w).max()))
            P, drop = load_preds(pfr, K, c2w, Wr, Hr, G, a)
            if far_thr is not None:
                for p in P: p["far"] = bool(G["word_to_merged"].get(p["word"]) == "vehicle" and p["dist"] >= far_thr)
            for k, v in drop.items(): V["drops"][k] += v
            track = {} if var == "tracked" else None
            for mode in ("merged", "fine"):
                classes = {}
                for r in recs:
                    c = class_of(r["word"], mode, G)
                    if c is None:   # fine mode: rider_vehicle -> ignore for bicycle and motorcycle
                        if r["xyxy"]:
                            for cc in ("bicycle", "motorcycle"): classes.setdefault(cc, dict(G=[], I=[], P=[], grp="A"))["I"].append(list(r["xyxy"]) + ["rider_vehicle:" + r["reason"]])
                        continue
                    e = classes.setdefault(c, dict(G=[], I=[], P=[], grp=group_of(r["word"], G)))
                    if r["reason"] == "kept":
                        e["G"].append(r)
                    elif r["xyxy"]:          # filtered but partly inside the image -> ignore region
                        e["I"].append(list(r["xyxy"]) + [r["reason"]])
                for t in ign_only:
                    c = class_of(t["word"], mode, G)
                    classes.setdefault(c, dict(G=[], I=[], P=[], grp=group_of(t["word"], G)))["I"].append(list(t["xyxy"]) + ["poly_only_object"])
                for p in P:
                    c = class_of(p["word"], mode, G)
                    classes.setdefault(c, dict(G=[], I=[], P=[], grp=group_of(p["word"], G)))["P"].append(p)
                for c, e in classes.items():
                    if e["grp"] == "A":
                        variants = {"all": (e["G"], e["P"], e["I"])}
                    else:
                        Gs = [g for g in e["G"] if g["area_frac"] < a.area_max]
                        Ig = e["I"] + [list(g["xyxy"]) + ["B_area25"] for g in e["G"] if g["area_frac"] >= a.area_max]
                        Ps = [p for p in e["P"] if p["area_frac"] < a.area_max]
                        if mode == "merged": V["drops"]["B_large"] += len(e["P"]) - len(Ps)
                        variants = {"area25": (Gs, Ps, Ig), "noarea": (e["G"], e["P"], e["I"])}
                    for vname, (Gl, Pl, Il) in variants.items():
                        tr = track if (track is not None and vname in ("all", "area25")) else None
                        tloc = {} if tr is not None else None
                        sc = score_class(Gl, Pl, Il, crits, edges, tloc)
                        slot = V["acc"].setdefault(mode, {}).setdefault(vname, {}).setdefault(c, {})
                        for name, acc in sc.items():
                            if name not in slot: slot[name] = new_acc(len(edges))
                            merge_acc(slot[name], acc)
                        if tloc is not None:
                            # every kept reference instance this frame: matched track id or None
                            for name in [crit_name(x) for x in crits]:
                                got = dict(tloc.get(name, []))
                                for g in Gl:
                                    V["track"].setdefault(mode, {}).setdefault(name, {}).setdefault(c, {}).setdefault(g["oid"], []).append(
                                        (f, got.get(g["oid"])))
    # tracking summary per instance
    for var, V in res["variants"].items():
        tsum = {}
        for mode, d1 in V["track"].items():
            for name, d2 in d1.items():
                for c, d3 in d2.items():
                    inst = []
                    for oid, seq in d3.items():
                        m = [tid for (_, tid) in seq if tid is not None]
                        sw = sum(1 for x, y in zip(m, m[1:]) if x != y)
                        inst.append([oid, len(seq), len(m), sw, len(set(m))])
                    tsum.setdefault(mode, {}).setdefault(name, {})[c] = inst
        V["track"] = tsum
    res["secs"] = round(time.time() - t0, 1)
    return res


# ---------------------------------------------------------------- aggregation
def summarize(seg_results, a, crits, edges):
    G = GROUPS
    def grp_classes(mode, grp):
        ws = {"A": G["groups"]["A_movable"], "B1": G["groups"]["B1_static_in_detany3d_table"],
              "B2": G["groups"]["B2_static_not_in_detany3d_table"]}[grp]
        return sorted({class_of(w, mode, G) for w in ws})
    out = {}
    for var in sorted({v for r in seg_results for v in r["variants"]}):
        for mode in ("merged", "fine"):
            for grp in ("A", "B1", "B2"):
                vnames = ["all"] if grp == "A" else ["area25", "noarea"]
                for vname in vnames:
                    per_class = {}
                    for c in grp_classes(mode, grp):
                        acc = {crit_name(cr): new_acc(len(edges)) for cr in crits}
                        for r in seg_results:
                            V = r["variants"].get(var)
                            if not V: continue
                            s = V["acc"].get(mode, {}).get(vname, {}).get(c, {})
                            for name, x in s.items(): merge_acc(acc[name], x)
                        per_class[c] = acc
                    tot = {crit_name(cr): new_acc(len(edges)) for cr in crits}
                    for c, acc in per_class.items():
                        for name, x in acc.items(): merge_acc(tot[name], x)
                    key = f"{var}|{mode}|{grp}|{vname}"
                    out[key] = dict(total={n: metrics(x, edges) for n, x in tot.items()},
                                    per_class={c: {n: metrics(x, edges) for n, x in acc.items()} for c, acc in per_class.items()})
                    if var == "tracked":
                        out[key]["tracking"] = track_metrics(seg_results, var, mode, grp_classes(mode, grp), crits)
    return out


def metrics(x, edges):
    det = x["pred"] - x["pred_ign"]
    P = x["tp"] / det if det else float("nan"); R = x["tp"] / x["gt"] if x["gt"] else float("nan")
    F = 2 * P * R / (P + R) if (P == P and R == R and P + R > 0) else (0.0 if (P == 0 or R == 0) else float("nan"))
    e = x["err"]
    def med(v): return float(np.median(v)) if len(v) else float("nan")
    def mean(v): return float(np.mean(v)) if len(v) else float("nan")
    names = [f"{int(edges[i])}-{int(edges[i + 1])}m" if i + 1 < len(edges) else f"{int(edges[i])}m+" for i in range(len(edges))]
    return dict(gt=x["gt"], pred=x["pred"], pred_ignored=x["pred_ign"], pred_ignored_far=x.get("pred_ign_far", 0), pred_ignored_region=x.get("pred_ign_reg", 0), pred_far_all=x.get("pred_far_all", 0), pred_ignored_reason=dict(x.get("pred_ign_reason") or {}), tp=x["tp"], P=P, R=R, F1=F,
                recall_by_depth={n: (dict(gt=g, tp=t, R=t / g if g else float("nan"))) for n, g, t in zip(names, x["gt_bin"], x["tp_bin"])},
                center_err_med=med(e["center"]), center_err_mean=mean(e["center"]),
                depth_err_med=med(e["depth"]), depth_ratio_med=med(e["depth_ratio"]),
                rel_err_len_med=med(e["dl"]), rel_err_wid_med=med(e["dw"]), rel_err_hgt_med=med(e["dh"]), ase_mean=mean(e["ase"]),
                yaw_err_mod180_med=med(e["yaw180"]), yaw_err_mod360_med=med(e["yaw360"]), iou3d_med=med(e["iou"]))


def track_metrics(seg_results, var, mode, classes, crits):
    out = {}
    for cr in crits:
        name = crit_name(cr); kept = matched = sw = n_inst = mt = 0
        for r in seg_results:
            V = r["variants"].get(var)
            if not V: continue
            for c in classes:
                for oid, nk, nm, s, nid in V["track"].get(mode, {}).get(name, {}).get(c, []):
                    n_inst += 1; kept += nk; matched += nm; sw += s; mt += (nm >= 0.8 * nk)
        out[name] = dict(instances=n_inst, kept_frames=kept, matched_frames=matched, coverage=matched / kept if kept else float("nan"),
                         id_switches=sw, id_switches_per_100_matched=100 * sw / matched if matched else float("nan"),
                         mostly_tracked_frac=mt / n_inst if n_inst else float("nan"))
    return out


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and x != x) else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def write_md(summ, meta, path, a):
    L = [f"# DetAny3D 3D boxes vs reference scene — summary", "", f"- written {meta['written']}",
         f"- pairs table: {meta['pairs']} (md5 {meta['pairs_md5']}; CURRENT_TABLE says {meta.get('current_table')})",
         f"- reference column: {meta['ref_col']}  {meta['ref_note']}", f"- pred_dir: {meta['pred_dir']}", f"- note: {meta['note']}",
         f"- segments: {meta['n_segments']}; frames scored: {meta['frames_scored']}", ""]
    primB = "noarea" if a.no_area_rule else "area25"
    for key, v in summ.items():
        var, mode, grp, vname = key.split("|")
        if grp != "A" and mode == "fine": continue   # B words are the same in both class modes
        L += [f"## {var} | classes={mode} | group {grp} | {vname}", "",
              "| criterion | GT | pred (−ign) | TP | P | R | F1 | R 0–20 | R 20–40 | R 40+ | centre err med (m) | depth ratio med | yaw err mod180 med (°) | yaw mod360 med (°) | ASE mean |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n, m in v["total"].items():
            rb = list(m["recall_by_depth"].values())
            L.append(f"| {n} | {m['gt']} | {m['pred'] - m['pred_ignored']} | {m['tp']} | {fmt(m['P'])} | {fmt(m['R'])} | {fmt(m['F1'])} | "
                     + " | ".join(fmt(x["R"]) for x in rb) + f" | {fmt(m['center_err_med'], 2)} | {fmt(m['depth_ratio_med'])} | "
                     f"{fmt(m['yaw_err_mod180_med'], 1)} | {fmt(m['yaw_err_mod360_med'], 1)} | {fmt(m['ase_mean'])} |")
        if "tracking" in v:
            L += ["", "| criterion | ref instances | coverage | ID switches | IDSW / 100 matched | mostly tracked (≥80%) |", "|---|---|---|---|---|---|"]
            for n, t in v["tracking"].items():
                L.append(f"| {n} | {t['instances']} | {fmt(t['coverage'])} | {t['id_switches']} | {fmt(t['id_switches_per_100_matched'], 2)} | {fmt(t['mostly_tracked_frac'])} |")
        L += [""]
    open(path, "w").write("\n".join(L) + "\n")


ARGS = None; GROUPS = None


def main(argv=None):
    global ARGS, GROUPS
    a = ARGS = get_args(argv)
    GROUPS = json.load(open(a.groups))
    cur = None
    if not a.pairs:
        cur = open(os.path.join(EXPORT, "CURRENT_TABLE.txt")).read().split()
        a.pairs = os.path.join(EXPORT, cur[0])
    md5 = hashlib.md5(open(a.pairs, "rb").read()).hexdigest()
    if cur and len(cur) > 1 and cur[1] != md5:
        sys.exit(f"pairs table md5 {md5} != CURRENT_TABLE.txt {cur[1]}; refusing")
    pairs = {r["seg"]: r for r in csv.DictReader(open(a.pairs), delimiter="\t")}
    items = C.read_items(a.items, allow_test=True, only_keys=a.keys or None)
    test_keys = [r["key"] for r in items if r["split"] in C.TEST_SPLITS or str(r.get("is_gold", "")).lower() in ("true", "1")
                 or pairs.get(r["key"], {}).get("is_gold") == "1"]
    if test_keys and not a.allow_test:
        sys.exit(f"REFUSE: item table has {len(test_keys)} test entries (e.g. {test_keys[:3]}); pass --allow_test. Nothing was run.")
    os.makedirs(os.path.join(a.out, "per_seg"), exist_ok=True)
    ref_note = "" if a.ref_col == "gold_scene" else "REFERENCE IS NOT GOLD (automated scene): pipeline check only, NOT citable"
    meta = dict(written=datetime.datetime.now(TZ).strftime("%Y-%m-%d %H:%M %Z"), pairs=a.pairs, pairs_md5=md5,
                current_table=(" ".join(cur) if cur else "not used (--pairs given)"), ref_col=a.ref_col, ref_note=ref_note,
                pred_dir=a.pred_dir, note=a.note, args=vars(a), groups_file=a.groups,
                groups_sha256=hashlib.sha256(open(a.groups, "rb").read()).hexdigest(), test_keys=test_keys)
    jobs = []; skipped = []
    for r in items:
        k = r["key"]; pr = pairs.get(k)
        if pr is None or not pr.get(a.ref_col):
            skipped.append([k, f"no {a.ref_col} in pairs table"]); continue
        files = {"pred": os.path.join(a.pred_dir, k, "pred.json")}
        if a.tracked: files["tracked"] = os.path.join(a.pred_dir, k, "pred_tracked.json")
        miss = [p for p in files.values() if not os.path.isfile(p)]
        if miss:
            skipped.append([k, f"missing {miss}"]); continue
        sha_col = {"gold_scene": "gold_scene_sha1", "scene_json": "scene_sha1"}.get(a.ref_col)
        jobs.append((k, pr[a.ref_col], pr.get(sha_col, "") if sha_col else "", r, files))
    meta["skipped"] = skipped
    cfg_hash = hashlib.sha1(json.dumps({k: v for k, v in vars(a).items() if k not in ("workers", "out", "force", "keys", "note")},
                                       sort_keys=True).encode()).hexdigest()[:12]
    meta["config_hash"] = cfg_hash
    results = []; todo = []
    for j in jobs:
        p = os.path.join(a.out, "per_seg", f"{j[0]}.json")
        if os.path.isfile(p) and not a.force:
            d = json.load(open(p))
            if d.get("config_hash") == cfg_hash: results.append(d); continue
        todo.append(j)
    print(f"segments: {len(jobs)} ({len(results)} cached, {len(todo)} to score), skipped {len(skipped)}", flush=True)

    def done(res):
        res["config_hash"] = cfg_hash
        C.atomic_json(res, os.path.join(a.out, "per_seg", f"{res['key']}.json"))
        results.append(res)
        print(f"DONE {res['key']} frames={res['frames_scored']} {res['secs']}s", flush=True)
    if a.workers > 1 and len(todo) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers) as pool:
            for res in pool.imap_unordered(eval_segment, todo): done(res)
    else:
        for j in todo: done(eval_segment(j))
    results.sort(key=lambda r: r["key"])
    crits = parse_crits(a); edges = [float(x) for x in a.depth_bins.split(",")]
    meta["n_segments"] = len(results); meta["frames_scored"] = sum(r["frames_scored"] for r in results)
    meta["per_segment_checks"] = {r["key"]: dict(ref_sha1_ok=r["ref_sha1_ok"], ref_wh=r["ref_wh"], frames=r["frames_scored"],
                                                 **{v: dict(missing_frames=V["n_frames_missing_in_pred"], max_abs_dc2w=V["max_abs_dc2w"],
                                                            drops=V["drops"]) for v, V in r["variants"].items()}) for r in results}
    summ = summarize(results, a, crits, edges)
    C.atomic_json(dict(meta=meta, summary=summ), os.path.join(a.out, "summary.json"))
    write_md(summ, meta, os.path.join(a.out, "summary.md"), a)
    print("wrote", os.path.join(a.out, "summary.json"), flush=True)


if __name__ == "__main__":
    main()

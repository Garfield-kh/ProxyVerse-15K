"""Object recall of generated driving videos: are the movable objects of the proxy where the proxy puts them?

GT side: the movable objects (car/truck/bus/trailer -> vehicle, person, bicycle/motorcycle -> two_wheeler, cone, barrier) of the gold
proxy scene (--pairs: seg -> scene_json) are projected with the per-frame scene camera (item.json cam_json) into the evaluation window
(same crop/resize as the generator inputs). Static single boxes are replaced by oriented boxes from obox.py (--obox_module, checked
against --obox_table). Boxes behind the camera, mostly outside the frame (< --min_inframe), occluded (z-buffer visible share
< --min_visible) or tiny (< --min_side / --min_area) are not scored; partially visible filtered boxes are "ignore" regions.
Detection side: GroundingDINO SwinT-OGC on every generated frame with a fixed 24-word prompt (box 0.35 / text 0.25, per-class NMS 0.5),
movable words only. Per frame and class: Hungarian matching on IoU, IoU >= 0.5 = true positive. recall = TP / GT accumulated per clip
(from frame 1), then averaged over clips. Reference rows: _real (real window), _blockout (proxy video).
  python object_recall.py --inputs <inputs> --gen_dirs name=dir --manifest test_index.json --pairs scenes.tsv \
      --obox_module obox.py --obox_table gold_oriented_boxes.tsv --gdino_repo <GroundingDINO> --gdino_ckpt <pth> --bert_dir <bert-base-uncased> --out objA.json
"""
import argparse, csv, json, os, sys, time
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True); ap.add_argument("--gen_dirs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--pairs", required=True, help="tsv with columns seg, scene_json: the gold proxy scene of every test clip")
ap.add_argument("--skip_first", type=int, default=1)
ap.add_argument("--manifest", required=True, help="test index json (W/H/crop of every clip)")
ap.add_argument("--gdino_repo", default=os.environ.get("GDINO_REPO", ""), help="GroundingDINO repository checkout (built with its CUDA ops)")
ap.add_argument("--gdino_ckpt", default=os.environ.get("GDINO_CKPT", ""), help="groundingdino_swint_ogc.pth")
ap.add_argument("--bert_dir", default=os.environ.get("GDINO_BERT", ""), help="local bert-base-uncased directory")
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--min_inframe", type=float, default=0.5); ap.add_argument("--min_visible", type=float, default=0.3)
ap.add_argument("--min_side", type=float, default=12); ap.add_argument("--min_area", type=float, default=300)
ap.add_argument("--iou", type=float, default=0.5)
ap.add_argument("--box_thr", type=float, default=0.35); ap.add_argument("--text_thr", type=float, default=0.25); ap.add_argument("--nms_iou", type=float, default=0.5)
ap.add_argument("--no_occlusion", action="store_true")
ap.add_argument("--obox_module", default=""); ap.add_argument("--obox_table", default=""); ap.add_argument("--gt_only", type=int, default=0)
ap.add_argument("--save_boxes", action="store_true", help="write per-frame GT / detection boxes to <out>.boxes.json")
a = ap.parse_args()
r_sh, n_sh = map(int, a.shard.split("/"))

A_WORDS = ["car", "truck", "bus", "trailer", "motorcycle", "bicycle", "person", "traffic cone", "barrier"]   # movable classes (scored)
WORD2CLS = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle", "trailer": "vehicle", "person": "person",
            "bicycle": "two_wheeler", "motorcycle": "two_wheeler", "traffic cone": "cone", "barrier": "barrier"}
assert set(WORD2CLS) == set(A_WORDS), (set(WORD2CLS) ^ set(A_WORDS))
SCENE2CLS = {"car": "vehicle", "vehicle": "vehicle", "van": "vehicle", "vehicle.car": "vehicle", "truck": "vehicle", "vehicle.truck": "vehicle",
             "bus": "vehicle", "trailer": "vehicle", "person": "person", "pedestrian": "person", "human.pedestrian.adult": "person",
             "human.pedestrian.child": "person", "bicycle": "two_wheeler", "vehicle.bicycle": "two_wheeler", "motorcycle": "two_wheeler",
             "vehicle.motorcycle": "two_wheeler", "rider_vehicle": "two_wheeler", "cone": "cone", "traffic_cone": "cone", "traffic cone": "cone",
             "barrier": "barrier"}
CLASSES = ["vehicle", "person", "two_wheeler", "cone", "barrier"]

def target_size(W, H, h=480):
    w = int(round(W * h / H)); return w, h, (w // 32) * 32

def window_K(K, e, Wsrc, Hsrc):
    """Intrinsics of the source frame -> intrinsics of the evaluation window. Returns K', (wc, h)."""
    K = np.array(K, float).copy()
    c = e.get("crop")
    if c:
        t, l = round(c[0] * Hsrc), round(c[2] * Wsrc)
        Wc, Hc = Wsrc - l - round(c[3] * Wsrc), Hsrc - t - round(c[1] * Hsrc)
        K[0, 2] -= l; K[1, 2] -= t
    else:
        Wc, Hc = Wsrc, Hsrc
    w, h, wc = target_size(e["W"], e["H"])
    assert (Wc, Hc) == (e["W"], e["H"]), ((Wc, Hc), e["W"], e["H"])
    sx, sy = w / Wc, h / Hc
    K[0, 0] *= sx; K[1, 1] *= sy; K[0, 2] = (K[0, 2] + .5) * sx - .5; K[1, 2] = (K[1, 2] + .5) * sy - .5
    K[0, 2] -= (w - wc) // 2
    return K, (wc, h)

def box_corners(center, size, R):
    o = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * np.array(size, float)
    return np.array(center, float) + o @ np.array(R, float).T

EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
def project_pts(Pw, w2c, K, near=0.1, edges=EDGES):
    """World points (convex body vertices) -> pixel points after near-plane clipping; edges=None uses all point pairs (prism)."""
    Pc = Pw @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]
    if (z <= near).all(): return None, None
    pts = [p for p in Pc if p[2] > near]
    E = edges if edges is not None else [(i, j) for i in range(len(Pc)) for j in range(i + 1, len(Pc))]
    for i, j in E:
        if (z[i] > near) != (z[j] > near):
            t = (near - z[i]) / (z[j] - z[i]); pts.append(Pc[i] + t * (Pc[j] - Pc[i]))
    pts = np.array(pts); uv = pts @ K.T; uv = uv[:, :2] / uv[:, 2:3]
    return uv, float(np.median(Pc[:, 2]))

def prism_pts(poly, height):
    p = np.array(poly, float); top = p.copy(); top[:, 2] += float(height)
    return np.vstack([p, top])

OB = {}
def frame_box(o, f):
    bs = [b for b in o.get("boxes", []) if b.get("frame") == f] or [b for b in o.get("boxes", []) if b.get("frame") == -1]
    if bs and bs[0].get("frame") == -1 and id(o) in OB: return OB[id(o)]
    return bs[0] if bs else None

BOX_FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
def box_faces(center, size, R, scale=1.0):
    C = box_corners(center, np.array(size, float) * scale, R); return [C[list(f)] for f in BOX_FACES]

def prism_faces(poly, height):
    p = np.array(poly, float)
    if len(p) > 1 and np.allclose(p[0], p[-1]): p = p[:-1]
    top = p.copy(); top[:, 2] += float(height)
    fs = [p, top]
    for i in range(len(p)):
        j = (i + 1) % len(p); fs.append(np.array([p[i], p[j], top[j], top[i]]))
    return fs

def clip_near(P, near=0.1):
    out = []
    for i in range(len(P)):
        A, B = P[i], P[(i + 1) % len(P)]
        ia, ib = A[2] > near, B[2] > near
        if ia: out.append(A)
        if ia != ib:
            t = (near - A[2]) / (B[2] - A[2]); out.append(A + t * (B - A))
    return np.array(out)

def zraster(faces, oid, zbuf, idbuf, K, Kinv, w2c):
    H, W = zbuf.shape
    for F in faces:
        Pc = F @ w2c[:3, :3].T + w2c[:3, 3]
        if (Pc[:, 2] <= 0.1).all(): continue
        if (Pc[:, 2] <= 0.1).any(): Pc = clip_near(Pc)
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
        cv2.fillPoly(m, [np.round(uv - [x0, y0]).astype(np.int32)], 1)
        ys, xs = np.nonzero(m)
        if not len(ys): continue
        d = np.stack([xs + x0, ys + y0, np.ones_like(xs)], 0).astype(float)
        d = Kinv @ d; nd = nrm @ d
        with np.errstate(divide="ignore", invalid="ignore"): z = c / nd
        z = np.where(np.isfinite(z) & (z > 0), z, np.inf)
        Y, X = ys + y0, xs + x0
        closer = z < zbuf[Y, X]
        zbuf[Y[closer], X[closer]] = z[closer]; idbuf[Y[closer], X[closer]] = oid

def gt_for_frame(scene, objs_mov, occl_static, f, K, WH, w2c):
    """Projected box record of every movable object (cls, xyxy clipped to the image, reason, ...)."""
    Wc, H = WH
    Kinv = np.linalg.inv(K)
    zbuf = np.full((H, Wc), np.inf); idbuf = np.full((H, Wc), -1, np.int32)
    targets = []
    for idx, o in enumerate(objs_mov):
        b = frame_box(o, f)
        if b is None: continue
        uv, zm = project_pts(box_corners(b["center"], b["size"], b["R"]), w2c, K)
        targets.append((idx, o, uv, zm, b))
        if uv is not None and not a.no_occlusion: zraster(box_faces(b["center"], b["size"], b["R"]), idx, zbuf, idbuf, K, Kinv, w2c)
    if not a.no_occlusion:
        for oid, faces, pts in occl_static:
            uv, _ = project_pts(pts, w2c, K, edges=None)
            if uv is None or uv[:, 0].max() < 0 or uv[:, 0].min() > Wc or uv[:, 1].max() < 0 or uv[:, 1].min() > H: continue
            zraster(faces, oid, zbuf, idbuf, K, Kinv, w2c)
    out = []
    for idx, o, uv, zm, b in targets:
        cls = SCENE2CLS[o["category"]]
        if uv is None: out.append(dict(cls=cls, xyxy=None, reason="behind", oid=o.get("id"))); continue
        x1, y1, x2, y2 = uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
        full = max((x2 - x1) * (y2 - y1), 1e-9)
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(Wc, x2), min(H, y2)
        inA = max(0, cx2 - cx1) * max(0, cy2 - cy1)
        rec = dict(cls=cls, xyxy=[float(cx1), float(cy1), float(cx2), float(cy2)], oid=o.get("id"), depth=zm, inframe=inA / full)
        if inA <= 0 or inA / full < a.min_inframe:
            rec["reason"] = "outframe"; rec["partly_in"] = bool(inA > 0); out.append(rec); continue
        if not a.no_occlusion:
            m = np.zeros((H, Wc), np.uint8)
            hull = cv2.convexHull(np.clip(uv, -4 * Wc, 4 * Wc).astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(m, hull, 1); tot = int(m.sum())
            vis = float((idbuf[m > 0] == idx).sum() / max(tot, 1)); rec["visible"] = vis
            if vis < a.min_visible: rec["reason"] = "occluded"; out.append(rec); continue
        bw, bh = cx2 - cx1, cy2 - cy1
        if min(bw, bh) < a.min_side or bw * bh < a.min_area: rec["reason"] = "tiny"; out.append(rec); continue
        rec["reason"] = "kept"; out.append(rec)
    return out

VOCAB = ["car", "truck", "bus", "trailer", "motorcycle", "bicycle", "person", "traffic cone", "barrier", "guardrail", "tree", "bush", "hedge", "pole",
         "street lamp", "traffic light", "traffic sign", "building", "fence", "railing", "pillar", "bench", "trash bin", "utility box"]   # 24-word detector prompt
CAPTION = " . ".join(VOCAB) + " ."

def to_label(p):
    p = p.strip()
    if p in VOCAB: return p
    c = [w for w in VOCAB if p and (p in w or w in p)]
    return c[0] if len(c) == 1 else ""

GD = None
def gdino_init():
    global GD, torch, predict, box_convert, batched_nms, T, Image
    assert a.gdino_repo and a.gdino_ckpt and a.bert_dir, "set --gdino_repo / --gdino_ckpt / --bert_dir"
    sys.path.insert(0, a.gdino_repo)
    import torch
    import groundingdino, groundingdino._C
    from groundingdino.util.inference import load_model, predict
    import groundingdino.datasets.transforms as T
    from torchvision.ops import box_convert, batched_nms
    from PIL import Image
    src_cfg = f"{a.gdino_repo}/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    txt = open(src_cfg).read(); assert 'text_encoder_type = "bert-base-uncased"' in txt
    cfg_dir = f"{os.path.dirname(os.path.abspath(a.out))}/_gdino_cfg"; os.makedirs(cfg_dir, exist_ok=True); cfg = f"{cfg_dir}/GroundingDINO_SwinT_OGC_localbert.py"
    open(cfg, "w").write(txt.replace('text_encoder_type = "bert-base-uncased"', f'text_encoder_type = "{a.bert_dir}"'))
    GD = load_model(cfg, a.gdino_ckpt, device="cuda")

def detect(rgb):
    """rgb uint8 HxWx3 -> [(word, cls, xyxy, score)]; same transform as GroundingDINO load_image (short side 800, long side <= 1333, ImageNet normalisation)."""
    tf = T.Compose([T.RandomResize([800], max_size=1333), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    img, _ = tf(Image.fromarray(rgb).convert("RGB"), None)
    h, w = rgb.shape[:2]
    boxes, scores, phrases = predict(GD, img, CAPTION, box_threshold=a.box_thr, text_threshold=a.text_thr, device="cuda", remove_combined=True)
    xyxy = box_convert(boxes * torch.Tensor([w, h, w, h]), in_fmt="cxcywh", out_fmt="xyxy")
    labels = [to_label(p) for p in phrases]
    cand = [j for j, l in enumerate(labels) if l]
    if not cand: return []
    idx = torch.tensor(cand); lab = torch.tensor([VOCAB.index(labels[j]) for j in cand])
    k = batched_nms(xyxy[idx].float(), scores[idx].float(), lab, a.nms_iou)
    out = []
    for j in idx[k].tolist():
        if labels[j] in WORD2CLS:
            x1, y1, x2, y2 = [float(v) for v in xyxy[j].tolist()]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if min(x2 - x1, y2 - y1) < a.min_side or (x2 - x1) * (y2 - y1) < a.min_area: continue
            out.append((labels[j], WORD2CLS[labels[j]], [x1, y1, x2, y2], float(scores[j])))
    return out

from scipy.optimize import linear_sum_assignment
def iou_mat(A, B):
    A = np.array(A, float).reshape(-1, 4); B = np.array(B, float).reshape(-1, 4)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    I = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aA = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); aB = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return I / np.maximum(aA[:, None] + aB[None] - I, 1e-9), I / np.maximum(aB[None], 1e-9)

def match_frame(gts, dets, diag):
    """gts: kept / ignore records; dets: detections. Returns the accumulated counts."""
    s = dict(gt=0, det=0, det_ign=0, tp=0, cen=[], dxy=[], per={c: [0, 0, 0] for c in CLASSES})
    for c in CLASSES:
        G = [g["xyxy"] for g in gts if g["cls"] == c and g["reason"] == "kept"]
        I = [g["xyxy"] for g in gts if g["cls"] == c and g["reason"] != "kept" and g.get("xyxy") and (g["xyxy"][2] > g["xyxy"][0]) and (g["xyxy"][3] > g["xyxy"][1])]
        D = [d[2] for d in dets if d[1] == c]
        matched_d = set(); tp = 0
        if G and D:
            M, _ = iou_mat(G, D); ri, ci = linear_sum_assignment(-M)
            for i, j in zip(ri, ci):
                if M[i, j] >= a.iou:
                    tp += 1; matched_d.add(j)
                    cg = np.array([(G[i][0] + G[i][2]) / 2, (G[i][1] + G[i][3]) / 2]); cd = np.array([(D[j][0] + D[j][2]) / 2, (D[j][1] + D[j][3]) / 2])
                    s["cen"].append(float(np.linalg.norm(cg - cd) / diag)); s["dxy"].append((cd - cg).tolist())
        ign = 0
        if I and D:
            Mi, IoA = iou_mat(I, D)
            for j in range(len(D)):
                if j not in matched_d and (Mi[:, j].max() >= 0.5 or IoA[:, j].max() >= 0.5): ign += 1
        s["gt"] += len(G); s["det"] += len(D); s["det_ign"] += ign; s["tp"] += tp
        s["per"][c][0] += len(G); s["per"][c][1] += len(D) - ign; s["per"][c][2] += tp
    return s

def read_mp4(p):
    c = cv2.VideoCapture(p); fr = []
    while True:
        ok, im = c.read()
        if not ok: break
        fr.append(im[:, :, ::-1])
    return np.stack(fr) if fr else None

pairs = {r["seg"]: r for r in csv.DictReader(open(a.pairs), delimiter="\t")}
man = {e["key"]: e for e in json.load(open(a.manifest))}
gens = dict(kv.split("=", 1) for kv in a.gen_dirs.split(","))
names = sorted(d for d in os.listdir(a.inputs) if os.path.exists(f"{a.inputs}/{d}/arrays.npz"))[r_sh::n_sh]
res = {"_meta": dict(pairs=a.pairs, manifest=a.manifest, args=vars(a), caption=CAPTION, word2cls=WORD2CLS, scene2cls=SCENE2CLS)}
boxes_dump = {}
for nm in names:
    it = json.load(open(f"{a.inputs}/{nm}/item.json"))
    if it["domain"] != "ad": print("skip (not driving)", nm, flush=True); continue
    if nm not in pairs or not pairs[nm].get("scene_json"): print("skip (no scene_json in --pairs)", nm, flush=True); continue
    t0 = time.time()
    scene_path = pairs[nm]["scene_json"]; scene = json.load(open(scene_path))
    e = man[nm]; z = np.load(f"{a.inputs}/{nm}/arrays.npz"); ctl, ref = z["ctrl"], z["ref"]
    sf = {int(f.get("frame", i)): f for i, f in enumerate(scene["frames"])}
    Wsrc, Hsrc = int(scene["width"]), int(scene["height"])
    assert it.get("cam_json"), f"{nm}: item.json has no cam_json (run attach_cameras.py)"
    cam = json.load(open(it["cam_json"])); cf = {int(f.get("frame", i)): f for i, f in enumerate(cam["frames"])}
    sf = {k: dict(v, K=cf[k]["K"], c2w=cf[k]["c2w"]) for k, v in sf.items() if k in cf}
    Wsrc, Hsrc = int(cam["width"]), int(cam["height"])
    objs_mov = [o for o in scene["objects"] if o.get("kind") != "stuff" and o.get("category") in SCENE2CLS and o.get("boxes")]
    OB.clear(); obst = None
    if a.obox_module:
        import importlib.util, hashlib
        if "OBM" not in globals():
            sp = importlib.util.spec_from_file_location("parts_obox_common", a.obox_module); OBM = importlib.util.module_from_spec(sp); sp.loader.exec_module(OBM); globals()["OBM"] = OBM
            globals()["OBT"] = {}
            for r in csv.DictReader(open(a.obox_table), delimiter="\t"): OBT.setdefault(r["seg"], {})[r["obj_id"]] = r
            globals()["OBMD5"] = (hashlib.md5(open(a.obox_module, "rb").read()).hexdigest(), hashlib.md5(open(a.obox_table, "rb").read()).hexdigest())
        OBROWS = OBT.get(nm); assert OBROWS, f"{nm}: not in --obox_table"
        sha = hashlib.sha1(open(scene_path, "rb").read()).hexdigest(); tsha = {r["gold_scene_sha1"] for r in OBROWS.values()}
        assert tsha == {sha}, f"{nm}: scene sha1 {sha} differs from --obox_table {tsha} ({scene_path})"
        nchk = 0; dmax = 0.0
        for o in scene["objects"]:
            eo = OBM.obox(o)
            if not str(eo["method"]).startswith("rule"): continue
            OB[id(o)] = dict(frame=-1, center=eo["center"], size=eo["size"], R=eo["R"], _obox_method=eo["method"])
            r = OBROWS.get(o.get("id"))
            if r is not None and r["method"].startswith("rule"):
                tv = [float(r[k]) for k in ("center_x", "center_y", "center_z", "L", "W", "H")]; d = float(np.abs(np.array(tv) - np.array(list(eo["center"]) + list(eo["size"]))).max())
                dy = abs((float(r["yaw_deg_mod180"]) - eo["yaw_deg"] + 90) % 180 - 90); assert d < 2e-4 and (dy < 2e-3 or min(eo["size"][0], eo["size"][1]) < 1e-3 or abs(eo["size"][0] - eo["size"][1]) < 1e-3), (nm, o.get("id"), d, dy)
                assert r["method"] == eo["method"], (nm, o.get("id"), r["method"], eo["method"]); nchk += 1; dmax = max(dmax, d)
        movr = [o for o in objs_mov if id(o) in OB]
        def _d(o):
            b0 = o["boxes"][0]; return float(np.abs(np.array(b0["center"], float).ravel() - np.array(OB[id(o)]["center"])).max()), float(np.abs(np.sort(np.array(b0["size"], float).ravel()[:2]) - np.sort(np.array(OB[id(o)]["size"])[:2])).max())
        obst = dict(module_md5=OBMD5[0], table_md5=OBMD5[1], scene_sha1=sha, n_recomputed_objects=len(OB), n_checked_vs_table=nchk, max_abs_diff_vs_table=dmax,
                    n_gtclass_objects=len(objs_mov), n_gtclass_replaced=len(movr), gtclass_replaced=[dict(id=o.get("id"), category=o.get("category"), method=OB[id(o)]["_obox_method"], center_diff_m=_d(o)[0], footprint_size_diff_m=_d(o)[1]) for o in movr])
        print(nm, "obox", json.dumps({k: v for k, v in obst.items() if k != "gtclass_replaced"}), flush=True)
    mov_ids = {id(o) for o in objs_mov}
    occl = []
    SHAPE_SCALE = {"box": 1.0, "cyl": 0.9, "ell": 0.8}
    nid = len(objs_mov)
    for o in scene["objects"]:
        if id(o) in mov_ids: continue
        if o.get("kind") != "stuff" and o.get("parts"):
            for p in o["parts"]:
                if all(k in p for k in ("center", "size", "R")):
                    sc = SHAPE_SCALE.get(p.get("shape"), 1.0)
                    occl.append((nid, box_faces(p["center"], p["size"], p["R"], sc), box_corners(p["center"], np.array(p["size"], float) * sc, p["R"])))
            nid += 1
        elif o.get("kind") != "stuff" and o.get("boxes") and frame_box(o, -1) is not None:
            b = frame_box(o, -1); occl.append((nid, box_faces(b["center"], b["size"], b["R"]), box_corners(b["center"], b["size"], b["R"]))); nid += 1
        elif o.get("kind") == "stuff" and o.get("category") == "building" and o.get("poly") and o.get("height"):
            fs = prism_faces(o["poly"], o["height"]); occl.append((nid, fs, np.vstack(fs[:2]))); nid += 1
    idx = list(range(0, len(ctl), a.every))
    gt_frames = {}; reasons = {}
    for i in idx:
        f = it["start"] + i * it.get("stride", 1)
        K, WH = window_K(sf[f]["K"], e, Wsrc, Hsrc)
        assert WH == (ctl.shape[2], ctl.shape[1]), (WH, ctl.shape)
        w2c = np.linalg.inv(np.array(sf[f]["c2w"], float))
        g = gt_for_frame(scene, objs_mov, occl, f, K, WH, w2c); gt_frames[i] = g
        for x in g: reasons.setdefault(x["cls"], {}).setdefault(x["reason"], 0); reasons[x["cls"]][x["reason"]] += 1
    H, W = ctl.shape[1:3]; diag = float(np.hypot(W, H))
    if a.gt_only:
        res[nm] = {"domain": it["domain"], "scene_json": scene_path, "gt_filter_counts": reasons, "obox": obst, "gt": {str(i): g for i, g in gt_frames.items()}}; print(nm, "gt_only", json.dumps(reasons), flush=True); continue
    if GD is None: gdino_init()
    row = {"domain": it["domain"], "scene_json": scene_path, "gt_filter_counts": reasons, "n_frames_eval": len(idx), "obox": obst}
    srcs = dict(gens); srcs["_blockout"] = None; srcs["_real"] = None
    dets_real = None
    for name, d in srcs.items():
        if name == "_blockout": v = ctl
        elif name == "_real": v = ref
        else:
            fp = f"{d}/{nm}.mp4"
            assert os.path.exists(fp), f"missing {fp} (run precheck.py first)"
            v = read_mp4(fp)
            assert v is not None and v.shape == ctl.shape, f"{fp} shape {None if v is None else v.shape} != {ctl.shape} (run precheck.py first)"
        dd = {}; SS = {}
        for i in idx:
            dets = detect(np.ascontiguousarray(v[i])); dd[i] = dets
            SS[i] = match_frame(gt_frames[i], dets, diag)
        def agg(frames):
          acc = dict(gt=0, det=0, det_ign=0, tp=0, cen=[], dxy=[], per={c: [0, 0, 0] for c in CLASSES})
          for i in frames:
            s = SS[i]
            for k in ("gt", "det", "det_ign", "tp"): acc[k] += s[k]
            acc["cen"] += s["cen"]; acc["dxy"] += s["dxy"]
            for c in CLASSES:
                for q in range(3): acc["per"][c][q] += s["per"][c][q]
          ndet = acc["det"] - acc["det_ign"]
          return dict(recall=acc["tp"] / acc["gt"] if acc["gt"] else float("nan"), precision=acc["tp"] / ndet if ndet else float("nan"),
                 cen_off=float(np.mean(acc["cen"])) if acc["cen"] else float("nan"),
                 mean_dx_px=float(np.mean([x[0] for x in acc["dxy"]])) if acc["dxy"] else float("nan"),
                 mean_dy_px=float(np.mean([x[1] for x in acc["dxy"]])) if acc["dxy"] else float("nan"),
                 n_gt=acc["gt"], n_det=acc["det"], n_det_ignored=acc["det_ign"], n_tp=acc["tp"],
                 per_class={c: dict(gt=p[0], det=p[1], tp=p[2]) for c, p in acc["per"].items() if p[0] or p[1]})
        m_ex = agg([i for i in idx if i >= 1]); m_in = agg(idx)
        m = dict(m_ex if a.skip_first else m_in)
        for k in ("recall", "precision", "cen_off"): m[k + "_excl0"] = m_ex[k]; m[k + "_incl0"] = m_in[k]
        m["frames_rule"] = "from frame 1" if a.skip_first else "including frame 0"
        row[name] = m
        if name == "_real": dets_real = dd
        if a.save_boxes: boxes_dump.setdefault(nm, {})[name] = {str(i): x for i, x in dd.items()}
        print(nm, name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "per_class"}), flush=True)
    diagn = {}
    for i in idx:
        for g in gt_frames[i]:
            if not g.get("xyxy") or g["xyxy"][2] <= g["xyxy"][0] or g["xyxy"][3] <= g["xyxy"][1]: continue
            D = [d[2] for d in dets_real.get(i, []) if d[1] == g["cls"]]
            b = float(iou_mat([g["xyxy"]], D)[0].max()) if D else 0.0
            diagn.setdefault(g["reason"], []).append(b)
    row["diag_real_best_iou_by_reason"] = {k: dict(n=len(v), median=float(np.median(v)), ge03=float(np.mean(np.array(v) >= .3)), ge05=float(np.mean(np.array(v) >= .5)))
                                           for k, v in diagn.items()}
    if a.save_boxes: boxes_dump.setdefault(nm, {})["_gt"] = {str(i): g for i, g in gt_frames.items()}
    res[nm] = row; print(nm, "gt_filter", json.dumps(reasons), "diag", json.dumps(row["diag_real_best_iou_by_reason"]), f"{time.time() - t0:.0f}s", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
if a.save_boxes: json.dump(boxes_dump, open(a.out.replace(".json", "") + ".boxes.json", "w"))
meths = list(gens) + ["_blockout", "_real"]
print("\n| method | clips | recall@0.5 | precision@0.5 | centre offset / diagonal |\n|---|---|---|---|---|")
for g in meths:
    v = [res[k][g] for k in res if k != "_meta" and g in res[k]]
    if v: print(f"| {g} | {len(v)} | {np.nanmean([x['recall'] for x in v]):.3f} | {np.nanmean([x['precision'] for x in v]):.3f} | {np.nanmean([x['cen_off'] for x in v]):.4f} |")

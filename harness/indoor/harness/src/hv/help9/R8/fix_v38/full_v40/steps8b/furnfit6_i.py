"""v8b: + reject_people (standing people of this window with the pelvis inside the moved footprint may not increase).
furnfit6_i.py (integ chain v8; furnfit5_i.py untouched) = furnfit5 + check (c) reject_outside: the moved / enlarged
object may not spread into photo regions where no such furniture is.  Added region = new projected 2D box minus old box (clipped to the
image, raster 1/4 res), counted on frames where it is >= 1 % of the image.  Coverage = part of the added region inside the union of the
qwen grounding boxes of the same furniture word on that frame.  Two frame sets: the fit frames (grounding already cached) and up to 3
frames of THIS window with the largest added region (new grounding calls; Loc32_md48423: fit frames came from other windows, the sofa
corner appeared over the rug in this window).  Median coverage < .5 in either set -> act = reject_outside (object unchanged)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
"""furnfit5.py WINDOW OBJ_ID OUTDIR [--dry]  (small test, production untouched)
Class: borrowed movable large furniture (evidence 'movable', copied by the whole-home start from another recording) that is a few dm
off or too big, so its edges do not match the photo and the wearer / people walk into it.  General, no per-window / per-object rules.
1. Frames: the WHOLE recording (all windows sharing this object's pose, < 5 cm), every 6th frame; object (all parts) projects with
   >= 85 % of its 2D box inside the image, centre 1-5.5 m away, box >= 2.5 % of the image, >= 60 % of 15 sample points not hidden by
   other static parts / the wearer's hand+phone boxes; up to 10 frames spread in time.
2. Evidence: qwen3.8 grounding 'find every <thing>' on the full photo (unbiased, no hint box); the box with best IoU (>= .25) with our
   projection, unless another same-group object's projection matches that box better or a 2nd box is nearly as good -> frame dropped.
3. Fit: grid search translation dx,dy in [-.45,.45] (.03) and uniform xy scale k in [.75,1.05] (.05, height kept, about the footprint
   centre); cost = median over frames of (1 - IoU(projected 2D box, qwen box)).  Needs >= 4 frames from views >= 25 deg apart (depth).
4. Accept only if: median IoU gain >= .08 and after >= .55; >= 70 % frames improve; even/odd-frame halves agree (<= .15 m, <= .1 k);
   optimum not on the grid edge; change is real (|d| >= .08 or k <= .92).
5. Checks (else unchanged): 3D overlap of the object with other static furniture / walls (same floor) not up (+.03) and <= .15; wearer
   standing-inside frames over the whole recording not up; qwen A/B on 3 frames ('which box fits the <thing> better', box colours
   randomised): >= 2 of 3 pick the new box and none picks the old.
v2: xy scale per local axis (sx, sy in .70-1.05, frame of the largest part); smallest change within .015 of the best median
cost (unpinned directions stay put); views >= 10 deg apart suffice; visibility samples from the parts; up to 14 grounded frames.
v3: frames where SAM person boxes cover >= 20 % of our box are dropped; views < 10 deg apart (one standpoint) -> lateral
mode: only translation perpendicular to the mean view direction, no scale (depth and size are not pinned down).
v4/5: furniture word from a specific category first (generic "seat" -> id word); v5 fixes the v3/v4 non-lateral crash (ids like v_table_25 can be stools).
Applied to the object and its shell pieces (boxes + parts) in this window -> OUTDIR/WINDOW.json; log OUTDIR/WINDOW_OBJ.log.json."""
import sys, os, re, json, time, glob, base64, hashlib, random, urllib.request, numpy as np, cv2
W_, OID, OUT = sys.argv[1:4]; DRY = "--dry" in sys.argv
os.makedirs(OUT + "/img", exist_ok=True); os.makedirs(OUT + "/cache", exist_ok=True)
N = (V2B_HV + "/e42w/n6f"); QW = (V2B_QWEN_BASE + "/v1/chat/completions")
s = json.load(open(os.environ.get("INTEG_IN") or f"{N}/{W_}/scene.json")); Wd, Hd = s["width"], s["height"]
o = [x for x in s["objects"] if x["id"] == OID][0]; b0 = [x for x in o["boxes"] if x.get("frame", -1) == -1][0]
C = np.array(b0["center"], float); S = np.array(b0["size"], float); R = np.array(b0.get("R", np.eye(3)), float); zb = C[2] - S[2] / 2
_cc = (str(o.get("category", "")) + " " + OID).lower()      # candidate gate (same as absent2): floor furniture only
if "movable" not in str(o.get("evidence", "")) or S[0] * S[1] < .2 or not (.25 <= S[2] <= 1.5) or "rug" in _cc or \
   not any(x in _cc for x in ("sofa", "couch", "seat", "chair", "stool", "table", "ottoman", "bed", "desk", "bench")) or \
   any(x in _cc for x in ("lamp", "pendant", "chandelier", "light", "tv", "television", "display", "fan", "screen", "cup")):
    print(json.dumps(dict(w=W_, obj=OID, act="not_candidate"))); sys.exit(0)
def kind(x):
    KV = (("ottoman", "脚凳、软凳或方形大坐墩"), ("sofa", "沙发"), ("couch", "沙发"), ("table", "桌子或茶几"), ("desk", "书桌"),
          ("bed", "床"), ("stool", "凳子"), ("chair", "椅子"), ("bench", "长凳"), ("seat", "沙发、软凳或椅子"))
    cat = str(x.get("category", "")).lower(); idl = x["id"].lower()
    order = (idl, cat) if cat in ("seat", "furniture", "other", "object", "") else (cat, idl)      # v4: a specific category beats the id
    for c in order:      # (Loc10 'h0_v_table_25' has category stool); generic 'seat' -> the id's word (ottoman / sofa / chair)
        for k, v in KV:
            if k in c: return k, v
    return "other", "家具"
def grp(x):
    k = kind(x)[0]; bx = [y for y in x.get("boxes", []) if y.get("frame", -1) == -1]
    if k in ("chair", "seat") and bx and max(bx[0]["size"][:2]) >= 1.2: k = "sofa"
    return {"couch": "sofa", "seat": "sofa", "desk": "table"}.get(k, k)
K0, WORD = kind(o)
if K0 in ("chair", "seat") and max(S[0], S[1]) >= 1.2: K0, WORD = "sofa", "沙发"
COL = [v for k, v in (("blue", "蓝色"), ("brown", "棕色"), ("leather", "皮"), ("grey", "灰色"), ("gray", "灰色"), ("white", "白色"),
       ("black", "黑色"), ("red", "红色"), ("green", "绿色"), ("beige", "米色"), ("yellow", "黄色")) if k in OID.lower()]
if COL: WORD = "".join(COL) + "的" + WORD
G = grp(o)
def parts_of(x):
    return [p for p in (x.get("parts") or [y for y in x.get("boxes", []) if y.get("frame", -1) == -1]) if "center" in p]
def corners(x):
    out = []
    for p in parts_of(x):
        pc = np.array(p["center"], float); ps = np.array(p["size"], float); pr = np.array(p.get("R", np.eye(3)), float)
        out += [pc + pr @ (np.array([a, b, c]) * ps / 2) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    return np.array(out)
COR = corners(o)
log = dict(w=W_, obj=OID, word=WORD, size=np.round(S, 2).tolist())
def b64(im): return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
def qwen(imgs, text, mt=500):
    key = hashlib.md5((text + "|".join(hashlib.md5(cv2.imencode(".jpg", i)[1]).hexdigest() for i in imgs)).encode()).hexdigest()
    cf = f"{OUT}/cache/{key}.txt"
    if os.path.exists(cf): return open(cf).read()
    body = dict(model="qwen3.8", temperature=0, max_tokens=mt, chat_template_kwargs=dict(enable_thinking=False),
                messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64(i)}} for i in imgs] + [{"type": "text", "text": text}]}])
    for k in range(3):
        try:
            txt = json.loads(urllib.request.urlopen(urllib.request.Request(QW, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=180).read())["choices"][0]["message"]["content"]
            open(cf, "w").write(txt); return txt
        except Exception: time.sleep(4)
    return ""
def ground(im):
    t = f'找出照片中所有落地摆放的{WORD}（真实家具，不是画、屏幕或镜子里的）。只输出JSON列表：[{{"bbox_2d":[x1,y1,x2,y2],"label":"..."}}]，没有就输出[]。'
    txt = qwen([im], t); out = []
    try:
        m = re.search(r"\[.*\]", txt, re.S); L = json.loads(m.group(0)) if m else []
        for x in L:
            bb = [float(v) for v in x["bbox_2d"]]; bb = [bb[0] * Wd / 1000, bb[1] * Hd / 1000, bb[2] * Wd / 1000, bb[3] * Hd / 1000]
            if bb[2] > bb[0] + 3 and bb[3] > bb[1] + 3: out.append(bb)
    except Exception: pass
    return out[:10]
# ---- occluders (static parts of this window; wearer hand/phone boxes per window)
OCC = []
for q in s["objects"]:
    c = (str(q.get("category", "")) + " " + q["id"]).lower()
    if q.get("kind") in ("human", "dynamic") or any(x in c for x in ("floor", "ceiling", "rug", "mat", "terrain", "ground")): continue
    for p in parts_of(q): OCC.append((q["id"], np.array(p["center"], float), np.array(p["size"], float) / 2, np.array(p.get("R", np.eye(3)), float)))
OC = np.array([x[1] for x in OCC]); OS = np.array([x[2] for x in OCC]); ORr = np.array([x[3] for x in OCC]); OIDs = np.array([x[0] for x in OCC])
def hbox(sc):
    H = {}
    for q in sc["objects"]:
        if q.get("kind") not in ("human", "dynamic"): continue
        for x in q.get("boxes", []):
            if x.get("frame", -1) >= 0: H.setdefault(int(x["frame"]), []).append((np.array(x["center"], float), np.array(x["size"], float) / 2 * 1.1))
    return H
def visible(cam, pts, fr, HB):
    m = (OIDs != OID) & ~np.array([str(i).startswith(OID) for i in OIDs]); c, h, Rr = OC[m], OS[m], ORr[m]; vis = 0
    hb = HB.get(fr, [])
    if hb: c = np.vstack([c, [x[0] for x in hb]]); h = np.vstack([h, [x[1] for x in hb]]); Rr = np.concatenate([Rr, np.repeat(np.eye(3)[None], len(hb), 0)])
    for p in pts:
        oo = np.einsum("fi,fij->fj", cam - c, Rr); d = np.einsum("i,fij->fj", p - cam, Rr); d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        t1 = (-h - oo) / d; t2 = (h - oo) / d; tn = np.minimum(t1, t2).max(1); tf = np.maximum(t1, t2).min(1)
        vis += not np.any((tn <= tf) & (tf > .02) & (tn < .97))
    return vis / len(pts)
def proj(M, K, P):
    p = (np.linalg.inv(M) @ np.c_[P, np.ones(len(P))].T).T[:, :3]
    if p[:, 2].min() <= .1: return None
    uv = (K @ p.T).T; uv = uv[:, :2] / uv[:, 2:3]; return np.r_[uv.min(0), uv.max(0)]
def clipb(b): return np.array([max(0, b[0]), max(0, b[1]), min(Wd - 1, b[2]), min(Hd - 1, b[3])])
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix * iy
    return I / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I, 1e-6)
_SAM = {}
def person_occ(nm, i, cb):
    """v3: other people are not in scene.json (pp layer) -> SAM 'person' boxes (pp10/<window>/sam) covering >= 20 % of our box = occluded
    (Loc10: the stool under a sitting person, qwen saw only the person)"""
    if nm not in _SAM:
        L = {}
        for p in glob.glob(f"{os.environ['V2B_HV']}/help9/pp10/{nm}/sam/*.json"):
            try:
                for x in json.load(open(p)).get("dets", []):
                    if x.get("prompt") == "person" and x.get("score", 0) >= .3: L.setdefault(int(x["frame"]), []).append(x["box"])
            except Exception: pass
        _SAM[nm] = L
    A = max((cb[2] - cb[0]) * (cb[3] - cb[1]), 1)
    for b in _SAM[nm].get(i, []):
        ix = max(0, min(cb[2], b[2]) - max(cb[0], b[0])); iy = max(0, min(cb[3], b[3]) - max(cb[1], b[1]))
        if ix * iy >= .2 * A: return True
    return False
# ---- windows of the recording with the same pose
BASE = W_.rsplit("_", 2)[0]; WINS = []
for pth in glob.glob(f"{N}/{BASE}_*_*/scene.json"):
    nm = pth.split("/")[-2]; WINS.append((int(nm.rsplit("_", 2)[1]), nm))
WINS.sort(); others = []
for x in s["objects"]:
    if x is o or x.get("kind") != "static" or grp(x) != G or x.get("shell_of") == OID: continue
    if len(parts_of(x)): others.append((x["id"], corners(x)))
_pl = []      # v2: visibility samples from the parts (the frame -1 box is the AABB of rotated parts: Loc49)
for _p in parts_of(o):
    _pc = np.array(_p["center"], float); _ps = np.array(_p["size"], float); _pr = np.array(_p.get("R", np.eye(3)), float)
    if min(_ps) < .12: continue
    _pl += [_pc] + [_pc + _pr @ (np.array([a, b, 1.]) * _ps / 2 * .8) for a in (-1, 1) for b in (-1, 1)]
smp = [_pl[int(i)] for i in np.linspace(0, len(_pl) - 1, min(15, len(_pl)))] if _pl else [C]
cand = []
for t0, nm in WINS:
    sc = s if nm == W_ else json.load(open(f"{N}/{nm}/scene.json"))
    oo = [x for x in sc["objects"] if x["id"] == OID]; bb_ = [x for x in oo[0].get("boxes", []) if x.get("frame", -1) == -1] if oo else []
    if not bb_ or np.linalg.norm(np.array(bb_[0]["center"], float) - C) > .05: continue
    HB = hbox(sc)
    for i in range(0, len(sc["frames"]), 6):
        f = sc["frames"][i]; M = np.array(f["c2w"], float); K = np.array(f["K"], float)
        d = float(np.linalg.norm(C - M[:3, 3]))
        if not (1.0 <= d <= 5.5): continue
        pb = proj(M, K, COR)
        if pb is None: continue
        cb = clipb(pb); a0 = (pb[2] - pb[0]) * (pb[3] - pb[1]); a1 = (cb[2] - cb[0]) * (cb[3] - cb[1])
        if a0 <= 0 or a1 / a0 < .85 or a1 < .025 * Wd * Hd: continue
        if visible(M[:3, 3], smp, int(f["frame"]), HB) < .6: continue
        if person_occ(nm, i, cb): continue
        cand.append(dict(nm=nm, t=t0 + i / 15, i=i, img=f["image"], M=M, K=K, cam=M[:3, 3]))
log["cand_frames"] = len(cand)
pick = [cand[int(round(k))] for k in np.linspace(0, len(cand) - 1, min(14, len(cand)))] if cand else []
use = []
for fr in pick:
    im = cv2.imread(fr["img"])
    if im is None: continue
    bxs = ground(im); pb = clipb(proj(fr["M"], fr["K"], COR))
    sc_ = sorted([(iou(pb, b), j) for j, b in enumerate(bxs)], reverse=True); why = "ok"
    if not sc_ or sc_[0][0] < .25: why = "no_match"
    elif len(sc_) > 1 and sc_[1][0] >= .6 * sc_[0][0] and sc_[1][0] >= .25: why = "two_boxes"
    else:
        bb = bxs[sc_[0][1]]
        for oid, oc in others:
            q = proj(fr["M"], fr["K"], oc)
            if q is not None and iou(clipb(q), bb) > sc_[0][0]: why = f"other:{oid}"; break
    rec = dict(t=round(fr["t"], 1), nb=len(bxs), why=why, iou0=round(sc_[0][0], 3) if sc_ else 0)
    vis = im.copy(); cv2.rectangle(vis, tuple(int(v) for v in pb[:2]), tuple(int(v) for v in pb[2:]), (0, 0, 255), 2)
    for b in bxs: cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 230, 255), 2)
    cv2.imwrite(f"{OUT}/img/{W_}_{OID}_{rec['t']}.jpg", vis)
    if why == "ok": fr["det"] = np.array(bxs[sc_[0][1]]); fr["im"] = im; use.append(fr)
    log.setdefault("frames", []).append(rec)
log["used"] = len(use)
def view_spread(F):
    dirs = [(C - f["cam"])[:2] / (np.linalg.norm((C - f["cam"])[:2]) + 1e-9) for f in F]
    return max([np.degrees(np.arccos(np.clip(a @ b, -1, 1))) for a in dirs for b in dirs] + [0])
DX = np.arange(-.45, .451, .03); KS = np.arange(.70, 1.051, .05)
ctr = C[:2]
_big = max(parts_of(o), key=lambda p: p["size"][0] * p["size"][1]); RL = np.array(_big.get("R", np.eye(3)), float)[:2, :2]   # v2: local frame
def xform(P, d, k):
    """xy: centre + RL diag(sx, sy) RL^T (p - centre) + d"""
    P = np.array(P, float).copy(); q = (P[..., :2] - ctr) @ RL; q = q * np.array(k); P[..., :2] = ctr + q @ RL.T + d; return P
def cost_table(F):
    """T[f, ix, iy, isx, isy] = 1 - IoU"""
    T = np.ones((len(F), len(DX), len(DX), len(KS), len(KS)))
    G2 = np.stack(np.meshgrid(DX, DX, indexing="ij"), -1)      # ix,iy,2
    for fi, f in enumerate(F):
        Minv = np.linalg.inv(f["M"]); K = f["K"]; det = f["det"]; ad = (det[2] - det[0]) * (det[3] - det[1])
        for a, sx in enumerate(KS):
            for b, sy in enumerate(KS):
                P = xform(COR, np.zeros(2), (sx, sy))
                g = np.broadcast_to(P, (len(DX), len(DX)) + P.shape).copy(); g[..., :2] += G2[:, :, None, :]
                pc = g @ Minv[:3, :3].T + Minv[:3, 3]; z = pc[..., 2]
                uv = pc @ K.T; uv = uv[..., :2] / np.maximum(uv[..., 2:3], 1e-6)
                lo = np.maximum(uv.min(2), 0); hi = np.minimum(uv.max(2), [Wd - 1, Hd - 1]); bad = z.min(2) <= .1
                ix = np.clip(np.minimum(hi[..., 0], det[2]) - np.maximum(lo[..., 0], det[0]), 0, None)
                iy = np.clip(np.minimum(hi[..., 1], det[3]) - np.maximum(lo[..., 1], det[1]), 0, None); I = ix * iy
                A = np.clip(hi - lo, 0, None).prod(-1); T[fi, :, :, a, b] = np.where(bad, 1., 1 - I / np.maximum(A + ad - I, 1e-6))
    return T
CH = (np.hypot(*np.meshgrid(DX, DX, indexing="ij"))[:, :, None, None] + .8 * (np.abs(1 - KS)[None, None, :, None] + np.abs(1 - KS)[None, None, None, :]))
def best(T):
    """v2: smallest change whose median cost is within .015 of the best (directions the views do not pin down stay put)"""
    m = np.median(T, 0); ok = m <= m.min() + .015; j = np.unravel_index(np.argmin(np.where(ok, CH, 1e9)), m.shape); return j, m
def P5(j): return np.array([DX[j[0]], DX[j[1]]]), (float(KS[j[2]]), float(KS[j[3]]))
act = None
if len(use) < 4: act = "few_frames"
LAT = len(use) >= 5 and view_spread(use) < 10
if LAT:      # v3 lateral mode: mask every combo except k = 1 and d on the line perpendicular to the mean view direction
    vd = np.mean([(C - f["cam"])[:2] / (np.linalg.norm((C - f["cam"])[:2]) + 1e-9) for f in use], 0); vd /= np.linalg.norm(vd) + 1e-9
    GX, GY = np.meshgrid(DX, DX, indexing="ij"); along = np.abs(GX * vd[0] + GY * vd[1])
    MASK = np.zeros((len(DX), len(DX), len(KS), len(KS)), bool); k1_ = int(np.argmin(np.abs(KS - 1))); MASK[:, :, k1_, k1_] = along <= .021
    CH = np.where(MASK, CH, 1e9); log["lateral"] = True
elif len(use) >= 4 and view_spread(use) < 10: act = "narrow_views"
if act is None:
    T = cost_table(use)
    if LAT: T = np.where(MASK[None], T, 1.)
    j, m = best(T); z0 = int(np.argmin(np.abs(DX))); k1 = int(np.argmin(np.abs(KS - 1))); i0 = (z0, z0, k1, k1)
    d, k = P5(j); io0 = 1 - T[(slice(None),) + i0]; io1 = 1 - T[(slice(None),) + tuple(j)]
    jA, _ = best(T[0::2]); jB, _ = best(T[1::2]); dA, kA = P5(jA); dB, kB = P5(jB)
    log.update(fit=dict(dx=round(d[0], 2), dy=round(d[1], 2), sx=round(k[0], 2), sy=round(k[1], 2), iou_before=round(float(np.median(io0)), 3), iou_after=round(float(np.median(io1)), 3),
               improved=round(float(np.mean(io1 > io0 + .01)), 2), halves=[[round(dA[0], 2), round(dA[1], 2), kA], [round(dB[0], 2), round(dB[1], 2), kB]],
               spread=round(view_spread(use), 1), per_frame=[[round(float(a), 2), round(float(b), 2)] for a, b in zip(io0, io1)]))
    edge = j[0] in (0, len(DX) - 1) or j[1] in (0, len(DX) - 1) or j[2] == 0 or j[3] == 0
    if np.median(io1) - np.median(io0) < .08 or np.median(io1) < .55: act = "no_gain"
    elif np.mean(io1 > io0 + .01) < .7: act = "not_consistent"
    elif np.linalg.norm(dA - dB) > .15 or max(abs(kA[0] - kB[0]), abs(kA[1] - kB[1])) > .1: act = "halves_disagree"
    elif edge: act = "at_limit"
    elif np.linalg.norm(d) < .08 and min(k) > .92: act = "already_fits"
def newsize(sz, pr, k):
    """part size after the local-frame xy scale; dimensions < .25 m (arms, backs, legs) keep their size"""
    sz = np.array(sz, float).copy(); A = np.abs(np.asarray(pr, float)[:2, :2].T @ RL)      # part axis i vs local axis j
    f = A @ np.array(k) / np.maximum(A.sum(1), 1e-9)
    for i in range(2):
        if sz[i] >= .25: sz[i] *= f[i]
    return sz
if act is None:
    # ---- check 1: 3D overlap with other static furniture / walls on the same floor
    FP = []
    for x in s["objects"]:
        c_ = (str(x.get("category", "")) + " " + x["id"]).lower()
        if x is o or x.get("shell_of") == OID or x.get("kind") in ("human", "dynamic"): continue
        if any(w in c_ for w in ("floor", "ceiling", "rug", "mat", "terrain", "ground", "window", "picture", "curtain", "mirror", "light", "lamp", "plant", "door")): continue
        for y in parts_of(x):
            yc = np.array(y["center"], float); ys = np.array(y["size"], float); yr = np.array(y.get("R", np.eye(3)), float); ye = np.abs(yr) @ ys
            if yc[2] + ye[2] / 2 < zb + .05 or yc[2] - ye[2] / 2 > zb + S[2]: continue
            FP.append((yc, ys / 2, yr))
    PTS = []
    for p in parts_of(o):
        pc = np.array(p["center"], float); ps = np.array(p["size"], float); pr = np.array(p.get("R", np.eye(3)), float)
        g = np.linspace(-.45, .45, 4); PTS += [pc + pr @ (np.array([a, b, c_]) * ps) for a in g for b in g for c_ in g]
    PTS = np.array(PTS)
    def ov(P):
        h = np.zeros(len(P), bool)
        for yc, yh, yr in FP: h |= np.all(np.abs((P - yc) @ yr) <= yh, axis=1)
        return float(h.mean())
    ov0, ov1 = ov(PTS), ov(xform(PTS, d, k))
    # ---- check 2: wearer standing inside (whole recording)
    cams = []
    for _, nm in WINS:
        sc = s if nm == W_ else json.load(open(f"{N}/{nm}/scene.json")); cams += [np.asarray(f["c2w"], float)[:3, 3] for f in sc["frames"]]
    cams = np.array(cams)
    def stand(dd, kk):
        ins = np.zeros(len(cams), bool)
        for p in parts_of(o):
            pc = xform(np.array(p["center"], float), dd, kk); pr = np.array(p.get("R", np.eye(3)), float); ps = newsize(p["size"], pr, kk)
            if ps[2] < .25: continue
            q = (cams - pc) @ pr; ins |= np.all(np.abs(q[:, :2]) <= np.maximum(ps[:2] / 2 - .10, .03), axis=1)
        return int((ins & (cams[:, 2] - zb >= 1.35)).sum())
    st0, st1 = stand(np.zeros(2), (1., 1.)), stand(d, k)
    def ppl(dd, kk):      # v8b (c2): standing people (people layer of this window) whose pelvis is inside the object footprint
        n_ = 0
        for hh in s["objects"]:
            if hh.get("kind") != "human" or hh.get("is_observer"): continue
            for fk, P_ in (hh.get("poses") or {}).items():
                J0 = np.asarray(P_, float)[0, :3]
                if J0[2] - zb < .75: continue
                for p in parts_of(o):
                    pc = xform(np.array(p["center"], float), dd, kk); pr = np.array(p.get("R", np.eye(3)), float); ps = newsize(p["size"], pr, kk)
                    if ps[2] < .25: continue
                    q = (J0 - pc) @ pr
                    if np.all(np.abs(q[:2]) <= np.maximum(ps[:2] / 2 - .05, .03)): n_ += 1; break
        return n_
    pp0, pp1 = ppl(np.zeros(2), (1., 1.)), ppl(d, k)
    log.update(overlap=[round(ov0, 3), round(ov1, 3)], stand=[st0, st1], people=[pp0, pp1])
    if ov1 > ov0 + .03 or ov1 > .15: act = "reject_overlap"
    elif st1 > st0: act = "reject_stand"
    elif pp1 > pp0: act = "reject_people"      # v8b: do not move furniture onto a standing person (Loc22 chairs, Loc34 chair)
if act is None:
    # ---- v8 check (c): no spreading into empty photo regions
    SC = 4; GW, GH = int(Wd / SC) + 1, int(Hd / SC) + 1
    def rbox(m, b, v):
        m[max(0, int(b[1] / SC)):max(0, int(np.ceil(b[3] / SC))), max(0, int(b[0] / SC)):max(0, int(np.ceil(b[2] / SC)))] = v
    g5 = np.linspace(-.5, .5, 6); DEN = []      # dense points of the parts: an object partly behind / beside the camera still projects
    for p_ in parts_of(o):
        pc = np.array(p_["center"], float); ps = np.array(p_["size"], float); pr = np.array(p_.get("R", np.eye(3)), float)
        DEN += [pc + pr @ (np.array([a_, b_, c_]) * ps) for a_ in g5 for b_ in g5 for c_ in g5]
    DEN = np.array(DEN); DEN1 = xform(DEN, d, k)
    def pbox(M, K, P):
        p = (np.linalg.inv(M) @ np.c_[P, np.ones(len(P))].T).T[:, :3]; p = p[p[:, 2] > .1]
        if len(p) == 0: return None
        uv = (K @ p.T).T; uv = uv[:, :2] / uv[:, 2:3]
        uv = uv[(uv[:, 0] > -Wd) & (uv[:, 0] < 2 * Wd) & (uv[:, 1] > -Hd) & (uv[:, 1] < 2 * Hd)]
        if len(uv) == 0: return None
        b = clipb(np.r_[uv.min(0), uv.max(0)]); return b if b[2] > b[0] and b[3] > b[1] else None
    def added_mask(M, K):
        A = pbox(M, K, DEN); B = pbox(M, K, DEN1)
        if B is None: return None
        m = np.zeros((GH, GW), bool); rbox(m, B, True)
        if A is not None: rbox(m, A, False)
        return m
    def cover(m, im):
        cv_ = np.zeros_like(m)
        for bb in ground(im): rbox(cv_, bb, True)
        return float((m & cv_).sum() / max(m.sum(), 1))
    covF = []
    for f in use:
        m = added_mask(f["M"], f["K"])
        if m is not None and m.sum() >= .01 * GW * GH: covF.append(round(cover(m, f["im"]), 2))
    hid = set(o.get("hide_frames") or []); wc = []
    for i in range(0, len(s["frames"]), 6):
        f = s["frames"][i]
        if int(f["frame"]) in hid: continue
        M = np.array(f["c2w"], float); K = np.array(f["K"], float); m = added_mask(M, K)
        if m is not None and m.sum() >= .01 * GW * GH: wc.append((int(m.sum()), i, m))
    covW = []
    for _, i, m in sorted(wc, key=lambda x: -x[0])[:3]:
        im = cv2.imread(s["frames"][i]["image"])
        if im is not None: covW.append(round(cover(m, im), 2))
    log["outside_cov"] = dict(fit=covF, win=covW)
    if (covF and np.median(covF) < .5) or (covW and np.median(covW) < .5): act = "reject_outside"
if act is None:
    # ---- check 3: qwen A/B on 3 frames
    rnk = sorted(range(len(use)), key=lambda q: -(T[(q,) + i0] - T[(q,) + tuple(j)]))
    sel = [use[q] for q in sorted(rnk[:3])]; votes = []; rnd = random.Random(OID + W_)
    for f in sel:
        A = clipb(proj(f["M"], f["K"], COR)); B = clipb(proj(f["M"], f["K"], xform(COR, d, k)))
        sw = rnd.random() < .5; c1, c2 = ((B, A) if sw else (A, B))
        im = f["im"].copy(); cv2.rectangle(im, tuple(int(v) for v in c1[:2]), tuple(int(v) for v in c1[2:]), (255, 80, 0), 2)
        cv2.rectangle(im, tuple(int(v) for v in c2[:2]), tuple(int(v) for v in c2[2:]), (0, 200, 0), 2)
        q = (f"图中有两个框：蓝框和绿框，都是想框住照片里的那件{WORD}。哪个框更贴合这件{WORD}的实际边缘（左右上下边都要比较）？"
             '只输出一行JSON：{"answer": "蓝框|绿框|差不多|都不对", "evidence": "一句话"}')
        txt = qwen([im], q, 150); mm = re.search(r"\{.*\}", txt, re.S)
        try: a = str(json.loads(mm.group(0)).get("answer", "")).strip()
        except Exception: a = ""
        v = {"蓝框": "B" if sw else "A", "绿框": "A" if sw else "B"}.get(a, a)      # B = new box
        votes.append(v); cv2.imwrite(f"{OUT}/img/{W_}_{OID}_ab_{round(f['t'], 1)}_{'new_blue' if sw else 'new_green'}.jpg", im)
    log["ab"] = votes
    if sum(v == "B" for v in votes) < 2 or "A" in votes: act = "reject_ab"
    else: act = "fit"
log["act"] = act
if act == "fit" and not DRY:
    for x in s["objects"]:
        if x is o or x.get("shell_of") == OID:
            for y in x.get("boxes", []):
                if "center" in y and y.get("frame", -1) == -1:
                    y["center"] = xform(y["center"], d, k).tolist(); y["size"] = newsize(y["size"], y.get("R", np.eye(3)), k).tolist()
            for y in (x.get("parts") or []):
                if "center" in y:
                    y["center"] = xform(y["center"], d, k).tolist(); y["size"] = newsize(y["size"], y.get("R", np.eye(3)), k).tolist()
    try: s["post"].setdefault("furnfit", []).append(dict(obj=OID, dx=float(d[0]), dy=float(d[1]), k=list(k), tool="furnfit5"))
    except Exception: s["post_furnfit"] = dict(obj=OID, dx=float(d[0]), dy=float(d[1]), k=list(k), tool="furnfit5")
    json.dump(s, open(f"{OUT}/{W_}.json", "w"))
json.dump(log, open(f"{OUT}/{W_}_{OID}.log.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k_: v for k_, v in log.items() if k_ not in ("frames",)}, ensure_ascii=False))

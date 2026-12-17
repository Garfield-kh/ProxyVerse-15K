"""(full_v40 copy: only cache read/write made safe for parallel lanes; logic unchanged)
absent3d.py WINDOW OBJ_ID OUTDIR [CACHE]  (small test, production untouched)
Class: borrowed movable floor furniture that is NOT in this recording (whole-home start copied it from another recording).
Two independent qwen3.8 signals must agree, on frames from the WHOLE recording where the spot is in view and not hidden (same frame
selection as furnfit2: >= 85 % of the parts' 2D box inside the image, 1-5.5 m, >= 2.5 % of the image, >= 60 % of part samples visible past
other static parts and the wearer's hand/phone boxes; up to 12 frames spread in time):
 (a) unbiased grounding 'find every <thing>' on the full photo: per frame match (a box with IoU >= .25 with our projection), near (.05-.25)
     or none (< .05);
 (b) absent2's yes/no question with the yellow box (full + context crop) on up to 4 'none' frames.
Hide (all frames of this window, object + shell pieces) only if: >= 5 graded frames, views >= 10 deg apart, 0 match, <= 1 near, and
(b) gives >= 3 legal answers, all 'no'.  Otherwise keep (logged: keep_match / keep_near / keep_votes / few_frames / narrow_views).
v3b: frames where SAM person boxes cover >= 20 % of our box are dropped (Loc10 stool under a sitting person).
v3d: furniture word from a specific category first, generic "seat" uses the id word (Loc10 v_table_25 is a stool).
No walk-through requirement (walk-through alone is unsafe: the wearer sits/kneels on sofas that are really there -- Loc04/21/25/38)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
import sys, os, re, json, time, glob, base64, hashlib, random, urllib.request, numpy as np, cv2
W_, OID, OUT = sys.argv[1:4]; CACHE = sys.argv[4] if len(sys.argv) > 4 else OUT + "/cache"
os.makedirs(OUT + "/img", exist_ok=True); os.makedirs(CACHE, exist_ok=True)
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
    cf = f"{CACHE}/{key}.txt"
    if os.path.exists(cf):      # full_v40: a half-written / bad cache file is a miss (110 lanes share the cache)
        try: return open(cf, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError): pass
    body = dict(model="qwen3.8", temperature=0, max_tokens=mt, chat_template_kwargs=dict(enable_thinking=False),
                messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64(i)}} for i in imgs] + [{"type": "text", "text": text}]}])
    for k in range(3):
        try:
            txt = json.loads(urllib.request.urlopen(urllib.request.Request(QW, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=180).read())["choices"][0]["message"]["content"]
            tmp = f"{cf}.{os.getpid()}.tmp"; open(tmp, "w", encoding="utf-8").write(txt); os.replace(tmp, cf); return txt      # full_v40: atomic write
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
pick = [cand[int(round(k))] for k in np.linspace(0, len(cand) - 1, min(12, len(cand)))] if cand else []
A4 = ["有", "没有", "被挡住", "看不清"]
def ask(imgs):
    w = WORD
    q = (f"黄框标出的是地面上的一块位置。这个位置现在有没有一件{w}（真实的家具，不是画、屏幕或镜子里的）？只看黄框范围；家具被人或别的东西挡住看不到答被挡住。"
         '只输出一行JSON：{"answer": "有|没有|被挡住|看不清", "evidence": "一句话"}')
    txt = qwen(imgs, q, 150); m = re.search(r"\{.*\}", txt, re.S)
    try: a = str(json.loads(m.group(0)).get("answer", "")).strip()
    except Exception: a = ""
    return a if a in A4 else None
grades = []; nonef = []
for fr in pick:
    im = cv2.imread(fr["img"])
    if im is None: continue
    bxs = ground(im); pb = clipb(proj(fr["M"], fr["K"], COR))
    best_ = max([iou(pb, b) for b in bxs] + [0.])
    g = "match" if best_ >= .25 else ("near" if best_ >= .05 else "none"); grades.append(g); fr["pb"] = pb
    if g == "none": nonef.append(fr)
    vis = im.copy(); cv2.rectangle(vis, tuple(int(v) for v in pb[:2]), tuple(int(v) for v in pb[2:]), (0, 0, 255), 2)
    for b in bxs: cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 230, 255), 2)
    cv2.imwrite(f"{OUT}/img/{W_}_{OID}_{round(fr['t'], 1)}_{g}.jpg", vis)
    log.setdefault("frames", []).append(dict(t=round(fr["t"], 1), nb=len(bxs), iou=round(best_, 3), g=g))
def view_spread(F):
    dirs = [(C - f["cam"])[:2] / (np.linalg.norm((C - f["cam"])[:2]) + 1e-9) for f in F]
    return max([np.degrees(np.arccos(np.clip(a @ b, -1, 1))) for a in dirs for b in dirs] + [0])
nm_ = sum(g == "match" for g in grades); nn = sum(g == "near" for g in grades); log.update(graded=len(grades), match=nm_, near=nn, none=len(nonef))
act = None
if len(grades) < 5: act = "few_frames"
elif view_spread(pick) < 10 and len(grades) < 6: act = "narrow_views"      # v3d: absence needs no triangulation; one standpoint ok with >= 6 frames
elif nm_ > 0: act = "keep_match"
elif nn > 1: act = "keep_near"
else:
    sel = [nonef[int(round(k))] for k in np.linspace(0, len(nonef) - 1, min(4, len(nonef)))]; votes = []
    for fr in sel:
        im = cv2.imread(fr["img"]); x0, y0, x1, y1 = [int(v) for v in fr["pb"]]; full = im.copy(); cv2.rectangle(full, (x0, y0), (x1, y1), (0, 230, 255), 3)
        mx, my = int(.4 * (x1 - x0)) + 10, int(.4 * (y1 - y0)) + 10; crop = full[max(0, y0 - my):min(Hd, y1 + my), max(0, x0 - mx):min(Wd, x1 + mx)]
        votes.append(ask([full, crop]))
    log["votes"] = votes; leg = [v for v in votes if v in ("有", "没有")]
    act = "hide" if len(leg) >= 3 and all(v == "没有" for v in leg) else "keep_votes"
log["act"] = act
if act == "hide":
    fr_all = [int(f["frame"]) for f in s["frames"]]
    for q in s["objects"]:
        if q is o or q.get("shell_of") == OID: q["hide_frames"] = sorted(set(q.get("hide_frames") or []) | set(fr_all))
    try: s["post"].setdefault("absent3", []).append(OID)
    except Exception: s["post_absent3"] = OID
    json.dump(s, open(f"{OUT}/{W_}.json", "w"))
json.dump(log, open(f"{OUT}/{W_}_{OID}.log.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k_: v for k_, v in log.items() if k_ not in ("frames",)}, ensure_ascii=False))

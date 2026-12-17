"""reloc2.py WINDOW OBJ_ID OUTDIR  changes vs reloc.py:
 a. qwen boxes cached per prompt (OUT/cache), every box logged with its reject reason, rejected boxes drawn red.
 b. (tried, dropped in v2.2) skipping boxes cut by the image bottom: lost the verified Loc16 ottoman; reloc.py's 'behind' check already
    removes the close-up sofa boxes (Loc43).
 c. instance check by footprint: candidate footprint overlapping >= 25 % with ANOTHER object of the same group (sofa group = sofa/couch/
    seat/big chair; ottoman its own group since v2.3: an ottoman pushed against the sofa is normal, Loc16) -> qwen boxed that one (Loc49: brown leather sofa taken for the blue sofa) -> dropped.
 d. word: 'chair' with footprint side >= 1.2 m asks for sofa; colour words in the id (blue, brown, leather...) go into the prompt.
 e. consensus also needs >= 50 % of the frames that kept any candidate (Loc44: 6 dining chairs, candidates everywhere).
 f. (tried, dropped in v2.2) truncation-tolerant width check: same width/behind check as reloc.py.
--- original header ---
reloc.py WINDOW OBJ_ID OUTDIR  move a borrowed movable large object to where the
photos show it in this recording (batch finding: 94 recordings where the whole-home start copied a sofa / ottoman / table from another
recording to a spot the wearer stands in; Loc16 ottoman, Loc22 blue ottoman are 1-1.5 m off).
1. 12 frames over the window: qwen3.8 grounding "find every <thing>" (bbox_2d 0-1000, lentH.ground wording).
2. Each box: ray through the bottom-centre pixel hits the object's floor plane -> nearest-edge point; centre = point + half the smaller
   footprint side along the horizontal view ray. Kept if the object's projected width at that spot is .5-2x the box width and the point is
   > .5 m from every OTHER scene object of the same kind (those boxes are the other instances).
3. Cluster (.35 m): largest cluster with >= 3 different frames -> new xy = median. Rotation unchanged.
4. Checks: shift >= .3 m; at the new spot the wearer never stands in its footprint (camera >= 1.35 m above its bottom), footprint overlap with
   other floor furniture < 20 %. Else no change. Applied to the object and its shell pieces (boxes + parts) for the window."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
import sys, os, re, json, time, base64, urllib.request, numpy as np, cv2
W_, OID, OUT = sys.argv[1:4]; os.makedirs(OUT + "/img", exist_ok=True); os.makedirs(OUT + "/cache", exist_ok=True)
N = (V2B_HV + "/e42w/n6f"); QW = (V2B_QWEN_BASE + "/v1/chat/completions")
s = json.load(open(os.environ.get("INTEG_IN") or f"{N}/{W_}/scene.json")); FR = s["frames"]; Wd, Hd = s["width"], s["height"]
o = [x for x in s["objects"] if x["id"] == OID][0]; b0 = [x for x in o["boxes"] if x.get("frame", -1) == -1][0]
C = np.array(b0["center"], float); S = np.array(b0["size"], float); R = np.array(b0.get("R", np.eye(3)), float); zb = C[2] - S[2] / 2
def kind(x):
    c = (str(x.get("category", "")) + " " + x["id"]).lower()
    for k, v in (("ottoman", "脚凳、软凳或方形大坐墩"), ("sofa", "沙发"), ("couch", "沙发"), ("table", "桌子或茶几"), ("desk", "书桌"),
                 ("bed", "床"), ("stool", "凳子"), ("chair", "椅子"), ("bench", "长凳"), ("seat", "沙发、软凳或椅子")):
        if k in c: return k, v
    return "other", "家具"
K0, WORD = kind(o)
if K0 in ("chair", "seat") and max(S[0], S[1]) >= 1.2: K0, WORD = "sofa", "沙发"          # d (Loc14 v_chair_6 2.45 m)
COL = [v for k, v in (("blue", "蓝色"), ("brown", "棕色"), ("leather", "皮"), ("grey", "灰色"), ("gray", "灰色"), ("white", "白色"),
       ("black", "黑色"), ("red", "红色"), ("green", "绿色"), ("beige", "米色"), ("yellow", "黄色")) if k in OID.lower()]
if COL: WORD = "".join(COL) + "的" + WORD
def grp(x):
    k = kind(x)[0]; bx = [y for y in x.get("boxes", []) if y.get("frame", -1) == -1]
    if k in ("chair", "seat") and bx and max(bx[0]["size"][:2]) >= 1.2: k = "sofa"
    return {"couch": "sofa", "seat": "sofa", "desk": "table"}.get(k, k)
G = grp(o)
def b64(im): return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
def ground(im):
    t = f'找出照片中所有落地摆放的{WORD}（真实家具，不是画、屏幕或镜子里的）。只输出JSON列表：[{{"bbox_2d":[x1,y1,x2,y2],"label":"..."}}]，没有就输出[]。'
    body = dict(model="qwen3.8", temperature=0, max_tokens=500, chat_template_kwargs=dict(enable_thinking=False),
                messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64(im)}}, {"type": "text", "text": t}]}])
    for k in range(3):
        try:
            txt = json.loads(urllib.request.urlopen(urllib.request.Request(QW, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=180).read())["choices"][0]["message"]["content"]
            m = re.search(r"\[.*\]", txt, re.S); L = json.loads(m.group(0)) if m else []; out = []
            for x in L:
                bb = [float(v) for v in x["bbox_2d"]]; bb = [bb[0] * Wd / 1000, bb[1] * Hd / 1000, bb[2] * Wd / 1000, bb[3] * Hd / 1000]
                if bb[2] > bb[0] + 3 and bb[3] > bb[1] + 3: out.append(bb)
            return out[:8]
        except Exception: time.sleep(4)
    return []
others = []; others_id = []; others_fp = []
for x in s["objects"]:
    if x is o or x.get("kind") != "static" or grp(x) != G: continue
    bx = [y for y in x.get("boxes", []) if y.get("frame", -1) == -1]
    if bx: others.append(np.array(bx[0]["center"], float)); others_id.append(x["id"]); others_fp.extend((x["id"], y) for y in (x.get("parts") or bx) if "center" in y and abs(y["center"][2] - C[2]) < 1.0)
G1 = np.array([(R @ np.array([a, b_, 0]))[:2] for a in np.linspace(-S[0] / 2, S[0] / 2, 7) for b_ in np.linspace(-S[1] / 2, S[1] / 2, 7)])
def same_ov(xy):      # c: share of the candidate footprint covered by other same-group objects
    g = xy + G1; hit = np.zeros(len(g), bool); who = None
    for oid, y in others_fp:
        qq = np.c_[g - np.asarray(y["center"], float)[:2], np.zeros(len(g))] @ np.asarray(y.get("R", np.eye(3)), float)
        h = np.all(np.abs(qq[:, :2]) <= np.asarray(y["size"], float)[:2] / 2, axis=1)
        if h.any() and who is None: who = oid
        hit |= h
    return float(hit.mean()), who
cands = []; log = dict(w=W_, obj=OID, word=WORD, size=np.round(S, 2).tolist(), frames=[])
for i in np.linspace(0, len(FR) - 1, 12).astype(int):
    fr = FR[i]; M = np.array(fr["c2w"], float); K = np.array(fr["K"], float); cam = M[:3, 3]; im = cv2.imread(fr["image"])
    if im is None: continue
    import hashlib; cf = f"{OUT}/cache/{W_}_{OID}_{i}_{hashlib.md5(WORD.encode()).hexdigest()[:6]}.json"      # rl2: cache qwen boxes so re-runs only change geometry
    if os.path.exists(cf): boxes = json.load(open(cf))
    else: boxes = ground(im); json.dump(boxes, open(cf, "w"))
    kept = []; why = []
    for bb in boxes:
        def rej(r):
            why.append(r); cv2.rectangle(im, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (0, 0, 255), 3)
            cv2.putText(im, r, (int(bb[0]) + 4, int(bb[1]) + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        u, v = (bb[0] + bb[2]) / 2, bb[3]; d = M[:3, :3] @ np.linalg.solve(K, np.array([u, v, 1.]))
        if d[2] >= -1e-3: rej("up_ray"); continue
        t = (zb - cam[2]) / d[2]; P = cam + t * d
        if t <= 0 or t > 8: rej(f"far{t:.1f}"); continue
        hv = (P - cam)[:2]; hv /= np.linalg.norm(hv) + 1e-9; Cn = P.copy(); Cn[:2] += hv * min(S[0], S[1]) / 2; Cn[2] = C[2]
        cor = np.array([Cn + R @ (np.array([x, y, z]) * S / 2) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        p = (np.linalg.inv(M) @ np.c_[cor, np.ones(8)].T).T[:, :3]
        if p[:, 2].min() <= .1: rej("behind"); continue
        uv = (K @ p.T).T; uv = uv[:, :2] / uv[:, 2:3]; pw = uv[:, 0].max() - uv[:, 0].min(); r_ = pw / max(bb[2] - bb[0], 1)
        if not (.5 <= r_ <= 2.0): rej(f"w{r_:.2f}"); continue
        near = [(round(float(np.linalg.norm((Cn - oc)[:2])), 2), oid) for oc, oid in zip(others, others_id) if np.linalg.norm((Cn - oc)[:2]) < .5]
        if near: rej(f"other:{near[0][1]}"); continue
        so, who = same_ov(Cn[:2])
        if so >= .25: rej(f"otherfp:{who}"); continue
        why.append("kept")
        kept.append(Cn[:2].tolist()); cands.append((int(i), Cn[:2]))
        cv2.rectangle(im, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (0, 230, 255), 3)
    cv2.imwrite(f"{OUT}/img/{W_}_{OID}_{i}.jpg", im); log["frames"].append(dict(i=int(i), boxes=len(boxes), why=why, kept=[[round(a, 2) for a in k] for k in kept]))
best = []
for _, p in cands:
    cl = [(i, q) for i, q in cands if np.linalg.norm(q - p) <= .35]
    if len(set(i for i, _ in cl)) > len(set(i for i, _ in best)): best = cl
nf = len(set(i for i, _ in best)); log["cluster_frames"] = nf
nk = len(set(i for i, _ in cands)); log["cand_frames"] = nk
if nf < 3: log["act"] = "no_consensus"
elif nf < .5 * nk: log["act"] = "ambiguous"      # e
else:
    new = np.median(np.array([q for _, q in best]), 0)
    FP = []      # footprints (part level, >= .2 m tall) of the other floor furniture
    for x in s["objects"]:
        c_ = (str(x.get("category", "")) + " " + x["id"]).lower()
        if x is o or x.get("kind") != "static" or "rug" in c_: continue
        if not any(k in c_ for k in ("sofa", "couch", "table", "desk", "bed", "chair", "seat", "ottoman", "cabinet", "stool", "bench")): continue
        for y in (x.get("parts") or [y for y in x.get("boxes", []) if y.get("frame", -1) == -1]):
            yc = np.asarray(y.get("center", [0, 0, -1e9]), float); ye = np.abs(np.asarray(y.get("R", np.eye(3)), float)) @ np.asarray(y.get("size", [0, 0, 0]), float)
            if abs(yc[2] - C[2]) > (ye[2] + S[2]) / 2: continue      # v4: other floors (Loc16: the upstairs bed counted)
            if "center" in y and np.asarray(y["size"], float)[2] >= .2: FP.append((np.array(y["center"], float), np.array(y["size"], float), np.array(y.get("R", np.eye(3)), float)))
    G0 = np.array([(R @ np.array([a, b_, 0]))[:2] for a in np.linspace(-S[0] / 2, S[0] / 2, 7) for b_ in np.linspace(-S[1] / 2, S[1] / 2, 7)])
    def overlap(xy):
        g = xy + G0; hit = np.zeros(len(g), bool)
        for oc, os_, orr in FP:
            qq = np.c_[g - oc[:2], np.zeros(len(g))] @ orr; hit |= np.all(np.abs(qq[:, :2]) <= os_[:2] / 2, axis=1)
        return float(hit.mean())
    ov0 = overlap(new); best_xy = new; ov = ov0
    if ov0 >= .1:      # v3: the bottom-edge estimate is ~.3 m off (Loc16 ottoman against the sofa) -> nearest spot within .4 m with overlap < .1
        cand = sorted([(np.hypot(dx, dy), dx, dy) for dx in np.arange(-.4, .41, .05) for dy in np.arange(-.4, .41, .05)])
        for _, dx, dy in cand:
            ov_ = overlap(new + [dx, dy])
            if ov_ < .1: best_xy = new + np.array([dx, dy]); ov = ov_; break
    log["overlap_at_cluster"] = round(ov0, 2); log["refine"] = np.round(best_xy - new, 2).tolist()
    dv = np.r_[best_xy - C[:2], 0.]; log["shift"] = np.round(dv[:2], 2).tolist(); Cn = C + dv
    cams = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in FR]); q = (cams - Cn) @ R
    stand = int((np.all(np.abs(q[:, :2]) <= np.maximum(S[:2] / 2 - .10, .03), axis=1) & (cams[:, 2] - zb >= 1.35)).sum())
    log.update(stand_frames_new=stand, furn_overlap_new=round(ov, 2))
    if np.linalg.norm(dv) < .3: log["act"] = "already_there"
    elif stand > 0 or ov >= .2: log["act"] = "reject_checks"
    else:
        for x in s["objects"]:
            if x is o or x.get("shell_of") == OID:
                for y in x.get("boxes", []) + (x.get("parts") or []):
                    if "center" in y: y["center"] = (np.asarray(y["center"], float) + dv).tolist()
        log["act"] = "move"; json.dump(s, open(f"{OUT}/{W_}.json", "w"))
json.dump(log, open(f"{OUT}/{W_}_{OID}.log.json", "w"), ensure_ascii=False, indent=1); print(json.dumps({k: v for k, v in log.items() if k != "frames"}, ensure_ascii=False))

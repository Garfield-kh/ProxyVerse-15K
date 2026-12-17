"""absent2.py WINDOW OUTDIR [OBJ_ID ...]  hide a borrowed movable large object only when BOTH say it is not there:
 (a) walkthru4: the moving, standing wearer is inside its parts on >= 15 frames (path >= .5 m, or height >= 1.5 m and path >= .2 m);
 (b) bigabs4: qwen on the visible frames gives >= 3 legal votes, all 'no'.
v2: vote frames come from the WHOLE recording (all windows share one world frame and the object pose; checked Loc40/48/49),
nearest in time first, since in the window where the wearer walks through it the object is behind / under the camera on every frame
(v1: 18 of 20 'keep_unseen'). Only windows whose copy of the object sits at the same pose (< 5 cm) are used; occluders per window.
Walked-through but qwen says 'yes' -> keep_present; no visible frame -> keep_unseen; too few legal votes -> keep_unclear. Objects the
wearer does not walk through are not asked at all. Optional OBJ_IDs restrict to those objects. Production untouched.
--- bigabs4 header ---
bigabs4.py WINDOW OUTDIR  borrowed large furniture that is not there in this
recording (checker: 'foreground has a big orange round table / blue sofa block / white tall block, the photo shows only rug'). Candidates:
static objects whose evidence says 'movable' (copied by the whole-home start from another recording), footprint >= .2 m2, height .25-1.5 m.
Per candidate: up to 4 frames where its projected box is fully inside the image, centre 1.0-4.5 m away, box >= 4% of the image, spread
over the window; full frame with a yellow box + context crop; qwen small question 'is there a <thing> at the yellow box?'.
Decision: >= 3 legal answers (not blocked / unclear) and all 'no' -> hide the object (and its shell pieces) for the whole window.
v2: frames also need >= 60% of 15 sample points on the object visible from the camera (segment not crossing any
other static part / wall; floor, ceiling, rugs excluded) -- v1 asked about chairs hidden behind the table and a table behind a wall
(Loc13 / Loc26 / Loc25: qwen saw only the table / wall and answered 'no').
Writes OUTDIR/WINDOW.json (only if changed), .log.json and the question images."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
import sys, os, re, json, time, base64, urllib.request, numpy as np, cv2
W_, OUT = sys.argv[1:3]; ONLY = set(sys.argv[3:]); os.makedirs(OUT + "/img", exist_ok=True)
N = (V2B_HV + "/e42w/n6f"); QW = (V2B_QWEN_BASE + "/v1/chat/completions")
A = ["有", "没有", "被挡住", "看不清"]
def word(o):
    c = (str(o.get("category", "")) + " " + o["id"]).lower()
    for k, v in (("ottoman", "脚凳或软凳"), ("sofa", "沙发"), ("couch", "沙发"), ("bed", "床"), ("table", "桌子或茶几"), ("desk", "书桌"),
                 ("chair", "椅子"), ("seat", "沙发、椅子或凳子"), ("bench", "长凳")):
        if k in c: return v
    return "家具"
def b64(im): return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
def ask(imgs, w):
    q = (f"黄框标出的是地面上的一块位置。这个位置现在有没有一件{w}（真实的家具，不是画、屏幕或镜子里的）？只看黄框范围；家具被人或别的东西挡住看不到答被挡住。"
         '只输出一行JSON：{"answer": "有|没有|被挡住|看不清", "evidence": "一句话"}')
    body = dict(model="qwen3.8", temperature=0, max_tokens=150, chat_template_kwargs=dict(enable_thinking=False),
                messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64(i)}} for i in imgs] + [{"type": "text", "text": q}]}])
    for k in range(3):
        try:
            s = json.loads(urllib.request.urlopen(urllib.request.Request(QW, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=180).read())["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", s, re.S); a = str(json.loads(m.group(0)).get("answer", "")).strip() if m else ""
            return a if a in A else None
        except Exception: time.sleep(5)
    return None
s = json.load(open(os.environ.get("INTEG_IN") or f"{N}/{W_}/scene.json")); FR = s["frames"]; Wd, Hd = s["width"], s["height"]; log = []; changed = False
CAMS = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in FR])
def walk4(o, b):      # = walkthru4 per object
    C = np.array(b["center"], float); S = np.array(b["size"], float); top = C[2] + S[2] / 2; inside = np.zeros(len(CAMS), bool)
    for pp in (o.get("parts") or [b]):
        pC = np.array(pp["center"], float); pS = np.array(pp["size"], float); pR = np.array(pp.get("R", np.eye(3)), float)
        if pS[2] < .25: continue
        q = (CAMS - pC) @ pR; inside |= np.all(np.abs(q[:, :2]) <= np.maximum(pS[:2] / 2 - .10, .03), axis=1)
    inside &= (CAMS[:, 2] - (C[2] - S[2] / 2) >= 1.35) & (CAMS[:, 2] - top < 1.6)
    n = int(inside.sum())
    if n < 15: return dict(n=n, ok=False)
    ii = np.flatnonzero(inside); xy = CAMS[ii[::15], :2]
    if (len(ii) - 1) % 15: xy = np.vstack([xy, CAMS[ii[-1], :2]])
    path = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()); hmed = float(np.median(CAMS[ii, 2] - (C[2] - S[2] / 2)))
    return dict(n=n, path=round(path, 2), hmed=round(hmed, 2), ok=bool(path >= .5 or (hmed >= 1.5 and path >= .2)))
OCC = []
for q in s["objects"]:
    c = (str(q.get("category", "")) + " " + q["id"]).lower()
    if q.get("kind") in ("human", "dynamic") or any(x in c for x in ("floor", "ceiling", "rug", "mat")): continue
    for p in (q.get("parts") or [x for x in q.get("boxes", []) if x.get("frame", -1) == -1]):
        if "center" in p: OCC.append((q["id"], np.array(p["center"], float), np.array(p["size"], float) / 2, np.array(p.get("R", np.eye(3)), float)))
OC = np.array([x[1] for x in OCC]); OS = np.array([x[2] for x in OCC]); OR = np.array([x[3] for x in OCC]); OID = np.array([x[0] for x in OCC])
HB = {}      # v2b: people occlude too (Loc26: the chair a person sits on, qwen sees the person) -> per-frame human body boxes
for q in s["objects"]:      # v4: wearer hand / forearm / phone (kind dynamic, per-frame boxes) occlude too (ba5: Loc04 / Loc14 boxes on the phone)
    if q.get("kind") not in ("human", "dynamic"): continue
    for x in q.get("boxes", []):
        if x.get("frame", -1) >= 0: HB.setdefault(int(x["frame"]), []).append((np.array(x["center"], float), np.array(x["size"], float) / 2 * 1.1))
def hbox(sc):
    H = {}
    for q in sc["objects"]:
        if q.get("kind") not in ("human", "dynamic"): continue
        for x in q.get("boxes", []):
            if x.get("frame", -1) >= 0: H.setdefault(int(x["frame"]), []).append((np.array(x["center"], float), np.array(x["size"], float) / 2 * 1.1))
    return H
import glob
BASE = W_.rsplit("_", 2)[0]; T0, T1 = [int(v) for v in W_.rsplit("_", 2)[1:]]; WINS = []      # v2: (name, start, scene) of the recording
for pth in glob.glob(f"{N}/{BASE}_*_*/scene.json"):
    nm = pth.split("/")[-2]; a, b_ = [int(v) for v in nm.rsplit("_", 2)[1:]]; WINS.append((nm, a, b_))
WINS.sort(key=lambda x: (max(0, x[1] - T1, T0 - x[2]), x[1])); _SC = {}
def scene_of(nm):
    if nm not in _SC:
        sc = s if nm == W_ else json.load(open(f"{N}/{nm}/scene.json")); _SC[nm] = (sc, hbox(sc))
    return _SC[nm]
def visible(cam, pts, own, fr=None, HB=HB):
    """fraction of points whose segment from cam is not blocked by another static part or a person on frame fr (slab test)"""
    m = OID != own; c, h, R = OC[m], OS[m], OR[m]; vis = 0
    hb = HB.get(fr, [])
    if hb: c = np.vstack([c, [x[0] for x in hb]]); h = np.vstack([h, [x[1] for x in hb]]); R = np.concatenate([R, np.repeat(np.eye(3)[None], len(hb), 0)])
    for p in pts:
        o = np.einsum("fi,fij->fj", cam - c, R); d = np.einsum("i,fij->fj", p - cam, R); d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        t1 = (-h - o) / d; t2 = (h - o) / d; tn = np.minimum(t1, t2).max(1); tf = np.maximum(t1, t2).min(1)
        vis += not np.any((tn <= tf) & (tf > .02) & (tn < .97))
    return vis / len(pts)
for o in s["objects"]:
    if o.get("kind") != "static" or "movable" not in str(o.get("evidence", "")): continue
    b = [x for x in o.get("boxes", []) if x.get("frame", -1) == -1]
    if not b: continue
    if ONLY and o["id"] not in ONLY: continue
    C = np.array(b[0]["center"], float); S = np.array(b[0]["size"], float); R = np.array(b[0].get("R", np.eye(3)), float)
    if S[0] * S[1] < .25 or S[2] > 1.3 or S[2] < .3 or "foundation" in str(o.get("category")): continue      # walkthru gate
    wk = walk4(o, b[0])
    if not wk["ok"]: continue
    cc = (str(o.get("category", "")) + " " + o["id"]).lower()
    if S[0] * S[1] < .2 or not (.25 <= S[2] <= 1.5) or "rug" in cc: continue
    if not any(x in cc for x in ("sofa", "couch", "seat", "chair", "stool", "table", "ottoman", "bed", "desk", "bench")) or \
       any(x in cc for x in ("lamp", "pendant", "chandelier", "light", "tv", "television", "display", "fan", "screen")):
        rec = dict(id=o["id"], cat=o.get("category"), walk=wk, act="skip_cat"); log.append(rec); print(json.dumps(rec, ensure_ascii=False), flush=True); continue
    cor = np.array([C + R @ (np.array([x, y, z]) * S / 2) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    good = []
    for nm, a0, a1 in WINS:
        if len(good) >= 12: break
        sc, hbw = scene_of(nm); oo = [x for x in sc["objects"] if x["id"] == o["id"]]
        bb_ = [x for x in oo[0].get("boxes", []) if x.get("frame", -1) == -1] if oo else []
        if not bb_ or np.linalg.norm(np.array(bb_[0]["center"], float) - C) > .05: continue
        FRw = sc["frames"]
        for i in range(0, len(FRw), 6):
          M = np.array(FRw[i]["c2w"], float); K = np.array(FRw[i]["K"], float); p = (np.linalg.inv(M) @ np.c_[cor, np.ones(8)].T).T[:, :3]
          if p[:, 2].min() <= .3: continue
          d = float(np.linalg.norm(C - M[:3, 3]))
          if not (1.0 <= d <= 4.5): continue
          uv = (K @ p.T).T; uv = uv[:, :2] / uv[:, 2:3]; lo, hi = uv.min(0), uv.max(0)
          if lo[0] < 0 or lo[1] < 0 or hi[0] >= Wd or hi[1] >= Hd or (hi - lo).prod() < .04 * Wd * Hd: continue
          smp = [C + R @ (np.array([x, y, z]) * S / 2 * .9) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (0, 1) if (x, y) != (0, 0) or z == 1][:15]
          if visible(M[:3, 3], smp, o["id"], int(FRw[i]["frame"]), hbw) < .6: continue
          good.append(((nm, i), lo, hi))
    if False:
      for i in []:
        M = np.array(FR[i]["c2w"], float); K = np.array(FR[i]["K"], float); p = (np.linalg.inv(M) @ np.c_[cor, np.ones(8)].T).T[:, :3]
        if p[:, 2].min() <= .3: continue
        d = float(np.linalg.norm(C - M[:3, 3]))
        if not (1.0 <= d <= 4.5): continue
        uv = (K @ p.T).T; uv = uv[:, :2] / uv[:, 2:3]; lo, hi = uv.min(0), uv.max(0)
        if lo[0] < 0 or lo[1] < 0 or hi[0] >= Wd or hi[1] >= Hd or (hi - lo).prod() < .04 * Wd * Hd: continue
        smp = [C + R @ (np.array([x, y, z]) * S / 2 * .9) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (0, 1) if (x, y) != (0, 0) or z == 1][:15]
        if visible(M[:3, 3], smp, o["id"], int(FR[i]["frame"])) < .6: continue
        good.append((i, lo, hi))
    if not good:
        rec = dict(id=o["id"], cat=o.get("category"), walk=wk, act="keep_unseen"); log.append(rec); print(json.dumps(rec, ensure_ascii=False), flush=True); continue
    good.sort(key=lambda g: (int(g[0][0].rsplit("_", 2)[1]), g[0][1]))      # time order over the nearest windows
    pick = [good[int(round(k))] for k in np.linspace(0, len(good) - 1, min(4, len(good)))]
    votes = []; w = word(o)
    for (nm, i), lo, hi in pick:
        im = cv2.imread(scene_of(nm)[0]["frames"][i]["image"])
        if im is None: continue
        x0, y0 = [int(v) for v in lo]; x1, y1 = [int(v) for v in hi]; full = im.copy(); cv2.rectangle(full, (x0, y0), (x1, y1), (0, 230, 255), 3)
        mx, my = int(.4 * (x1 - x0)) + 10, int(.4 * (y1 - y0)) + 10; crop = full[max(0, y0 - my):min(Hd, y1 + my), max(0, x0 - mx):min(Wd, x1 + mx)]
        cv2.imwrite(f"{OUT}/img/{W_}_{o['id']}_{nm.rsplit('_', 2)[1]}s_{i}.jpg", full); votes.append(ask([full, crop], w))
    leg = [v for v in votes if v in ("有", "没有")]
    rec = dict(id=o["id"], cat=o.get("category"), word=w, size=np.round(S, 2).tolist(), frames=[f"{p_[0][0].rsplit('_', 2)[1]}s+{p_[0][1]}" for p_ in pick], votes=votes, walk=wk)
    if len(leg) >= 3 and all(v == "没有" for v in leg):
        fr_all = [int(f["frame"]) for f in FR]
        for q in s["objects"]:
            if q is o or q.get("shell_of") == o["id"]: q["hide_frames"] = sorted(set(q.get("hide_frames") or []) | set(fr_all))
        rec["act"] = "hide"; changed = True
    else: rec["act"] = "keep_present" if "有" in leg else "keep_unclear"
    log.append(rec); print(json.dumps(rec, ensure_ascii=False), flush=True)
if changed: json.dump(s, open(f"{OUT}/{W_}.json", "w"))
json.dump(log, open(f"{OUT}/{W_}.log.json", "w"), ensure_ascii=False, indent=1)

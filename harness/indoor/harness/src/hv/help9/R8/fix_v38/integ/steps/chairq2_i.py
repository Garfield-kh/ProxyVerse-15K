"""chairq.py WINDOW OUTDIR  Qwen small question "chair with a backrest or backless
stool / ottoman?" for every chair-category object in view (checker class: Loc08 low ottoman with bags built as a blue chair, 5 recordings).
Per object: up to 3 frames where its projected box lies fully inside the image, centre 0.8-3.5 m away, spread over the window; full frame
with a yellow box + context crop. Decision: 3 legal answers all 'stool/ottoman' -> replace the parts by one box (same footprint, height
.45, on the box bottom); anything else -> keep. Writes OUTDIR/WINDOW.json (only if changed), .log.json and the question images."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
import sys, os, re, json, time, base64, urllib.request, numpy as np, cv2
W_, OUT = sys.argv[1:3]; os.makedirs(OUT + "/img", exist_ok=True)
N = (V2B_HV + "/e42w/n6f"); QW = (V2B_QWEN_BASE + "/v1/chat/completions")
A = ["有靠背的椅子", "没有靠背的凳子、脚凳或软凳", "沙发或扶手椅", "桌子或柜子", "看不清或被挡住"]
Q = ("黄框里是一件家具。它是哪一种？只看黄框里的东西本身：" + "／".join(A) + "。上面放着包或衣服不影响判断，看它有没有靠背。"
     '只输出一行JSON：{"answer": "' + "|".join(A) + '", "evidence": "一句话"}')
def b64(im): return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
def ask(imgs):
    body = dict(model="qwen3.8", temperature=0, max_tokens=150, chat_template_kwargs=dict(enable_thinking=False),
                messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64(i)}} for i in imgs] + [{"type": "text", "text": Q}]}])
    for k in range(3):
        try:
            s = json.loads(urllib.request.urlopen(urllib.request.Request(QW, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=180).read())["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", s, re.S); a = str(json.loads(m.group(0)).get("answer", "")).strip() if m else ""
            return a if a in A else None
        except Exception: time.sleep(5)
    return None
s = json.load(open(os.environ.get("INTEG_IN") or f"{N}/{W_}/scene.json")); FR = s["frames"]; Wd, Hd = s["width"], s["height"]; log = []; changed = False
for o in s["objects"]:
    c = (str(o.get("category", "")) + " " + o["id"]).lower()
    if o.get("kind") != "static" or str(o.get("category")) not in ("chair", "seat"): continue
    if any(x in c for x in ("sofa", "armchair", "recliner")) and "couch" not in o["id"]: continue
    b = [x for x in o.get("boxes", []) if x.get("frame", -1) == -1]
    if not b: continue
    C = np.array(b[0]["center"], float); S = np.array(b[0]["size"], float); R = np.array(b[0].get("R", np.eye(3)), float)
    cor = np.array([C + R @ (np.array([x, y, z]) * S / 2) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    good = []
    for i in range(0, len(FR), 6):
        M = np.array(FR[i]["c2w"], float); K = np.array(FR[i]["K"], float); p = (np.linalg.inv(M) @ np.c_[cor, np.ones(8)].T).T[:, :3]
        if p[:, 2].min() <= .3: continue
        d = float(np.linalg.norm(C - M[:3, 3]))
        if not (.8 <= d <= 3.5): continue
        uv = (K @ p.T).T; uv = uv[:, :2] / uv[:, 2:3]
        if uv[:, 0].min() < 0 or uv[:, 1].min() < 0 or uv[:, 0].max() >= Wd or uv[:, 1].max() >= Hd: continue
        good.append((i, uv.min(0), uv.max(0)))
    if not good: continue
    pick = [good[int(round(k))] for k in np.linspace(0, len(good) - 1, min(3, len(good)))]
    votes = []
    for i, a, bb in pick:
        im = cv2.imread(FR[i]["image"])
        if im is None: continue
        x0, y0 = [int(v) for v in a]; x1, y1 = [int(v) for v in bb]; full = im.copy(); cv2.rectangle(full, (x0, y0), (x1, y1), (0, 230, 255), 3)
        mx, my = int(.5 * (x1 - x0)) + 10, int(.5 * (y1 - y0)) + 10; crop = full[max(0, y0 - my):min(Hd, y1 + my), max(0, x0 - mx):min(Wd, x1 + mx)]
        cv2.imwrite(f"{OUT}/img/{W_}_{o['id']}_{i}.jpg", full); votes.append(ask([full, crop]))
    leg = [v for v in votes if v and v != A[4]]
    rec = dict(id=o["id"], cat=o.get("category"), size=np.round(S, 2).tolist(), frames=[p_[0] for p_ in pick], votes=votes)
    if S[2] < .85 or "stool" in o["id"].lower(): rec["act"] = "keep_already_backless"      # v2: bar / island stools (.68-.72 m) are
    elif len(leg) == 3 and all(v == A[1] for v in leg):                                             # backless already, qwen right but nothing to fix
        bot = C - R @ np.array([0, 0, S[2] / 2]); nc = bot + R @ np.array([0, 0, .225])
        o["parts"] = [dict(shape="box", center=nc.round(4).tolist(), size=[float(S[0]), float(S[1]), .45], R=R.tolist())]
        o["boxes"] = [dict(b[0], center=nc.round(4).tolist(), size=[float(S[0]), float(S[1]), .45])] + [x for x in o["boxes"] if x.get("frame", -1) != -1]
        o["category"] = "ottoman"; o["chairq"] = "qwen 3/3 stool/ottoman"; rec["act"] = "to_ottoman"; changed = True
    if "act" not in rec: rec["act"] = "keep"
    log.append(rec); print(json.dumps(rec, ensure_ascii=False), flush=True)
if changed: json.dump(s, open(f"{OUT}/{W_}.json", "w"))
json.dump(log, open(f"{OUT}/{W_}.log.json", "w"), ensure_ascii=False, indent=1)

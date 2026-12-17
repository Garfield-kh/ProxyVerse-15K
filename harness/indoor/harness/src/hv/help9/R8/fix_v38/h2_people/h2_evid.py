

import sys, os, json, base64, time, re, urllib.request, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import h2_detect as D
QW = os.environ.get("H2_QWEN") or os.environ["V2B_QWEN_VL_BASE"].rstrip("/") + "/v1/chat/completions"
Q1 = ("照片中的 M1 能明确归属于哪项：拍摄者身体／场景中的另一真人／镜子或屏幕中的人像／其他物体／无法判断？请指出可见的连接证据：连接到哪一躯干或人物，还是只看到孤立肢体。没有连接证据不要猜测归属。")
Q2 = ("前后照片中，M1 是否能连续关联到已标记的人物 P1？回答：可以／不可以／无法判断。只按可见身体、衣着和连续位置判断。")
Q3 = ("M1 中是否明确可见同一真人的头部与躯干？回答：是／否／无法判断。")
SYS = ("你是照片核对员，只根据照片里看得见的东西回答。绿色实线轮廓 M1 是照片分割出的区域；蓝色实线轮廓是照片里另外分割出的人；"
       "橙色虚线框 P1 是三维模型预测的位置，不代表照片中存在。只输出一行 JSON，不要解释以外的文字。")
FMT1 = '输出格式：{"answer": "拍摄者身体|场景中的另一真人|镜子或屏幕中的人像|其他物体|无法判断", "evidence": "连接到哪一躯干或人物 / 只看到孤立肢体 / ..."}'
FMT2 = '输出格式：{"answer": "可以|不可以|无法判断", "evidence": "..."}'
FMT3 = '输出格式：{"answer": "是|否|无法判断", "evidence": "..."}'
A1 = ["拍摄者身体", "场景中的另一真人", "镜子或屏幕中的人像", "其他物体", "无法判断"]; A2 = ["可以", "不可以", "无法判断"]; A3 = ["是", "否", "无法判断"]
def b64(im): return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
def ask(imgs, text, log):
    c = [{"type": "image_url", "image_url": {"url": b64(i)}} for i in imgs] + [{"type": "text", "text": text}]
    body = dict(model=os.environ.get("V2B_QWEN_VL_MODEL", "qwen3-vl-30b"), messages=[{"role": "system", "content": SYS}, {"role": "user", "content": c}], max_tokens=300, temperature=0,
                chat_template_kwargs=dict(enable_thinking=False))
    for k in range(3):
        try:
            t0 = time.time(); r = json.loads(urllib.request.urlopen(urllib.request.Request(QW, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=180).read())
            s = r["choices"][0]["message"]["content"]; u = r.get("usage") or {}
            log.append(dict(sec=round(time.time() - t0, 1), pt=u.get("prompt_tokens"), ct=u.get("completion_tokens"))); return s
        except Exception as ex:
            err = repr(ex)[:200]; time.sleep(5)
    return "ERROR " + err
def parse(s, allowed):
    m = re.search(r"\{.*\}", s, re.S); a = None; ev = ""
    if m:
        try: j = json.loads(m.group(0)); a = str(j.get("answer", "")).strip(); ev = str(j.get("evidence", ""))
        except Exception: pass
    if a not in allowed: a = None
    return a, ev
def dashed(im, b, col, lab):
    x0, y0, x1, y1 = [int(v) for v in b]
    for (p, q) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        L = int(np.hypot(q[0] - p[0], q[1] - p[1]));
        for s in range(0, L, 14):
            a = s / max(L, 1); e = min(s + 8, L) / max(L, 1)
            cv2.line(im, (int(p[0] + (q[0] - p[0]) * a), int(p[1] + (q[1] - p[1]) * a)), (int(p[0] + (q[0] - p[0]) * e), int(p[1] + (q[1] - p[1]) * e)), col, 2)
    cv2.putText(im, lab, (x0 + 2, max(y0 - 4, 14)), cv2.FONT_HERSHEY_SIMPLEX, .6, col, 2)
def outline(im, m, col, lab):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cs, -1, col, 2)
    ys, xs = np.nonzero(m); x, y = int(xs.min()), int(ys.min())
    ty = y - 6 if y > 20 else min(int(ys.max()) + 18, im.shape[0] - 4); tx = min(max(x, 2), im.shape[1] - 40)
    cv2.putText(im, lab, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4); cv2.putText(im, lab, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, .7, col, 2)
def crop(im, box, W, H):
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0; s = max(w, h) * 1.0 + 80
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; a0, b0 = int(max(cx - s, 0)), int(max(cy - s, 0)); a1, b1 = int(min(cx + s, W)), int(min(cy + s, H))
    c = im[b0:b1, a0:a1]; f = 448 / max(c.shape[:2]); return cv2.resize(c, None, fx=f, fy=f) if f > 1 else c
def main():
    w, DET, IN, OUT = sys.argv[1:5]; os.makedirs(OUT + "/img", exist_ok=True)
    X = D.Win(w); det = json.load(open(DET)); S = json.load(open(IN)); HS = {str(o["id"]): o for o in D.humans(S)}; PD = D.person_dets(X)
    res = dict(win=w, runs=[], calls=[])
    for R in det["runs"]:
        fs = R["frames"]; rr = dict(id=R["id"], samples=[], q2=[])
        def run_mask(f):
            rw = R["rows"][str(f)]; hit = [d for d in PD.get(f, []) if d["row"] == rw]
            return hit[0] if len(hit) == 1 else None
        order = [.2, .5, .8, .35, .65]; done = set()
        for k, p in enumerate(order):
            if k == 3:
                a1 = [s_["q1"] for s_ in rr["samples"] if s_["q1"]]
                if a1 and max(a1.count(x) for x in set(a1)) >= 3: break
            f = fs[min(int(round(p * (len(fs) - 1))), len(fs) - 1)]
            if f in done: continue
            done.add(f); d = run_mask(f)
            if d is None: continue
            im0 = cv2.imread(f"{X.N}/frames/{f:05d}.jpg"); im = im0.copy(); j = 0
            for e in PD.get(f, []):
                if e is d: continue
                j += 1; outline(im, e["m"], (255, 120, 0), f"H{j}")
            outline(im, d["m"], (0, 220, 0), "M1"); cr = crop(im, d["box"], X.W, X.H)
            cv2.imwrite(f"{OUT}/img/{w}_{R['id']}_f{f}_full.jpg", im); cv2.imwrite(f"{OUT}/img/{w}_{R['id']}_f{f}_crop.jpg", cr)
            pre = "图1 是原始照片（无标记），图2 是同一照片加标记（M1 绿色实线；H1/H2… 蓝色实线是照片里其他被分割的人），图3 是 M1 附近的放大上下文。\n"
            s1 = ask([im0, im, cr], pre + Q1 + "\n" + FMT1, res["calls"]); s3 = ask([im0, im, cr], pre + Q3 + "\n" + FMT3, res["calls"])
            a1, e1 = parse(s1, A1); a3, e3 = parse(s3, A3)
            rr["samples"].append(dict(f=f, t=round(float(X.ts[f]), 2), q1=a1, q1_ev=e1, q3=a3, q3_ev=e3, raw1=s1[:400], raw3=s3[:400]))
        for b in R["bridge"][:2]:
            o = HS.get(b["hid"]);
            if o is None: continue
            fm = fs[len(fs) // 2]; d = run_mask(fm); ims = []
            for g in (b["a"], fm, b["b"]):
                im = cv2.imread(f"{X.N}/frames/{g:05d}.jpg")
                if g == fm and d is not None: outline(im, d["m"], (0, 220, 0), "M1")
                else:
                    pb = X.pbox(o["poses"][str(g)], g)
                    if pb is not None: dashed(im, pb, (0, 140, 255), "P1")
                ims.append(im)
            for i, g in enumerate((b["a"], fm, b["b"])): cv2.imwrite(f"{OUT}/img/{w}_{R['id']}_{b['hid']}_q2_{i}.jpg", ims[i])
            pre = f"图1 是较早时刻（{X.ts[b['a']]:.1f} 秒），橙色虚线框 P1 是模型预测的人物位置；图2 是中间时刻（{X.ts[fm]:.1f} 秒），绿色实线 M1 是照片分割出的人体区域；图3 是较晚时刻（{X.ts[b['b']]:.1f} 秒），P1 同上。\n"
            s2 = ask(ims, pre + Q2 + "\n" + FMT2, res["calls"]); a2, e2 = parse(s2, A2)
            rr["q2"].append(dict(hid=b["hid"], a=b["a"], b=b["b"], q2=a2, q2_ev=e2, raw2=s2[:400]))
        res["runs"].append(rr); print(w, R["id"], [(s_["t"], s_["q1"], s_["q3"]) for s_ in rr["samples"]], [(q["hid"], q["q2"]) for q in rr["q2"]], flush=True)
    json.dump(res, open(f"{OUT}/{w}.evid.json", "w"), ensure_ascii=False, indent=0)
if __name__ == "__main__": main()

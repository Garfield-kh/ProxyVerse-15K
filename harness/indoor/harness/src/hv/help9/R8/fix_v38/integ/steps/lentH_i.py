"""lentH.py (h5_lent, R8 indoor, Harness Distillation of "borrowed tabletop decor that is not there"; new file, production untouched).
Built on fix2_obj/lentB.py.  Production chain has no checker model and no human:
  rules (candidate, support, visibility with SAM foreground + static rays) -> qwen3.8 small questions (r2 sec.5 wording) per sample
  -> DeepSeek (deepseek-flash via the indoor forwarder) picks ONE tool with evidence ids -> code checks the tool's preconditions
  -> patch applied on a copy -> recheck on held-out samples (not shown to DeepSeek) -> commit overlay or roll back.
  ev     KEY                 : evidence packs for every candidate of recording KEY -> ev/KEY.json
  decide KEY [--nods]        : DeepSeek + precondition check + recheck -> dec/KEY.json (overlay: per object hide range or move)
  apply  IN OUT LOG --key KEY --win WIN : per window, add hide_frames / translation from dec/KEY.json (donor objects untouched)
Tools: disable_borrowed_instance (hide the object in [t0,t1] of this recording via hide_frames; scene objects not deleted),
       fit_object_transform (xy translation measured by code from qwen-located instances on the support; only with >= 3 agreeing samples),
       keep, need_more_views.
"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
import json, sys, os, re, glob, argparse, hashlib, time, base64, urllib.request, numpy as np, cv2
sys.path.insert(0, (V2B_HV + "/help9/R8/fix_v38/doorB")); sys.path.insert(0, (V2B_HV + "/help9/R8/fix_v38/bigobj"))
sys.path.insert(0, (V2B_PROJ + "/code/blockout_gold/indoor_v30/dsh_in/ds3/v13"))
import doorB as DB, bigobj as BO
N = (V2B_HV + "/e42w/n6f"); PP = (V2B_HV + "/help9/pp10")
D5 = os.environ.get("LENT_D5") or (V2B_HV + "/help9/R8/fix_v38/h5_lent"); QC = (V2B_HV + "/help9/R8/fix_v38/h5_lent/qcache")
QURL = os.environ.get("H5_QWEN", (V2B_QWEN_BASE + "/v1/chat/completions"))
VIS_MIN = 0.70; NSAMP = 8; GAP = 3.0; MINPX = 45
WORD = {"plant": "盆栽植物、花、花瓶或插花", "tray": "托盘、碗、果盘或多层点心架"}
TOOLS = ("disable_borrowed_instance", "fit_object_transform", "keep", "need_more_views")

# ---------------- geometry ----------------
def box_of(o):
    lo, hi = BO.aabb(BO.static_parts(o)); return np.asarray(lo, float), np.asarray(hi, float)
def cam(fr):
    M = np.asarray(fr["c2w"], float) if not isinstance(fr["c2w"], str) else np.asarray(json.loads(fr["c2w"]), float)
    K = np.asarray(fr["K"], float) if not isinstance(fr["K"], str) else np.asarray(json.loads(fr["K"]), float)
    return M, K
def project(fr, P):
    M, K = cam(fr); q = (np.asarray(P, float) - M[:3, 3]) @ M[:3, :3]
    if (q[:, 2] < 0.1).any(): return None, q[:, 2]
    return q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]], q[:, 2]
def corners(lo, hi): return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
def top_face(lo, hi): return np.array([[lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]])

class FG:
    """SAM foreground (person / hand / arm / phone) per window frame, score >= .3"""
    def __init__(s, win, key):
        s.D = {}
        for sub in ("sam", "sam_phone"):
            j, z = f"{PP}/{win}/{sub}/{key}.json", f"{PP}/{win}/{sub}/{key}.npz"
            if not (os.path.exists(j) and os.path.exists(z)): continue
            d = json.load(open(j)); m = np.load(z)["m"]; W, H = int(d["W"]), int(d["H"])
            for x in d["dets"]:
                if x.get("score", 0) >= 0.3: s.D.setdefault(int(x["frame"]), []).append((m, x["row"], W, H))
        s.ok = os.path.exists(f"{PP}/{win}/sam/{key}.json")   # no SAM file = unknown foreground, not "no foreground"
        s.cache = {}
    def mask(s, fi):
        if fi in s.cache: return s.cache[fi]
        tot = None
        for m, row, W, H in s.D.get(fi, []):
            mk = np.unpackbits(m[row], bitorder="big")[:W * H].reshape(H, W); tot = mk if tot is None else (tot | mk)
        s.cache = {fi: tot}; return tot
    def frac(s, fi, box):
        L = s.D.get(fi)
        if not L: return 0.0
        u0, v0, u1, v1 = [int(round(v)) for v in box]; tot = None
        for m, row, W, H in L:
            mk = np.unpackbits(m[row], bitorder="big")[:W * H].reshape(H, W)[v0:v1, u0:u1]
            tot = mk if tot is None else (tot | mk)
        return float(tot.mean()) if tot is not None and tot.size else 0.0

# ---------------- qwen ----------------
def enc(im, q=90): return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1]).decode()
def qwen(images, text, max_tokens=200):
    h = hashlib.md5((text + "|".join(hashlib.md5(i.tobytes()).hexdigest() for i in images)).encode()).hexdigest(); cf = f"{QC}/{h}.json"
    if os.path.exists(cf): return json.load(open(cf))
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + enc(i)}} for i in images] + [{"type": "text", "text": text}]
    body = {"model": "qwen3.8", "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": content}]}
    r = {"_err": "fail"}
    for k in range(3):
        try:
            txt = json.loads(urllib.request.urlopen(urllib.request.Request(QURL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=180).read())["choices"][0]["message"]["content"]
            m = re.search(r"[\[{].*[\]}]", txt, re.S)
            r = {"v": json.loads(m.group(0))} if m else {"_raw": txt}; break
        except Exception as e: r = {"_err": str(e)[:120]}; time.sleep(3 + 4 * k)
    if "_err" not in r: json.dump(r, open(cf, "w"), ensure_ascii=False)
    return r

def ground(im, fam):
    t = f'找出照片中所有的{WORD[fam]}（桌上的和落地的都要）。只输出JSON列表：[{{"bbox_2d":[x1,y1,x2,y2],"label":"..."}}]，没有就输出[]。'
    r = qwen([im], t, 500); H, W = im.shape[:2]; out = []
    for x in (r.get("v") if isinstance(r.get("v"), list) else []):
        try:
            b = [float(v) for v in x["bbox_2d"]]; b = [b[0] * W / 1000, b[1] * H / 1000, b[2] * W / 1000, b[3] * H / 1000]
            if b[2] > b[0] + 3 and b[3] > b[1] + 3: out.append(b)
        except Exception: pass
    return out[:8]

def dashed(im, a, b, col, th):
    (u0, v0), (u1, v1) = a, b
    for (p, q) in (((u0, v0), (u1, v0)), ((u1, v0), (u1, v1)), ((u1, v1), (u0, v1)), ((u0, v1), (u0, v0))):
        L = int(np.hypot(q[0] - p[0], q[1] - p[1])); n = max(1, L // 12)
        for k in range(0, n, 2):
            s0 = np.array(p) + (np.array(q) - p) * k / n; s1 = np.array(p) + (np.array(q) - p) * min(k + 1, n) / n
            cv2.line(im, tuple(int(x) for x in s0), tuple(int(x) for x in s1), col, th)

def marked(img, R1, S1poly, F):
    """context crop of R1 + S1 (+ margin) with marks: S1 solid green polygon, R1 dashed red, F_i thin yellow + label outside."""
    H, W = img.shape[:2]; P = np.vstack([np.array([[R1[0], R1[1]], [R1[2], R1[3]]]), S1poly])
    a = np.clip(P.min(0), 0, [W, H]); b = np.clip(P.max(0), 0, [W, H]); m = np.maximum(120, 0.35 * (b - a))
    c0 = np.clip(a - m, 0, [W, H]).astype(int); c1 = np.clip(b + m, 0, [W, H]).astype(int)
    s = max(1.0, 640 / max(1, max(c1 - c0))); crop = cv2.resize(img[c0[1]:c1[1], c0[0]:c1[0]], None, fx=s, fy=s)
    T = lambda p: (int((p[0] - c0[0]) * s), int((p[1] - c0[1]) * s))
    cv2.polylines(crop, [np.array([T(p) for p in S1poly], np.int32)], True, (0, 220, 0), 2)
    sp = min(S1poly, key=lambda p: p[1]); cv2.putText(crop, "S1", T((sp[0], sp[1] + 18 / s)), 0, 0.8, (0, 220, 0), 2)
    dashed(crop, T(R1[:2]), T(R1[2:]), (0, 0, 255), 2); cv2.putText(crop, "R1", (T(R1[:2])[0], max(18, T(R1[:2])[1] - 6)), 0, 0.8, (0, 0, 255), 2)
    keep = []
    for i, f in enumerate(F):
        if f[2] < c0[0] or f[0] > c1[0] or f[3] < c0[1] or f[1] > c1[1]: continue
        keep.append(i); cv2.rectangle(crop, T(f[:2]), T(f[2:]), (0, 230, 255), 1)
        cv2.putText(crop, f"F{i + 1}", (T(f[:2])[0], max(16, T(f[:2])[1] - 4)), 0, 0.7, (0, 230, 255), 2)
    return crop, keep

PRE = ("第一张是原始照片（第一视角头戴相机），第二张是同一照片的局部放大并加了标记：绿色实线 S1 是桌面/台面/柜面在照片里的预计位置；"
       "红色虚线框 R1 是预计放{w}的位置——虚线只是预计，不代表照片中真的有东西；黄色细框加编号 F1、F2… 是在照片里检测到的{w}（植物也可能漏检）。")
Q1 = "哪些编号植物的花盆底部明确放在 S1 桌面上？回答编号列表／没有／无法判断。若底部被挡或接触关系看不清，回答无法判断。S1 上有没框出来的植物/花/花瓶时回答 有未编号的（电脑、杯子、碗等其他东西不算）。"
Q1N = "S1 桌面上有没有底部明确放在上面的{w}（图里没有编号框，直接看照片）？回答 有／没有／无法判断。若底部被挡或接触关系看不清，回答无法判断。"
Q2 = "哪些编号植物明确由地面支撑？回答编号列表／没有／无法判断。"
Q3 = ("S1 上标记的目标区域 R1 是：可看清且有目标物体／可看清且没有目标物体／被遮挡／区域位置无法确认？目标物体是放在 S1 上、位于 R1 里的{w}；"
      "R1 里看到的椅子、沙发、人、墙面、窗外、落地植物、别的家具都不算目标物体。R1 被人、手、手机挡住大半答被遮挡；S1 在照片里对不上真实的桌面/台面答区域位置无法确认。")
OUTL = ' 先写看到的证据再给答案，答案必须和证据一致。只输出JSON：{"evidence": "一句话", "answer": ["F1", ...] 或 "没有" 或 "无法判断" 或 "有未编号的"}'
OUTN = ' 先写看到的证据再给答案，答案必须和证据一致。只输出JSON：{"evidence": "一句话", "answer": "有" 或 "没有" 或 "无法判断"}'
OUT3 = ' 先写看到的证据再给答案，答案必须和证据一致。只输出JSON：{"evidence": "一句话", "answer": "可看清且有目标物体" 或 "可看清且没有目标物体" 或 "被遮挡" 或 "区域位置无法确认"}'
A3 = ("可看清且有目标物体", "可看清且没有目标物体", "被遮挡", "区域位置无法确认")
def norm_list(v, nF):
    a = v.get("answer") if isinstance(v, dict) else v
    if isinstance(a, list):   # only a truly empty list means none; unparsable / out of range -> invalid
        if not a or all(str(x).strip() in ("没有", "无", "none", "") for x in a): return "没有"
        if any("无法" in str(x) for x in a): return "无法判断"
        if any("未编号" in str(x) for x in a): return "未编号"
        ids = []
        for x in a:
            mm = re.fullmatch(r"\s*F?(\d+)\s*", str(x))
            if not mm or not 1 <= int(mm.group(1)) <= nF: return "invalid"
            ids.append(int(mm.group(1)))
        return sorted(set(ids))
    a = str(a)
    if "无法" in a: return "无法判断"
    if "未编号" in a: return "未编号"
    ids = sorted({int(m) for m in re.findall(r"F(\d+)", a) if 1 <= int(m) <= nF})
    if ids: return ids
    if "没有" in a or a.strip() in ("[]", ""): return "没有"
    return "invalid"
def ask_sample(img, R1, S1poly, fam):
    w = WORD[fam]; F = ground(img, fam); crop, keep = marked(img, R1, S1poly, F); pre = PRE.format(w=w)
    Fk = [F[i] for i in keep]; out = dict(F=[[round(v) for v in F[i]] for i in keep], Fidx=[i + 1 for i in keep])
    if fam == "tray": q1, q2 = Q1.replace("植物的花盆底部", "物体的底部"), Q2.replace("植物", "物体")
    else: q1, q2 = Q1, Q2
    if keep:
        r1 = qwen([img, crop], pre + q1 + OUTL).get("v", {}); a1 = norm_list(r1, len(F)); a1 = (a1 if all(i - 1 in keep for i in a1) else "invalid") if isinstance(a1, list) else a1
        r2 = qwen([img, crop], pre + q2 + OUTL).get("v", {}); a2 = norm_list(r2, len(F)); a2 = (a2 if all(i - 1 in keep for i in a2) else "invalid") if isinstance(a2, list) else a2
    else:
        r1 = qwen([img, crop], pre + Q1N.format(w=w) + OUTN).get("v", {}); a = str(r1.get("answer", "")) if isinstance(r1, dict) else ""
        a1 = "无法判断" if "无法" in a else "没有" if "没有" in a else "有" if "有" in a else "invalid"; a2 = "没有"; r2 = {}
    r3 = qwen([img, crop], pre + Q3.format(w=w) + OUT3).get("v", {}); a = str(r3.get("answer", "")) if isinstance(r3, dict) else ""
    a3 = next((x for x in A3 if x in a), "invalid")
    out.update(q1=a1, q2=a2, q3=a3, why=[str((r or {}).get("evidence", ""))[:60] if isinstance(r, dict) else "" for r in (r1, r2, r3)])
    # state from the answers + where the listed instances are (code, not qwen)
    def ov(f):   # share of instance box inside R1 (grown 20 %)
        g = 0.2 * max(R1[2] - R1[0], R1[3] - R1[1]); x0, y0, x1, y1 = R1[0] - g, R1[1] - g, R1[2] + g, R1[3] + g
        iw = max(0, min(f[2], x1) - max(f[0], x0)); ih = max(0, min(f[3], y1) - max(f[1], y0)); return iw * ih / max(1, (f[2] - f[0]) * (f[3] - f[1]))
    if isinstance(a1, list):   # exam: grounding false positives (blurry picture, laptop) -> verify each claimed instance on its own crop
        ver = []
        for i in a1[:4]:
            f = F[i - 1]; mw, mh = 0.6 * (f[2] - f[0]) + 10, 0.6 * (f[3] - f[1]) + 10
            u0, v0, u1, v1 = int(max(0, f[0] - mw)), int(max(0, f[1] - mh)), int(min(img.shape[1], f[2] + mw)), int(min(img.shape[0], f[3] + mh))
            cr = img[v0:v1, u0:u1].copy(); cv2.rectangle(cr, (int(f[0] - u0), int(f[1] - v0)), (int(f[2] - u0), int(f[3] - v0)), (0, 230, 255), 2)
            sc_ = max(1.0, 384 / max(cr.shape[:2])); cr = cv2.resize(cr, None, fx=sc_, fy=sc_)
            rv = qwen([cr], f"黄框里的东西是真实摆放的{w}吗？画、照片、屏幕里的不算；电脑、杯子、瓶子、人、衣服等别的东西也不算。看不清答无法判断。" + ' 只输出JSON：{"evidence": "一句话", "answer": "是" 或 "不是" 或 "无法判断"}').get("v", {})
            av = str(rv.get("answer", "")) if isinstance(rv, dict) else ""
            if av.startswith("是"): ver.append(i)
        out["q1_verified"] = ver; a1 = ver or "没有"
    if isinstance(a1, list) and isinstance(a2, list):   # same instance answered "on S1" and "on the floor" -> contradictory, drop it from q1
        a1 = [i for i in a1 if i not in a2] or "无法判断"; out["q1"] = a1
    on_s1 = [F[i - 1] for i in a1] if isinstance(a1, list) else []
    floor = set(a2) if isinstance(a2, list) else set()
    Sp = np.asarray(S1poly, np.float32).reshape(-1, 1, 2)
    unclaimed_in_R = [i for i in keep if ov(F[i]) >= 0.5 and (i + 1) not in floor and   # its bottom-centre lies on the S1 top face in the image
                      cv2.pointPolygonTest(Sp, (float((F[i][0] + F[i][2]) / 2), float(F[i][3])), True) >= 3]   # a detected instance sits in R1 and nobody says it is on the floor
    inR = [f for f in on_s1 if ov(f) >= 0.3]; outR = [f for f in on_s1 if ov(f) < 0.3]
    if a3 == A3[3]: st = "support_fail"      # support / occlusion first, they end the in-place judgement
    elif a3 == A3[2]: st = "occluded"
    elif inR or (a3 == A3[0] and a1 != "没有"): st = "present"   # exam: Q3 "has" contradicted by Q1 "no plant on S1" (windowsill plant behind) -> unsure
    elif outR and a3 == A3[1]: st = "moved"
    elif a3 == A3[1] and a1 == "没有" and not unclaimed_in_R: st = "absent"
    else: st = "unsure"      # incl. q1 "yes" / "yes, unnumbered" (somewhere on S1, unlocated) and invalid answers
    out.update(state=st, moved_boxes=[[round(v) for v in f] for f in outR]); return out, crop

# ---------------- evidence ----------------
def windows(key): return sorted([d for d in glob.glob(f"{N}/{key}_*_*") if os.path.exists(d + "/scene.json")], key=lambda d: int(d.rsplit("_", 2)[-2]))

def evidence(key, only=None, save_png=True):
    cand = {}; fr_ev = {}
    for d in windows(key):
        win = os.path.basename(d); sc = json.load(open(d + "/scene.json")); W, H = sc.get("width", 640), sc.get("height", 480)
        cs = BO.scan(sc)
        cs = [x for x in cs if "whole-home start" in str(x.get("src", ""))]   # only borrowed instances
        if only: cs = [x for x in cs if x["id"] in only]
        if not cs: continue
        G = DB.Geo(sc); O = {o.get("id"): o for o in sc["objects"]}; fg = FG(win, key)
        for x in cs:
            o = O[x["id"]]; so = O.get(x["support"])
            if so is None or not BO.static_parts(so): continue
            lo, hi = box_of(o); slo, shi = box_of(so)
            cand.setdefault(x["id"], dict(cat=x["cat"], fam=x["fam"], support=x["support"], size=[round(float(v), 2) for v in x["size"]], src=str(x["src"])[:120],
                                          center=[round(float(v), 3) for v in (lo + hi) / 2], top=round(float(shi[2]), 3)))
            own = [j for j, L in enumerate(G.L) if sc["objects"][L[0]] is o]
            for i in range(0, len(sc["frames"]), 5):
                fr = sc["frames"][i]; uv, z = project(fr, corners(lo, hi))
                if uv is None: continue
                a = np.clip(uv.min(0), 0, [W, H]); b = np.clip(uv.max(0), 0, [W, H]); bw, bh = b - a
                zc = float(np.mean(z))
                if not (0.4 < zc < 4.5) or bw < MINPX or bh < MINPX or bw * bh > 0.45 * W * H: continue   # calibration: far targets < 45 px read as "none" (Loc31 mqhca1c)
                cu = (uv.min(0) + uv.max(0)) / 2
                if not (0.05 * W < cu[0] < 0.95 * W and 0.05 * H < cu[1] < 0.95 * H): continue
                sp, sz = project(fr, top_face(slo, shi))
                if sp is None: continue
                sa = np.clip(sp.min(0), 0, [W, H]); sb = np.clip(sp.max(0), 0, [W, H])
                if (sb - sa).min() < 20: continue
                # visibility: 3x3 rays in the object's box vs other static parts, and SAM foreground share of the R1 box
                M, K = cam(fr); us, vs = np.meshgrid(np.linspace(a[0], b[0], 5)[1:-1], np.linspace(a[1], b[1], 5)[1:-1])
                us, vs = np.meshgrid(np.linspace(a[0], b[0], 7)[1:-1], np.linspace(a[1], b[1], 7)[1:-1]); UV = np.stack([us.ravel(), vs.ravel()], 1)
                C, Dd = G.rays(fr, UV); t, _, _, _ = G.hit(C, Dd, hidden=own)
                dd = np.where(np.abs(Dd) < 1e-9, 1e-9, Dd); ta = (lo - C) / dd; tb = (hi - C) / dd
                te = np.minimum(ta, tb).max(1); tx = np.maximum(ta, tb).min(1); te = np.where(tx >= te, np.maximum(te, 0), np.inf)   # entry into own box
                if not fg.ok: continue
                hitT = np.isfinite(te)
                if hitT.sum() < 3: continue
                sb_ = np.isfinite(t) & (t < te - 0.05); mk = fg.mask(int(fr.get("frame", i)))
                fgp = mk[np.clip(UV[:, 1].astype(int), 0, mk.shape[0] - 1), np.clip(UV[:, 0].astype(int), 0, mk.shape[1] - 1)].astype(bool) if mk is not None else np.zeros(len(UV), bool)
                blk = float(sb_[hitT].mean()); fgf = float(fgp[hitT].mean()); vis = 1 - float((sb_ | fgp)[hitT].mean())
                fr_ev.setdefault(x["id"], []).append(dict(t=float(fr.get("t", 0)), win=win, fi=i, img=fr["image"], R1=[float(v) for v in (*a, *b)],
                                                           S1=sp.tolist(), vis=round(vis, 2), blk=round(blk, 2), fg=round(fgf, 2), area=float(bw * bh / (W * H))))
    packs = {}
    for oid, L in fr_ev.items():
        L.sort(key=lambda e: e["t"]); V = [e for e in L if e["vis"] >= VIS_MIN]
        nvis_all = len(L)
        S = []
        if V:
            bins = np.array_split(np.arange(len(V)), min(NSAMP, len(V)))
            for bn in bins:
                for k in sorted(bn, key=lambda k: abs(np.log(max(V[k]["area"], 1e-4) / 0.05))):
                    if all(abs(V[k]["t"] - s_["t"]) >= GAP for s_ in S): S.append(V[k]); break
        fam = cand[oid]["fam"]; os.makedirs(f"{D5}/ev/png", exist_ok=True)
        for j, e in enumerate(S):
            img = cv2.imread(e["img"]); ans, crop = ask_sample(img, e["R1"], e["S1"], fam); e.update(ans); e["id"] = f"e{j + 1}"
            e["role"] = "H" if j % 3 == 1 else "D"   # held out from DeepSeek, used only for the recheck
            if save_png: cv2.imwrite(f"{D5}/ev/png/{key}__{oid}__{e['id']}.jpg", np.hstack([cv2.resize(img, (int(480 * img.shape[1] / img.shape[0]), 480)), cv2.resize(crop, (int(480 * crop.shape[1] / crop.shape[0]), 480))]), [cv2.IMWRITE_JPEG_QUALITY, 80])
        occl = sum(1 for e in L if e["vis"] < VIS_MIN)
        packs[oid] = dict(cand[oid], n_frames_projected=nvis_all, n_frames_visible=len(V), n_frames_occluded=occl, samples=[{k: v for k, v in e.items() if k not in ("img",)} for e in S])
    for oid in cand:
        if oid not in packs: packs[oid] = dict(cand[oid], n_frames_projected=0, n_frames_visible=0, n_frames_occluded=0, samples=[])
    t_all = [float(sc_f) for d in windows(key)[:1] for sc_f in [0]]
    span = [int(windows(key)[0].rsplit("_", 2)[-2]), int(windows(key)[-1].rsplit("_", 1)[-1])] if windows(key) else [0, 0]
    out = dict(key=key, span=span, packs=packs); os.makedirs(f"{D5}/ev", exist_ok=True)
    json.dump(out, open(f"{D5}/ev/{key}.json", "w"), ensure_ascii=False, indent=1); return out

# ---------------- DeepSeek ----------------
SYS = ("你是室内白模修复流水线的决策器。场景里有一个从同一住宅别的录像借来的桌面小物件（植物/花瓶/托盘），要判断它在本录像里是否真的在。"
       "你只能根据给你的规则结果和视觉小问题答案（证据编号 e*）选择一个工具；不要编造证据。工具："
       "disable_borrowed_instance（在时间段 [t0,t1] 内隐藏这个借来的物体，不删原模型；前提：同一稳定时段至少 3 个可见样本明确缺失、且没有任何样本显示目标在原位置）；"
       "fit_object_transform（目标在同一支撑家具的另一位置；前提：至少 3 个样本显示它在 S1 上但不在 R1）；"
       "need_more_views（可见样本不够或被遮挡/支撑定位失败太多，需要换帧）；keep（有存在证据或证据冲突，保持原状）。"
       "借来的物体是静态的：没有反证时 t0/t1 取整段录像 recording_span_s；只有出现状态变化时才缩短。"
       "state 是代码按答案算好的：只有 present 和 moved 是反证；unsure、occluded、support_fail 只是弃权，不是冲突。满足 disable 前提且没有反证时，应调用 disable_borrowed_instance，不要因为有弃权样本就选 keep。"
       "落地植物（q2）与目标无关：既不算存在证据，也不影响某个样本的 absent 判断。"
       '只输出JSON：{"target": 物体id, "t0": 秒, "t1": 秒, "tool": 工具名, "params": {}, "evidence": ["e1", ...], "reason": "一句话"}')
def ds_call(payload, key, oid):
    import dsfwd
    os.environ["DSFWD_USE"] = f"{D5}/ds_use.tsv"; os.environ["DSFWD_KEY"] = key
    body = {"model": "deepseek-flash", "temperature": 0, "max_tokens": 4000,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False) + "\n简短思考，直接输出JSON。"}]}
    t0 = time.time(); r = dsfwd.post(body, 300, "h5lent")
    if not (r.get("choices") or [{}])[0].get("message", {}).get("content"): r2 = dsfwd.post(dict(body, temperature=0.6), 300, "h5lent"); u0 = r.get("usage") or {}; r = r2; r.setdefault("usage", {}); r["usage"]["prompt_tokens"] = r["usage"].get("prompt_tokens", 0) + u0.get("prompt_tokens", 0); r["usage"]["completion_tokens"] = r["usage"].get("completion_tokens", 0) + u0.get("completion_tokens", 0)
    u = r.get("usage") or {}; pin, pout = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)); cny = pin / 1e6 + 4 * pout / 1e6
    with open(f"{D5}/cost.jsonl", "a") as f: f.write(json.dumps(dict(time=(time.strftime("%m-%d %H:%M:%S") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), key=key, oid=oid, prompt_tokens=pin, completion_tokens=pout, cny=round(cny, 5), sec=round(time.time() - t0, 1))) + "\n")
    txt = r["choices"][0]["message"]["content"]; m = re.search(r"\{.*\}", txt, re.S)
    try: return json.loads(m.group(0)) if m else {"_raw": txt[:300]}
    except Exception: return {"_raw": txt[:300]}
def spent():
    try: return sum(json.loads(l)["cny"] for l in open(f"{D5}/cost.jsonl"))
    except Exception: return 0.0

# ---------------- preconditions, recheck ----------------
def localize_xy(e, pack, sc_frames_cache):
    """moved: ray through the bottom-centre of each listed instance -> support top plane -> world xy (median over boxes)."""
    fr = sc_frames_cache[(e["win"], e["fi"])]; M, K = cam(fr); out = []
    for f in e.get("moved_boxes", []):
        u, v = (f[0] + f[2]) / 2, f[3]; d = M[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        if abs(d[2]) < 1e-6: continue
        s = (pack["top"] - M[2, 3]) / d[2]
        if s > 0: out.append((M[:3, 3] + s * d)[:2])
    return out
def check(act, pack, span, oid):
    """code-side preconditions; DeepSeek cannot relax them. returns (ok, why, params)"""
    S = {e["id"]: e for e in pack["samples"] if e["role"] == "D"}; tool = act.get("tool")
    if act.get("target") != oid: return False, f"target mismatch {act.get('target')}", None
    if tool not in TOOLS: return False, f"bad tool {tool}", None
    if tool in ("keep", "need_more_views"): return True, "no-op", None
    ev0 = act.get("evidence", []) if isinstance(act.get("evidence"), list) else []
    ev = sorted(set(x for x in ev0 if x in S))
    if len(ev) != len(set(ev0)): return False, "evidence id not in decision set", None
    try: t0, t1 = float(act["t0"]), float(act["t1"]); assert np.isfinite(t0) and np.isfinite(t1)
    except Exception: return False, "t0/t1 missing", None
    if tool == "fit_object_transform": t0, t1 = span   # a move is per recording (the whole-home object is static)
    t0, t1 = max(t0, span[0]), min(t1, span[1])
    if t1 <= t0: return False, "empty time range", None
    t0 -= 0.5; t1 += 0.5   # payload times are rounded to 0.1 s
    inr = [e for e in S.values() if t0 <= e["t"] <= t1]
    if any(e["state"] == "present" for e in inr): return False, "present evidence inside range", None
    if tool == "disable_borrowed_instance" and any(e["state"] == "present" for e in pack["samples"]):   # brief: real-presence evidence anywhere rejects the removal (static object)
        return False, "present evidence elsewhere in the recording", None
    if tool == "disable_borrowed_instance":
        ab = sorted([S[x] for x in ev if S[x]["state"] == "absent" and t0 <= S[x]["t"] <= t1], key=lambda e: e["t"])
        if len(ab) != len(ev): return False, "cited evidence not all absent in range", None
        far = [ab[0]] if ab else []
        for e in ab[1:]:
            if e["t"] - far[-1]["t"] >= GAP: far.append(e)
        if len(far) < 3: return False, f"only {len(far)} absent samples >= {GAP}s apart", None
        if any(e["state"] == "moved" for e in inr): return False, "moved evidence in range (use fit_object_transform)", None
        return True, "ok", dict(t0=t0, t1=t1)
    if tool == "fit_object_transform":
        mv = sorted([S[x] for x in ev if S[x]["state"] == "moved"], key=lambda e: e["t"]); far = mv[:1]
        for e in mv[1:]:
            if e["t"] - far[-1]["t"] >= GAP: far.append(e)
        if len(far) < 3 or len(mv) != len(ev): return False, "needs >= 3 cited moved samples >= 3 s apart", None
        if any(e["state"] == "absent" for e in inr): return False, "absent evidence in range", None
        return True, "ok", dict(t0=t0, t1=t1, moved=[e["id"] for e in mv])
    return False, "?", None
def recheck(pack, tool, params):
    """held-out samples (never shown to DeepSeek): any real-presence evidence -> reject; need >= 1 held-out sample agreeing."""
    H = [e for e in pack["samples"] if e["role"] == "H" and params["t0"] <= e["t"] <= params["t1"]]
    bad = ("present", "moved") if tool == "disable_borrowed_instance" else ("present", "absent")   # moved also vetoes a removal
    if any(e["state"] in bad for e in H): return False, "held-out counter-evidence: " + ",".join(e["id"] + ":" + e["state"] for e in H if e["state"] in bad)
    want = "absent" if tool == "disable_borrowed_instance" else "moved"
    ok = [e for e in H if e["state"] == want]
    if not ok: return False, f"no held-out sample confirms ({[e['state'] for e in H]})"
    return True, f"held-out {want}: " + ",".join(e["id"] for e in ok)

def decide(key, nods=False):
    evp = f"{D5}/ev/{key}.json"; E = json.load(open(evp)) if os.path.exists(evp) else evidence(key)
    res = {}
    for oid, p in E["packs"].items():
        Ds = [e for e in p["samples"] if e["role"] == "D"]
        payload = dict(target=oid, category=p["cat"], family=p["fam"], support=p["support"], borrowed_from=p["src"], recording_span_s=E["span"],
                       rules=dict(frames_projected=p["n_frames_projected"], frames_visible_ge70=p["n_frames_visible"], frames_occluded=p["n_frames_occluded"]),
                       samples=[dict(id=e["id"], t=round(e["t"], 1), visible=e["vis"], n_instances_marked=len(e["F"]), q1_on_S1=e["q1"], q2_on_floor=e["q2"], q3_R1=e["q3"], state=e["state"]) for e in Ds])
        if not Ds: res[oid] = dict(tool="need_more_views", why="no visible sample (rules)", final="keep", verdict="unknown"); continue
        if nods or spent() > 18.0: res[oid] = dict(tool="keep", why="no DeepSeek (budget/--nods)", final="keep", verdict="unknown"); continue
        act = ds_call(payload, key, oid)
        ok, why, prm = check(act, p, E["span"], oid)
        r = dict(ds=act, check=why, ok=ok)
        if not ok or act.get("tool") in ("keep", "need_more_views"):
            r.update(final="keep", verdict="unknown" if act.get("tool") == "need_more_views" or not ok else "keep")
        else:
            ok2, w2 = recheck(p, act["tool"], prm); r.update(recheck=w2)
            if ok2:
                r.update(final=act["tool"], params=prm, verdict="remove" if act["tool"] == "disable_borrowed_instance" else "move")
                if act["tool"] == "fit_object_transform":   # translation measured by code
                    cache = {}
                    for d in windows(key):
                        sc = json.load(open(d + "/scene.json"))
                        for e in p["samples"]:
                            if e["win"] == os.path.basename(d): cache[(e["win"], e["fi"])] = sc["frames"][e["fi"]]
                    xy = [q for e in p["samples"] if e["id"] in prm["moved"] for q in localize_xy(e, p, cache)]
                    if len(xy) < 3: r.update(final="keep", verdict="unknown", rollback="localization < 3 points")
                    else:
                        xy = np.array(xy); med = np.median(xy, 0); spread = float(np.median(np.linalg.norm(xy - med, axis=1)))
                        dxy = med - np.array(p["center"][:2])
                        if spread > 0.25 or np.linalg.norm(dxy) > 1.5: r.update(final="keep", verdict="unknown", rollback=f"localization spread {spread:.2f} / shift {np.linalg.norm(dxy):.2f}")
                        else:
                            r["params"]["dxy"] = [round(float(v), 3) for v in dxy]
                            # verify the NEW position on held-out samples (moved instance bottom near the translated centre)
                            c = np.array(p["center"]); c[:2] += dxy; c[2] = p["top"]; hits = 0; Hs = [e for e in p["samples"] if e["role"] == "H" and e["state"] == "moved"]
                            for e in Hs:
                                uv, _ = project(cache[(e["win"], e["fi"])], c[None])
                                if uv is not None and any(f[0] - 0.3 * (f[2] - f[0]) <= uv[0, 0] <= f[2] + 0.3 * (f[2] - f[0]) and f[1] <= uv[0, 1] <= f[3] + 0.3 * (f[3] - f[1]) for f in e["moved_boxes"]): hits += 1
                            if hits == 0: r.update(final="keep", verdict="unknown", rollback=f"new position not confirmed on held-out ({len(Hs)} moved samples)")
            else: r.update(final="keep", verdict="keep", rollback=w2)
        res[oid] = r
    os.makedirs(f"{D5}/dec", exist_ok=True)
    out = dict(key=key, span=E["span"], objects=res); json.dump(out, open(f"{D5}/dec/{key}.json", "w"), ensure_ascii=False, indent=1)
    print("H5", key, {k: (v["final"], v.get("check", ""), v.get("recheck", v.get("rollback", ""))) for k, v in res.items()})
    return out

# ---------------- apply (per window, overlay only) ----------------
def apply(inp, out, log, key, win, ddir=None):
    sc = json.load(open(inp)); f = f"{ddir or D5 + '/dec'}/{key}.json"; dec = json.load(open(f))
    if dec.get("key") != key or not win.startswith(key): raise SystemExit("key mismatch")
    done = []; backup = {}
    for oid, r in dec["objects"].items():
        if r.get("final") not in ("disable_borrowed_instance", "fit_object_transform"): continue
        o = next((q for q in sc["objects"] if q.get("id") == oid), None)
        if o is None: continue
        t0, t1 = r["params"]["t0"], r["params"]["t1"]
        fis = [int(fr.get("frame", i)) for i, fr in enumerate(sc["frames"]) if t0 <= float(fr.get("t", -1)) <= t1]
        if not fis: continue
        backup[oid] = dict(hide_frames=o.get("hide_frames"), parts=None)
        if r["final"] == "disable_borrowed_instance":
            o["hide_frames"] = sorted(set(o.get("hide_frames") or []) | set(fis)); done.append((oid, "hide", len(fis)))
        else:
            dx, dy = r["params"]["dxy"]; backup[oid]["parts"] = json.loads(json.dumps(o.get("parts"))); backup[oid]["boxes"] = json.loads(json.dumps(o.get("boxes")))
            for pp in (o.get("parts") or []) + (o.get("boxes") or []):
                if isinstance(pp, dict) and isinstance(pp.get("center"), list): pp["center"][0] += dx; pp["center"][1] += dy
            done.append((oid, "move", [dx, dy]))
    sc.setdefault("post", {})["h5_lent"] = dict(code="R8/fix_v38/h5_lent/lentH.py", changes=done, before=backup)
    tmp = out + ".tmp"; json.dump(sc, open(tmp, "w")); os.replace(tmp, out)
    json.dump(dict(inp=inp, key=key, win=win, changes=done), open(log, "w")); print("H5_APPLY", win, done)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("a"); ap.add_argument("b", nargs="?"); ap.add_argument("c", nargs="?")
    ap.add_argument("--nods", action="store_true"); ap.add_argument("--key", default=""); ap.add_argument("--win", default=""); ap.add_argument("--only", default="")
    x = ap.parse_args(); os.makedirs(QC, exist_ok=True)
    if x.mode == "ev": r = evidence(x.a, set(x.only.split(",")) if x.only else None); print("EV", x.a, {k: [e["state"] + e["role"] for e in v["samples"]] for k, v in r["packs"].items()})
    elif x.mode == "decide": decide(x.a, x.nods)
    else: apply(x.a, x.b, x.c, x.key, x.win)

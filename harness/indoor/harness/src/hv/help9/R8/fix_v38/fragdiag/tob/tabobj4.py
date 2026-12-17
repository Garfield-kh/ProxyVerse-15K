"""tabobj4.py REC OUTDIR WIN [WIN ...]   (small test only; production untouched)
class: small items on table / counter tops missing (cups, boxes, books, laptops ...). Successor of tabobj.py:
 * decided per RECORDING (all n6f windows of REC share world coords + object ids): one item list REC.items.json, applied identically to
   every requested window -> windows of one recording get the same items.
 * per table crops: for each table top, up to NPT frames spread over the whole recording where the top is fully in view, .6-3.2 m away
   and seen from above; crop = projected top (+.35 m above) padded, upscaled; qwen3.8 grounds items standing on THAT top only
   (removes wall pictures / far furniture / floor stuff).
 * box kept if not cut by the image border; bottom-centre ray hits this top's plane inside the top (+.04 m tolerance).
 * clusters (.10 m) need >= 3 frames AND support >= 35 % of the frames whose crop covered that spot (rejects one-off hallucinations).
 * size: width = median box width at depth; height = 30th pct of the vertical-ray height (low views bias least); clamped to a per-label
   prior range; footprint depth = clamp(width * prior aspect). Overlapping clusters merged (one item, not three).
 * category = label family (book / cup / bottle / bowl / plate / box / bag / laptop / small_item) so the palette shows them in their own
   colour (tabletop_item matched 'table' and rendered table-coloured); flag tob=true, id tob_*.
 * skipped when an existing static part already occupies the spot, or would intersect an existing part (wall-mounted
   windows / doors / curtains / pictures / mirrors ignored: items stand in front of them). v3.
 v4 (after the checker findings): boxes cut by the crop edge dropped; one box per frame per cluster; support >= TOB_SUP (default 35 %; 45 % tested: -58 items, mostly real ones on 3 of 8 frames);
   final box must reproject with IoU >= .3 in >= 3 frames; item larger than the top / sticking out of a round top rejected."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
import sys, os, re, json, time, glob, base64, urllib.request, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
REC, OUT = sys.argv[1:3]; WINS = sys.argv[3:]; os.makedirs(OUT + "/img", exist_ok=True); os.makedirs(OUT + "/cache", exist_ok=True)
N = (V2B_HV + "/e42w/n6f"); QW = (V2B_QWEN_BASE + "/v1/chat/completions")
NPT = int(os.environ.get("TOB_NPT", "8"))
ALLW = sorted(glob.glob(f"{N}/{REC}_*_*/scene.json"), key=lambda p: int(p.split("/")[-2].split("_")[-2]))
s0 = json.load(open(ALLW[0])); Wd, Hd = s0["width"], s0["height"]
TABW = ("table", "desk", "counter", "island", "console", "sideboard", "dresser", "nightstand")
NOT = ("chair", "stool", "sofa", "couch", "seat", "bench", "bed", "ottoman", "plant", "rug", "carpet", "mat", "curtain", "window", "door", "lamp")
# label family -> (category, w range, h range, depth/width aspect, round)
FAM = [(("laptop", "computer", "notebook computer", "monitor", "tablet"), ("laptop", (.25, .42), (.02, .30), .75, 0)),
       (("book", "magazine", "notebook", "paper", "folder"), ("book", (.12, .40), (.02, .12), .75, 0)),
       (("mug", "cup", "glass", "tumbler"), ("cup", (.06, .12), (.07, .16), 1., 1)),
       (("bottle", "can", "jar", "spray"), ("bottle", (.05, .12), (.10, .35), 1., 1)),
       (("vase", "flower", "plant", "pot"), ("vase", (.08, .30), (.10, .45), 1., 1)),
       (("bowl",), ("bowl", (.10, .32), (.04, .14), 1., 1)), (("plate", "dish", "tray"), ("plate", (.15, .45), (.01, .05), 1., 1)),
       (("bag", "purse", "backpack", "cloth", "towel", "shirt", "jacket", "blanket"), ("bag", (.15, .50), (.05, .35), .6, 0)),
       (("box", "case", "container", "basket", "package", "carton", "tissue"), ("box", (.08, .50), (.04, .35), .7, 0)),
       (("phone", "remote", "controller", "keys", "wallet", "pen"), ("small_item", (.05, .20), (.01, .04), .5, 0))]
DEF = ("small_item", (.05, .40), (.03, .30), .8, 0)
def fam(lab):
    l = lab.lower()
    return next((v for ks, v in FAM if any(k in l for k in ks)), DEF)
def static_parts(o):
    return [p for p in (o.get("parts") or [b for b in o.get("boxes", []) if b.get("frame", -1) == -1]) if "center" in p]
tops = []      # dict(id, cat, c, h (half xy), R, z, cyl)
for o in s0["objects"]:
    c = (str(o.get("category", "")) + " " + o["id"]).lower()
    if o.get("kind") != "static" or not any(k in c for k in TABW) or any(k in c for k in NOT): continue
    best = None
    for p in static_parts(o):
        pc = np.array(p["center"], float); ps = np.array(p["size"], float); pr = np.array(p.get("R", np.eye(3)), float)
        if ps[2] > .15 and o.get("parts") and len(o["parts"]) > 1: continue
        if min(ps[0], ps[1]) < .25: continue
        zt = pc[2] + ps[2] / 2
        if best is None or zt > best["z"]: best = dict(id=o["id"], cat=str(o.get("category", "")), c=pc, h=ps[:2] / 2, R=pr, z=zt, cyl=p.get("shape") in ("cyl", "cup"))
    if best and best["z"] > -5: tops.append(best)
def inside_top(t, xy, tol):
    q = (np.r_[xy - t["c"][:2], 0.] @ t["R"])[:2]
    if t["cyl"]: return float(np.sum((q / (t["h"] + tol)) ** 2)) <= 1.
    return bool(np.all(np.abs(q) <= t["h"] + tol))
def top_corners(t, dz=0.):
    if t["cyl"]: L = [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    else: L = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    return np.array([t["c"] + t["R"] @ np.array([a * t["h"][0], b * t["h"][1], 0.]) for a, b in L]) * [1, 1, 0] + [0, 0, t["z"] + dz]
def proj(M, K, X):
    Mi = np.linalg.inv(M); pc = (Mi[:3, :3] @ X.T).T + Mi[:3, 3]; uv = (K @ pc.T).T; return uv[:, :2] / uv[:, 2:3], pc[:, 2]
# ---------- frames over the whole recording ----------
FRS = []        # (window, frame idx, frame dict)
for p in ALLW:
    w = p.split("/")[-2]; FR = json.load(open(p))["frames"]
    for i in range(0, len(FR), 5): FRS.append((w, i, FR[i]))
def b64(im): return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode()
def ask(im, q):
    body = dict(model="qwen3.8", temperature=0, max_tokens=900, chat_template_kwargs=dict(enable_thinking=False),
                messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64(im)}}, {"type": "text", "text": q}]}])
    for k in range(3):
        try:
            txt = json.loads(urllib.request.urlopen(urllib.request.Request(QW, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=180).read())["choices"][0]["message"]["content"]
            m = re.search(r"\[.*\]", txt, re.S); return json.loads(m.group(0)) if m else []
        except Exception: time.sleep(4)
    return []
QT = ('这是室内照片的局部，中间是一张{cat}。找出直接摆放在这张{cat}台面上的每一件物品（例如杯子、瓶子、碗、盘子、盒子、书、笔记本电脑、遥控器、包、衣物、玩具、花瓶、棋盘），'
      '每件物品单独一个框；不包括台面本身、台面上方墙上挂的东西、其他家具上的东西、地上的东西、人以及人手里拿着的东西。'
      '只输出JSON列表：[{{"bbox_2d":[x1,y1,x2,y2],"label":"英文名"}}]，没有就输出[]。')
log = dict(rec=REC, windows=len(ALLW), tables=[t["id"] for t in tops], tasks=[], clusters=[], items=[])
jobs = []
for ti, t in enumerate(tops):
    ok = []
    for k, (w, i, fr) in enumerate(FRS):
        M = np.array(fr["c2w"], float); K = np.array(fr["K"], float)
        if M[2, 3] < t["z"] + .2: continue
        C = top_corners(t); uv, dz = proj(M, K, C)
        if np.any(dz < .3): continue
        dc = float(np.linalg.norm(M[:3, 3] - np.r_[t["c"][:2], t["z"]]))
        if not (.6 <= dc <= 3.5): continue
        inn = (uv[:, 0] >= -2) & (uv[:, 0] <= Wd + 2) & (uv[:, 1] >= -2) & (uv[:, 1] <= Hd + 2)
        uc, dcz = proj(M, K, np.array([[t["c"][0], t["c"][1], t["z"]]]))
        if dcz[0] < .3 or not (0 <= uc[0, 0] < Wd and 0 <= uc[0, 1] < Hd) or inn.mean() < .5: continue
        ok.append(k)
    if len(ok) < 3: continue
    pick = sorted(set(ok[int(round(x))] for x in np.linspace(0, len(ok) - 1, min(NPT, len(ok)))))
    for k in pick: jobs.append((ti, k))
def run(job):
    ti, k = job; t = tops[ti]; w, i, fr = FRS[k]; M = np.array(fr["c2w"], float); K = np.array(fr["K"], float); cam = M[:3, 3]
    im = cv2.imread(fr["image"])
    if im is None: return []
    uv, _ = proj(M, K, np.vstack([top_corners(t), top_corners(t, .35)]))
    x0, y0 = uv.min(0); x1, y1 = uv.max(0); px, py = .12 * (x1 - x0) + 10, .12 * (y1 - y0) + 10
    x0, y0, x1, y1 = int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(Wd, x1 + px)), int(min(Hd, y1 + py))
    if x1 - x0 < 60 or y1 - y0 < 40: return []
    cr = im[y0:y1, x0:x1]; sc = min(3., 768 / max(cr.shape[:2])); cr = cv2.resize(cr, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    cat = re.sub("[_0-9]+", " ", t["cat"] or "table").strip() or "table"
    cf = f"{OUT}/cache/{REC}_{t['id']}_{w.split('_')[-2]}_{i}.json"
    if os.path.exists(cf): L = json.load(open(cf))
    else: L = ask(cr, QT.format(cat=cat)); json.dump(L, open(cf, "w"))
    obs = []; vis = im.copy()
    cv2.polylines(vis, [uv[:len(uv) // 2].astype(np.int32)], True, (255, 120, 0), 1)
    for x in L[:30]:
        try: bb = [float(v) for v in x["bbox_2d"]]; lab = str(x.get("label", ""))
        except Exception: continue
        bb = [x0 + bb[0] / 1000 * (x1 - x0), y0 + bb[1] / 1000 * (y1 - y0), x0 + bb[2] / 1000 * (x1 - x0), y0 + bb[3] / 1000 * (y1 - y0)]
        r = dict(w=w, i=i, t=t["id"], bb=[round(v) for v in bb], lab=lab)
        if bb[2] < bb[0] + 3 or bb[3] < bb[1] + 3: r["why"] = "tiny"; obs.append(r); continue
        if bb[0] <= 1 or bb[2] >= Wd - 2 or bb[3] >= Hd - 2: r["why"] = "border"; obs.append(r); continue
        if (bb[0] <= x0 + 1 and x0 > 0) or (bb[2] >= x1 - 1 and x1 < Wd) or (bb[1] <= y0 + 1 and y0 > 0) or (bb[3] >= y1 - 1 and y1 < Hd): r["why"] = "crop_edge"; obs.append(r); continue
        u, v = (bb[0] + bb[2]) / 2, bb[3] - .03 * (bb[3] - bb[1]); d = M[:3, :3] @ np.linalg.solve(K, np.array([u, v, 1.]))
        if d[2] > -1e-3: r["why"] = "ray_up"; obs.append(r); continue
        P = cam + (t["z"] - cam[2]) / d[2] * d
        if not inside_top(t, P[:2], .12): r["why"] = "off_top"; r["P"] = np.round(P[:2], 2).tolist(); obs.append(r); continue
        depth = float((np.linalg.inv(M) @ np.r_[P, 1.])[2]); wm = (bb[2] - bb[0]) / K[0, 0] * depth
        hs = np.linspace(0, .7, 71); vv, _ = proj(M, K, np.c_[np.full(71, P[0]), np.full(71, P[1]), t["z"] + hs])
        hr = float(hs[np.argmin(np.abs(vv[:, 1] - bb[1]))])
        r.update(P=P[:2].tolist(), wm=wm, hr=hr, ok=1, bbf=bb, M=M.tolist(), K=K.tolist()); obs.append(r)
        cv2.rectangle(vis, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (0, 230, 255), 2)
        cv2.putText(vis, lab[:12], (int(bb[0]), int(bb[1]) - 2), 0, .4, (0, 230, 255), 1)
    for r in obs:
        if not r.get("ok"):
            bb = r["bb"]; cv2.rectangle(vis, (bb[0], bb[1]), (bb[2], bb[3]), (0, 0, 255), 1)
    cv2.imwrite(f"{OUT}/img/{REC}_{ti}_{w.split('_')[-2]}_{i}.jpg", vis)
    return obs
with ThreadPoolExecutor(4) as ex: RES = list(ex.map(run, jobs))
allobs = [r for R in RES for r in R]
for (ti, k), R in zip(jobs, RES): log["tasks"].append(dict(t=tops[ti]["id"], w=FRS[k][0], i=FRS[k][1], n=len(R), ok=sum(1 for r in R if r.get("ok")), why=[r.get("why") for r in R if not r.get("ok")]))
# ---------- multi-view box fit: (offset, w, d, h) whose projected 3D box best matches the 2D boxes (mean 1-IoU) ----------
_U = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (0., 1.)])
def fitbox(OB, t, xy0, wr, hr, rnd):
    R2 = t["R"][:2, :2]; sz = np.geomspace(.04, .6, 13); hs = np.geomspace(.01, .45, 13); off = np.linspace(-.2, .2, 9)
    if rnd: WD = [(a, a) for a in sz]
    else: WD = [(a, b) for a in sz for b in sz]
    cfg = np.array([(ox, oy, a, b, h) for ox in off for oy in off for a, b in WD for h in hs])          # C x 5
    ctr = xy0 + cfg[:, :2] @ R2.T
    loc = _U[None] * cfg[:, None, 2:5]                                                            # C x 8 x 3 (table frame, z from 0)
    X = np.concatenate([ctr[:, None, :] + loc[..., :2] @ R2.T, t["z"] + loc[..., 2:3]], -1).reshape(-1, 3)
    loss = np.zeros(len(cfg))
    for r in OB:
        M = np.array(r["M"]); K = np.array(r["K"]); uv, dz = proj(M, K, X); uv = uv.reshape(-1, 8, 2); bad = (dz.reshape(-1, 8) < .05).any(1)
        a0, a1 = uv.min(1), uv.max(1); b = np.array(r["bbf"])
        iw = np.clip(np.minimum(a1[:, 0], b[2]) - np.maximum(a0[:, 0], b[0]), 0, None); ih = np.clip(np.minimum(a1[:, 1], b[3]) - np.maximum(a0[:, 1], b[1]), 0, None)
        I = iw * ih; U = (a1[:, 0] - a0[:, 0]) * (a1[:, 1] - a0[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - I
        loss += np.where(bad, 1., 1 - I / np.maximum(U, 1e-6))
    loss /= len(OB)
    pen = lambda v, lo, hi: np.maximum(np.log(lo / v), 0) + np.maximum(np.log(v / hi), 0)
    loss += .15 * (pen(cfg[:, 2], *wr) + pen(cfg[:, 4], *hr))
    k = int(np.argmin(loss)); c = cfg[k]; w, d = sorted(c[2:4], reverse=True) if not rnd else (c[2], c[3])
    w, d = (c[2], c[3])
    return ctr[k], float(w), float(d), float(c[4]), float(loss[k])
# ---------- clusters per table ----------
cl_out = []
for ti, t in enumerate(tops):
    O = [r for r in allobs if r.get("ok") and r["t"] == t["id"]]; used = set()
    tf = [(FRS[k][2], FRS[k][0], FRS[k][1]) for (tj, k) in jobs if tj == ti]
    near = lambda a, b: np.linalg.norm(np.subtract(O[a]["P"], O[b]["P"])) <= max(.10, .25 * (O[a]["wm"] + O[b]["wm"]) + .03)
    seeds = sorted(range(len(O)), key=lambda a: -sum(1 for b in range(len(O)) if near(a, b)))
    for a in seeds:
        if a in used: continue
        cl = [b for b in range(len(O)) if b not in used and near(a, b)]
        fr = set((O[b]["w"], O[b]["i"]) for b in cl)
        if len(fr) < 3: continue
        xy = np.median([O[b]["P"] for b in cl], 0); best = {}
        for b in cl:      # one box per frame: the one nearest the cluster median
            kf = (O[b]["w"], O[b]["i"]); dd = np.linalg.norm(np.subtract(O[b]["P"], xy))
            if kf not in best or dd < best[kf][0]: best[kf] = (dd, b)
        cl = [b for _, b in best.values()]; used |= set(cl); xy = np.median([O[b]["P"] for b in cl], 0)
        cov = 0      # frames of this table whose crop covered the spot (spot projects inside image, in front)
        for fd, w_, i_ in tf:
            uv, dz = proj(np.array(fd["c2w"], float), np.array(fd["K"], float), np.array([[xy[0], xy[1], t["z"] + .03]]))
            if dz[0] > .3 and 0 <= uv[0, 0] < Wd and 0 <= uv[0, 1] < Hd: cov += 1
        labs = [O[b]["lab"].lower() for b in cl]; lab = sorted(set(labs), key=lambda x: (-labs.count(x), x))[0]
        cat, wr, hr_, asp, rnd = fam(lab)
        wv = float(np.median([O[b]["wm"] for b in cl])); hv = float(np.percentile([O[b]["hr"] for b in cl], 30))
        xy, w, dpt, h, fl = fitbox([O[b] for b in cl], t, xy, wr, hr_, rnd)
        sup = len(fr) / max(cov, 1)
        cl_out.append(dict(ti=ti, xy=xy, lab=lab, cat=cat, rnd=rnd, w=w, d=dpt, h=h, fl=fl, obs=[O[b] for b in cl], nf=len(fr), cov=cov, sup=sup, wraw=wv, hraw=hv))
for c in cl_out:
    log["clusters"].append(dict(t=tops[c["ti"]]["id"], xy=np.round(c["xy"], 2).tolist(), lab=c["lab"], nf=c["nf"], cov=c["cov"], sup=round(c["sup"], 2),
                                w=round(c["w"], 2), d=round(c["d"], 2), h=round(c["h"], 2), fit=round(c["fl"], 3), wraw=round(c["wraw"], 2), hraw=round(c["hraw"], 2)))
# ---------- choose items ----------
occ = []
WALLY = ("window", "door", "curtain", "textile", "blind", "picture", "mirror", "whiteboard", "blackboard", "poster", "painting", "wall")
for o in s0["objects"]:
    if o.get("kind") != "static" or any(k in (str(o.get("category", "")) + " " + o["id"]).lower() for k in WALLY): continue
    for p in static_parts(o):
        pc = np.array(p["center"], float); ex = np.abs(np.array(p.get("R", np.eye(3)), float)) @ np.array(p["size"], float)
        occ.append((o["id"], pc - ex / 2, pc + ex / 2))
items = []
for c in sorted(cl_out, key=lambda c: (-c["sup"] * min(c["nf"], 6))):
    t = tops[c["ti"]]
    if c["sup"] < float(os.environ.get("TOB_SUP", ".35")): c["act"] = "low_support"; continue
    if any(k in c["lab"] for k in ("lamp", "light")): c["act"] = "lamp_other_class"; continue      # lamps are modelled by the main chain
    hw = np.abs(t["R"][:2, :2]) @ np.array([c["w"], c["d"]]) / 2
    q = (np.r_[c["xy"] - t["c"][:2], 0.] @ t["R"])[:2]      # pull inside the top
    if not t["cyl"]: q = np.clip(q, -np.maximum(t["h"] - np.array([c["w"], c["d"]]) / 2, 0), np.maximum(t["h"] - np.array([c["w"], c["d"]]) / 2, 0))
    xy = t["c"][:2] + (t["R"] @ np.r_[q, 0.])[:2]
    if not t["cyl"] and np.any(np.array([c["w"], c["d"]]) / 2 > t["h"]): c["act"] = "bigger_than_top"; continue
    if t["cyl"] and np.linalg.norm(q) + max(c["w"], c["d"]) / 2 > t["h"].min() + .02: c["act"] = "off_round_top"; continue
    loc = _U * [c["w"], c["d"], c["h"]]; X = np.c_[xy + loc[:, :2] @ t["R"][:2, :2].T, t["z"] + loc[:, 2]]; good = set()
    for r in c["obs"]:
        uv, dz = proj(np.array(r["M"]), np.array(r["K"]), X); b = r["bbf"]
        if np.any(dz < .05): continue
        a0, a1 = uv.min(0), uv.max(0); I = max(0, min(a1[0], b[2]) - max(a0[0], b[0])) * max(0, min(a1[1], b[3]) - max(a0[1], b[1]))
        U_ = (a1[0] - a0[0]) * (a1[1] - a0[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I
        if I / max(U_, 1e-6) >= .3: good.add((r["w"], r["i"]))
    c["ngood"] = len(good)
    if len(good) < 3: c["act"] = "reproj_fail"; continue
    lo = np.r_[xy - hw, t["z"] + .005]; hi = np.r_[xy + hw, t["z"] + c["h"]]
    hit = [oid for oid, a, b in occ if oid != t["id"] and np.all(np.minimum(hi, b) - np.maximum(lo, a) > np.r_[hw * .5, .01])]
    if hit: c["act"] = "occupied:" + hit[0]; continue
    if any(e["t"] == t["id"] and np.all(np.abs(xy - e["xy"]) <= (hw + e["hw"]) * .7) for e in items): c["act"] = "merged"; continue
    if sum(1 for e in items if e["t"] == t["id"]) >= 10: c["act"] = "cap"; continue
    c["act"] = "add"; items.append(dict(t=t["id"], tz=float(t["z"]), xy=xy, hw=hw, w=c["w"], d=c["d"], h=c["h"], lab=c["lab"], cat=c["cat"], rnd=c["rnd"],
                                       R=t["R"].tolist(), nf=c["nf"], sup=round(c["sup"], 2)))
for k, c in enumerate(cl_out): log["clusters"][k]["act"] = c.get("act"); log["clusters"][k]["ngood"] = c.get("ngood")
IT = [dict(t=e["t"], tz=e["tz"], xy=np.round(e["xy"], 4).tolist(), size=[round(e["w"], 3), round(e["d"], 3), round(e["h"], 3)], lab=e["lab"], cat=e["cat"],
           rnd=e["rnd"], R=e["R"], nf=e["nf"], sup=e["sup"]) for e in items]
json.dump(dict(rec=REC, code="R8/fix_v38/fragdiag/tob/tabobj4.py", items=IT), open(f"{OUT}/{REC}.items.json", "w"), indent=1)
log["items"] = [dict(t=e["t"], xy=e["xy"], size=e["size"], lab=e["lab"], cat=e["cat"], nf=e["nf"], sup=e["sup"]) for e in IT]
# ---------- apply to windows ----------
log["applied"] = {}
for W_ in WINS:
    s = json.load(open(f"{N}/{W_}/scene.json")); byid = {o["id"]: o for o in s["objects"]}; n = 0
    for k, e in enumerate(IT):
        o = byid.get(e["t"])
        if o is None or not any(abs(float(p["center"][2]) + float(p["size"][2]) / 2 - e["tz"]) < .02 for p in static_parts(o)): continue
        ctr = [e["xy"][0], e["xy"][1], e["tz"] + e["size"][2] / 2]
        part = dict(shape="cyl" if e["rnd"] else "box", center=ctr, size=e["size"], R=e["R"])
        if e["rnd"]: part["axis"] = 2
        s["objects"].append(dict(id=f"tob_{k}_{re.sub('[^a-z]', '', e['lab'].lower())[:12]}", category=e["cat"], kind="static", name=e["lab"], tob=True,
                                 boxes=[dict(frame=-1, center=ctr, size=e["size"], R=e["R"])], parts=[part],
                                 evidence=f"tabobj4 qwen crops {e['nf']} frames (support {e['sup']}) on {e['t']}"))
        n += 1
    log["applied"][W_] = n
    if n:
        s.setdefault("post", {})["tabobj"] = dict(code="R8/fix_v38/fragdiag/tob/tabobj4.py test", n=n, items=f"{REC}.items.json")
        json.dump(s, open(f"{OUT}/{W_}.json", "w"))
json.dump(log, open(f"{OUT}/{REC}.log.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(dict(rec=REC, tables=len(tops), jobs=len(jobs), obs=len(allobs), ok=sum(1 for r in allobs if r.get("ok")), clusters=len(cl_out),
                      items=[(e["t"], e["lab"], e["size"], e["sup"]) for e in IT], applied=log["applied"]), ensure_ascii=False))

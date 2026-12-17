#!/usr/bin/env python3
"""sweep5.py KEY SCENE OUT.json [--t1 S] [--nf 36]: things the home model has no piece for (teacher: black lounge chair, microwave, second nightstand, end tables, stools, tall cabinet). Tools only, DeepSeek decides later.
Spread frames over the recording -> qwen lists big furniture with boxes -> sensor depth puts each box in 3D -> drop what an existing piece explains -> merge across frames, keep things seen at >=2 times. Out: found items with box, kind words, shape, colour, times. No scene change."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import json, os, re, sys, base64, argparse, urllib.request, concurrent.futures as cf
import numpy as np, cv2
X = os.environ.get("X5") or os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, X); sys.path.insert(0, (V2B_PROJ + "/code/blockout_gold/indoor_v30/dsh_in/ds3"))
import eye3
ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--t1", type=float, default=1e9); ap.add_argument("--nf", type=int, default=36); a = ap.parse_args()
E = eye3.Eye(a.key, a.t1); sc = json.load(open(a.scene)); QW = eye3.QWEN
NAMES = "chair, armchair, sofa, stool, bench, ottoman, dining table, coffee table, side table, nightstand, desk, cabinet, dresser, wardrobe, bookshelf, open shelf, coat rack, bed, microwave, stove, oven, refrigerator, dishwasher, washing machine, trash bin, floor lamp, big potted plant, floor mat, exercise machine, piano"
SKIPN = re.compile("person|people|man|woman|hand|arm$|phone|bag|cloth|towel|box|book$|cup|bottle|door|window|wall|floor$|ceiling|curtain|blind|picture|painting|mirror|tv|television|monitor|screen|laptop|counter|sink|faucet|toilet|shower|stair|rail|fireplace|radiator|pillow|cushion|blanket|carpet|rug")
Q = ('Photo from a head-worn camera in a home. List each large piece of furniture or big appliance you can clearly see, such as: ' + NAMES + '. Do not list people, clothes, bags, small things, walls, doors, windows, built-in kitchen counters or things seen in a mirror or on a screen. Answer JSON only: '
     '{"items":[{"name":"short name","bbox":[x0,y0,x1,y1],"cut":true|false,"shape":"max 8 words","color":"#rrggbb"}]} bbox in 0-1000 image coordinates, cut = true if the thing runs off the photo or is mostly hidden. At most 8 items.')
def pick():
    ids = [i for i in range(len(E.F)) if E.depth(i) is not None]
    fw = E.C[:, :3, 2]; ch = []
    feat = np.c_[E.pos, 1.5 * fw]; d = np.full(len(feat), 1e9); i = ids[len(ids) // 2]
    for _ in range(min(a.nf, len(ids))):
        ch.append(i); d = np.minimum(d, np.linalg.norm(feat - feat[i], axis=1)); m = np.full(len(feat), -1.); m[ids] = d[ids]; i = int(m.argmax())
    return sorted(ch)
def sharp(i):
    im = cv2.imread(f"{E.pk}/frames_all/{int(E.F[i]['frame']):05d}.jpg", 0); return cv2.Laplacian(im, cv2.CV_64F).var() if im is not None else 0
def ask(i):
    p = f"{E.pk}/frames_all/{int(E.F[i]['frame']):05d}.jpg"; im = cv2.imread(p)
    k = 960 / max(im.shape[:2]); ok, buf = cv2.imencode(".jpg", cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else im, [1, 88])
    body = dict(model="qwen3.8", temperature=0, max_tokens=700, chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())), dict(type="text", text=Q)])])
    for _ in range(3):
        try:
            r = json.loads(urllib.request.urlopen(urllib.request.Request(QW + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=120).read()); E.calls += 1; E.tok += (r.get("usage") or {}).get("total_tokens", 0)
            t = r["choices"][0]["message"]["content"]; j = json.loads(re.search(r"[\[{].*[\]}]", t, re.S).group(0)); j = j.get("items", []) if isinstance(j, dict) else j
            return [dict(name=q.get("name") or q.get("label"), bbox=q.get("bbox") or q.get("bbox_2d"), shape=q.get("shape"), color=q.get("color"), cut=q.get("cut")) for q in j if isinstance(q, dict)]
        except Exception: pass
    return []
def lift(i, b):
    """box in the image -> world points of the middle of the box"""
    D = E.depth(i); W, H = E.W, E.H; x0, y0, x1, y1 = b[0] * W / 1000, b[1] * H / 1000, b[2] * W / 1000, b[3] * H / 1000; mw, mh = (x1 - x0) * .2, (y1 - y0) * .2
    u, v = np.meshgrid(np.arange(int(x0 + mw), max(int(x1 - mw), int(x0 + mw) + 1), 2), np.arange(int(y0 + mh), max(int(y1 - mh), int(y0 + mh) + 1), 2)); u = u.ravel(); v = v.ravel(); m = (u >= 0) & (u < D.shape[1]) & (v >= 0) & (v < D.shape[0]); u, v = u[m], v[m]; z = D[v, u]; m = z > .2; u, v, z = u[m], v[m], z[m]
    if z.size < 25: return None
    lo, hi = np.percentile(z, [10, 70]); m = (z >= lo - .05) & (z <= hi + .1); u, v, z = u[m], v[m], z[m]    # front mass, not the wall behind
    K = E.K[i]; Yc = np.c_[(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z]; return Yc @ E.C[i][:3, :3].T + E.C[i][:3, 3]
STRUCT = re.compile("wall|floor|ceil|door|window|stair|rail|opening|ground|beam|column|glass|curtain|baseboard|human|person|rug|carpet|mat$")
O = []
for o in sc["objects"]:
    if o.get("kind") == "human" or STRUCT.search(str(o.get("category")).lower()): continue
    Y = eye3.corners(o)
    if Y is not None: O.append((str(o["id"]), str(o.get("category")).split("__#")[0], Y.min(0), Y.max(0)))
def explained(Pw):
    best = 0; who = None
    for i_, c_, lo, hi in O:
        f = ((Pw > lo - .15) & (Pw < hi + .15)).all(1).mean()
        if f > best: best, who = float(f), (i_, c_)
    return best, who
fr = pick(); fr = [i for i in fr if sharp(i) > 15]
with cf.ThreadPoolExecutor(4) as ex: A = list(ex.map(ask, fr))
det = []
for i, L in zip(fr, A):
    for d in L:
        n = str(d.get("name", "")).lower(); b = d.get("bbox")
        if SKIPN.search(n) or not (isinstance(b, list) and len(b) == 4 and b[2] > b[0] and b[3] > b[1]): continue
        Pw = lift(i, b)
        if Pw is None: continue
        f, who = explained(Pw); det.append(dict(i=i, t=round(float(E.F[i].get("t", 0)), 1), frame=int(E.F[i]["frame"]), name=n, shape=d.get("shape"), color=d.get("color"), cut=bool(d.get("cut")), bbox=b, c=np.median(Pw, 0).tolist(), n=len(Pw), expl=round(f, 2), who=who, _P=Pw))
print("frames", len(fr), "dets", len(det), "unexplained", sum(d["expl"] < .35 for d in det), "qwen tok", E.tok, flush=True)
import add5
U = [d for d in det if d["expl"] < .35]; G = []
def join(d):
    for g in G:
        if add5.famw(g["m"][0]["name"]) == add5.famw(d["name"]) and np.linalg.norm(np.array(g["c"])[:2] - np.array(d["c"])[:2]) < .7 and abs(g["c"][2] - d["c"][2]) < .7: g["m"].append(d); return
    G.append(dict(c=d["c"], m=[d]))
for d in sorted(U, key=lambda d: -d["n"]):
    if add5.famw(d["name"]): join(d)
# seeds: seen once, look again from other frames that show that place (Loc32 lounge chair, Loc24 microwave: few of the spread frames saw them)
seeds = [g for g in G if len({m["frame"] for m in g["m"]}) < 2 or max(m["t"] for m in g["m"]) - min(m["t"] for m in g["m"]) < 3]; asked = {}
def more(g):
    P = g["m"][0]["_P"]; lo, hi = np.percentile(P, [5, 95], axis=0); v = E.views(eye3.box_corners((lo + hi) / 2, np.maximum(hi - lo + .2, .4)), n=4, gap=3.0); have = {m["frame"] for m in g["m"]}
    return g, [q for q in v if q["frame"] not in have and E.depth(q["i"]) is not None]
L_ = [more(g) for g in seeds[:24]]; idx = sorted({q["i"] for _, v in L_ for q in v})
with cf.ThreadPoolExecutor(4) as ex: AA = dict(zip(idx, ex.map(ask, idx)))
for g, v in L_:
    f = add5.famw(g["m"][0]["name"])
    for q in v:
        i = q["i"]
        for d in AA.get(i, []):
            n = str(d.get("name", "")).lower(); b = d.get("bbox")
            if add5.famw(n) != f or SKIPN.search(n) or not (isinstance(b, list) and len(b) == 4 and b[2] > b[0] and b[3] > b[1]): continue
            Pw = lift(i, b)
            if Pw is None: continue
            c = np.median(Pw, 0); e_, who = explained(Pw)
            if e_ >= .35 or np.linalg.norm(c[:2] - np.array(g["c"])[:2]) > .8 or abs(c[2] - g["c"][2]) > .8: continue
            g["m"].append(dict(i=i, t=round(float(E.F[i].get("t", 0)), 1), frame=int(E.F[i]["frame"]), name=n, shape=d.get("shape"), color=d.get("color"), cut=bool(d.get("cut")), bbox=b, c=c.tolist(), n=len(Pw), expl=round(e_, 2), who=who, _P=Pw)); break
print("seeds", len(seeds), "extra frames", len(idx), flush=True)
out = []
for g in G:
    ts = sorted(m["t"] for m in g["m"])
    if len(g["m"]) < 2 or ts[-1] - ts[0] < 3: continue
    Pw = np.vstack([m["_P"] for m in g["m"]]); names = [m["name"] for m in g["m"]]; nm = max(set(names), key=names.count)
    lo, hi = np.percentile(Pw, [4, 96], axis=0); cc = np.median(Pw, 0)
    out.append(dict(name=nm, names=names, times=ts, c=np.round((lo + hi) / 2, 2).tolist(), size=np.round(hi - lo, 2).tolist(), shape=[m["shape"] for m in g["m"]][:3], color=[m["color"] for m in g["m"]][:3], cut=[m["cut"] for m in g["m"]], views=[dict(frame=m["frame"], t=m["t"], bbox=m["bbox"]) for m in g["m"]], near=[m["who"] for m in g["m"]][:2]))
json.dump(dict(key=a.key, frames=len(fr), dets=[{k: v for k, v in d.items() if k != "_P"} for d in det], found=out, qwen_tok=E.tok, qwen_calls=E.calls), open(a.out, "w"), ensure_ascii=False, indent=0)
for x in out: print(" found", x["name"], x["c"], x["size"], x["times"][:6], x["shape"][:1], flush=True)

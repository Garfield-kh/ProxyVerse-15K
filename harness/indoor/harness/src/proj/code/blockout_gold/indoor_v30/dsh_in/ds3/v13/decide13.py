#!/usr/bin/env python3
# decide13.py: decide8 with all model calls through v13/dsfwd (official deepseek-flash via forwarder, token read inside). URL argument is ignored (pass fwd).
"""decide5.py (decide4 + r1 gates + add_new, retemplate; colours are paint.py at render time): KEY GPU URL ROUND [--t1 S] [--rounds 2]: DeepSeek as the decision-maker, not a free agent (free sessions spent 30 min and 1.3-2.6 M tokens on raw point analysis, Loc26 changed nothing, Loc32 only moved a floor wrongly).
Tools compute evidence (issues3: rays, fit, qwen votes; here also a vote at the fit target, camera inside). DeepSeek gets the whole list once and returns ops as JSON. furn_edit applies them. Detectors re-run, DeepSeek decides once more on what is new. err_c and hole are guards only.
Out: T/ds3/runs/ROUND/ds3/out/ds/KEY/final_scene.json, DECIDE.json (ops, reasons, tokens, seconds)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_CONDA = _v2b_os.environ["V2B_CONDA"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
import json, os, sys, re, time, argparse, subprocess, base64, urllib.request, shutil, concurrent.futures as cf
import numpy as np, cv2
P = (V2B_PROJ); T = f"{P}/data/indoor_v30/dsh_in"; DI = f"{P}/code/blockout_gold/indoor_v30/dsh_in"; X = f"{DI}/ds3"; GOLD = f"{P}/data/indoor_v30/gold"
PY = (V2B_CONDA + "/envs/main/bin/python"); QWEN = os.environ.get("DD_QWEN", (V2B_QWEN_BASE + "/v1"))   # R8: was a hard-coded dead endpoint (variable unused)
ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("gpu"); ap.add_argument("url"); ap.add_argument("round"); ap.add_argument("--t1", type=float, default=1e6); ap.add_argument("--rounds", type=int, default=2); ap.add_argument("--nods", action="store_true"); a = ap.parse_args()
key = a.key; pk = f"{GOLD}/_pkgs/{key}"; St = f"{T}/ds3/starts/{key}"; O = f"{T}/ds3/runs/{a.round}/ds3/out/ds/{key}"; W = f"{T}/ds3/dec/{a.round}/{key}"; os.makedirs(O, exist_ok=True); os.makedirs(W, exist_ok=True); Ex = f"{T}/cands/ds3/examples/{key}"
t00 = time.time(); LOG = dict(key=key, round=a.round, t1=a.t1, rounds=[], tok_in=0, tok_out=0, calls=0)
# views / ask reused from issues3
src = open(f"{X}/v13/issues3.py").read(); seg = src[src.index("cam = json.load"):src.index("def vote(x):")]
exec(seg)
def vote_at(c, size, cat):
    v = views(c, size); res = [(f[3], *ask(f[1], f[2], cat)) for f in v]; y = sum(r[1] == "yes" for r in res); n = sum(r[1] == "no" for r in res)
    return dict(ans="yes" if y >= 2 else "no" if n >= 2 else "unsure", votes=f"yes{y}/no{n}/of{len(res)}", seen=sorted({r[2] for r in res if r[2]})[:3])
def gi_env():
    return dict(os.environ, DSH_OUT=f"{T}/ws", DSH_SID=key, DSH_SNAP=f"{DI}/p1snap_f4n/lib", PATH=(V2B_CONDA + "/envs/geomchk/bin:") + os.environ["PATH"], CUDA_VISIBLE_DEVICES=a.gpu)
def metrics(p):
    r = subprocess.run(["python3", f"{DI}/tools/gi.py", "metrics", p], env=gi_env(), capture_output=True, text=True, timeout=300); return json.loads(re.sub(r" \(\d+ s\)$", "", r.stdout.split("\n")[0]))
def issues(scene, tag):
    out = f"{W}/{tag}.md"; r = subprocess.run([PY, f"{X}/v13/issues3.py", key, scene, out, "--gpu", a.gpu, "--t1", str(a.t1)], capture_output=True, text=True, timeout=600)
    if r.returncode: raise SystemExit("issues failed " + r.stdout[-300:] + r.stderr[-300:])
    return json.load(open(out + ".json"))
def rec(x, kind):
    d = dict(kind=kind, id=x["id"], cat=x["cat"], c=x["c"], size=x["size"], rays_hit=x["hit"], rays_behind=x["thru"], vote=x.get("vote"), votes=x.get("votes"), seen=x.get("seen"))
    if "t_thru" in x and kind == "doubtful": d["t_thru"] = x["t_thru"]
    if "fit" in x:
        q = x["fit"]; d["fit"] = dict(dx=q["dx"], dy=q["dy"], surface_points_before=q["s0"], surface_points_after=q["s1"])
        if "vote_at_fit" in x: d["vote_at_fit"] = x["vote_at_fit"]
    if kind == "missing": d["ref"] = f"{x['src']}:{x['id']}"; d["unexplained_rays"] = x.get("new")
    if kind == "structure": d["frames_seen_through"] = x.get("n_thru_f")
    return d
RULES = open(f"{X}/v8/rules8.txt").read() + (("\n\nMore worked examples:\n" + open(f"{X}/teach_extra.txt").read()) if os.path.exists(f"{X}/teach_extra.txt") else "")
sys.path.insert(0, X); sys.path.insert(0, f"{X}/v6"); sys.path.insert(0, f"{X}/v13"); import dsfwd, eye3, add5
assert eye3.__file__.startswith(f"{X}/v13/"), eye3.__file__
E = eye3.Eye(key, a.t1); ECACHE = {}
WALLS5 = add5.obbs(json.load(open(f"{St}/start.json")), re.compile("wall")); E.wall = lambda p_, q_: bool(add5.seg_hits(p_, q_, WALLS5))
TEMP = re.compile("person|people|man|woman|hand|arm|bag|food|cloth|fabric|towel|box|package|blur|dark|floor|wall$|unclear|no answer")
def see(i, sc_by, align=False):
    """eyes for one item. i: decision item. Adds eye, photo_fit, ray_fit_photo."""
    o = sc_by.get(i.get("id")) if i["kind"] != "missing" else None
    Xc = eye3.corners(o) if o is not None else eye3.box_corners(i["c"], i["size"])
    if Xc is None: return i
    ck = (i.get("ref") or i["id"], tuple(np.round(Xc.mean(0), 1)))
    if ck not in ECACHE:
        A = E.look(Xc, i["cat"]); ECACHE[ck] = (A, E.fit(Xc, A, i["cat"]))
    A, F = ECACHE[ck]; S = eye3.summary(A); S.pop("colors", None); i["eye"] = S; i["_A"] = A
    if F: i["photo_fit"] = F
    if i.get("fit"):
        B = [q for q in A if q.get("box") and not q.get("cut") and q.get("inside") == "this"]
        if len(B) >= 2:
            i["ray_fit_photo"] = dict(iou_now=round(E.iou_at(Xc, B)[0], 2), iou_at_ray_fit=round(E.iou_at(Xc + [i["fit"]["dx"], i["fit"]["dy"], 0], B)[0], 2))
    return i
SCOPE = re.compile("bag|backpack|luggage|suitcase|food|package|parcel|laundry|clothes")
NOPLACE = re.compile("cabinet|counter|sink|oven|stove|fridge|refrig|appliance|dishwasher|washer|dryer|stair|toilet|tub|shower|wardrobe|closet|hood|microwave|bag|backpack|container|box|vase|food|cup|laptop|cloth")
def fit_ok(f, cat=""):
    """built-ins do not change between recordings and qwen's box of a sink or cabinet is not the piece's box (Loc47 first run: 8 of 11 places were built-ins or clutter)"""
    if not f or NOPLACE.search(str(cat).lower()) or f["iou1"] < .65 or f["iou1"] - f["iou0"] < .12 or not (.7 <= f["sh"] <= 1.3 and .7 <= f["sv"] <= 1.3): return False
    real = [(p_, q_) for p_, q_ in f["per_view"] if p_ > 0]     # twelfth: a pair starting at 0 means the piece was not in that frame, the mean gain was fake (Loc34 h1_v_couch_6 real views .84/.93/.81 -> .89/.78/.92 counted as .65 -> .90)
    if len(real) < 2 or np.mean([q_ - p_ for p_, q_ in real]) < .12 or sum(q_ >= p_ for p_, q_ in real) * 3 < len(real) * 2: return False
    dist = float(np.hypot(f["dx"], f["dy"]))
    if (dist > .35 and f["views"] < 3) or dist > 1.0 or (re.search("sofa|couch|bed|armchair|recliner", str(cat).lower()) and f["sv"] < .85): return False
    better = sum(b >= a for a, b in f["per_view"]); return better >= max(2, len(f["per_view"]) - 1) and sorted(b for a, b in f["per_view"])[len(f["per_view"]) // 2] >= .55 and np.hypot(f["dx"], f["dy"]) <= 1.3
def del_ok(q):
    e = q.get("eye") or {}; return q.get("kind") == "clutter" or (e.get("empty_seen_through", 0) >= 2 and e.get("this", 0) == 0)
def del_other_ok(q):
    e = q.get("eye") or {}
    if e.get("this", 0) or e.get("other", 0) < 2: return False
    W = [set(re.findall("[a-z]+", str(p.get("what")).lower())) for p in e["per_photo"] if p.get("inside") == "other" and p.get("exposed") in ("full", "part") and not TEMP.search(str(p.get("what")).lower())]
    return any(W[i] & W[j] for i in range(len(W)) for j in range(i + 1, len(W)))
def del_other_strict(q, Wl):
    A = [x for x in q.get("_A", []) if x.get("inside") == "other" and x.get("exposed") in ("full", "part")]; c = np.array(q["c"], float)
    return sum((x.get("on") or 0) >= .3 and not add5.seg_hits(E.pos[E.idx[x["frame"]]], c, Wl, skip=(q.get("id"),)) for x in A) >= 2
def add_ok(q):
    e = q.get("eye") or {}; return e.get("this", 0) >= 2
def place(sc, id_, f):
    """move + resize one piece by a photo fit; things standing on it go along"""
    o = next(x for x in sc["objects"] if str(x.get("id")) == id_); Xc = eye3.corners(o); c = Xc.mean(0); z0 = Xc[:, 2].min(); top = Xc[:, 2].max(); hang = bool(eye3.HANG.search(str(o.get("category")).lower())); d = np.array([f["dx"], f["dy"], f["dz"]], float); sh, sv = f["sh"], f["sv"]
    lo, hi = Xc[:, :2].min(0), Xc[:, :2].max(0); carried = []
    for p in sc["objects"]:
        if p is o or p.get("kind") == "human" or STRUCT.search(str(p.get("category")).lower()): continue
        Y = eye3.corners(p)
        if Y is None: continue
        m = Y[:, :2].mean(0)
        if SCOPE.search(str(p.get("category")).lower()) or SCOPE.search(str(p.get("id")).lower()): continue     # twelfth: seminar bag went with its table onto a laptop; bags stay where they are
        if (m > lo).all() and (m < hi).all() and abs(Y[:, 2].min() - top) < .12: carried.append(p)
    def z_(z): return (c[2] + (z - c[2]) * sv) if hang else (z0 + (z - z0) * sv)
    def f_(b):
        q = np.array(b["center"], float); q[:2] = c[:2] + (q[:2] - c[:2]) * sh; q[2] = z_(q[2]); b["center"] = (q + d).tolist()
        z = np.array(b["size"], float); z[:2] *= sh; z[2] *= sv; b["size"] = z.tolist()
    def w_(x, fn):
        if isinstance(x, dict):
            if isinstance(x.get("center"), list) and len(x["center"]) == 3 and "size" in x: fn(x)
            for v in x.values(): w_(v, fn)
        elif isinstance(x, list):
            for v in x: w_(v, fn)
    w_({"b": o.get("boxes"), "p": o.get("parts")}, f_)
    dt = d + [0, 0, z_(top) - top]
    def g_(b): b["center"] = (np.array(b["center"], float) + dt).tolist()
    for p in carried: w_({"b": p.get("boxes"), "p": p.get("parts")}, g_)
    return [str(p["id"]) for p in carried]
def rule_ops(items):
    """same evidence, same hard filters, no DeepSeek: the RULES text as code. For the comparison asked on: what does DeepSeek add over start + deterministic detection."""
    ops = []
    for i in items:
        k = i["kind"]
        if k in ("gone", "doubtful", "align", "suspect", "clutter"):
            if k != "align" and del_ok(i): ops.append(dict(op="del", id=i["id"], why="rule empty x2"))
            elif k != "align" and del_other_ok(i): ops.append(dict(op="del_other", id=i["id"], why="rule other x2"))
            elif fit_ok(i.get("photo_fit"), i["cat"]): ops.append(dict(op="place", id=i["id"], why="rule photo fit"))
            else: ops.append(dict(op="keep", id=i["id"], why="rule keep"))
        elif k == "missing":
            ops.append(dict(op="add", ref=i["ref"], why="rule eye") if add_ok(i) else dict(op="keep", id=i["id"], why="rule skip"))
    return ops
def ask_ds(items, extra):
    if a.nods: return rule_ops(items)
    """near items go together (a move needs its candidate next to it); Loc32: 60+ items in one call ran out of output in reasoning"""
    srt = sorted(items, key=lambda i: (round(i["c"][2] / 2.2), round(i["c"][0] / 3), round(i["c"][1] / 3))); ch = [srt[i:i + 10] for i in range(0, len(srt), 10)] or [[]]
    with cf.ThreadPoolExecutor(2) as ex: R_ = list(ex.map(lambda c: ask_one(c, extra), ch))
    return [o for r in R_ for o in r]
def ask_one(items, extra):
    body = dict(model="deepseek-flash", temperature=0.2, max_tokens=20000, messages=[dict(role="system", content=RULES), dict(role="user", content=extra + "\nITEMS:\n" + "\n".join(json.dumps({k_: v_ for k_, v_ in i.items() if k_ != "_A"}, ensure_ascii=False) for i in items))])
    for k in range(3):
        try:
            r = dsfwd.post(body, 900, "decide")
            LOG["calls"] += 1; u = r.get("usage") or {}; LOG["tok_in"] += u.get("prompt_tokens", 0); LOG["tok_out"] += u.get("completion_tokens", 0)
            t = r["choices"][0]["message"]["content"]; m = re.search(r"\{.*\}", t, re.S); return json.loads(m.group(0))["ops"]
        except Exception as e: print("ds retry", k, repr(e)[:160], flush=True)
    raise SystemExit("DeepSeek gave no ops")
FIXED = re.compile("railing|counter|cabinet|stair|fireplace|oven|hood|sink|television|^tv|display|picture|art|painting|mirror|wardrobe|closet|built|radiator|shower|toilet|bathtub|tub")
HANG = re.compile("fireplace|television|^tv|display|picture|art|painting|mirror")
PTS = None
def wall_groups(cur, xs):
    """things fixed to a wall do not move alone. If several ask to go through their wall, the wall is what is off (Loc26: fit pushed the fireplace behind the wall). Wall position: strongest sensor point plane along the wall normal, not the box fit (fit is unreliable on walls)."""
    global PTS
    if PTS is None:
        Q = np.load(f"{pk}/materials/points.npz")["P"]; PTS = Q[np.isfinite(Q).all(1) & (np.abs(Q) < 200).all(1)]
    sc = json.load(open(cur)); cm = pos.mean(0); out = {}
    W_ = []
    for o in sc["objects"]:
        if "wall" not in str(o.get("category")).lower(): continue
        for q in (o.get("parts") or o.get("boxes") or []):
            if "center" not in q or "size" not in q: continue
            c = np.array(q["center"], float); h = np.array(q["size"], float) / 2; R = np.array(q.get("R", np.eye(3)), float); ax = int(np.argmin(h[:2]))
            if h[:2].max() < .6: continue
            W_.append((o, c, h, R, ax))
    for x in xs:
        c = np.array(x["c"], float); best = None
        for o, wc, h, R, ax in W_:
            L = R.T @ (c - wc); gap = abs(L[ax]) - h[ax]; ot = 1 - ax
            if gap < .45 and abs(L[ot]) < h[ot] and abs(L[2]) < h[2] and (best is None or gap < best[0]): best = (gap, o, wc, h, R, ax)
        if best is None: continue
        _, o, wc, h, R, ax = best; n = R[:, ax].copy(); n[2] = 0; n /= np.linalg.norm(n); t = R[:, 1 - ax]
        side = 1 if (pos.mean(0) - wc) @ n > 0 else -1; n = n * side
        X = PTS - wc; dn = X @ n - h[ax]; dt = X @ t; dz = X @ R[:, 2]
        m = (np.abs(dn) < .8) & (np.abs(dt) < h[1 - ax]) & (np.abs(dz) < h[2]) & (np.abs(PTS[:, 2] - cm[2]) < 1.6)
        if m.sum() < 500: continue
        hh, e = np.histogram(dn[m], np.arange(-.8, .81, .04)); hh = np.convolve(hh, [1, 2, 1], "same"); i = int(hh.argmax()); sh = float((e[i] + e[i + 1]) / 2)
        k = str(o["id"]); g = out.setdefault(k, dict(kind="wall_group", id=k, cat="wall", c=x["c"], size=x["size"], rays_hit=0, rays_behind=0, members=[], plane_shift=round(sh, 2), plane_points=int(hh[i]), points_near=int(m.sum()), dx=round(float(n[0] * sh), 2), dy=round(float(n[1] * sh), 2), n=n, wc=wc, h=h, ax=ax)); g["members"].append(dict(id=x["id"], cat=x["cat"], vote=x.get("vote"), fit_along_normal=round(float(x["fit0"]["dx"] * n[0] + x["fit0"]["dy"] * n[1]), 2)))
    res = []
    for k, g in out.items():
        if abs(g["plane_shift"]) < .1: continue
        have = {m["id"] for m in g["members"]}; n, wc, hw = g.pop("n"), g.pop("wc"), g.pop("h"); ax = g.pop("ax")
        for o in sc["objects"]:      # everything else hanging on that wall goes with it
            if not HANG.search(str(o.get("category")).lower()) or str(o["id"]) in have: continue
            b = aabb(o)
            if b is not None and abs(((b[0] + b[1]) / 2 - wc) @ n) - hw[ax] < .45 and abs(((b[0] + b[1]) / 2 - wc) @ np.cross(n, [0, 0, 1.])) < hw[:2].max(): g["members"].append(dict(id=str(o["id"]), cat=str(o.get("category")), vote=None))
        res.append(g)
    return res
def aabb(o):
    L = [(np.array(p["center"], float), np.array(p["size"], float) / 2) for p in (o.get("parts") or o.get("boxes") or []) if "center" in p and "size" in p]
    return (np.min([c - h for c, h in L], 0), np.max([c + h for c, h in L], 0)) if L else None
STRUCT = re.compile("wall|floor|ceil|door|window|stair|rail|opening|ground|rug|carpet|mat$")
def dup_of(ref, objs):
    """candidate overlaps a piece already there (Loc26: TV moved in round 1, the old TV of another model added in round 2): rugs and structure do not count"""
    s_, i_ = ref.split(":", 1); fs = f"{Ex}/same_home/{s_}.json"
    if not os.path.exists(fs): return "nosrc"
    c = next((o for o in json.load(open(fs))["objects"] if str(o.get("id")) == i_), None); b = aabb(c) if c else None
    if b is None: return "noobj"
    v = np.prod(np.maximum(b[1] - b[0], .02))
    for o in objs:
        if o.get("kind") == "human" or STRUCT.search(str(o.get("category")).lower()): continue
        q = aabb(o)
        if q is None: continue
        ov = np.prod(np.maximum(np.minimum(b[1], q[1]) - np.maximum(b[0], q[0]), 0)); vq = np.prod(np.maximum(q[1] - q[0], .02))
        if ov > .25 * min(v, vq): return str(o["id"])
    return None
FAM = [("plant", "plant|tree|flower"), ("seat", "sofa|couch|seat|chair|stool|ottoman|bench"), ("screen", "tv|television|display|monitor"), ("table", "table|desk"), ("bed", "bed"), ("fridge", "fridge|refrigerator"), ("lamp", "lamp|light|pendant")]
def fam(c):
    c = str(c).lower(); return next((n for n, r in FAM if re.search(r, c)), c)
def near_same(ref, objs, dels):
    """same kind of thing already within 1.5 m: that is the thing the rays saw (Loc26 d2: a second big plant next to the real one, a second TV)"""
    s_, i_ = ref.split(":", 1); c = next((o for o in json.load(open(f"{Ex}/same_home/{s_}.json"))["objects"] if str(o.get("id")) == i_), None); b = aabb(c) if c else None
    if b is None: return None
    m = (b[0] + b[1]) / 2; f = fam(c.get("category"))
    for o in objs:
        if str(o.get("id")) in dels or o.get("kind") == "human" or fam(o.get("category")) != f: continue
        q = aabb(o)
        if q is not None and np.linalg.norm(((q[0] + q[1]) / 2 - m)[:2]) < 1.5 and abs(((q[0] + q[1]) / 2 - m)[2]) < 1.5: return str(o["id"])
    return None
import gone5
def apply(cur, ops, out):
    cmd = []; ok = []; S0 = json.load(open(cur))["objects"]; have = {str(o["id"]) for o in S0}; added = []
    DO = [o for o in ops if o.get("op") == "del_other" and KIND.get(o.get("id"))]
    for x in DO:
        if any(y is not x and np.linalg.norm(np.array(KIND[x["id"]]["c"], float) - np.array(KIND[y["id"]]["c"], float)) < 1.5 for y in DO): x["op"] = "keep"; x["skipped"] = "two pieces each called the other"
    dels = {o.get("id") for o in ops if o.get("op") in ("del", "del_other")}; moved = set(); places = []; Wl0 = add5.obbs(json.load(open(cur)))
    for o in ops:
        t = o.get("op")
        if t == "del_other": t = "del"
        if t == "move": o["skipped"] = "raw moves are off, only photo_fit"; continue
        if t == "place":
            q = KIND.get(o.get("id"))
            if o.get("id") in dels: o["skipped"] = "del and place"; continue
            if not q or q["kind"] == "missing" or not fit_ok(q.get("photo_fit"), q["cat"]) or o.get("id") not in have: o["skipped"] = "photo fit too weak"; continue
            Wl = add5.obbs(json.load(open(cur))); f_ = q["photo_fit"]; c0 = np.array(q["c"], float); c1 = c0 + [f_["dx"], f_["dy"], f_["dz"]]; fr_ = [E.pos[i] for i in (int(np.argmin(np.abs(np.array([x.get("t", 0) for x in E.F]) - t))) for t in f_["at_s"])]; hb = sum(bool(add5.seg_hits(p_, c1, Wl)) for p_ in fr_); h0 = sum(bool(add5.seg_hits(p_, c0, Wl)) for p_ in fr_)
            if add5.seg_hits(c0, c1, Wl) or hb * 2 > len(fr_) and hb > h0: o["skipped"] = "would end behind a wall or glass"; continue
            if float(np.hypot(f_["dx"], f_["dy"])) > .35 and (q.get("eye") or {}).get("other", 0) >= 1: o["skipped"] = "far move, one photo saw something else"; continue
            places.append(o); continue
        if t in ("move", "move_group") and (o.get("id") in dels or o.get("id") in moved): o["skipped"] = "two ops on one piece"; continue   # Loc32: del + move of one id failed the whole batch
        if t == "move": moved.add(o.get("id"))
        if t == "move" and o.get("id") in have and (abs(float(o.get("dx", 0))) + abs(float(o.get("dy", 0)))) > 0: cmd += ["--move", o["id"], str(o["dx"]), str(o["dy"])]; ok.append(o)
        elif t == "del" and o.get("id") in have:
            q = KIND.get(o["id"])
            ry = gone5.rays_ok(q, q.get("cat")) if q else (False, "")
            if ry[0]: o["gone"] = dict(ok=True, why="rays: " + ry[1]); cmd += ["--del", o["id"]]; ok.append(o); continue
            if not q or not (del_ok(q) if o.get("op") == "del" else (del_other_ok(q) and del_other_strict(q, Wl0))): o["skipped"] = "delete needs two photos showing the free place"; continue
            g_ = gone5.gone(E, next(x for x in S0 if str(x["id"]) == o["id"]), eye3); o["gone"] = {k_: g_[k_] for k_ in ("ok", "why", "frames_near", "on", "through")}
            if not g_["ok"]: o["skipped"] = "gone5: " + g_["why"]; continue
            cmd += ["--del", o["id"]]; ok.append(o)
        elif t == "move_group" and o.get("id") in have:
            q = KIND.get(o["id"])
            if not q or q["kind"] != "wall_group": o["skipped"] = "not a wall group"; continue
            for i_ in [o["id"]] + [m["id"] for m in q["members"]]:
                if i_ in have: cmd += ["--move", i_, str(q["dx"]), str(q["dy"])]
            ok.append(o)
        elif t == "add" and ":" in str(o.get("ref")):
            if not add_ok(CAND.get(o["ref"]) or {}): o["skipped"] = "add needs two photos of it"; continue
            d = dup_of(o["ref"], S0 + added)
            if d: o["skipped"] = "overlaps " + d; continue
            d = near_same(o["ref"], S0 + added, {str(q.get("id")) for q in ops if q.get("op") == "del"})
            if d: o["skipped"] = "same kind nearby " + d; continue
            q = CAND.get(o["ref"])
            if q and q["rays_behind"] > .5 * max(q.get("unexplained_rays") or 0, 1): o["skipped"] = f"seen through {q['rays_behind']}/{q.get('unexplained_rays')}"; continue
            s_, i_ = o["ref"].split(":", 1); added += [e for e in json.load(open(f"{Ex}/same_home/{s_}.json"))["objects"] if str(e.get("id")) == i_]
            cmd += ["--add", o["ref"]]; ok.append(o)
    if places:
        sc_ = json.load(open(cur))
        for o in places: o["carried"] = place(sc_, o["id"], KIND[o["id"]]["photo_fit"]); ok.append(o)
        cur = out + ".pl.json"; json.dump(sc_, open(cur, "w"), ensure_ascii=False)
    if not cmd: shutil.copy(cur, out); return ok
    r = subprocess.run([PY, f"{X}/furn_edit.py", cur, out] + cmd, cwd=Ex, capture_output=True, text=True, timeout=120)
    if r.returncode: print("furn_edit failed", r.stdout[-300:], r.stderr[-300:], flush=True); shutil.copy(cur, out); return []
    return ok
cur = f"{W}/r0.json"; shutil.copy(f"{St}/start.json", cur); m0 = metrics(cur); LOG["start"] = m0; EYE0 = subprocess.run([PY, f"{X}/eye_check.py", cur], capture_output=True, text=True).returncode; LOG["eye_start_fail"] = EYE0; print("start", m0, flush=True); seen_ids = set()
for R in range(1, a.rounds + 1):
    t0 = time.time(); J = issues(cur, f"r{R}"); ti = time.time() - t0
    gone, odd, miss, wrong = J["gone"], J["odd"], J["missing"], J["wrong"]
    FS = {str(x["id"]): x for x in json.load(open(f"{W}/r{R}.md.fs.json"))["rows"] if x["src"] == "scene"}
    if R > 1:      # a move must keep its rays: Loc26 fit pushed the fireplace behind its wall, surface points up, thing gone from view
        rv = [o for o in LOG["rounds"][-1].get("ops", []) if o.get("op") == "move" and o.get("id") in FS and o.get("id") in FS0 and not o.get("dropped") and FS[o["id"]]["hit"] < .5 * FS0[o["id"]]["hit"]]
        if rv:
            sc = json.load(open(cur)); pv = {str(e["id"]): e for e in json.load(open(PREV))["objects"]}
            sc["objects"] = [pv[str(e["id"])] if any(str(e["id"]) == o["id"] for o in rv) else e for e in sc["objects"]]; cur2 = f"{W}/r{R}_rv.json"; json.dump(sc, open(cur2, "w"), ensure_ascii=False); cur = cur2
            for o in rv: o["reverted"] = f"rays {FS0[o['id']]['hit']}->{FS[o['id']]['hit']}"
            print("reverted", [o["id"] for o in rv], flush=True)
    FS0 = FS; PREV = cur
    fx = [x for x in gone + odd if "fit" in x and FIXED.search(str(x["cat"]).lower())]
    for x in fx: x["fit0"] = x.pop("fit")     # fixed things do not change between recordings; they go with their wall or stay
    WG = []     # walls stay unless photos say otherwise (teacher 4 recordings: 0 walls moved by rays; decide3 moved walls and everything on them by 5-10 cm)
    fl = [x for x in gone + odd if "fit" in x]
    def vf(x):
        c = np.array(x["c"], float) + [x["fit"]["dx"], x["fit"]["dy"], 0]; x["vote_at_fit"] = vote_at(c, x["size"], x["cat"])
    CAND = {}
    items = [rec(x, "gone") for x in gone] + [rec(x, "doubtful") for x in odd] + [rec(x, "missing") for x in miss]
    scb = {str(o.get("id")): o for o in json.load(open(cur))["objects"]}; t_e = time.time()
    al = []
    if R == 1:     # things nobody flagged can still sit wrong: teacher's moves and resizes were mostly here (TV, pictures, shelves)
        fl_ids = {i.get("id") for i in items}
        al = [o for i_, o in scb.items() if i_ not in fl_ids and o.get("kind") != "human" and not STRUCT.search(str(o.get("category")).lower()) and aabb(o) is not None and not re.search("human|person|baseboard|beam|column|glass", str(o.get("category")).lower())]
        al = sorted(al, key=lambda o: (not SCOPE.search(str(o.get("category")).lower()), -float(np.prod(np.sort(aabb(o)[1] - aabb(o)[0])[1:]))))
        al = [o for o in al if len(E.views(eye3.corners(o), 2)) >= 2][:40]     # whatever two photos can see, not only what rays report (Loc26: art hangs flat, rays barely count it)
        al = [dict(kind="align", id=str(o["id"]), cat=str(o.get("category")).split("__#")[0], c=np.round((aabb(o)[0] + aabb(o)[1]) / 2, 2).tolist(), size=np.round(aabb(o)[1] - aabb(o)[0], 2).tolist(), rays_hit=FS.get(str(o["id"]), {}).get("hit", 0), rays_behind=FS.get(str(o["id"]), {}).get("thru", 0)) for o in al]
    with cf.ThreadPoolExecutor(6) as ex: list(ex.map(lambda i: see(i, scb), items + al))
    n_al = len(al)
    for i in al:      # sweep by eye: the wrong-thing errors teacher found were never in the report (cabinet box over a window, cart that is not there)
        e_ = i.get("eye") or {}
        if SCOPE.search(str(i["cat"]).lower()): i["kind"] = "clutter"
        elif e_.get("this", 0) == 0 and (e_.get("empty_seen_through", 0) >= 1 or e_.get("other", 0) >= 2): i["kind"] = "suspect"
    al = [i for i in al if i["kind"] != "align" or fit_ok(i.get("photo_fit"), i["cat"])]; items += al
    for i in items:     # same-kind pieces already standing near a candidate
        if i["kind"] == "missing":
            f_ = fam(i["cat"]); c_ = np.array(i["c"], float); i["same_kind_near"] = [dict(id=k_, dist=round(float(np.linalg.norm(((aabb(o)[0] + aabb(o)[1]) / 2 - c_)[:2])), 1)) for k_, o in scb.items() if o.get("kind") != "human" and fam(o.get("category")) == f_ and aabb(o) is not None and np.linalg.norm(((aabb(o)[0] + aabb(o)[1]) / 2 - c_)[:2]) < 2.5][:4]
    CAND = {i["ref"]: i for i in items if i["kind"] == "missing"}
    te = time.time() - t_e; print("eyes", len(items), "of which align", len(al), "of", n_al, "qwen calls", E.calls, f"{te:.0f}s", flush=True)
    ik = lambda i: f"{i.get('ref') or i['id']}@{np.round(np.array(i['c'], float), 1).tolist()}"    # a piece that moved gets a fresh decision
    n_det = dict(gone=len(gone), doubtful=len(odd), missing=len(miss), structure=len(wrong), wall_groups=len(WG)); items = [i for i in items + WG if ik(i) not in seen_ids]; KIND = {i["id"]: i for i in items if "id" in i}
    ci = subprocess.run([PY, f"{X}/cam_inside.py", cur], capture_output=True, text=True).stdout.split("\n")[1:9]
    if not items: LOG["rounds"].append(dict(r=R, detectors=n_det, items=0, applied=0, ops=[])); print("round", R, "detectors", n_det, "nothing new to decide", flush=True); break
    t1 = time.time(); ops = ask_ds(items, ("Earlier rounds already decided other items; these are what the detectors still report.\n" if R > 1 else "") + "camera_inside:\n" + "\n".join(ci)); td = time.time() - t1
    nxt = f"{W}/r{R}.json"; done = apply(cur, ops, nxt); m1 = metrics(nxt)
    eye = subprocess.run([PY, f"{X}/eye_check.py", nxt], capture_output=True, text=True).returncode
    bad = m1["err_c_approx"] > m0["err_c_approx"] + .04 or m1["hole"] > m0["hole"] + .01 or (eye and not EYE0)
    if bad and len(done) > 1:      # replay one by one, drop only the ops that hurt by themselves (Loc24: 11 ops rejected together, the good ones lost too)
        c2 = cur; mc = metrics(cur); kept = []
        for j, o in enumerate(done):
            t_ = f"{W}/r{R}_t{j}.json"
            if not apply(c2, [o], t_): continue
            mt = metrics(t_)
            if mt["err_c_approx"] > mc["err_c_approx"] + .012 or mt["hole"] > mc["hole"] + .005: o["dropped"] = f"err {mc['err_c_approx']:.3f}->{mt['err_c_approx']:.3f} hole {mt['hole']:.3f}"; continue
            c2 = t_; mc = mt; kept.append(o)
        shutil.copy(c2, nxt); done = kept; m1 = mc; eye = subprocess.run([PY, f"{X}/eye_check.py", nxt], capture_output=True, text=True).returncode
        bad = m1["err_c_approx"] > m0["err_c_approx"] + .04 or m1["hole"] > m0["hole"] + .01 or (eye and not EYE0)
    byk = {i.get("ref") or i["id"]: i for i in items}
    for o in ops:
        q = byk.get(o.get("ref") or o.get("id"))
        if q: o["kind"] = q["kind"]; o["cat"] = q["cat"]; o["c"] = q["c"]; o["size"] = q["size"]; o["evidence"] = dict(hit=q["rays_hit"], behind=q["rays_behind"], votes=q.get("votes"), seen=q.get("seen"), vote_at_fit=q.get("vote_at_fit"))
    LOG["rounds"].append(dict(r=R, detectors=n_det, items=len(items), ops=ops, applied=len(done), metric=m1, guard_rejected=bad, s_issues=round(ti), s_ds=round(td), s_eye=round(te), eye_items=[{k_: i.get(k_) for k_ in ("kind", "id", "ref", "cat", "c", "size", "rays_hit", "rays_behind", "fit", "eye", "photo_fit", "ray_fit_photo")} for i in items]))
    print("round", R, "items", len(items), "applied", len(done), m1, "rejected" if bad else "", f"issues {ti:.0f}s ds {td:.0f}s", flush=True)
    seen_ids |= {ik(i) for i in items}
    if bad: break
    cur = nxt
    if not done: break
exec(open(f"{X}/v6/stage5.py").read())
shutil.copy(cur, f"{O}/final_scene.json"); LOG["seconds"] = round(time.time() - t00); LOG["qwen_calls"] = E.calls; LOG["qwen_tok"] = E.tok; LOG["final"] = metrics(cur); json.dump(LOG, open(f"{O}/DECIDE.json", "w"), ensure_ascii=False, indent=1)
print("DECIDE_DONE", key, a.round, LOG["seconds"], "s tokens", LOG["tok_in"], LOG["tok_out"], "calls", LOG["calls"], LOG["final"], flush=True)

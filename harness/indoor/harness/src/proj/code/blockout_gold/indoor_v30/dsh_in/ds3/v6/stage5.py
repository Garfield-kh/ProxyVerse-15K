import os
import cv2
SOLIDK = ('cabinet', 'shelf_open', 'wardrobe', 'dresser', 'fridge', 'bookcase')
# ---- v5 stages, exec'd at the end of decide5 (globals: E, cur, key, W, O, a, LOG, PY, X, aabb, ...)
import tpl5, add5, math
def ds_json(system, user, tag):
    if a.nods: return None
    body = dict(model="deepseek-flash", temperature=0.2, max_tokens=16000, messages=[dict(role="system", content=system), dict(role="user", content=user)])
    for k in range(3):
        try:
            r = json.loads(urllib.request.urlopen(urllib.request.Request(a.url + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900).read()); LOG["calls"] += 1; u = r.get("usage") or {}; LOG["tok_in"] += u.get("prompt_tokens", 0); LOG["tok_out"] += u.get("completion_tokens", 0)
            return json.loads(re.search(r"\{.*\}", r["choices"][0]["message"]["content"], re.S).group(0))["ops"]
        except Exception as e: print(tag, "ds retry", k, repr(e)[:120], flush=True)
    return None
E.idx = {int(f["frame"]): i for i, f in enumerate(E.F)}
ADD = """You add pieces to a blockout of a real home for ONE recording. Tools found big things in photos of this recording that no piece of the model explains; a person compares the render with the video. A wrong add is worse than a missed add.
Each item: name (what the vision model called it), shapes, times seen (seconds), size L W H (m), on_floor, eye (a second look at the place: this = photos showing that kind of thing, other, empty), eye_what, eye_beside, near (same-kind pieces of the model nearby, with distance in m).
Add only a lasting piece of furniture or a big appliance. Skip: clutter, people, things carried, a thing that is part of a neighbour (a chair arm, a counter end), a thing whose names disagree (eye_what names something else), a thing that is probably one of the `near` pieces drawn at a slightly wrong place. A row of same chairs or stools at one table is normal: a further one is fine when it stands clear of its neighbours.
Answer JSON only: {"ops":[{"op":"add_new","i":N,"tpl":"KIND","why":"..."},{"op":"skip","i":N,"why":"..."}]}. why under 14 words, naming the photo fact. KIND from this list:
""" + "\n".join(f"{k}: {v}" for k, v in tpl5.menu().items())
def orient(it):
    """which way a new piece faces, from data only. Back of seats: side with the higher sensor points. Appliances and cabinets: the side photos see."""
    yaw = it["yaw"]; c = np.array(it["c"][:2]); k = it["tpl"]; ca, sa = math.cos(yaw), math.sin(yaw); ax = np.array([-sa, ca])     # local +y in world
    if k in ("chair", "armchair", "sofa", "bed"):
        Q = np.load(f"{pk}/materials/points.npz")["P"]; d = Q[:, :2] - c; lx = d @ np.array([ca, sa]); ly = d @ ax; L, Wd, H = it["size"]; z = Q[:, 2] - it["z0"]; m = (abs(lx) < L / 2) & (abs(ly) < Wd / 2 + .05) & (z > .6 * H) & (z < H + .1)
        if m.sum() >= 20: return yaw if ly[m].mean() >= 0 else yaw + math.pi, "points"
        return yaw, "unknown"
    if k in ("cabinet", "microwave", "stove", "fridge", "washer", "desk", "nightstand_closed"):
        cam = E.pos[[E.idx[t] for t in it.get("frames", []) if t in E.idx]]
        if len(cam): return (yaw if (cam[:, :2] - c).mean(0) @ ax < 0 else yaw + math.pi), "views"
    return yaw, "n/a"
t0 = time.time(); sw = f"{W}/sweep.json"; r_ = subprocess.run([PY, f"{X}/v5/sweep5.py", key, cur, sw, "--t1", str(a.t1) if a.t1 < 1e5 else "1000000"], capture_output=True, text=True, timeout=500); print("sweep", r_.stdout[-300:], r_.stderr[-200:], flush=True)
LOG["adds"] = dict(items=[], ops=[], applied=[])
if os.path.exists(sw) and r_.returncode == 0:
    J = json.load(open(sw)); sc = json.load(open(cur)); I = add5.run(E, sc, J); LOG["adds"]["items"] = I; LOG["qwen_tok_sweep"] = J.get("qwen_tok"); P_ = [i for i in I if not i.get("why_not")]
    fr_ = {tuple(f["times"]): [v["frame"] for v in f["views"]] for f in J["found"]}
    for n, i in enumerate(P_):
        i["i"] = n; i["frames"] = fr_.get(tuple(i["times"]), []); c_ = np.array(i["c"][:2]); i["near"] = [dict(id=x[0], cat=x[1], dist=round(float(np.linalg.norm(((x[2] + x[3]) / 2)[:2] - c_)), 1)) for x in add5.aabbs(sc) if add5.famw(x[1]) == i["fam"] and np.linalg.norm(((x[2] + x[3]) / 2)[:2] - c_) < 2.5][:4]
    if os.environ.get("V2B_STAGE5_ADD", "0") == "1":   # harness: off by default; not enabled when the released data was produced
        ops = ds_json(ADD, "ITEMS:\n" + "\n".join(json.dumps({k_: v_ for k_, v_ in i.items() if k_ not in ("frames", "yaw", "z0", "fam", "kind", "colors")}, ensure_ascii=False) for i in P_), "add") if P_ else []
    else:
        ops = []
        if P_: print("add off (V2B_STAGE5_ADD not 1): no add request, scene kept", flush=True)
    if a.nods: ops = []
    ops = ops or []; LOG["adds"]["ops"] = ops; nadd = 0
    for o in ops:
        if o.get("op") != "add_new" or nadd >= 6: continue
        i = next((q for q in P_ if q["i"] == o.get("i")), None); k = o.get("tpl")
        if i is None or k not in tpl5.KINDS: o["skipped"] = "bad item or kind"; continue
        if k in ("mat", "rug") and any(re.search("rug|carpet|mat$|mat_", str(q_.get("category")).lower() + " " + str(q_.get("id")).lower()) and eye3.corners(q_) is not None and float(np.linalg.norm(eye3.corners(q_).mean(0)[:2] - np.array(i["c"][:2], float))) < 1.2 for q_ in sc["objects"]): o["skipped"] = "a mat or rug is already there"; continue    # Loc12: door mat became two
        i["tpl"] = k; yaw, how = orient(i)
        if how == "unknown": o["skipped"] = "cannot tell its back"; continue
        L, Wd, H = i["size"]; new = tpl5.build(k, i["c"][0], i["c"][1], i["z0"], L, Wd, H, yaw, f"f5_{k}_{nadd}")
        if k in SOLIDK:
            hs = gone5.scan(E, gone5.pts(new, eye3)); hs = [v for v in hs if v["blk"] <= .35]; thr = float(np.median([v["far"] for v in hs])) if hs else 0
            if len(hs) >= 3 and thr >= .4: o["skipped"] = f"sensor passes through {thr:.2f}: not a solid piece"; continue
        new["evidence"] = dict(times=i["times"], eye=i.get("eye"), why=o.get("why"), orient=how); sc["objects"].append(new); nadd += 1; LOG["adds"]["applied"].append(dict(id=new["id"], kind=k, c=i["c"], size=i["size"], yaw=round(yaw, 3), orient=how, times=i["times"][:5], name=i["name"], why=o.get("why")))
    if nadd: cur2 = f"{W}/add.json"; json.dump(sc, open(cur2, "w"), ensure_ascii=False); cur = cur2
LOG["adds"]["seconds"] = round(time.time() - t0); print("adds", len(LOG["adds"]["applied"]), "of", len(LOG["adds"]["items"]), [x["id"] for x in LOG["adds"]["applied"]], f"{time.time() - t0:.0f}s", flush=True)
# ---- change the look of a piece: ask which template it is, two photos must agree
OPTS = {"store": ["cabinet", "shelf_open", "stove", "microwave", "fridge", "washer"], "table": ["table", "round_table", "side_table", "desk", "cabinet"], "seat": ["chair", "armchair", "stool", "ottoman", "sofa"]}
WORD = dict(cabinet="a closed cabinet with doors or drawers", shelf_open="open shelves with no doors, the things on them are in view", stove="a cooking range or stove with an oven front", microwave="a microwave oven", fridge="a refrigerator", washer="a washing machine or dryer", table="a table on four legs", round_table="a round table on one column", side_table="a small end table or nightstand with legs", desk="a desk", chair="a chair with a back and four legs", armchair="a soft lounge chair with arms", stool="a backless stool", ottoman="a low soft footstool", sofa="a sofa")
CURK = [("shelf|bookcase|rack", "shelf_open"), ("microwave", "microwave"), ("stove|oven|range", "stove"), ("fridge|refrigerator", "fridge"), ("washer|dryer|washing", "washer"), ("cabinet|dresser|wardrobe|closet|drawer", "cabinet"), ("nightstand", "side_table"), ("desk", "desk"), ("table", "table"), ("armchair|recliner", "armchair"), ("stool", "stool"), ("ottoman", "ottoman"), ("sofa|couch", "sofa"), ("chair", "chair")]
def curk(c): return next((k for r, k in CURK if re.search(r, str(c).lower())), None)
def famk(k): return next((f for f, v in OPTS.items() if k in v), None)
def ask_kind(f, cat, opts):
    v = E.ask.__self__ if False else None
    im = cv2.imread(f"{pk}/materials/frames_all/{f['frame']:05d}.jpg"); x0, y0, x1, y1 = f["rect"]; mx = max(.5 * (x1 - x0), 60); my = max(.5 * (y1 - y0), 60); a_, b_, c_, d_ = int(max(x0 - mx, 0)), int(max(y0 - my, 0)), int(min(x1 + mx, E.W)), int(min(y1 + my, E.H)); cr = im[b_:d_, a_:c_].copy(); k = 640 / max(cr.shape[:2]); cr = cv2.resize(cr, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); ok, buf = cv2.imencode(".jpg", cr, [1, 88])
    q = "Photo crop in the middle of it is one piece of furniture or appliance. Which fits it best?\n" + "\n".join(f"{n}: {WORD[n]}" for n in opts) + "\nunclear: blocked, too dark, or none of these.\nAnswer JSON only: {\"kind\":\"...\",\"seen\":\"1-4 words\"}"
    body = dict(model="qwen3.8", temperature=0, max_tokens=60, chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())), dict(type="text", text=q)])])
    for _ in range(2):
        try:
            r = json.loads(urllib.request.urlopen(urllib.request.Request(QWEN + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=90).read()); E.calls += 1; E.tok += (r.get("usage") or {}).get("total_tokens", 0); return json.loads(re.search(r"\{.*\}", r["choices"][0]["message"]["content"], re.S).group(0))
        except Exception: pass
    return {}
def same_piece(o, k):
    """teacher: photos must show the new kind ON this piece, not beside it: in >=2 views qwen's box of the kind sits on the piece's rectangle, nothing else claims it"""
    X_ = eye3.corners(o); V_ = E.views(X_, 4); n_ = 0
    for v_ in V_:
        a_ = E.ask(v_, k); b_ = a_.get("box"); r_ = v_["rect"]
        if not b_ or a_.get("inside") != "this" or a_.get("exposed") == "none": continue
        w_ = max(min(r_[2], b_[2]) - max(r_[0], b_[0]), 0) * max(min(r_[3], b_[3]) - max(r_[1], b_[1]), 0); u_ = (r_[2] - r_[0]) * (r_[3] - r_[1]) + (b_[2] - b_[0]) * (b_[3] - b_[1]) - w_
        n_ += w_ / max(u_, 1) >= .4
    return n_ >= 2
def kind_item(o):
    Xc = eye3.corners(o); k0 = curk(o.get("category")); fm = famk(k0)
    if Xc is None or fm is None: return None
    v = E.views(Xc, 3)
    if len(v) < 2: return None
    v = [q for q in v if (q["near"] or 0) < .15]
    if len(v) < 2: return None
    R_ = [ask_kind(f, o.get("category"), OPTS[fm]) for f in v]; ks = [str(r.get("kind")) for r in R_]; good = [k for k in ks if k in OPTS[fm]]
    if len(good) < 2 or len(set(good)) > 1 or good[0] == k0: return None
    b = aabb(o); return dict(id=str(o["id"]), cat=str(o.get("category")).split("__#")[0], now=k0, photo_says=good[0], votes=f"{len(good)} of {len(ks)}", seen=[r.get("seen") for r in R_], size=np.round(b[1] - b[0], 2).tolist(), parts=len(o.get("parts") or []), at_s=[round(q["t"]) for q in v])
RET = """You fix the look of pieces in a blockout of a real home. Each item: the piece's kind now, and what two photos say it is. Answer with op retemplate only when the piece really is the other kind and the size fits it: a stove is 0.5-1 m wide, a microwave under 0.8 m, open shelves show things in the cells. A piece that is part of a built-in row, or a template change that would only follow a blurry look, stays. A wrong change is worse than none.
JSON only: {"ops":[{"op":"retemplate","id":ID,"tpl":KIND,"why":"..."},{"op":"keep","id":ID,"why":"..."}]}. why under 12 words."""
t0 = time.time(); sc = json.load(open(cur)); FSL = globals().get("FS") or {}
obs = [o for o in sc["objects"] if o.get("kind") != "human" and not str(o.get("id")).startswith("f5_") and curk(o.get("category")) and aabb(o) is not None and FSL.get(str(o["id"]), {}).get("hit", 0) + FSL.get(str(o["id"]), {}).get("thru", 0) >= 300]
obs = sorted(obs, key=lambda o: -float(np.prod(np.sort(aabb(o)[1] - aabb(o)[0])[1:])))[:24]
with cf.ThreadPoolExecutor(4) as ex: KI = [x for x in ex.map(kind_item, obs) if x]
if os.environ.get("V2B_STAGE5_RET", "0") == "1":   # harness: off by default; not enabled when the released data was produced
    ops = (ds_json(RET, "ITEMS:\n" + "\n".join(json.dumps(i, ensure_ascii=False) for i in KI), "ret") or []) if KI else []
else:
    ops = []
    if KI: print("ret off (V2B_STAGE5_RET not 1): no retemplate request, scene kept", flush=True)
byid = {str(o["id"]): o for o in sc["objects"]}; rt = []
for o in ops:
    if o.get("op") != "retemplate" or o.get("id") not in byid: continue
    i = next((q for q in KI if q["id"] == o["id"]), None); k = o.get("tpl")
    if not i or k != i["photo_says"] or famk(k) != famk(i["now"]): o["skipped"] = "not what the photos said"; continue
    if re.search("stove|oven|washer|dryer|fridge|refrig|microwave|dishwasher|sink|toilet|tub", str(k)): o["skipped"] = "no retemplate into appliances"; continue    # Loc15 cooktop became a washer seen far behind it
    if not same_piece(byid[o["id"]], k): o["skipped"] = "photos do not show this kind on this piece"; continue
    p = byid[o["id"]]; S_ = eye3.solids(p); b = aabb(p); Rm = max(S_, key=lambda s: float(np.prod(s[1] * 2)))[2]; yaw = math.atan2(Rm[1, 0], Rm[0, 0]); Y = eye3.corners(p); (_, (mw, mh), ma) = cv2.minAreaRect(Y[:, :2].astype(np.float32)); L, Wd = float(max(mw, mh)), float(min(mw, mh)); yaw = math.radians(ma if mw >= mh else ma + 90)   # Loc23: extents read along another yaw turned a 1.10 x 1.22 m armchair into 1.56 x 1.87 m
    c_ = (b[0] + b[1]) / 2; it = dict(tpl=k, yaw=yaw, c=c_.tolist(), size=[L, Wd, float(b[1][2] - b[0][2])], z0=float(b[0][2]), frames=[]); v_ = E.views(eye3.corners(p), 3); it["frames"] = [q["frame"] for q in v_]; yaw, how = orient(it)
    n = tpl5.build(k, float(c_[0]), float(c_[1]), float(b[0][2]), L, Wd, float(b[1][2] - b[0][2]), yaw, p["id"], str(p.get("category")).split("__#")[0] if k in ("cabinet", "shelf_open") else None)
    if p.get("color"): n["color"] = p["color"]
    Yn = eye3.corners(n); (_, (nw, nh), _) = cv2.minAreaRect(Yn[:, :2].astype(np.float32)); nL, nW = max(nw, nh), min(nw, nh)
    if nL > 1.1 * L + .02 or nW > 1.1 * Wd + .02 or float(Yn[:, 2].max() - Yn[:, 2].min()) > 1.1 * float(b[1][2] - b[0][2]) + .02: o["skipped"] = f"new template grows {L:.2f}x{Wd:.2f} to {nL:.2f}x{nW:.2f}"; continue
    sc["objects"][sc["objects"].index(p)] = n; rt.append(dict(id=o["id"], now=i["now"], tpl=k, why=o.get("why")))
if rt: cur2 = f"{W}/ret.json"; json.dump(sc, open(cur2, "w"), ensure_ascii=False); cur = cur2
LOG["retemplate"] = dict(items=KI, ops=ops, applied=rt, seconds=round(time.time() - t0)); print("retemplate", len(rt), "of", len(KI), rt[:6], f"{time.time() - t0:.0f}s", flush=True)

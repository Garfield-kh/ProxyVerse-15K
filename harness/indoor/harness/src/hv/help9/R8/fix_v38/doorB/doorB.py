"""doorB.py (R8 indoor class B "door open in the photo, closed in the blockout"; new file, production scripts untouched).
  python doorB.py IN.json OUT.json LOG.json [--noq] [--qcache DIR] [--parts front,door]
Runs on the final n6f scene (after phys_fix / sd_step / ppl steps). Uses the renderer's hide_frames / show_frames hook (d17 render_person_sw.py).
 front : furniture with a door / drawer (fridge, cabinet, counter run, dishwasher, oven, wardrobe ...) that fills the view from close by.
         Geometry candidate per frame: 9x9 rays, one part of an OPENABLE object is the first hit within .8 m for >= 45 % of the rays, or the
         camera centre is inside it (cam_ cases). Runs of the same part (gaps <= 8 frames bridged, >= 8 frames long) are sampled every 7 frames
         and the photo is asked to qwen3.8 (yes/no: an open fridge / cabinet door / drawer / dishwasher / oven right in front of the camera?).
         Open frames = yes samples +-4 frames, consecutive yes samples bridged, yes share >= 30 % of the run's samples.
         Presentation on the open frames: the object is hidden and a copy is shown in which the hit part is a 2.5 cm shell, opened on the face
         the camera looks into (opening <= .9 m wide for fridges / appliances, <= .6 m otherwise, centred on the camera), dividers at the opening
         edges, two shelves inside, and a door leaf swung 90 deg out of the opening (front faces only; hinge side that never comes within .12 m
         of the camera; no leaf when both sides would). Existing cam_ shells of the object are hidden on those frames too.
 door  : room doors (category door, one thin leaf .5-1.3 m wide, > 1.5 m high) with a lintel / header wall part above the doorway.
         Leaf across the lintel = closed, perpendicular = open. The other state is built (closed: leaf on the lintel line; open: leaf rotated 90 deg
         about the lintel end nearer the current leaf ... only closed is built from open, open-from-closed uses the lintel end away from the camera).
         Frames where the doorway is in view (projected closed-leaf box >= 2 % of the image, 0.4-7 m) are sampled every 15 frames; the photo with the
         doorway marked by a red box is asked: door closed / open / unknown. Known answers are spread to the neighbouring frames (nearest known
         sample, <= 30 frames). Where the answer differs from the model state for >= 2 samples, the model leaf is swapped on those frames.
         Camera centre inside a door leaf -> leaf hidden on those frames (cam_ never covered category door).
"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
import json, sys, os, re, argparse, base64, time, hashlib, urllib.request, numpy as np, cv2
QURL = (V2B_QWEN_BASE + "/v1/chat/completions")
OPENABLE = re.compile(r"^(refrigerator|fridge|cabinet|appliance|wardrobe|closet|dresser|nightstand|dishwasher|oven|stove|range|counter|"
                      r"tv_stand|washing_machine|washer|dryer|mirror|pantry|cupboard|sideboard|chest_of_drawers|drawer|drawers|freezer|vanity|kitchen_island|island)$")
FRIDGE = re.compile(r"refrig|fridge|freezer|appliance|oven|dishwasher|washer|dryer", re.I)
SKIPOCC = {"floor", "ceiling", "rug", "window", "curtain", "picture", "lamp", "light", "chandelier"}
def cat(o): return str(o.get("category") or "").lower().replace(" ", "_")
def sparts(o): return [p for p in (o.get("parts") or o.get("boxes") or []) if isinstance(p, dict) and "center" in p and "size" in p and p.get("frame", -1) in (-1, None)]
def obb(p): return np.asarray(p["center"], float), np.asarray(p.get("R", np.eye(3)), float), np.asarray(p["size"], float) / 2
def r4(v): return [round(float(x), 4) for x in v]
def jl(M): return [[round(float(v), 5) for v in r] for r in M]

class Geo:
    def __init__(s, sc):
        s.sc = sc; s.W, s.H = sc["width"], sc["height"]; s.L = []   # (obj index, part index, c, R, h)
        for oi, o in enumerate(sc["objects"]):
            if o.get("kind") not in ("static", "stuff") or cat(o) in SKIPOCC or o.get("show_frames") is not None: continue
            for pi, p in enumerate(sparts(o)):
                c, R, h = obb(p)
                if np.all(h > 1e-3): s.L.append((oi, pi, c, R, h))
        s.C = np.stack([c for _, _, c, _, _ in s.L]) if s.L else np.zeros((0, 3)); s.Rs = np.stack([R for _, _, _, R, _ in s.L]) if s.L else np.zeros((0, 3, 3))
        s.Hs = np.stack([h for _, _, _, _, h in s.L]) if s.L else np.zeros((0, 3))
        us, vs = np.meshgrid(np.linspace(.05, .95, 9) * s.W, np.linspace(.05, .95, 9) * s.H); s.uv = np.stack([us.ravel(), vs.ravel()], 1)
    def rays(s, fr, uv=None):
        M = np.asarray(fr["c2w"], float); K = np.asarray(fr["K"], float); uv = s.uv if uv is None else uv
        px = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], 1)
        D = px @ M[:3, :3].T; return M[:3, 3], D / np.linalg.norm(D, axis=1, keepdims=True)
    def hit(s, C, D, hidden=()):
        """first hit per ray over all parts: t (n,), index into L (n,), entry axis (n,), entry sign (n,)"""
        if not s.L: z = np.zeros(len(D), int); return np.full(len(D), np.inf), z - 1, z, z
        o = np.einsum("pij,pi->pj", s.Rs, (C - s.C))            # (P,3) origin in part frames
        d = np.einsum("pij,ni->pnj", s.Rs, D); d = np.where(np.abs(d) < 1e-9, 1e-9, d)   # (P,n,3)
        ta = (-s.Hs[:, None] - o[:, None]) / d; tb = (s.Hs[:, None] - o[:, None]) / d
        tn = np.minimum(ta, tb); tx = np.maximum(ta, tb); t0 = tn.max(2); t1 = tx.min(2); ax = tn.argmax(2)
        ok = (t1 >= t0) & (t1 > 0)
        if hidden: ok[list(hidden)] = False
        t = np.where(ok, np.maximum(t0, 0), np.inf); bi = t.argmin(0); bt = t[bi, np.arange(len(D))]
        bax = ax[bi, np.arange(len(D))]; bd = d[bi, np.arange(len(D)), bax]; return bt, np.where(np.isfinite(bt), bi, -1), bax, -np.sign(bd)
    def inside(s, C, i, m=0.0): _, _, c, R, h = s.L[i]; return bool(np.all(np.abs((C - c) @ R) < h - m))

# ---------------- qwen ----------------
def b64img(path, box=None):
    im = cv2.imread(path)
    if im is None: return None
    if box is not None:
        u0, v0, u1, v1 = [int(round(x)) for x in box]; cv2.rectangle(im, (u0, v0), (u1, v1), (0, 0, 255), max(3, im.shape[1] // 200))
    sc_ = 768 / max(im.shape[:2]); im = cv2.resize(im, None, fx=sc_, fy=sc_) if sc_ < 1 else im
    return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
def qask(path, text, box=None, cache=None):
    key = hashlib.md5((path + text + str(box)).encode()).hexdigest()
    cf = os.path.join(cache, key + ".json") if cache else None
    if cf and os.path.exists(cf): return json.load(open(cf))
    b = b64img(path, box)
    if b is None: return {"_err": "noimg"}
    body = {"model": "qwen3.8", "temperature": 0, "max_tokens": 80, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}}, {"type": "text", "text": text}]}]}
    r = {"_err": "fail"}
    for k in range(3):
        try:
            req = urllib.request.Request(QURL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            txt = json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", txt, re.S); r = json.loads(m.group(0)) if m else {"_raw": txt}; break
        except Exception as e: r = {"_err": str(e)[:120]}; time.sleep(3 + 4 * k)
    if cf and "_err" not in r: json.dump(r, open(cf, "w"))
    return r
QF = ("这是一张第一视角（头戴相机）拍的室内照片。镜头正前方、离镜头很近的家具（冰箱、柜子、橱柜、抽屉、洗碗机、烤箱、衣柜、床头柜等），"
      "它的门、抽屉或翻盖现在是不是打开着的——能看到它里面的隔板、内部空间或里面放的东西？门关着、只是贴近柜面或台面、在台面上做事都算 false。"
      "只输出JSON：{\"open\": true/false}")
QD = ("这是一张第一视角（头戴相机）拍的室内照片，红框标出的位置是一个房门门口。门口的门现在是关着的（门板挡住门口、看不到门后面），"
      "还是开着的（能看到门后面的房间或空间）？红框里看不到门口、被挡住或看不清就答 unknown。只输出JSON：{\"door\": \"closed\" 或 \"open\" 或 \"unknown\"}")
def yes(r, k="open"): v = r.get(k); return v is True or (isinstance(v, str) and v.lower() == "true")

# ---------------- front (cabinet / fridge) ----------------
def runs_of(lst, gap=8):
    """lst: sorted [(frame index, key)] -> [(key, [frame indices])] with gaps <= gap bridged for the same key"""
    out = []
    for i, k in lst:
        if out and out[-1][0] == k and i - out[-1][1][-1] <= gap: out[-1][1].append(i)
        else: out.append((k, [i]))
    return out
def shell_parts(c, R, h, ax, sg, ucam, wmax, front, cams, t=0.025, drop=None):
    """pieces (local centre, local size) of the shell of box h opened on face (ax, sg); opening along in-plane axis u limited to wmax, centred at ucam"""
    vert = int(np.argmax(np.abs(R[2, :])))
    if front: u = [a for a in range(3) if a not in (ax, vert)][0]; v = vert
    else: u, v = sorted([a for a in range(3) if a != ax], key=lambda a: -h[a])
    hu = h[u]; w = min(2 * hu, wmax); u0 = float(np.clip(ucam - w / 2, -hu, hu - w)); u1 = u0 + w
    P = []
    def box(lo, hi): lo = np.asarray(lo, float); hi = np.asarray(hi, float); return ((lo + hi) / 2, hi - lo)
    lo, hi = -h.copy(), h.copy()
    for a in range(3):
        for s_ in (-1, 1):
            l2, h2 = lo.copy(), hi.copy()
            if s_ < 0: h2[a] = lo[a] + t
            else: l2[a] = hi[a] - t
            if drop is not None and (a, s_) == tuple(drop): continue   # camera inside: the wall it looks at goes too
            if a == ax and s_ == sg:      # opened face: keep the pieces left / right of the opening
                if u0 - (-hu) > 0.01: a2, b2 = l2.copy(), h2.copy(); b2[u] = u0; P.append(box(a2, b2))
                if hu - u1 > 0.01: a2, b2 = l2.copy(), h2.copy(); a2[u] = u1; P.append(box(a2, b2))
            else: P.append(box(l2, h2))
    for ue, side in ((u0, 1), (u1, -1)):  # dividers closing the compartment behind the opening
        if -hu + 0.02 < ue < hu - 0.02: l2, h2 = lo.copy(), hi.copy(); l2[u] = ue - t / 2; h2[u] = ue + t / 2; P.append(box(l2, h2))
    if front and 2 * h[v] > 0.45:          # shelves
        n = 2 if 2 * h[v] > 0.9 else 1
        for k in range(1, n + 1):
            zv = -h[v] + k * 2 * h[v] / (n + 1); l2, h2 = lo.copy(), hi.copy(); l2[u], h2[u] = u0, u1; l2[v], h2[v] = zv - t / 2, zv + t / 2
            if sg > 0: h2[ax] = hi[ax] - 0.04
            else: l2[ax] = lo[ax] + 0.04
            P.append(box(l2, h2))
    leaves = []
    if front and 2 * h[v] > 0.3:
        def leaf(uh, outdir, wl):
            l2, h2 = lo.copy(), hi.copy(); l2[v], h2[v] = -h[v] + 0.01, h[v] - 0.01
            face = sg * h[ax]; l2[ax], h2[ax] = sorted((face, face + sg * wl)); l2[u], h2[u] = sorted((uh, uh + outdir * t)); return box(l2, h2)
        def hits_cam(b):
            cc, ss = b; q = (cams - c) @ R - cc; return bool(np.any(np.all(np.abs(q) < ss / 2 + 0.12, 1)))
        cand = []
        if FRIDGE_double(w): cand = [[leaf(u0, -1, w / 2)], [leaf(u1, 1, w / 2)]]; both = True
        else: both = False; order = (u0, u1) if abs(ucam - u0) > abs(ucam - u1) else (u1, u0); cand = [[leaf(order[0], -1 if order[0] == u0 else 1, w)], [leaf(order[1], -1 if order[1] == u0 else 1, w)]]
        if both: leaves = [b[0] for b in cand if not hits_cam(b[0])]
        else:
            for b in cand:
                if not hits_cam(b[0]): leaves = b; break
    return P, leaves, (u, v, u0, u1)
_DOUBLE = {"w": 0.8}
def FRIDGE_double(w): return w > _DOUBLE["w"]

def do_front(sc, G, log, args, qc):
    F = sc["frames"]; fidx = {f["frame"]: i for i, f in enumerate(F)}; cand = []
    for i, fr in enumerate(F):
        C, D = G.rays(fr); t, bi, bax, bsg = G.hit(C, D)
        near = (t < 0.8) & (bi >= 0)
        if near.sum() == 0:
            ins = [j for j in range(len(G.L)) if OPENABLE.match(cat(sc["objects"][G.L[j][0]])) and G.inside(C, j, 0.02)]
            if ins: cand.append((i, ins[0]))
            continue
        js, n = np.unique(bi[near], return_counts=True); j = int(js[n.argmax()]); cov = n.max() / len(D)
        oi = G.L[j][0]; o = sc["objects"][oi]
        if OPENABLE.match(cat(o)) and (cov >= 0.45 or G.inside(C, j, 0.02)) and G.L[j][4].min() * 2 >= 0.12: cand.append((i, j))
    nq = 0
    for j, idx in runs_of(cand):
        if len(idx) < 8: continue
        lo, hi = idx[0], idx[-1]; S = list(range(lo, hi + 1, 7))
        if hi not in S: S.append(hi)
        S = S[:: max(1, int(np.ceil(len(S) / 14)))]
        ans = {}
        for i in S:
            r = {"open": False, "_noq": 1} if args.noq else qask(F[i]["image"], QF, None, qc); nq += 0 if args.noq else 1; ans[i] = yes(r)
        ys = [i for i in S if ans[i]]
        if not ys or len(ys) < 0.3 * len(S):
            log.append(dict(part="front", obj=sc["objects"][G.L[j][0]]["id"], frames=[F[lo]["frame"], F[hi]["frame"]], samples=len(S), yes=len(ys), act="none")); continue
        op = set(); half = max(3, ((S[1] - S[0]) if len(S) > 1 else 7) // 2)
        for a, b in zip(S, S[1:]):
            if ans[a] and ans[b]: op.update(range(a, b + 1))     # bridge only consecutive yes samples (items 3, 7)
        for a in ys: op.update(range(a - half, a + half + 1))
        nos = [i for i in S if not ans[i]]
        op = sorted(x for x in op if lo <= x <= hi and not (nos and min(abs(x - n_) for n_ in nos) < min(abs(x - y_) for y_ in ys)))
        if not op: continue
        apply_front(sc, G, j, op, log, len(S), len(ys))
    return nq

def apply_front(sc, G, j, op, log, ns, ny):
    F = sc["frames"]; oi, pi, c, R, h = G.L[j]; o = sc["objects"][oi]
    done = set(x for q in sc["objects"] if q.get("openB_of") == o["id"] for x in q["show_frames"])   # no two copies on one frame
    op = [i for i in op if F[i]["frame"] not in done]
    if not op: log.append(dict(part="front", obj=o["id"], act="none", why="frames already opened")); return
    frames = [F[i]["frame"] for i in op]
    cams = np.array([np.asarray(F[i]["c2w"], float)[:3, 3] for i in op])
    # opened face: majority entry face of the centre rays over the open frames (camera inside -> the face behind the camera)
    votes = {}; vin = {}
    for i in op[:: max(1, len(op) // 12)]:
        C, D = G.rays(F[i], np.array([[G.W * a, G.H * b] for a in (.35, .5, .65) for b in (.35, .5, .65)]))
        if G.inside(C, j):
            fwd = np.asarray(F[i]["c2w"], float)[:3, 2] @ R; a = int(np.argmax(np.abs(fwd))); k = (a, -int(np.sign(fwd[a]) or 1)); votes[k] = votes.get(k, 0) + 1; vin[k] = vin.get(k, 0) + 1; continue
        o_ = (C - c) @ R
        for d in D @ R:
            d = np.where(np.abs(d) < 1e-9, 1e-9, d); ta = (-h - o_) / d; tb = (h - o_) / d; tn = np.minimum(ta, tb)
            if np.maximum(ta, tb).min() >= tn.max() > 0: a = int(tn.argmax()); k = (a, -int(np.sign(d[a]))); votes[k] = votes.get(k, 0) + 1
    if not votes: log.append(dict(part="front", obj=o["id"], act="noface")); return
    ax, sg = max(votes, key=votes.get); vert = int(np.argmax(np.abs(R[2, :]))); front = ax != vert
    if not front and sg * np.sign(R[2, vert]) < 0: log.append(dict(part="front", obj=o["id"], act="bottomface")); return   #
    drop = (ax, -sg) if vin.get((ax, sg), 0) * 2 > votes[(ax, sg)] else None   # camera inside -> remove the wall in front too
    u = ([a for a in range(3) if a not in (ax, vert)][0]) if front else max([a for a in range(3) if a != ax], key=lambda a: h[a])
    ucam = float(np.median(((cams - c) @ R)[:, u]))
    wmax = 0.9 if FRIDGE.search(cat(o) + " " + o["id"] + " " + str(o.get("name", ""))) else 0.6
    _DOUBLE["w"] = 0.8 if wmax > 0.6 else 9
    P, leaves, (uu, vv, u0, u1) = shell_parts(c, R, h, ax, sg, ucam, wmax, front, cams, drop=drop)
    # no new piece may contain a camera centre, no leaf may cut the centre rays in front of the part
    def cam_in(b, m): cc, ss = b; q = (cams - c) @ R - cc; return bool(np.any(np.all(np.abs(q) < ss / 2 + m, 1)))
    P = [b for b in P if not cam_in(b, 0.03)]; keep = []
    for b in leaves:
        cc, ss = b; bad = cam_in(b, 0.12)
        for i in op[:: max(1, len(op) // 10)]:
            if bad: break
            C, D = G.rays(F[i], np.array([[G.W * a, G.H * b_] for a in (.3, .5, .7) for b_ in (.3, .5, .7)]))
            o_ = (C - c) @ R - cc; dl = D @ R; dl = np.where(np.abs(dl) < 1e-9, 1e-9, dl); hh = ss / 2
            ta = (-hh - o_) / dl; tb = (hh - o_) / dl; t0 = np.minimum(ta, tb).max(1); t1 = np.maximum(ta, tb).min(1)
            o2 = (C - c) @ R; ta2 = (-h - o2) / dl; tb2 = (h - o2) / dl; tp = np.maximum(np.minimum(ta2, tb2).max(1), 0)
            bad = bool(np.any((t1 >= t0) & (t1 > 0) & (t0 < tp + 0.05)))
        if not bad: keep.append(b)
    leaves = keep
    def W(b): cc, ss = b; return dict(shape="box", center=r4(c + R @ cc), size=r4(ss), R=jl(R))
    newp = [p for k, p in enumerate(sparts(o)) if k != pi] + [W(b) for b in P] + [W(b) for b in leaves]
    nb = sum(1 for q in sc["objects"] if q.get("openB_of") == o["id"]); cp = dict(id=o["id"] + "__openB%d" % nb, category=o.get("category"), kind="static", boxes=json.loads(json.dumps(o.get("boxes") or [dict(frame=-1, center=r4(c), size=r4(2 * h), R=jl(R))])),
              parts=newp, show_frames=frames, openB_of=o["id"])
    for k in ("color", "tint_rgb", "template", "name"):
        if k in o: cp[k] = o[k]
    o["hide_frames"] = sorted(set(o.get("hide_frames") or []) | set(frames))
    for q in sc["objects"]:
        if q.get("shell_of") == o["id"]: q["hide_frames"] = sorted(set(q.get("hide_frames") or []) | set(frames))
    sc["objects"].append(cp)
    log.append(dict(part="front", obj=o["id"], cat=cat(o), act="open", face=[ax, sg], drop=drop, front=front, width=round(u1 - u0, 2), leaves=len(leaves),
                    frames=len(frames), span=[frames[0], frames[-1]], samples=ns, yes=ny))

# ---------------- room doors ----------------
def door_states(sc):
    out = []; walls = []
    for o in sc["objects"]:
        if cat(o) == "wall" and re.search(r"lintel|header", o["id"], re.I):
            for p in sparts(o): walls.append((o["id"],) + obb(p))
    allwalls = [obb(p) for o in sc["objects"] if cat(o) == "wall" and o.get("show_frames") is None for p in sparts(o)]
    for oi, o in enumerate(sc["objects"]):
        if cat(o) != "door" or o.get("kind") != "static" or o.get("show_frames") is not None: continue
        if re.search(r"closet|wardrobe|sliding|slide|double|cabinet|pantry|garage|glaz|glass|french|patio", o["id"] + " " + str(o.get("name", "")), re.I): continue
        ps = sparts(o)
        if not ps: continue
        k = max(range(len(ps)), key=lambda q: np.prod(ps[q]["size"])); c, R, h = obb(ps[k]); s2 = 2 * h
        vert = int(np.argmax(np.abs(R[2, :]))); hor = [a for a in range(3) if a != vert]; th, wd = sorted(hor, key=lambda a: s2[a])
        if not (s2[th] < 0.15 and 0.5 <= s2[wd] <= 1.3 and s2[vert] > 1.5): continue
        best = None
        for wid, wc, wR, wh in walls:
            wl = int(np.argmax(np.where(np.abs(wR[2, :]) > .7, -1, wh)))   # lintel long horizontal axis
            ldir = wR[:, wl]; L = 2 * wh[wl]
            if not (0.55 <= L <= 1.6): continue
            if abs(wc[2] - (c[2] + h[vert])) > 0.6: continue
            d = np.linalg.norm((wc - c)[:2])
            ends = [wc + e * ldir * wh[wl] for e in (1, -1)]; edges = [c + e * R[:, wd] * h[wd] for e in (1, -1)]
            if min(np.linalg.norm((a_ - b_)[:2]) for a_ in ends for b_ in edges) > 0.3: continue   # a leaf edge must sit at a lintel end
            if d < 1.3 and (best is None or d < best[0]): best = (d, wid, wc, ldir, L)
        wdir = R[:, wd].copy(); wdir[2] = 0; wdir /= np.linalg.norm(wdir)
        if best is None:
            # no lintel: a wall part touching one vertical edge of the leaf. Wall across the leaf -> leaf open (hinge = that edge);
            # wall along the leaf -> leaf closed.
            fb = None
            for e in (1, -1):
                ep = c + e * wdir * h[wd]
                for wc, wR, wh in allwalls:
                    if abs(wc[2] - c[2]) > wh[int(np.argmax(np.abs(wR[2, :])))] + 0.3: continue
                    q = (ep - wc) @ wR; dd = np.linalg.norm(np.maximum(np.abs(q) - wh, 0)[[a for a in range(3) if abs(wR[2, a]) < .7]])
                    if dd > 0.12: continue
                    wl = int(np.argmax(np.where(np.abs(wR[2, :]) > .7, -1, wh))); la = wR[:, wl].copy(); la[2] = 0; la /= np.linalg.norm(la)
                    if abs(la @ wdir) < 0.3:
                        s_ = -np.sign((wc - ep) @ la) or 1.; cc = ep + s_ * la * h[wd]
                        cand_ = (dd, ep, la, cc)
                        if fb is None or dd < fb[0]: fb = cand_
                    elif abs(la @ wdir) > 0.8 and fb is None: fb = (dd, None, wdir, c.copy())
            if fb is None: out.append(dict(oi=oi, pi=k, ok=False, why="nolintel")); continue
            _, ep, ldir, cc = fb; n = np.array([-ldir[1], ldir[0], 0.0]); Rc = np.stack([ldir, n, [0, 0, 1]], 1); hc = np.array([h[wd], h[th], h[vert]])
            cc = np.array([cc[0], cc[1], c[2]])
            out.append(dict(oi=oi, pi=k, ok=True, lintel="wall_edge", closed_now=ep is None, closed=(cc, Rc, hc), cur=(c, R, h), ldir=ldir, n=n, L=2 * h[wd])); continue
        _, wid, wc, ldir, L = best; ldir = ldir.copy(); ldir[2] = 0; ldir /= np.linalg.norm(ldir)
        closed_now = abs(wdir @ ldir) > 0.8
        n = np.array([-ldir[1], ldir[0], 0.0]); zc = c[2]
        Rc = np.stack([ldir, n, [0, 0, 1]], 1); hc = np.array([min(L, s2[wd] + 0.1) / 2, h[th], h[vert]])
        cc = np.array([wc[0], wc[1], zc])
        out.append(dict(oi=oi, pi=k, ok=True, lintel=wid, closed_now=bool(closed_now), closed=(cc, Rc, hc), cur=(c, R, h), ldir=ldir, n=n, L=L))
    return out
def proj_box(fr, c, R, h, W, H):
    M = np.asarray(fr["c2w"], float); K = np.asarray(fr["K"], float); g = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float)
    P = c + (g * h) @ R.T; q = (P - M[:3, 3]) @ M[:3, :3]
    if (q[:, 2] < 0.1).any(): return None, float(np.linalg.norm(c - M[:3, 3]))
    uv = (q[:, :2] / q[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    u0, v0 = np.clip(uv.min(0), 0, [W, H]); u1, v1 = np.clip(uv.max(0), 0, [W, H])
    if u1 - u0 < 2 or v1 - v0 < 2: return None, 0
    return (u0, v0, u1, v1), float(np.median(q[:, 2]))
DOOR_OPEN = False   # exam: closed->open swaps fired on closets / sliding doors with guessed hinges, off
def do_doors(sc, G, log, args, qc):
    F = sc["frames"]; nq = 0; W, H = sc["width"], sc["height"]
    cams = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in F])
    # camera inside a door leaf -> hide on those frames
    for o in sc["objects"]:
        if cat(o) != "door" or o.get("kind") != "static": continue
        m = np.zeros(len(F), bool)
        for p in sparts(o):
            c, R, h = obb(p); m |= np.all(np.abs((cams - c) @ R) < h, 1)   # centre strictly inside
        if m.any():
            idx = np.where(m)[0]; fl = sorted({F[k]["frame"] for i0 in idx for k in range(max(0, i0 - 1), min(len(F), i0 + 2))})
            o["hide_frames"] = sorted(set(o.get("hide_frames") or []) | set(fl)); log.append(dict(part="door", obj=o["id"], act="hide_cam_inside", frames=len(fl)))
    for d in door_states(sc):
        o = sc["objects"][d["oi"]]
        if not d["ok"]: log.append(dict(part="door", obj=o["id"], act="skip", why=d["why"])); continue
        cc, Rc, hc = d["closed"]; vis = []
        for i, fr in enumerate(F):
            b, z = proj_box(fr, cc, Rc, hc, W, H)
            if b is None or not (0.4 < z < 7): continue
            if (b[2] - b[0]) * (b[3] - b[1]) >= 0.02 * W * H: vis.append((i, b))
        if not vis: continue
        S = [vis[k] for k in range(0, len(vis), 15)]
        if vis[-1] is not S[-1]: S.append(vis[-1])
        ans = {}
        for i, b in S:
            r = {"door": "unknown"} if args.noq else qask(F[i]["image"], QD, b, qc); nq += 0 if args.noq else 1
            ans[i] = str(r.get("door", "unknown")).lower()
        known = {i: a for i, a in ans.items() if a in ("open", "closed")}
        want_closed = [i for i, a in known.items() if a == "closed"]; want_open = [i for i, a in known.items() if a == "open"]
        if d["closed_now"] and not DOOR_OPEN: log.append(dict(part="door", obj=o["id"], act="none", why="closed_now (to_open off)")); continue
        flip = want_open if d["closed_now"] else want_closed
        rec = dict(part="door", obj=o["id"], closed_now=d["closed_now"], samples=len(S), closed=len(want_closed), open=len(want_open))
        if len(flip) < 2 or len(flip) < 0.5 * len(known): log.append(dict(rec, act="none")); continue
        if len(flip) >= 3 and len(flip) == len(known):   # every known sample disagrees with the model: the whole window (no popping, exam Loc04)
            fl = {f["frame"] for f in F}
        else:
          ks = sorted(ans); fl = set(); fset = set(flip)   # unknown samples are boundaries, <= 15 frames from a flip sample
          for i in range(len(F)):
            near = min(ks, key=lambda k: abs(k - i))
            if abs(near - i) <= 15 and near in fset: fl.add(F[i]["frame"])
        if d["closed_now"]:
            # open state: rotate 90 deg about the lintel end away from the mean camera, swing to the side of the camera-free half space
            cur_c, cur_R, cur_h = d["cur"]; ld, n = d["ldir"], d["n"]; wl = 2 * hc[0]
            mc = cams[[k for k in flip]].mean(0); side = 1 if (mc - cc) @ n > 0 else -1
            end = 1 if (mc - cc) @ ld < 0 else -1; hinge = cc + end * ld * (wl / 2)
            nc = hinge + (-side) * n * (wl / 2); nc[2] = cc[2]; Rn = np.stack([n, ld, [0, 0, 1]], 1); hn = np.array([wl / 2, hc[1], hc[2]])
            newc, newR, newh = nc, Rn, hn
        else:
            newc, newR, newh = cc, Rc, hc
        coll = {F[k]["frame"] for k in range(len(F)) if F[k]["frame"] in fl and np.all(np.abs((cams[k] - newc) @ newR) < newh + 0.15)}
        coll = {f + d_ for f in coll for d_ in range(-8, 9)}; fl = fl - coll   # drop only the colliding frames (+-8)
        if not fl: log.append(dict(rec, act="skip_cam_collide")); continue
        cp = dict(id=o["id"] + "__stateB", category=o.get("category"), kind="static", boxes=[dict(frame=-1, center=r4(newc), size=r4(2 * newh), R=jl(newR))],
                  parts=[dict(shape="box", center=r4(newc), size=r4(2 * newh), R=jl(newR))], show_frames=sorted(fl), stateB_of=o["id"])
        for k in ("color", "tint_rgb", "name"):
            if k in o: cp[k] = o[k]
        o["hide_frames"] = sorted(set(o.get("hide_frames") or []) | fl); sc["objects"].append(cp)
        log.append(dict(rec, act="to_open" if d["closed_now"] else "to_closed", frames=len(fl)))
    return nq

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("log")
    ap.add_argument("--noq", action="store_true"); ap.add_argument("--qcache", default=(V2B_HV + "/help9/R8/fix_v38/doorB/qcache"))
    ap.add_argument("--parts", default="front,door"); ap.add_argument("--only_changed", action="store_true"); a = ap.parse_args(); os.makedirs(a.qcache, exist_ok=True)
    sc = json.load(open(a.inp)); G = Geo(sc); log = []; t0 = time.time(); nq = 0
    if "front" in a.parts: nq += do_front(sc, G, log, a, a.qcache)
    if "door" in a.parts: nq += do_doors(sc, G, log, a, a.qcache)
    sc.setdefault("post", {})["doorB"] = dict(code="R8/fix_v38/doorB/doorB.py", parts=a.parts, n_changes=sum(1 for x in log if x.get("act") not in ("none", "skip")))
    nch = sum(1 for x in log if x.get("act") not in ("none", "skip"))
    if nch or not a.only_changed: tmp = a.out + ".tmp"; json.dump(sc, open(tmp, "w")); os.replace(tmp, a.out)
    json.dump(dict(inp=a.inp, qwen_calls=nq, sec=round(time.time() - t0, 1), changes=log), open(a.log, "w"), ensure_ascii=False, indent=1)
    print("DOORB", a.inp, "q", nq, "acts", [(x["part"], x["obj"], x["act"]) for x in log if x.get("act") not in ("none", "skip")])

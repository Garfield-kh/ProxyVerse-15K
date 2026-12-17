import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
# v13 copy of v6/eye3.py: qwen closed, the same prompt goes to deepseek-flash vision via dsfwd
import sys as _s; _s.path.insert(0, (V2B_PROJ + "/code/blockout_gold/indoor_v30/dsh_in/ds3/v13")); import dsfwd
#!/usr/bin/env python3
"""eye3.py: DeepSeek's eyes. For one piece: which photos really show its place (sensor depth decides what is blocked), crop 3-4 of them, ask qwen fixed questions per photo (no vote), and fit a move / resize against the box qwen draws in each photo.
Expert, 4 recordings: it could not decide moves, colours or deletes from text; it looked at photos and fitted corners over several views. CLI: eye3.py KEY SCENE ID[,ID] OUTDIR draws what qwen saw."""
import json, os, re, sys, base64, urllib.request
import numpy as np, cv2
P = (V2B_PROJ); GOLD = f"{P}/data/indoor_v30/gold"; QWEN = os.environ.get("DD_QWEN", (V2B_QWEN_BASE + "/v1"))
CO = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
HANG = re.compile("fireplace|television|^tv|display|picture|art|painting|mirror|lamp|light|pendant|shelf|cabinet")
WALLHUNG = re.compile("fireplace|television|^tv|display|picture|art|painting|mirror")
def solids(o):
    L = [q for q in (o.get("parts") or []) if "center" in q and "size" in q] or [q for q in (o.get("boxes") or []) if "center" in q and "size" in q and q.get("frame", -1) in (-1, None)]
    return [(np.array(q["center"], float), np.abs(np.array(q["size"], float)) / 2, np.array(q.get("R") or np.eye(3), float)) for q in L]
def corners(o):
    S = solids(o)
    return np.vstack([c + (CO * h) @ R.T for c, h, R in S]) if S else None
def box_corners(c, size): return np.asarray(c, float) + CO * np.asarray(size, float) / 2
class Eye:
    def __init__(s, key, t1=1e9):
        s.key = key; s.pk = f"{GOLD}/_pkgs/{key}/materials"; cam = json.load(open(s.pk + "/cameras.json")); s.W, s.H = int(cam["width"]), int(cam["height"])
        s.F = [f for f in cam["frames"] if f.get("t", 0) <= t1 and os.path.exists(f"{s.pk}/frames_all/{int(f['frame']):05d}.jpg")]
        s.C = np.array([np.asarray(f["c2w"], float) for f in s.F]); s.Wc = np.linalg.inv(s.C); s.pos = s.C[:, :3, 3]; s.K = np.array([np.asarray(f["K"], float) for f in s.F]); s.dep = {}; s.tok = 0; s.calls = 0; s.idx = {int(f["frame"]): i for i, f in enumerate(s.F)}
    def depth(s, i):
        fr = int(s.F[i]["frame"])
        if fr not in s.dep:
            p = f"{s.pk}/sensor_depth/{fr:05d}.png"; s.dep[fr] = cv2.imread(p, -1).astype(np.float32) / 1000 if os.path.exists(p) else None
        return s.dep[fr]
    def proj(s, i, X):
        w = s.Wc[i]; Y = X @ w[:3, :3].T + w[:3, 3]; K = s.K[i]; z = np.maximum(Y[:, 2], 1e-3)
        return Y[:, 0] / z * K[0, 0] + K[0, 2], Y[:, 1] / z * K[1, 1] + K[1, 2], Y[:, 2]
    def rect(s, i, X):
        u, v, z = s.proj(i, X)
        if (z < .25).any(): return None
        return u.min(), v.min(), u.max(), v.max(), z.min(), z.max()
    def rect_in(s, i, Q):
        u, v, z = s.proj(i, Q); m = (z > .25) & (u > -s.W * .2) & (v > -s.H * .2) & (u < s.W * 1.2) & (v < s.H * 1.2)
        if m.sum() < .3 * len(Q): return None
        return u[m].min(), v[m].min(), u[m].max(), v[m].max(), z[m].min(), z[m].max()
    def views(s, X, n=4, gap=4.0, min_in=.5):
        """frames that show the place. near = share of sensor pixels in front of it (a person, another object): blocked is not gone. on / far: sensor lands on the place / passes behind it."""
        c = X.mean(0); d = np.linalg.norm(s.pos - c, axis=1); dz = s.pos[:, 2] - c[2]; ok = np.nonzero((d < 6.5) & (d > .5) & (dz < 2.6) & (dz > -1.4))[0]; out = []
        Qi = np.vstack([c[None]] + [c + a_ * (X - c) for a_ in (.35, .7)])     # Loc12 cabinet: photos from the next room, its wall stands in front of the inside of the piece
        for i in ok:
            r = s.rect(i, X)
            if r is None: r = s.rect_in(i, Qi)      # Loc12: camera right under the cabinet, one corner behind the lens, every such frame was dropped
            if r is None: continue
            x0, y0, x1, y1, z0, z1 = r; a0, b0, a1, b1 = max(x0, 0), max(y0, 0), min(x1, s.W - 1), min(y1, s.H - 1)
            if a1 - a0 < 24 or b1 - b0 < 24: continue
            vis = (a1 - a0) * (b1 - b0) / max((x1 - x0) * (y1 - y0), 1)
            if vis < (min(min_in, .3) if d[i] < 3 else min_in): continue
            near = on = far = None; D = s.depth(i)
            if D is not None:
                q = D[int(b0):int(b1), int(a0):int(a1)]; q = q[q > 0]
                if q.size > 30: near = float((q < z0 - .2).mean()); far = float((q > z1 + .2).mean()); on = 1 - near - far
            if near is not None and near > .4: continue
            sc = min((a1 - a0) * (b1 - b0) / 6e4, 1) * vis * (1 - (near or .2))
            out.append(dict(i=int(i), frame=int(s.F[i]["frame"]), t=float(s.F[i].get("t", 0)), rect=[int(a0), int(b0), int(a1), int(b1)], near=near, on=on, far=far, sc=float(sc)))
        out.sort(key=lambda v: -v["sc"]); pick = []
        for v in sorted(out, key=lambda v: d[v["i"]]):     # half the photos from the closest camera spots: the wall model has gaps (Loc12), the big-rectangle score liked the next room
            if len(pick) >= n // 2: break
            if d[v["i"]] < 3 and all(abs(v["t"] - p["t"]) >= gap for p in pick) and not (getattr(s, "wall", None) and s.wall(s.pos[v["i"]], c)): pick.append(v)
        for v in out:
            if getattr(s, "wall", None) and s.wall(s.pos[v["i"]], c): continue     # Loc12: photos from the next room saw the back of the cabinet's wall. Depth cannot tell this from a solid piece's front (office table: inside is always "blocked"), the model's own walls can
            if all(abs(v["t"] - p["t"]) >= gap for p in pick): pick.append(v)
            if len(pick) >= n: break
        return sorted(pick, key=lambda v: v["t"])
    def ask(s, v, cat):
        im = cv2.imread(f"{s.pk}/frames_all/{v['frame']:05d}.jpg"); x0, y0, x1, y1 = v["rect"]; mx = max(.6 * (x1 - x0), 70); my = max(.6 * (y1 - y0), 70)
        a, b, c, d = int(max(x0 - mx, 0)), int(max(y0 - my, 0)), int(min(x1 + mx, s.W)), int(min(y1 + my, s.H)); cr = im[b:d, a:c].copy(); k = 640 / max(cr.shape[:2]); cr = cv2.resize(cr, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(cr, (int((x0 - a) * k), int((y0 - b) * k)), (int((x1 - a) * k), int((y1 - b) * k)), (0, 255, 0), 2); ok, buf = cv2.imencode(".jpg", cr, [1, 88]); name = str(cat).split("__#")[0].replace("_", " ")
        q = (f"Crop of a photo from a head-worn camera in a home. The green rectangle marks where a rough 3D model puts a {name}; the model can be off, too big or wrong. Ignore the wearer's hands, arms, phone. Answer JSON only:\n"
             '{"exposed":"full|part|none",  // can you really see the place inside the rectangle? none = covered by a person or nearer thing, or too dark or blurred\n'
             ' "inside":"empty|this|other", // empty = only bare floor, wall or rug; this = a ' + name + '; other = something else\n'
             ' "what":"1-3 words, main thing inside",\n "color_hex":"#rrggbb of that thing",\n "shape":"max 8 words",\n'
             ' "same_kind_beside":"none or where: left,right,above,below", // another ' + name + ' just outside the rectangle?\n'
             ' "bbox":[x0,y0,x1,y1]} // tight box of the real ' + name + ' nearest the rectangle, even if it sticks out of the rectangle, in 0-1000 image coordinates; null if there is none')
        body = dict(model="qwen3.8", temperature=0, max_tokens=220, chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())), dict(type="text", text=q)])])
        for _ in range(3):
            try:
                r = dsfwd.post(body, 150, "eye"); s.calls += 1; s.tok += (r.get("usage") or {}).get("total_tokens", 0)
                j = json.loads(re.search(r"\{.*\}", r["choices"][0]["message"]["content"], re.S).group(0)); bb = j.get("bbox"); j["box"] = None
                if isinstance(bb, list) and len(bb) == 4 and bb[2] > bb[0] and bb[3] > bb[1]:
                    hc, wc = cr.shape[:2]; X0, Y0, X1, Y1 = [float(t) / 1000 for t in bb]; e = .012
                    j["box"] = [a + X0 * (c - a), b + Y0 * (d - b), a + X1 * (c - a), b + Y1 * (d - b)]
                    j["cut"] = bool((X0 < e and a > 0) or (Y0 < e and b > 0) or (X1 > 1 - e and c < s.W) or (Y1 > 1 - e and d < s.H))   # stopped at the crop edge, not at the object's edge
                    D = s.depth(v["i"])
                    if D is not None:
                        B = [int(t) for t in j["box"]]; mw, mh = (B[2] - B[0]) // 4, (B[3] - B[1]) // 4; q = D[max(B[1] + mh, 0):max(B[3] - mh, 0), max(B[0] + mw, 0):max(B[2] - mw, 0)]; q = q[q > 0]
                        if q.size > 15: j["md"] = float(np.percentile(q, 25))
                j.pop("bbox", None); return dict(t=round(v["t"], 1), frame=v["frame"], rect=v["rect"], near=v["near"], on=v["on"], far=v["far"], **j)
            except Exception as ex: err = repr(ex)[:80]
        return dict(t=round(v["t"], 1), frame=v["frame"], rect=v["rect"], near=v["near"], on=v["on"], far=v["far"], exposed="none", inside="other", what="no answer", box=None)
    def look(s, X, cat, n=4):
        v = s.views(X, n)
        if len(v) < 2: v = s.views(X, n, min_in=.22)     # Loc26 ottoman: only ever half in frame
        A = [s.ask(q, cat) for q in v]
        clear = lambda a: a.get("exposed") in ("full", "part") and not re.search("person|people|man|woman|hand|arm|body|blur|dark|unclear|no answer", str(a.get("what")).lower())
        if sum(clear(a) for a in A) < 2:      # blocked by people: other moments, the ones with the least in front first (v5, item d: a thing behind a person is not unknown forever)
            have = {a["frame"] for a in A}; w = [q for q in s.views(X, 12, gap=2.5, min_in=.3) if q["frame"] not in have]; w.sort(key=lambda q: q["near"] or 0)
            B = [s.ask(q, cat) for q in w[:4]]; A = [a for a in A if clear(a)] + [a for a in B if clear(a)] + [a for a in A + B if not clear(a)][:1]
        return A
    def iou_at(s, X, A, pen=False):
        r = []; p_ = []
        for a in A:
            q = s.rect(s.idx[a["frame"]], X)
            if q is None: r.append(0.); continue
            x0, y0, x1, y1 = max(q[0], 0), max(q[1], 0), min(q[2], s.W - 1), min(q[3], s.H - 1); b = a["box"]
            w = max(min(x1, b[2]) - max(x0, b[0]), 0) * max(min(y1, b[3]) - max(y0, b[1]), 0); u = max(x1 - x0, 0) * max(y1 - y0, 0) + (b[2] - b[0]) * (b[3] - b[1]) - w; r.append(w / max(u, 1))
            m = a.get("md")      # sensor depth on the thing: flat views cannot tell far-and-big from near-and-small (Loc26 TV pushed .26 m into its wall)
            if m is not None: p_.append(min(max(abs(q[4] - m) - .07, 0), 1) if pen == 2 else min(max(q[4] - .12 - m, m - q[5] - .12, 0), 1))   # pen 2: flat wall thing, sensor must land on its front face
        return float(np.mean(r)) - (.6 * float(np.mean(p_)) if pen and p_ else 0), r
    def fit(s, X, A, cat):
        """A: answers with a box. Search move and size so the projected piece matches the boxes qwen drew, over all views at once (teacher did this by hand: corners over 3 views). Standing things keep their floor height."""
        A = [a for a in A if a.get("box") and not a.get("cut") and a.get("inside") == "this" and a.get("exposed") != "none"]
        if len(A) < 2: return None
        c = X.mean(0); z0 = X[:, 2].min(); hang = bool(HANG.search(str(cat).lower())); i0, r0 = s.iou_at(X, A); P_ = 2 if WALLHUNG.search(str(cat).lower()) else 1; best = (s.iou_at(X, A, P_)[0], 0., 0., 0., 1., 1.)
        def tr(dx, dy, dz, sh, sv):
            Y = X.copy(); Y[:, :2] = c[:2] + (Y[:, :2] - c[:2]) * sh; Y[:, 2] = (c[2] + (Y[:, 2] - c[2]) * sv) if hang else (z0 + (Y[:, 2] - z0) * sv); return Y + [dx, dy, dz]
        nrm = None
        if P_ == 2:
            w_, v_ = np.linalg.eigh(np.cov((X[:, :2] - c[:2]).T)); nrm = v_[:, 0]
        for step, rng in ((.1, 1.0), (.04, .12)):
            bx, by = best[1], best[2]; g = np.arange(-rng, rng + 1e-6, step)
            for dx in bx + g:
                for dy in by + g:
                    if nrm is not None and abs(dx * nrm[0] + dy * nrm[1]) > .03: continue     # wall things slide along their wall, never through it (Loc26 fireplace -.44 m)
                    v = s.iou_at(tr(dx, dy, best[3], best[4], best[5]), A, P_)[0] - .04 * np.hypot(dx, dy)
                    if v > best[0]: best = (v, float(dx), float(dy), best[3], best[4], best[5])
            for sh in np.arange(.6, 1.41, .05):
                for sv in np.arange(.6, 1.41, .05):
                    for dz in ((-.3, -.15, 0, .15, .3) if hang else (0,)):
                        v = s.iou_at(tr(best[1], best[2], dz, sh, sv), A, P_)[0] - .04 * np.hypot(best[1], best[2])
                        if v > best[0]: best = (v, best[1], best[2], float(dz), float(sh), float(sv))
        _, dx, dy, dz, sh, sv = best; Y = tr(dx, dy, dz, sh, sv); v, r1 = s.iou_at(Y, A)
        # move-only result too: a move is the safer op
        s.lastY = tr; return dict(views=len(A), iou0=round(i0, 2), iou1=round(v, 2), per_view=[(round(p, 2), round(q, 2)) for p, q in zip(r0, r1)], dx=round(dx, 2), dy=round(dy, 2), dz=round(dz, 2), sh=round(sh, 2), sv=round(sv, 2), at_s=[a["t"] for a in A])
def summary(A):
    """what goes into the evidence, per photo, not a vote"""
    ex = [a for a in A if a.get("exposed") in ("full", "part")]; col = [a.get("color_hex") for a in ex if a.get("inside") == "this" and a.get("color_hex")]
    return dict(photos=len(A), exposed=len(ex), empty=sum(a.get("inside") == "empty" and a.get("exposed") == "full" for a in A), empty_seen_through=sum(a.get("inside") == "empty" and a.get("exposed") == "full" and (a.get("far") or 0) >= .25 for a in A), this=sum(a.get("inside") == "this" for a in ex), other=sum(a.get("inside") == "other" for a in ex), sensor_passes_behind=[None if a["far"] is None else round(a["far"], 2) for a in A], per_photo=[dict(t=a["t"], exposed=a.get("exposed"), inside=a.get("inside"), what=a.get("what"), shape=a.get("shape"), color=a.get("color_hex"), beside=a.get("same_kind_beside")) for a in A], colors=col)
if __name__ == "__main__":
    key, scene, ids, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True); sc = json.load(open(scene)); E = Eye(key); by = {str(o.get("id")): o for o in sc["objects"]}; E.idx = {int(f["frame"]): i for i, f in enumerate(E.F)}
    for i_ in ids.split(","):
        o = by[i_]; X = corners(o); A = E.look(X, o.get("category")); F = E.fit(X, A, o.get("category")); print(i_, o.get("category"), json.dumps(summary(A), ensure_ascii=False)); print("  fit", F, flush=True)
        rows = []
        for a in A:
            im = cv2.imread(f"{E.pk}/frames_all/{a['frame']:05d}.jpg"); x0, y0, x1, y1 = a["rect"]; cv2.rectangle(im, (x0, y0), (x1, y1), (255, 255, 255), 1)
            if a.get("box"): b = [int(t) for t in a["box"]]; cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (0, 255, 255), 2)
            if F:
                Y = X.copy(); c = X.mean(0); Y[:, :2] = c[:2] + (Y[:, :2] - c[:2]) * F["sh"] + [F["dx"], F["dy"]]; r = E.rect(E.idx[a["frame"]], Y)
                if r: cv2.rectangle(im, (int(r[0]), int(r[1])), (int(r[2]), int(r[3])), (0, 0, 255), 1)
            cv2.putText(im, f"{a['t']}s {a.get('exposed')} {a.get('inside')} {a.get('what')}", (5, 18), 0, .5, (0, 255, 255), 1, cv2.LINE_AA); rows.append(cv2.resize(im, (480, 360)))
        if rows: cv2.imwrite(f"{out}/{re.sub('[^a-zA-Z0-9_]', '_', i_)}.jpg", np.hstack(rows), [1, 80])

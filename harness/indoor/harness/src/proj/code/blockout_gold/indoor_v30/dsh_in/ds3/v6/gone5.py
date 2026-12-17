#!/usr/bin/env python3
"""gone5.py: last check before any delete. Loc12: wood wall cabinet deleted. eye3.views threw away every frame where the camera stands in front of it (a corner behind the lens -> no rectangle)
and kept frames from the next room, looking at the back of its wall, so qwen answered "wall art". Here: sample points INSIDE the piece, compare each with the sensor pixel, so a wall in front is seen as blocked and a near camera still counts.
gone(E, X, cat) -> dict(ok, why, views...). ok only if the place is really seen from close, from the open side, is bare in >=2 photos, no photo shows this kind, and the sensor did not land on a thing in the piece's place."""
import re, numpy as np, cv2
FURN = re.compile("cabinet|cupboard|shelf|shelves|drawer|dresser|wardrobe|closet|sideboard|counter|table|desk|chair|stool|bench|sofa|couch|bed|nightstand|lamp|curtain|blind|tv|television|monitor|microwave|oven|fridge|refrigerator|appliance|sink|bookcase|box|bag|basket|plant")
MISC = re.compile("bag|backpack|purse|book|clutter|toy|box|bottle|cup|shoe|towel|clothes|laundry|paper|magazine")   # user is still deciding whether loose things go by class: they stay
SOLID = re.compile("cabinet|cupboard|drawer|dresser|wardrobe|nightstand|bedside|counter|sideboard|fridge|refrigerator|oven|washer|dryer")
def rays_ok(q, cat):
    """sensor over the whole recording, not 2 close photos: eye views are missing for a piece seen from afar (Loc32 cart: 0 close views, 294 rays passing behind it) and neighbours of the same kind fool the photo question (Loc47 cabinet over a window, 92% of rays behind it). Solid kinds cannot let rays through: >=.5 is enough. Others: >=.4 and no photo vote for it. Measured on 7 teacher deletes (4 pass) and 14 bad deletes (0 pass). -> (ok, text)"""
    c = str(cat).split("__#")[0].lower(); h, t = q.get("rays_hit"), q.get("rays_behind")
    if MISC.search(c) or MISC.search(str(q.get("id")).lower()): return False, "loose thing, waits for the user"
    if h is None or t is None or h + t < 200: return False, "no ray evidence"
    r = t / (h + t); m = re.match(r"yes(\d+)/no(\d+)", str(q.get("votes"))); y, n = (int(m[1]), int(m[2])) if m else (9, 0)
    if SOLID.search(c + " " + str(q.get("id")).lower()) and r >= .5: return True, f"solid, rays behind {r:.2f}"
    if r >= .4 and y == 0 and n >= 2: return True, f"rays behind {r:.2f}, photos no {n}"
    return False, f"rays behind {r:.2f} votes {q.get('votes')}"
def pts(o, eye3, n=7):
    S = eye3.solids(o); g = (np.arange(n) + .5) / n * 2 - 1; G = np.array([[a, b, c] for a in g for b in g for c in g]); return np.vstack([c + (G * h) @ R.T for c, h, R in S])
def scan(E, Q, step=1, maxd=4.0):
    """per frame: share of the piece's inner points in view, and of those: blocked (sensor stops well before), on (sensor lands there), through (sensor passes behind)"""
    out = []; c = Q.mean(0); dmin = np.linalg.norm(E.pos[:, None, :] - Q[None, ::7, :], axis=2).min(1)
    for i in np.nonzero(dmin < maxd)[0][::step]:
        u, v, z = E.proj(i, Q); m = (z > .2) & (u >= 0) & (v >= 0) & (u < E.W) & (v < E.H)
        if m.sum() < .12 * len(Q): continue
        D = E.depth(i)
        if D is None: continue
        d = D[v[m].astype(int), u[m].astype(int)]; zz = z[m]; k = d > 0
        if k.sum() < .5 * m.sum(): continue
        d, zz = d[k], zz[k]; blk = float((d < zz - .25).mean()); thr = float((d > zz + .25).mean()); on = 1 - blk - thr
        a0, b0, a1, b1 = u[m].min(), v[m].min(), u[m].max(), v[m].max()
        out.append(dict(i=int(i), frame=int(E.F[i]["frame"]), t=float(E.F[i].get("t", 0)), rect=[int(a0), int(b0), int(a1), int(b1)], seen=float(m.mean()), near=blk, on=on, far=thr, dmin=float(dmin[i]), blk=blk))
    return out
def pick(L, n=4, gap=6.0, maxblk=.35):
    L = [v for v in L if v["blk"] <= maxblk and v["rect"][2] - v["rect"][0] >= 24 and v["rect"][3] - v["rect"][1] >= 24]
    L.sort(key=lambda v: v["dmin"] - 1.5 * v["seen"]); P = []
    for v in L:
        if all(abs(v["t"] - p["t"]) >= gap for p in P): P.append(v)
        if len(P) >= n: break
    return sorted(P, key=lambda v: v["t"])
def gone(E, o, eye3, n=4):
    Q = pts(o, eye3); cat = str(o.get("category")); L = scan(E, Q); V = pick(L, n)
    # carving over the whole recording: a thing in the place leaves sensor hits; an empty place is passed through
    on_all = float(np.mean([v["on"] for v in L])) if L else 0; far_all = float(np.mean([v["far"] for v in L])) if L else 0
    clear = len(V)
    if clear < 2: V = pick(L, n, maxblk=1.01)      # nothing seen from the open side: still look, for the record; ok stays False below
    A = [E.ask(v, cat) for v in V]; bare = [a for a in A if a.get("exposed") in ("full", "part") and a.get("inside") == "empty"]; this = [a for a in A if a.get("inside") == "this" or (a.get("inside") == "other" and FURN.search(str(a.get("what")).lower()))]
    beside = [a for a in A if str(a.get("same_kind_beside", "none")).lower() not in ("none", "null", "")]
    why = []
    if clear < 2: why.append(f"only {clear} clear close views of {len(L)}")
    if len(bare) < 2: why.append(f"{len(bare)} bare photos")
    if this: why.append("photo shows a thing: " + ", ".join(sorted({str(a.get('what')) for a in this}))[:60])
    if beside: why.append(f"same kind beside x{len(beside)}")
    good = sum(x.get("exposed") == "full" and x.get("inside") == "empty" and v["far"] >= .4 and v["blk"] <= .35 for x, v in zip(A, V))   # teacher: bare photo and sensor passing through must be the same photo, and nothing may clear a veto
    if good < 2: why.append(f"{good} photos both bare and passed through")
    return dict(ok=not why, why="; ".join(why), frames_near=len(L), on=round(on_all, 2), through=round(far_all, 2), A=A, V=V)

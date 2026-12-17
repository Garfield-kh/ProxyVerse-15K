"""openB3.py (from openB2.py: fix2_obj, class B v2 = doorB front step redone; new file, production untouched).
  python openB3.py IN.json OUT.json LOG.json [--noq] [--qcache DIR] [--strip_v1 PRE_DOORB.json]
Why v2 (traceB.py on the 53 checker B moments after doorB v1 went live):
  1. 17/53 moments: v1 DID open the fridge / cabinet on that frame, but the opened shell is the object's own flat colour inside and out
     (fridge = dark grey), 2 shelves at 1/3 and 2/3 height -> the checker still sees "full screen grey".  -> interior liner in a light
     colour (separate object, category interior_liner / liner_basin for fridges), more shelves (fridge every .38 m, cabinet .35 m, glass
     shelves for fridges), the compartment closed by dividers.
  2. 6/53: no candidate at all although the fridge fills the view: (a) the first hit is a DOOR PANEL part (multi-part fridge: body +
     .06-.07 m door slabs) and v1 skips parts thinner than .12 m; (b) coverage counted per PART, split between body and doors (58+20/81);
     (c) camera stands .8-.9 m in front of the open fridge (v1 range .8 m).  -> object-level coverage (all parts of one object), range 1.0 m,
     door-panel parts on the opened face are removed in the opened copy (thin vertical slab within .12 m of the body face), tray bodies
     (open-top box already hollow) need no shell.
  Same qwen3.8 yes/no per run as v1 (cached, doorB/qcache), same hide_frames/show_frames renderer hook, same run/bridging rules.
v1 front copies in IN (production windows got doorB v1) are always stripped first (strip_v1); --strip_v1 PRE only tells\nwhich hide frames existed before v1.
"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import json, sys, os, re, argparse, time, numpy as np
sys.path.insert(0, (V2B_HV + "/help9/R8/fix_v38/doorB"))
import doorB as V1
from doorB import cat, sparts, obb, r4, jl, qask, yes, QF, OPENABLE, FRIDGE, runs_of

QDR = ("这是一张第一视角（头戴相机）拍的厨房照片，镜头前有一台冰箱。现在打开的是冰箱的门（能看到冷藏室里的隔板），还是只有冰箱下部的抽屉被拉出来（门是关着的）？"
       "只输出JSON：{\"open\": \"door\" 或 \"drawer\" 或 \"unknown\"}")
QS = ("这是一张第一视角（头戴相机）拍的室内照片。镜头前很近的冰箱或柜子：现在能不能看到它里面的大部分内部空间（隔板、里面的东西占了这件家具在画面里的一半以上）？"
      "门只开了一条缝、正在开或正在关、只看到门板或柜面，都算 false。只输出JSON：{\"open\": true/false}")
DMAX = 1.0; COV = 0.45; T = 0.025
FR_SHELF = 0.38; CAB_SHELF = 0.35

def strip_v1(sc, pre=None):
    """remove doorB v1 front copies (openB_of) and only the hide_frames v1 added for them (do not restore whole hide lists
    from PRE, other steps may have added hide frames since).  frames hidden in PRE as well stay hidden."""
    P = {o["id"]: o for o in (pre or {}).get("objects", [])}
    v1 = {}
    for o in sc["objects"]:
        if o.get("openB_of"): v1.setdefault(o["openB_of"], set()).update(o.get("show_frames") or [])
    if not v1: return sc
    for o in sc["objects"]:
        own = o["id"] if o["id"] in v1 else o.get("shell_of") if o.get("shell_of") in v1 else None
        if own is None or o.get("hide_frames") is None: continue
        keep = set((P.get(o["id"]) or {}).get("hide_frames") or [])
        hf = sorted(x for x in o["hide_frames"] if x not in v1[own] or x in keep)
        if hf: o["hide_frames"] = hf
        else: o.pop("hide_frames", None)
    sc["objects"] = [o for o in sc["objects"] if not o.get("openB_of")]
    sc.setdefault("post", {}).setdefault("openB2_stripped_v1", sorted(v1)); return sc

def body_of(o):
    ps = [p for p in sparts(o)]
    if not ps: return None, None
    k = max(range(len(ps)), key=lambda i: float(np.prod(ps[i]["size"])))
    return k, ps[k]

def door_parts(o, kb, c, R, h, ax, sg):
    """indices of thin vertical slabs lying on the body face (ax, sg): door panels / drawer fronts"""
    out = []
    for i, p in enumerate(sparts(o)):
        if i == kb: continue
        pc, pR, ph = obb(p); s2 = 2 * ph
        if s2.min() > 0.09: continue
        th = int(np.argmin(s2)); n = pR[:, th]
        if abs(n[2]) > 0.5: continue                         # horizontal slab = shelf, not a door
        q = (pc - c) @ R                                       # centre in body frame
        if abs(abs(n @ R[:, ax]) - 1) > 0.15: continue          # slab normal along the face normal
        if abs(q[ax] - sg * h[ax]) > 0.12: continue             # on that face (just outside or just inside)
        big = sorted(s2)[1:]
        if big[0] < 0.2: continue
        out.append(i)
    return out

def build_open(c, R, h, ax, sg, ucam, wmax, cams, fridge, drop=None, shell=True, inset=T):
    """local pieces: walls (exterior colour), liner (interior colour), shelves, leaves"""
    vert = int(np.argmax(np.abs(R[2, :]))); front = ax != vert
    if front: u = [a for a in range(3) if a not in (ax, vert)][0]; v = vert
    else: u, v = sorted([a for a in range(3) if a != ax], key=lambda a: -h[a])
    hu = h[u]; w = min(2 * hu, wmax); u0 = float(np.clip(ucam - w / 2, -hu, hu - w)); u1 = u0 + w
    def box(lo, hi): lo = np.asarray(lo, float); hi = np.asarray(hi, float); return ((lo + hi) / 2, hi - lo)
    lo, hi = -h.copy(), h.copy(); walls, liner, shelves = [], [], []
    if shell:
        for a in range(3):
            for s_ in (-1, 1):
                l2, h2 = lo.copy(), hi.copy()
                if s_ < 0: h2[a] = lo[a] + T
                else: l2[a] = hi[a] - T
                if drop is not None and (a, s_) == tuple(drop): continue
                if a == ax and s_ == sg:
                    if u0 - (-hu) > 0.01: a2, b2 = l2.copy(), h2.copy(); b2[u] = u0; walls.append(box(a2, b2))
                    if hu - u1 > 0.01: a2, b2 = l2.copy(), h2.copy(); a2[u] = u1; walls.append(box(a2, b2))
                else: walls.append(box(l2, h2))
        for ue in (u0, u1):
            if -hu + 0.02 < ue < hu - 0.02: l2, h2 = lo.copy(), hi.copy(); l2[u] = ue - T / 2; h2[u] = ue + T / 2; walls.append(box(l2, h2))
    # compartment interior (inside the walls / dividers, behind the opening)
    ilo, ihi = lo + inset, hi - inset; ilo[u] = max(u0 + T / 2, -hu + inset); ihi[u] = min(u1 - T / 2, hu - inset)
    if sg > 0: ihi[ax] = hi[ax]
    else: ilo[ax] = lo[ax]
    tl = 0.008
    if np.any(ihi - ilo < 0.08): return walls, [], [], [], (u, v, u0, u1)   # degenerate interior
    for a in range(3):
        for s_ in (-1, 1):
            if a == ax and s_ == sg: continue
            if drop is not None and (a, s_) == tuple(drop): continue
            l2, h2 = ilo.copy(), ihi.copy()
            if s_ < 0: h2[a] = ilo[a] + tl
            else: l2[a] = ihi[a] - tl
            liner.append(box(l2, h2))
    if front and 2 * h[v] > 0.45:
        sp = FR_SHELF if fridge else CAB_SHELF; n = max(1, int(round(2 * h[v] / sp)) - 1)
        for k in range(1, n + 1):
            zv = -h[v] + k * 2 * h[v] / (n + 1); l2, h2 = ilo.copy(), ihi.copy(); l2[v], h2[v] = zv - 0.012, zv + 0.012
            if sg > 0: h2[ax] = hi[ax] - 0.03
            else: l2[ax] = lo[ax] + 0.03
            shelves.append(box(l2, h2))
    leaves = []
    if shell and front and 2 * h[v] > 0.3:
        def leaf(uh, outdir, wl):
            l2, h2 = lo.copy(), hi.copy(); l2[v], h2[v] = -h[v] + 0.01, h[v] - 0.01
            face = sg * h[ax]; l2[ax], h2[ax] = sorted((face, face + sg * wl)); l2[u], h2[u] = sorted((uh, uh + outdir * T)); return box(l2, h2)
        def hits_cam(b):
            cc, ss = b; q = (cams - c) @ R - cc; return bool(np.any(np.all(np.abs(q) < ss / 2 + 0.12, 1)))
        if fridge and w > 0.8: leaves = [b for b in (leaf(u0, -1, w / 2), leaf(u1, 1, w / 2)) if not hits_cam(b)]
        else:
            order = (u0, u1) if abs(ucam - u0) > abs(ucam - u1) else (u1, u0)
            for uh in order:
                b = leaf(uh, -1 if uh == u0 else 1, w)
                if not hits_cam(b): leaves = [b]; break
    return walls, liner, shelves, leaves, (u, v, u0, u1)

def KB_ok(pb, R, ax, sg):
    """tray body whose open side (local +z) is the opened face"""
    return ax == 2 and sg > 0

def obj_hits(G, sc, fr):
    C, D = G.rays(fr); t, bi, _, _ = G.hit(C, D)
    near = (t < DMAX) & (bi >= 0); cnt = {}
    for j in bi[near]: oi = G.L[j][0]; cnt[oi] = cnt.get(oi, 0) + 1
    return C, D, cnt

def do_front(sc, G, log, args, qc):
    F = sc["frames"]; cand = []
    for i, fr in enumerate(F):
        C, D, cnt = obj_hits(G, sc, fr); best = None
        for oi, n in sorted(cnt.items(), key=lambda kv: -kv[1]):
            o = sc["objects"][oi]
            if not OPENABLE.match(cat(o)): continue
            kb, pb = body_of(o)
            if pb is None or 2 * bbox_in(sparts(o), obb(pb)[1])[1].min() < 0.12: continue
            if n / len(D) >= COV: best = oi
            break
        if best is None:
            for j in range(len(G.L)):
                oi = G.L[j][0]
                if OPENABLE.match(cat(sc["objects"][oi])) and G.inside(C, j, 0.02): best = oi; break
        if best is not None: cand.append((i, best))
    nq = 0
    for oi, idx in runs_of(cand):
        if len(idx) < 8: continue
        lo, hi = idx[0], idx[-1]; S = list(range(lo, hi + 1, 7))
        if hi not in S: S.append(hi)
        S = S[:: max(1, int(np.ceil(len(S) / 14)))]
        ans = {}
        for i in S:
            r = {"open": False, "_noq": 1} if args.noq else qask(F[i]["image"], QF, None, qc); nq += 0 if args.noq else 1; ans[i] = yes(r)
        ys = [i for i in S if ans[i]]
        if not ys or len(ys) < 0.3 * len(S):
            log.append(dict(part="front", obj=sc["objects"][oi]["id"], frames=[F[lo]["frame"], F[hi]["frame"]], samples=len(S), yes=len(ys), act="none")); continue
        ob = sc["objects"][oi]
        if re.search(r"refrig|fridge|freezer", cat(ob) + " " + ob["id"] + " " + str(ob.get("name", "")), re.I) and not args.noq:
            # exam Loc11 mw8od3c: only the freezer drawer at the bottom was out, the doors were closed -> do not open the fridge
            kinds = [str(qask(F[i]["image"], QDR, None, qc).get("open", "unknown")).lower() for i in ys[:4]]; nq += len(ys[:4])
            if kinds.count("door") <= len(kinds) / 2:      # drawer / unknown do not support opening the fridge
                log.append(dict(part="front", obj=ob["id"], act="drawer_only", kinds=kinds)); continue
        op = set(); half = max(3, ((S[1] - S[0]) if len(S) > 1 else 7) // 2)
        for a, b in zip(S, S[1:]):
            if ans[a] and ans[b]: op.update(range(a, b + 1))
        for a in ys: op.update(range(a - half, a + half + 1))
        nos = [i for i in S if not ans[i]]
        op = sorted(x for x in op if lo <= x <= hi and not (nos and min(abs(x - n_) for n_ in nos) < min(abs(x - y_) for y_ in ys)))
        if op and not args.noq:      # v3: trim run ends where the door is only ajar / closing (rand10 Loc26 ms6rlkq f269, f353:
            segs = []                  # the coarse QF says open, the fix shows the fully open box). Walk in from each end every 3 frames with
            for x in op:               # the strict QS until the first yes; frames before it are dropped.
                if segs and x == segs[-1][-1] + 1: segs[-1].append(x)
                else: segs.append([x])
            keep = []; ntr = 0
            for sg_ in segs:
                lo_, hi_ = 0, len(sg_) - 1
                for side in (0, 1):
                    k = 0
                    while k <= (hi_ - lo_):
                        j = sg_[lo_ + k] if side == 0 else sg_[hi_ - k]
                        r_ = qask(F[j]["image"], QS, None, qc); nq += 1
                        if r_.get("_err") or yes(r_): break
                        k += 3
                    k = min(k, hi_ - lo_ + 1)
                    if side == 0: lo_ += k
                    else: hi_ -= k
                    ntr += k
                if hi_ >= lo_: keep += sg_[lo_:hi_ + 1]
            log.append(dict(part="front", obj=sc["objects"][oi]["id"], act="trim_ends", before=len(op), after=len(keep)))
            op = keep
        if op: apply_front(sc, G, oi, op, log, len(S), len(ys))
    return nq

def part_corners(p):
    pc, pR, ph = obb(p); g = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float); return pc + (g * ph) @ pR.T

def bbox_in(parts, R):
    P = np.concatenate([part_corners(p) for p in parts]) @ R; lo, hi = P.min(0), P.max(0); return R @ ((lo + hi) / 2), (hi - lo) / 2

def apply_front(sc, G, oi, op, log, ns, ny):
    F = sc["frames"]; o = sc["objects"][oi]
    done = set(x for q in sc["objects"] if q.get("openB_of") == o["id"] for x in q["show_frames"])
    op = [i for i in op if F[i]["frame"] not in done]
    if not op: return
    pre_hidden = set(o.get("hide_frames") or [])
    op = [i for i in op if F[i]["frame"] not in pre_hidden]
    if len(op) < 3: return
    frames = [F[i]["frame"] for i in op]; cams = np.array([np.asarray(F[i]["c2w"], float)[:3, 3] for i in op])
    PS = sparts(o); kb, pb = body_of(o); _, R, _ = obb(pb); c, h = bbox_in(PS, R)
    # opened face of the object box: majority entry face of the centre rays (camera inside -> the face behind the camera)
    votes = {}; vin = {}
    for i in op[:: max(1, len(op) // 12)]:
        C, D = G.rays(F[i], np.array([[G.W * a, G.H * b] for a in (.35, .5, .65) for b in (.35, .5, .65)]))
        o_ = (C - c) @ R
        if np.all(np.abs(o_) < h):
            fwd = np.asarray(F[i]["c2w"], float)[:3, 2] @ R; a = int(np.argmax(np.abs(fwd))); k = (a, -int(np.sign(fwd[a]) or 1)); votes[k] = votes.get(k, 0) + 9; vin[k] = vin.get(k, 0) + 9; continue
        for d in D @ R:
            d = np.where(np.abs(d) < 1e-9, 1e-9, d); ta = (-h - o_) / d; tb = (h - o_) / d; tn = np.minimum(ta, tb)
            if np.maximum(ta, tb).min() >= tn.max() > 0: a = int(tn.argmax()); k = (a, -int(np.sign(d[a]))); votes[k] = votes.get(k, 0) + 1
    if not votes: log.append(dict(part="front", obj=o["id"], act="noface")); return
    ax, sg = max(votes, key=votes.get); vert = int(np.argmax(np.abs(R[2, :]))); front = ax != vert
    if not front and sg * np.sign(R[2, vert]) < 0: log.append(dict(part="front", obj=o["id"], act="bottomface")); return
    drop = (ax, -sg) if vin.get((ax, sg), 0) * 2 > votes[(ax, sg)] else None
    dps = door_parts(o, -1, c, R, h, ax, sg)
    if dps:   # exam Loc11 mw8od3c: freezer drawer open below closed doors -> only open when the view is on the door slabs
        nd = nt = 0
        for i in op[:: max(1, len(op) // 10)]:
            C, D = G.rays(F[i], np.array([[G.W * a_, G.H * b_] for a_ in (.35, .5, .65) for b_ in (.35, .5, .65)]))
            for d in D:
                best = (np.inf, None)
                for k_, p_ in enumerate(PS):
                    pc_, pR_, ph_ = obb(p_); o2 = (C - pc_) @ pR_; dl = d @ pR_; dl = np.where(np.abs(dl) < 1e-9, 1e-9, dl)
                    ta = (-ph_ - o2) / dl; tb = (ph_ - o2) / dl; t0 = np.minimum(ta, tb).max(); t1 = np.maximum(ta, tb).min()
                    if t1 >= t0 and t1 > 0 and max(t0, 0) < best[0]: best = (max(t0, 0), k_)
                if best[1] is not None: nt += 1; nd += best[1] in dps
        if nt == 0 or nd < 0.3 * nt: log.append(dict(part="front", obj=o["id"], act="doors_not_in_view", door_hits=nd, hits=nt)); return
    rest = [i for i in range(len(PS)) if i not in dps]
    if not rest: log.append(dict(part="front", obj=o["id"], act="alldoors")); return
    c, h = bbox_in([PS[i] for i in rest], R)          # the box without its door slabs
    fridge = bool(FRIDGE.search(cat(o) + " " + o["id"] + " " + str(o.get("name", ""))))     # opening width (appliances)
    cold = bool(re.search(r"refrig|fridge|freezer", cat(o) + " " + o["id"] + " " + str(o.get("name", "")), re.I))
    pcb, _, phb = obb(pb)
    thin = [i for i in rest if i != kb and 2 * obb(PS[i])[2].min() <= 0.09]
    hollow = (pb.get("shape") == "tray" and KB_ok(pb, R, ax, sg)) or (kb in rest and pb.get("shape", "box") == "box" and float(np.prod(phb)) < 0.5 * float(np.prod(h)) and len(thin) >= 3)
    solid = not hollow and pb.get("shape", "box") == "box" and kb in rest   # single or multi solid: shell the dominant solid part (two stacked solids are not hollow)
    if not (solid or hollow): log.append(dict(part="front", obj=o["id"], act="unknown_structure")); return
    if solid: cb, hb = pcb, phb
    else: cb, hb = c, h
    u = ([a for a in range(3) if a not in (ax, vert)][0]) if front else max([a for a in range(3) if a != ax], key=lambda a: hb[a])
    ucam = float(np.median(((cams - cb) @ R)[:, u])); wmax = 0.9 if fridge else 0.6
    walls, liner, shelves, leaves, (uu, vv, u0, u1) = build_open(cb, R, hb, ax, sg, ucam, wmax if solid else 99, cams, cold, drop=drop if solid else None, shell=solid, inset=T if solid else 0.09)
    # hollow objects (tray / panels built by the gold): their horizontal inner slabs become the shelves
    inner_sh = [] if solid else [i for i in rest if i != kb and obb(PS[i])[2].min() * 2 <= 0.06 and abs(obb(PS[i])[1][2, int(np.argmin(obb(PS[i])[2]))]) > 0.8
                                and np.all(np.abs((obb(PS[i])[0] - c) @ R) < h - 0.005) and abs(((obb(PS[i])[0] - c) @ R)[vert]) < h[vert] - 0.08]
    if inner_sh: shelves = []
    def cam_in(b, m): cc, ss = b; q = (cams - cb) @ R - cc; return bool(np.any(np.all(np.abs(q) < ss / 2 + m, 1)))
    walls = [b for b in walls if not cam_in(b, 0.03)]; liner = [b for b in liner if not cam_in(b, 0.03)]; shelves = [b for b in shelves if not cam_in(b, 0.03)]
    keep = []
    for b in leaves:
        cc, ss = b; bad = cam_in(b, 0.12)
        for i in op[:: max(1, len(op) // 10)]:
            if bad: break
            C, D = G.rays(F[i], np.array([[G.W * a, G.H * b_] for a in (.3, .5, .7) for b_ in (.3, .5, .7)]))
            o_ = (C - cb) @ R - cc; dl = D @ R; dl = np.where(np.abs(dl) < 1e-9, 1e-9, dl); hh = ss / 2
            ta = (-hh - o_) / dl; tb = (hh - o_) / dl; t0 = np.minimum(ta, tb).max(1); t1 = np.maximum(ta, tb).min(1)
            o2 = (C - cb) @ R; ta2 = (-hb - o2) / dl; tb2 = (hb - o2) / dl; tp = np.maximum(np.minimum(ta2, tb2).max(1), 0)
            bad = bool(np.any((t1 >= t0) & (t1 > 0) & (t0 < tp + 0.05)))
        if not bad: keep.append(b)
    leaves = keep
    def W(b): cc, ss = b; return dict(shape="box", center=r4(cb + R @ cc), size=r4(ss), R=jl(R))
    others = [PS[i] for i in rest if not (solid and i == kb) and i not in inner_sh]
    nb = sum(1 for q in sc["objects"] if q.get("openB_of") == o["id"]); base = dict(kind="static", show_frames=frames, openB_of=o["id"])
    bx = [dict(frame=-1, center=r4(c), size=r4(2 * h), R=jl(R))]
    cp = dict(base, id=o["id"] + "__openB%d" % nb, category=o.get("category"), boxes=bx, parts=others + [W(b) for b in walls] + [W(b) for b in leaves])
    for k in ("color", "tint_rgb", "template", "name"):
        if k in o: cp[k] = o[k]
    new = [cp]
    if liner: new.append(dict(base, id=o["id"] + "__openB%d_in" % nb, category="liner_basin" if cold else "interior_liner", parts=[W(b) for b in liner], boxes=bx))
    shp = [W(b) for b in shelves] + [PS[i] for i in inner_sh]
    if shp: new.append(dict(base, id=o["id"] + "__openB%d_sh" % nb, category="glass_shelf" if cold else "shelf", parts=shp, boxes=bx))
    if not cp["parts"]: new = new[1:]
    else: cc_, hh_ = bbox_in(cp["parts"], R); cp["boxes"] = [dict(frame=-1, center=r4(cc_), size=r4(2 * hh_), R=jl(R))]
    o["hide_frames"] = sorted(set(o.get("hide_frames") or []) | set(frames))
    for q in sc["objects"]:
        if q.get("shell_of") == o["id"]: q["hide_frames"] = sorted(set(q.get("hide_frames") or []) | set(frames))
    sc["objects"] += new
    log.append(dict(part="front", obj=o["id"], cat=cat(o), act="open", face=[ax, sg], drop=drop, front=front, solid=bool(solid), width=round(u1 - u0, 2), leaves=len(leaves),
                    doors_removed=len(dps), shelves=len(shp), frames=len(frames), span=[frames[0], frames[-1]], samples=ns, yes=ny))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("log")
    ap.add_argument("--noq", action="store_true"); ap.add_argument("--qcache", default=(V2B_HV + "/help9/R8/fix_v38/doorB/qcache"))
    ap.add_argument("--strip_v1", default=""); ap.add_argument("--only_changed", action="store_true"); a = ap.parse_args(); os.makedirs(a.qcache, exist_ok=True)
    sc = json.load(open(a.inp))
    sc = strip_v1(sc, json.load(open(a.strip_v1)) if a.strip_v1 and os.path.exists(a.strip_v1) else None)   # always: openB2 replaces v1 front
    G = V1.Geo(sc); log = []; t0 = time.time(); nq = do_front(sc, G, log, a, a.qcache)
    nch = sum(1 for x in log if x.get("act") == "open")
    sc.setdefault("post", {})["openB3"] = dict(code="R8/fix_v38/fix2_obj/openB3.py (openB2 + end trim)", n_changes=nch)
    if nch or not a.only_changed: tmp = a.out + ".tmp"; json.dump(sc, open(tmp, "w")); os.replace(tmp, a.out)
    json.dump(dict(inp=a.inp, qwen_calls=nq, sec=round(time.time() - t0, 1), changes=log), open(a.log, "w"), ensure_ascii=False, indent=1)
    print("OPENB2", a.inp, "q", nq, "acts", [(x["obj"], x["act"], x.get("span"), "solid" if x.get("solid") else "hollow", x.get("doors_removed")) for x in log if x.get("act") != "none"])

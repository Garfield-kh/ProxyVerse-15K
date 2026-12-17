"""wobfix.py IN OUT [LOG]  v10.  Class: a person who jumps near / far along the camera ray ("wobble").
Source (diagnosis): the range of a person is weak in every frame. Monocular PromptHMR range (pp10/WIN/ppl.json) is calm but has a size bias;
d17/place.py re-places every frame by the evidence that frame has (feet on the floor / seat top / upper-body plane), the kinds disagree by .4-1 m
and its total-variation prior lets the track step out and back, with dwell times of 1-4 s (too long for a 1 s median).
Detector (full_v40/wob_main.py): bounce = |p(f+15)-p(f)| > .4 m and |p(f+30)-p(f)| < .2 m; radial = > .5 m in 1 s, >= 70 % along the ray.
Fix, per person track, per run of frames (gap <= GAP).  The horizontal direction camera -> pelvis of every frame is KEPT (image column stays), z is
kept (floor / seat heights of the chain stay); only the horizontal range changes:
 1 candidates per frame: the placed range itself, and (when the monocular body of the same person is matched, pelvis ray < 8 deg) monocular range x
   exp(Qk), Qk = the modes of log(placed / monocular) over the run (up to 3; the levels the placement jumps between; changes in time then come
   from the size of the person in the photo, not from the evidence kind).
 2 one path through the candidates (Viterbi): total variation of log range + per frame evidence: photo (1 - IoU of the padded projected joint box
   with the SAM person box), a sitting body off every seat, pelvis / knees / ankles inside a non-seat solid.  So the level with the photo, the
   seat and free space on its side wins, and a step only the placement made disappears; monocular noise is not imported (the placed candidate stays).
   A person the photo shows staying in one place (monocular body at one level: 90 % within WOB_STAT .25 m of its median place, >= 3 s) takes ONE
   level for the whole run, the one with the best evidence in total: one world place, no steps.
 3 world XY running median over +-HW frames of that path (window shrinks symmetrically at run ends), Gaussian smoothed, projected back on the
   frame's own ray.  A static person lands on its robust median place; the median of a straight walk is the walk.
   exp(Qk) is clipped to the placed ranges the person had within +-ENV frames (3 s): the fix only chooses among ranges the track itself visited then.
Gates: first on the run as a whole (all changed frames together); a run that fails is gated stretch by stretch.  Last, the detector itself: a run that
would count more bounces (or > 5 more radial frames) after the fix is left as it was ("worse").
Gates per changed stretch (frames moved >= WOB_MIN, grown to >= 2 cm; all other frames stay bit-identical); a stretch that fails one is left as it was (logged):
  photo   : IoU with the SAM person box (pp10/WIN/sam, score >= .5) must not get worse (median - .03, <= 10 % frames worse by .15)
  collide : pelvis / knees / ankles inside a non-seat solid, or camera->pelvis sight through a wall: not more frames than before (+5 %)
  walk    : where the person travelled >= .9 m in 3 s before and is still away 3 s later (a bounce comes back) and the chosen path shows the
            travel too, it still travels >= 60 % of that
            hidden  : sight camera -> head through a wall / door / window / solid that did not block it before: <= 1 frame per stretch
  twin    : another body on the same ray and < .5 m away (two tracks of one person) must not end > .3 m further apart (<= 5 frames)
  (frames over a seat before / after are logged, not gated: a seat footprint is a weak proxy, the photo decides)
v10: gates that a run-level pass can NOT overrule (per changed stretch):
  vis     : joints the render shows (inside the image, sight camera -> joint not through any static part or another person's box) must not drop:
            body points = every joint and the points .12 m to its left / right (72); a frame is bad when it loses > max(4, 15 %) of the points it showed; > max(1, 5 %) bad frames -> stretch left as it was.  Also a cost in the path.
  photo   : the stretch photo gate above always holds (v9 let a run-level pass overrule it: a person pulled closer / bigger than the photo)
  edge    : a stretch with no photo box to check against where the body is mostly outside the image (< half the joints inside, >= 30 % of its frames)
  A standing body (not sitting) with pelvis / knee / ankle inside a seat volume counts as a collision (v9: seats were never solid).
  WOB_ONLY=1 (minimal mode): only changed stretches that overlap a detector hit (bounce f..f+30 / radial f..f+15 frames of wob_main.py) are applied; every other frame stays bit-identical.
  Local taper: where a stretch fails vis on a few frames the change is ramped to zero around them (1 s) and gated again.  Second pass: what was refused gets the plain
  +-2 s median of the accepted path (no level change), gated against the original; used only when the run then counts fewer hits and the seams are continuous.
Persons with is_observer / wearer / GT provenance are never moved.  No window / scene / recording names anywhere.  OUT='-' : dry run.
env WOB_HW (30) WOB_SIG (5) WOB_MIN (.15 m: a stretch whose largest move is smaller is not touched) WOB_NOMONO=1 (median only) WOB_DBG=<id>."""
import sys, os, json, numpy as np
HW = int(os.environ.get("WOB_HW", 30)); SIG = float(os.environ.get("WOB_SIG", 5)); MINMV = float(os.environ.get("WOB_MIN", .15)); GAP = 8; HWMIN = 7; ENV = int(os.environ.get("WOB_ENV", 45)); STAT = float(os.environ.get("WOB_STAT", .25))
COSM = float(np.cos(np.radians(8))); SWC = .02; WPH = float(os.environ.get("WOB_WPH", .05)); WSOL = .1; WSEAT = .03; PAD = .1
WVIS = float(os.environ.get("WOB_WVIS", .1)); WBAN = float(os.environ.get("WOB_WBAN", 0)); PDROP = float(os.environ.get("WOB_PDROP", .06)); ABL = os.environ.get("WOB_ABL", ""); ONLY = bool(os.environ.get("WOB_ONLY")); NO2 = bool(os.environ.get("WOB_NO2")); SLK = float(os.environ.get("WOB_SLK", .1)); BW = float(os.environ.get("WOB_BW", .12)); VA = float(os.environ.get("WOB_VA", 4)); VR = float(os.environ.get("WOB_VR", .15)); NOSEE = ("rug", "floor", "ground", "ceiling", "foundation", "window", "mirror", "picture", "stairs")
SEATS = ("seat", "sofa", "chair", "stool", "bed", "couch", "bench", "armchair"); FLAT = ("rug", "floor", "ground", "ceiling", "stairs", "foundation", "curtain", "window", "door", "picture", "mirror")
def isgt(o): return "root from GT" in str(o.get("src", "")) + str(o.get("pose_src", "")) or "GT" in str(o.get("provenance", ""))
def count(cam, B):
    """wob_main.py counts on {frame: centre}"""
    nr = 0; fb = []
    for f in sorted(B):
        if f + 15 in B:
            d1 = B[f + 15] - B[f]; n1 = float(np.linalg.norm(d1))
            if n1 > .5:
                ray = B[f] - cam[f]; ray /= np.linalg.norm(ray) + 1e-9
                if abs(float(d1 @ ray)) >= .7 * n1: nr += 1
            if f + 30 in B and n1 > .4 and np.linalg.norm(B[f + 30] - B[f]) < .2: fb.append(f)
    ev = 0; last = -99
    for f in fb:
        if f - last > 30: ev += 1
        last = f
    return ev, nr
def hits(cam, B):
    """frames that belong to a detector hit (bounce: f..f+30, radial: f..f+15)"""
    H_ = set()
    for f in sorted(B):
        if f + 15 in B:
            d1 = B[f + 15] - B[f]; n1 = float(np.linalg.norm(d1))
            if n1 > .5:
                ray = B[f] - cam[f]; ray /= np.linalg.norm(ray) + 1e-9
                if abs(float(d1 @ ray)) >= .7 * n1: H_.update(range(f, f + 16))
            if f + 30 in B and n1 > .4 and np.linalg.norm(B[f + 30] - B[f]) < .2: H_.update(range(f, f + 31))
    return H_
def slab(o, d, h):
    """segment o + t d, t in (0, 1): o (k,3), d (k,m,3), half sizes h (3,) or (k,3) -> entry t (k,m), inf when the box is missed"""
    h = np.broadcast_to(np.asarray(h, float), o.shape)[:, None, :]; o = o[:, None, :]; dd = np.where(np.abs(d) < 1e-9, 1e-9, d)
    t1 = (-h - o) / dd; t2 = (h - o) / dd; lo = np.minimum(t1, t2).max(2); hi = np.maximum(t1, t2).min(2)
    return np.where((lo < hi) & (hi > .02), np.maximum(lo, 0.), np.inf)
def boxes_see(s):
    """every part that hides what is behind it in the render (any shape, as its box)"""
    Ov = []
    for o in s["objects"]:
        if o.get("poses") or o.get("kind") == "human" or o.get("layer") in ("dynamic", "human") or str(o.get("category")) in NOSEE: continue
        for b in (o.get("parts") or o.get("boxes") or []):
            if isinstance(b, dict) and "center" in b and "size" in b and "frame" not in b: Ov.append((np.array(b["center"], float), np.array(b["size"], float) / 2, np.array(b.get("R") or np.eye(3), float)))
    return Ov
def boxes_of(s):
    S = []; Wl = []; Se = []; Oc = []
    for o in s["objects"]:
        if o.get("poses") or o.get("kind") == "human" or o.get("layer") == "dynamic": continue
        cat = str(o.get("category")); bb = [b for b in (o.get("parts") or o.get("boxes") or []) if isinstance(b, dict) and "center" in b and "size" in b and b.get("shape", "box") == "box"]
        for b in bb:
            e = (np.array(b["center"], float), np.array(b["size"], float) / 2, np.array(b.get("R") or np.eye(3), float))
            if cat in ("wall", "door", "window", "curtain") or (cat not in SEATS and cat not in FLAT and o.get("kind") == "static"): Oc.append(e)
            if cat == "wall": Wl.append(e)
            elif cat in SEATS: Se.append(e)
            elif cat not in FLAT and o.get("kind") == "static": S.append(e)
    return S, Wl, Se, Oc
def inside(P, bx, m=.05, xy=False):
    """P (n,3) -> (n,) bool, inside any box shrunk by m (xy: footprint only)"""
    r = np.zeros(len(P), bool)
    for c, h, R in bx:
        q = np.abs((P - c) @ R); hh = np.maximum(h - m, 0)
        r |= (q[:, 0] < hh[0]) & (q[:, 1] < hh[1]) & ((q[:, 2] < hh[2]) | xy)
    return r
def modes(q, bw=.04, frac=.08, kmax=3):
    """1D modes of q (log ratio): smoothed histogram peaks holding >= frac of the frames"""
    lo, hi = float(q.min()) - bw, float(q.max()) + bw; nb = max(int((hi - lo) / (bw / 2)), 3); h, e = np.histogram(q, bins=nb, range=(lo, hi)); h = np.convolve(h, [.25, .5, .25], mode="same"); out = []
    for i in range(nb):
        if h[i] > 0 and h[i] >= (h[i - 1] if i else 0) and h[i] > (h[i + 1] if i < nb - 1 else 0):
            c = .5 * (e[i] + e[i + 1]); m = np.abs(q - c) <= bw
            if m.mean() >= frac: out.append((float(m.mean()), float(np.median(q[m]))))
    out.sort(reverse=True); res = []
    for _, c in out:
        if all(abs(c - x) > 1.5 * bw for x in res): res.append(c)
    return res[:kmax]
def main(IN, OUT, LOG=None):
    s = json.load(open(IN)); F = s["frames"]; fidx = {int(f["frame"]): i for i, f in enumerate(F)}; C = np.array([f["c2w"] for f in F], float); K = np.array(F[0]["K"], float); W, H = s["width"], s["height"]
    cam = {f: C[i][:3, 3] for f, i in fidx.items()}; S, Wl, Se, Oc = boxes_of(s); Ov = boxes_see(s); DBG = os.environ.get("WOB_DBG")
    base = os.path.dirname(F[0]["image"]).rsplit("/frames", 1)[0]; SB = {}; sj = base + "/sam/" + str(s.get("seq")) + ".json"
    if os.path.exists(sj):
        for d in json.load(open(sj))["dets"]:
            if d["prompt"] == "person" and float(d["score"]) >= .5: SB.setdefault(int(d["frame"]), []).append([float(x) for x in d["box"]])
    MQ = []
    if os.path.exists(base + "/ppl.json") and not os.environ.get("WOB_NOMONO"):
        try: MQ = [{int(k): np.array(v, float)[0] for k, v in q["poses"].items() if v} for q in json.load(open(base + "/ppl.json"))["objects"] if q.get("poses") and not q.get("is_observer")]
        except Exception: MQ = []
    def pbox(f, J):
        """padded box of the projected joints, chest pixel"""
        c = C[fidx[f]]; p = (J - c[:3, 3]) @ c[:3, :3]; ok = p[:, 2] > .05
        if ok.sum() < 6 or p[9, 2] <= .05: return None, None
        u = (p[ok] / p[ok, 2:3]) @ K.T; pd = PAD * K[0, 0] / max(float(np.median(p[ok, 2])), .3)
        return [np.clip(u[:, 0].min() - pd, 0, W), np.clip(u[:, 1].min() - pd, 0, H), np.clip(u[:, 0].max() + pd, 0, W), np.clip(u[:, 1].max() + pd, 0, H)], (p[9] / p[9, 2]) @ K.T
    def iou(a, b):
        iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
        if iw <= 0 or ih <= 0: return 0.
        return iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih + 1e-9)
    def sambox(f, J):
        if f not in SB: return None
        bb, ch = pbox(f, J)
        if bb is None: return None
        bs = [b for b in SB[f] if b[0] - 20 <= ch[0] <= b[2] + 20 and b[1] - 20 <= ch[1] <= b[3] + 20]
        return max(bs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if bs else None
    def piou(f, J, sb):
        bb, _ = pbox(f, J); return iou(bb, sb) if bb is not None else 0.
    def nvis(r, cc, JJ, OB):
        """joints the render shows per frame: JJ (n,24,3) -> (n,) count; in the image and not behind a static part / another person's box (10 cm slack)"""
        n = len(r); cw = np.array([C[fidx[f]] for f in r]); pr = JJ[:, 0, :2] - cc[:, :2]; pr /= np.linalg.norm(pr, axis=1)[:, None] + 1e-9; pp = np.c_[-pr[:, 1], pr[:, 0], np.zeros(n)][:, None] * BW
        JJ = np.concatenate([JJ, JJ + pp, JJ - pp], 1)      # the body is wider than its joints: every joint and the points BW m to its left / right (72 points)
        p = np.einsum("nmj,njk->nmk", JJ - cc[:, None], cw[:, :3, :3]); z = np.maximum(p[..., 2], 1e-6)
        uu = K[0, 0] * p[..., 0] / z + K[0, 2]; vv = K[1, 1] * p[..., 1] / z + K[1, 2]; ok = (p[..., 2] > .05) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        d = JJ - cc[:, None]; lim = 1 - SLK / np.maximum(np.linalg.norm(d, axis=2), .2); hd = np.zeros(ok.shape, bool)
        for c, h, R in Ov: hd |= slab((cc - c) @ R, d @ R, h) < lim
        for q in OB:
            ii = [i for i, f in enumerate(r) if f in q]
            if ii: hd[ii] |= slab(cc[ii] - np.array([q[r[i]][0] for i in ii]), d[ii], np.array([q[r[i]][1] for i in ii])) < lim[ii]
        return (ok & ~hd).sum(1), ok.sum(1), ok & ~hd, ok
    st = dict(sam=bool(SB), mono=len(MQ), persons=[])
    for o in s["objects"]:
        if not o.get("poses") or o.get("kind") != "human" or o.get("wearer") or o.get("is_observer") in (True, "True") or isgt(o): continue
        fr = sorted(int(k) for k, v in o["poses"].items() if v and int(k) in fidx)
        if len(fr) < 15: continue
        J = {f: np.array(o["poses"][str(f)], float) for f in fr}; hid = set(o.get("hide_frames") or [])
        Bc = {b["frame"]: np.array(b["center"], float) for b in o.get("boxes", []) if b.get("frame", -1) in cam and b["frame"] not in hid}
        b0 = count(cam, Bc) if len(Bc) >= 31 else (0, 0); runs = [[fr[0]]]
        for f in fr[1:]:
            if f - runs[-1][-1] <= GAP: runs[-1].append(f)
            else: runs.append([f])
        D = {}; rl = []; OTH = [{int(k): np.array(v, float)[0] for k, v in q["poses"].items() if v} for q in s["objects"] if q.get("poses") and q.get("kind") == "human" and q is not o and not q.get("wearer")]
        OB = [{b["frame"]: (np.array(b["center"], float), np.array(b["size"], float) / 2) for b in q.get("boxes", []) if "frame" in b and b["frame"] not in set(q.get("hide_frames") or [])} for q in s["objects"] if q.get("poses") and q.get("kind") == "human" and q is not o and not q.get("wearer") and not q.get("is_observer") in (True, "True")]
        HIT = hits(cam, Bc) if len(Bc) >= 31 else set()
        for r in runs:
            n = len(r)
            if n < 15: continue
            if ONLY and not HIT.intersection(r): rl.append(dict(f0=int(r[0]), f1=int(r[-1]), n=n, segs=[], res="nohit")); continue
            ra = np.array(r); P = np.array([J[f][0] for f in r]); cc = np.array([cam[f] for f in r]); d = P[:, :2] - cc[:, :2]; rho = np.linalg.norm(d, axis=1); val = rho > .3; u = d / np.maximum(rho, 1e-6)[:, None]
            SBr = [sambox(f, J[f][:24]) for f in r]
            sitp = np.array([np.mean([abs(J[f][k, 2] - J[f][h_, 2]) / (np.linalg.norm(J[f][k] - J[f][h_]) + 1e-6) for h_, k in ((1, 4), (2, 5))]) < .5 and (J[f][12] - J[f][0])[2] > .6 * np.linalg.norm(J[f][12] - J[f][0]) for f in r])
            JA = np.array([J[f][:24] for f in r]); vb, inb, vmb, _ = nvis(r, cc, JA, OB)
            PX = P[:, :2].copy(); nm = 0; nsel = 0; lev = []; static = False; lb = np.full(n, np.nan)
            if MQ:
                u3 = P - cc; u3 /= np.linalg.norm(u3, axis=1)[:, None]
                for i, f in enumerate(r):
                    if not val[i]: continue
                    best = None
                    for q in MQ:
                        x = q.get(f)
                        if x is None: continue
                        dq = x - cc[i]; hq = np.linalg.norm(dq[:2]); ang = float(dq @ u3[i]) / (np.linalg.norm(dq) + 1e-9)
                        if hq > .3 and ang > COSM and (best is None or ang > best[0]): best = (ang, hq)
                    if best: lb[i] = np.log(best[1])
                hv = ~np.isnan(lb); nm = int(hv.sum())
                if nm >= 15:
                    ih = np.where(hv)[0]; m_ = len(ih); bs = np.array([np.median(lb[ih][np.abs(ra[ih] - ra[i]) <= 7]) for i in ih]); la = np.log(rho[ih]); lev = modes(la - bs)
                    elo = np.array([la[np.abs(ra[ih] - ra[i]) <= ENV].min() for i in ih]); ehi = np.array([la[np.abs(ra[ih] - ra[i]) <= ENV].max() for i in ih])
                    X2 = np.stack([la] + [np.clip(bs + q_, elo, ehi) for q_ in lev], 1); nk = X2.shape[1]; U = np.zeros((m_, nk)); U[:, 1:] = .003
                    for k_ in range(nk):
                        dk = np.zeros((m_, 3)); dk[:, :2] = (np.exp(X2[:, k_]) - rho[ih])[:, None] * u[ih]
                        pts = np.array([J[r[i]][[0, 4, 5, 7, 8]] for i in ih]) + dk[:, None]
                        if S: U[:, k_] += WSOL * inside(pts.reshape(-1, 3), S).reshape(m_, -1).any(1)
                        if Se: U[:, k_] += WSOL * (~sitp[ih] & inside(pts.reshape(-1, 3), Se).reshape(m_, -1).any(1))
                        if k_:
                            vk = nvis([r[i] for i in ih], cc[ih], JA[ih] + dk[:, None], OB)[0]; U[:, k_] += WVIS * np.maximum(vb[ih] - vk, 0) / 72. + WBAN * (vk < vb[ih] - np.maximum(VA, VR * vb[ih]))
                        if Se: U[:, k_] += WSEAT * (sitp[ih] & ~inside(P[ih] + dk, Se, m=0., xy=True))
                        for j_, i in enumerate(ih):
                            if SBr[i] is not None: U[j_, k_] += WPH * (1 - piou(r[i], J[r[i]][:24] + dk[j_], SBr[i]))
                    cst = U[0].copy(); bk = np.zeros((m_, nk), int)
                    for i in range(1, m_):
                        tr = np.abs(X2[i][None, :] - X2[i - 1][:, None]) + SWC * (1 - np.eye(nk)); c2 = cst[:, None] + tr; bk[i] = c2.argmin(0); cst = c2.min(0) + U[i]
                    sel = np.zeros(m_, int); sel[-1] = int(cst.argmin())
                    for i in range(m_ - 1, 0, -1): sel[i - 1] = bk[i][sel[i]]
                    # a person the photo shows staying in one place (monocular body, one level: 90 % within STAT m of its median place) takes ONE level for
                    # the whole run, the one with the best evidence in total (photo box, seat for a sitting body, free of solids): one world place, no steps
                    if nk > 1 and m_ >= 45 and not os.environ.get("WOB_NOSTATIC"):
                        Xw = cc[ih, :2] + np.exp(bs + lev[0])[:, None] * u[ih]; dd = np.linalg.norm(Xw - np.median(Xw, axis=0), axis=1)
                        if np.percentile(dd, 90) < STAT:
                            static = True; ks = 1 + int(np.argmin(U[:, 1:].sum(0))); sel[:] = ks
                    x = X2[np.arange(m_), sel]; nsel = int((sel > 0).sum()); PX[ih] = cc[ih, :2] + np.exp(x)[:, None] * u[ih]
                    if DBG == o["id"]: print("DBG levels", np.round(np.exp(lev), 2).tolist(), "f:placed/raw_mono/sel", " ".join(f"{ra[ih][i]}:{np.exp(la[i]):.2f}/{np.exp(lb[ih][i]):.2f}/{sel[i]}{'s' if sitp[ih][i] else ''}" for i in range(0, m_, 6)), file=sys.stderr)
                else: nm = -nm
            def smooth(PXa):
                Xm = np.zeros((n, 2))
                for i in range(n):
                    hw = max(HWMIN, min(HW, ra[i] - ra[0], ra[-1] - ra[i])); m = np.abs(ra - ra[i]) <= hw; Xm[i] = np.median(PXa[m], axis=0)
                Xs = np.zeros((n, 2))
                for i in range(n):
                    wt = np.exp(-.5 * ((ra - ra[i]) / SIG) ** 2); Xs[i] = (wt[:, None] * Xm).sum(0) / wt.sum()
                rn = np.maximum(((Xs - cc[:, :2]) * u).sum(1), .3); dl = (rn - rho)[:, None] * u
                if (~val).any():
                    if val.sum() < 5: return None
                    for k in range(2): dl[~val, k] = np.interp(ra[~val], ra[val], dl[val, k])
                if DBG == o["id"]: print("DBG f:new", " ".join(f"{ra[i]}:{rn[i]:.2f}" for i in range(0, n, 6)), file=sys.stderr)
                return dl
            def gate0(dl, ent):
                mv = np.linalg.norm(dl, axis=1)
                d3 = np.c_[dl, np.zeros(n)]; segs = []; i = 0
                while i < n:      # changed stretches: move >= MINMV, grown to >= .02 m; everything else stays bit-identical
                    if mv[i] < MINMV: i += 1; continue
                    a_ = i; b_ = i
                    while a_ > 0 and mv[a_ - 1] >= .02: a_ -= 1
                    while b_ < n - 1 and mv[b_ + 1] >= .02: b_ += 1
                    segs.append((a_, b_)); i = b_ + 1
                pts = np.array([J[f][[0, 4, 5, 7, 8]] for f in r]); nb = inside(pts.reshape(-1, 3), S).reshape(n, -1).any(1); na = inside((pts + d3[:, None]).reshape(-1, 3), S).reshape(n, -1).any(1)
                if Se and "S" not in ABL: nb = nb | (~sitp & inside(pts.reshape(-1, 3), Se).reshape(n, -1).any(1)); na = na | (~sitp & inside((pts + d3[:, None]).reshape(-1, 3), Se).reshape(n, -1).any(1))
                va, ina, vma, oka = nvis(r, cc, JA + d3[:, None], OB); far = (dl * u).sum(1) > 0
                # joints lost: shown before and now behind something (always), or now outside the image (only when pushed away: a body pulled closer may grow past the border); joints gained count against
                lost = (vmb & oka & ~vma).sum(1) + far * (vmb & ~oka).sum(1) - (~vmb & vma).sum(1); vbad = (mv >= .05) & (lost > np.maximum(VA, VR * vb)); edge = (mv >= .05) & (inb < 36)
                if Wl:      # v10: a joint inside a wall counts too (v9: only the sight line to the pelvis)
                    nb = nb | inside(pts.reshape(-1, 3), Wl, m=0.).reshape(n, -1).any(1); na = na | inside((pts + d3[:, None]).reshape(-1, 3), Wl, m=0.).reshape(n, -1).any(1)
                    tt = np.linspace(.15, 1., 10)[None, :, None]; sb_ = (cc[:, None] + tt * (P - cc)[:, None]).reshape(-1, 3); sa_ = (cc[:, None] + tt * (P + d3 - cc)[:, None]).reshape(-1, 3)
                    nb = nb | inside(sb_, Wl, m=.02).reshape(n, -1).any(1); na = na | inside(sa_, Wl, m=.02).reshape(n, -1).any(1)
                hid_new = np.zeros(n, bool)
                if Oc:      # the head must not go behind a wall / door / solid it was in front of (sight camera -> head, 20 samples)
                    tt = np.linspace(.15, .97, 20)[None, :, None]; Hd = np.array([J[f][15] for f in r])
                    hb_ = inside((cc[:, None] + tt * (Hd - cc)[:, None]).reshape(-1, 3), Oc, m=.02).reshape(n, -1).any(1); ha_ = inside((cc[:, None] + tt * (Hd + d3 - cc)[:, None]).reshape(-1, 3), Oc, m=.02).reshape(n, -1).any(1); hid_new = ha_ & ~hb_
                def med1(X): return np.array([np.median(X[np.abs(ra - ra[i]) <= 7], axis=0) for i in range(n)])
                mo = med1(P[:, :2]); mn_ = med1(P[:, :2] + dl); mx = med1(PX) if nm > 0 else mo; pos = {f: i for i, f in enumerate(r)}; wkf = np.zeros(n, bool); wbad = np.zeros(n, bool)
                for i, f in enumerate(r):
                    j = pos.get(f + 45)
                    if j is None: continue
                    k2 = pos.get(f + 90); k0 = pos.get(f - 45); vo = np.linalg.norm(mo[j] - mo[i])
                    p_ = np.linalg.norm(mo[k2] - mo[i]) > .9 if k2 is not None else (np.linalg.norm(mo[j] - mo[k0]) > .9 if k0 is not None else False)
                    if vo > .9 and p_ and np.linalg.norm(mx[j] - mx[i]) > .5 * vo: wkf[i:j + 1] = True; wbad[i:j + 1] |= np.linalg.norm(mn_[j] - mn_[i]) < .6 * vo
                twin = {}      # another body on the same ray (< 8 deg) and < .5 m away before (two tracks of one person): must not be pulled > .3 m further apart
                for i, f in enumerate(r):
                    if mv[i] < .05: continue
                    for q_ in OTH:
                        x = q_.get(f)
                        if x is None: continue
                        dq = x - cc[i]; d0 = P[i] - cc[i]
                        if float(dq @ d0) / (np.linalg.norm(dq) * np.linalg.norm(d0) + 1e-9) > COSM and np.linalg.norm(x - P[i]) < .5 and np.linalg.norm(x - P[i] - d3[i]) > np.linalg.norm(x - P[i]) + .3: twin[f] = True
                # run level first (v4 gates on all changed frames together); only a run that fails is gated stretch by stretch
                ch = mv >= .05; rib = []; ria = []
                for i in np.where(ch)[0]:
                    if SBr[i] is not None: rib.append(piou(r[i], J[r[i]][:24], SBr[i])); ria.append(piou(r[i], J[r[i]][:24] + d3[i], SBr[i]))
                rib = np.array(rib); ria = np.array(ria); runok = bool(segs)
                if len(rib) >= 5:
                    ent["photo"] = [len(rib), round(float(np.median(rib)), 3), round(float(np.median(ria)), 3), round(float(np.mean(ria < rib - .15)), 3)]
                    if np.median(ria) < np.median(rib) - .03 or np.mean(ria < rib - .15) > .1: runok = False
                ent["collide"] = [int(nb.sum()), int(na.sum())]
                if na.sum() > nb.sum() + max(3, .05 * n): runok = False
                if wkf.sum() >= 5 and wbad.sum() > .1 * wkf.sum(): runok = False
                if len(twin) > 5: runok = False
                if hid_new.sum() > 1: runok = False
                ent["vis"] = [int(vbad.sum()), int(np.median(vb)), int(np.median(va))]; ent["_vb"] = vbad
                if DBG == o["id"]: print("DBG vis f:mv/vb/va/lost/in_b/in_a", " ".join(f"{ra[i]}:{mv[i]:.2f}/{vb[i]}/{va[i]}/{lost[i]}/{inb[i]}/{ina[i]}" for i in range(n) if mv[i] >= .05), file=sys.stderr)
                ent["run_ok"] = runok; Dr = {}
                for a_, b_ in segs:
                    sl = slice(a_, b_ + 1); m_ = b_ - a_ + 1; se = dict(f0=int(ra[a_]), f1=int(ra[b_]), max_move=round(float(mv[sl].max()), 2)); fail = []; ib = []; ia = []
                    for i in range(a_, b_ + 1):
                        if mv[i] < .05 or SBr[i] is None: continue
                        ib.append(piou(r[i], J[r[i]][:24], SBr[i])); ia.append(piou(r[i], J[r[i]][:24] + d3[i], SBr[i]))
                    if len(ib) >= 3:
                        ib = np.array(ib); ia = np.array(ia); se["photo"] = [len(ib), round(float(np.median(ib)), 3), round(float(np.median(ia)), 3), round(float(np.mean(ia < ib - .15)), 3)]
                        if np.median(ia) < np.median(ib) - .03 or np.mean(ia < ib - .15) > .1: fail.append("photo")
                    se["collide"] = [int(nb[sl].sum()), int(na[sl].sum())]
                    if na[sl].sum() > nb[sl].sum() + max(2, .05 * m_): fail.append("collide")
                    if Se: se["seat"] = [int(inside(P[sl], Se, m=0., xy=True).sum()), int(inside(P[sl] + d3[sl], Se, m=0., xy=True).sum())]
                    if hid_new[sl].sum() > 1: fail.append("hidden"); se["hidden"] = int(hid_new[sl].sum())
                    tw = int(sum(twin.get(r[i], False) for i in range(a_, b_ + 1))); se["twin"] = tw
                    if tw > 5: fail.append("twin")
                    if wkf[sl].sum() >= 5:
                        se["walk"] = [int(wkf[sl].sum()), round(float(wbad[sl].sum() / wkf[sl].sum()), 3)]
                        if wbad[sl].sum() > .1 * wkf[sl].sum(): fail.append("walk")
                    if runok: fail = [x for x in fail if x == "photo" and (np.median(ia) < np.median(ib) - PDROP or np.mean(ia < ib - .15) > .1)]
                    nch = max(int((mv[sl] >= .05).sum()), 1); se["vis"] = [int(vbad[sl].sum()), round(float(vb[sl].mean()), 1), round(float(va[sl].mean()), 1)]
                    if vbad[sl].sum() > max(1, .05 * nch) and "V" not in ABL: fail.append("vis")
                    if len(ib) < 3 and edge[sl].sum() >= .3 * nch and "E" not in ABL: fail.append("edge"); se["edge"] = int(edge[sl].sum())
                    if ONLY and not any(r[i] in HIT for i in range(a_, b_ + 1)): fail.append("nohit")
                    se["res"] = "kept:" + "+".join(fail) if fail else "fixed"; ent["segs"].append(se)
                    if not fail:
                        for i in range(a_, b_ + 1): Dr[r[i]] = d3[i]
                if Dr:      # the detector itself must not count more on this run after the fix
                    Bb = {f: P[i] for i, f in enumerate(r)}; Ba = {f: P[i] + Dr.get(f, 0.) for i, f in enumerate(r)}; cb = count(cam, Bb); ca = count(cam, Ba); ent["det"] = [list(cb), list(ca)]
                    if ca[0] > cb[0] or ca[1] > cb[1] + 5:
                        Dr = {}
                        for se in ent["segs"]:
                            if se["res"] == "fixed": se["res"] = "kept:worse"
                return Dr
            ent = dict(mono=nm, mono_used=nsel, static=static, levels=np.round(np.exp(lev), 2).tolist(), f0=int(ra[0]), f1=int(ra[-1]), n=n, segs=[])
            pos2 = {f: i for i, f in enumerate(r)}
            def gate(dl, ent):
                """gate0; where only a few frames lose visible joints the change is tapered to zero around them (1 s ramp) and gated again, up to 3 times"""
                base = {k: v for k, v in ent.items() if k != "segs"}; Dr = gate0(dl, ent); bad = ent.pop("_vb").copy()
                for it in range(3):
                    if not bad.any() or not any("vis" in s_["res"] for s_ in ent["segs"]): break
                    w = np.clip((np.abs(ra[:, None] - ra[bad][None, :]).min(1) - 3) / 15., 0, 1); e2 = dict(base, segs=[]); Dr2 = gate0(dl * w[:, None], e2); b2 = e2.pop("_vb")
                    if len(Dr2) > len(Dr): Dr = Dr2; ent.clear(); ent.update(e2); ent["taper"] = int(bad.sum())
                    if not (b2 & ~bad).any(): break
                    bad |= b2
                return Dr
            dl = smooth(PX)
            if dl is None: continue
            Dr = gate(dl, ent)
            if not NO2:      # second pass (v10): what the gates refused gets the plain +-2 s median of the accepted path (no level change), gated against the ORIGINAL again
                P1 = P[:, :2].copy()
                for i, f in enumerate(r):
                    if f in Dr: P1[i] += Dr[f][:2]
                dl2 = smooth(P1); cur = np.array([Dr[f][:2] if f in Dr else (0., 0.) for f in r])
                if dl2 is not None and np.abs(dl2 - cur).max() >= .05:
                    e2 = dict(segs=[]); Dr2 = gate(dl2, e2); fin = cur.copy(); use = []
                    for se in e2["segs"]:
                        if se["res"] != "fixed": continue
                        if any(("vis" in s1["res"] or "edge" in s1["res"]) and s1["f0"] <= se["f1"] and se["f0"] <= s1["f1"] for s1 in ent["segs"]): se["res"] = "kept:p1vis"; continue      # refused for visibility in pass 1: not touched at all
                        a_ = pos2[se["f0"]]; b_ = pos2[se["f1"]]; ok_ = True
                        if a_ > 0 and np.linalg.norm(dl2[a_] - cur[a_ - 1]) > .06: ok_ = False
                        if b_ < n - 1 and np.linalg.norm(dl2[b_] - cur[b_ + 1]) > .06: ok_ = False
                        if ok_: fin[a_:b_ + 1] = dl2[a_:b_ + 1]; use.append((a_, b_))
                        else: se["res"] = "kept:seam"
                    if use:
                        c1 = count(cam, {f: P[i] + np.r_[cur[i], 0.] for i, f in enumerate(r)}); c2 = count(cam, {f: P[i] + np.r_[fin[i], 0.] for i, f in enumerate(r)})
                        if c2[0] < c1[0] or (c2[0] == c1[0] and c2[1] < c1[1]):
                            Dr = {f: np.r_[fin[i], 0.] for i, f in enumerate(r) if np.linalg.norm(fin[i]) > 0}; e2["det"] = [list(c1), list(c2)]; e2["used"] = True
                    ent["p2"] = e2
            D.update(Dr)
            ent["res"] = "fixed" if Dr else ("kept" if ent["segs"] else "small"); rl.append(ent)
        if D and len(Bc) >= 31:      # the detector on the whole track (box centres, as wob_main.py): more bounces after -> the track is left as it was
            bt = count(cam, {f: c + (D[f] if f in D else 0.) for f, c in Bc.items()})
            if bt[0] > b0[0] or bt[1] > b0[1] + 5:
                D = {}
                for r_ in rl:
                    for se in r_.get("segs", []):
                        if se["res"] == "fixed": se["res"] = "kept:worse"
        if D:
            for f, d_ in D.items(): o["poses"][str(f)] = np.round(J[f] + d_, 4).tolist()
            for b_ in o.get("boxes", []):
                f = b_.get("frame")
                if f in D: b_["center"] = [round(b_["center"][0] + float(D[f][0]), 4), round(b_["center"][1] + float(D[f][1]), 4), b_["center"][2]]
            mvs = np.array([np.linalg.norm(v) for v in D.values()])
            o["wobfix"] = dict(code="wob/wobfix.py v10", frames_moved=int((mvs > .01).sum()), median_shift_m=round(float(np.median(mvs)), 3), max_shift_m=round(float(mvs.max()), 3))
        Bc2 = {b["frame"]: np.array(b["center"], float) for b in o.get("boxes", []) if b.get("frame", -1) in cam and b["frame"] not in hid}
        b1 = count(cam, Bc2) if len(Bc2) >= 31 else (0, 0)
        st["persons"].append(dict(id=o["id"], n=len(fr), h=o.get("person_h_m"), bounce=[b0[0], b1[0]], radial=[b0[1], b1[1]], moved=len(D), runs=rl))
    st["bounce"] = [sum(p["bounce"][0] for p in st["persons"]), sum(p["bounce"][1] for p in st["persons"])]; st["radial"] = [sum(p["radial"][0] for p in st["persons"]), sum(p["radial"][1] for p in st["persons"])]
    st["changed"] = any(p["moved"] for p in st["persons"])
    if OUT != "-":
        tmp = OUT + ".tmp"; json.dump(s, open(tmp, "w")); os.replace(tmp, OUT)
    if LOG: json.dump(st, open(LOG, "w"))
    if not os.environ.get("WOB_QUIET"): print(json.dumps(st))
    return st
if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)

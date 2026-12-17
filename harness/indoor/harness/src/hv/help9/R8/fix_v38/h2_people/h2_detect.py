"""h2_detect.py WIN IN.json OUT.json  (h2_people, harness "missing person" rule stage; read-only, zero token)
Rule: a SAM person region (pp10/WIN/sam, prompt person, score>=.3, wearer low-edge pieces removed as pp_track does) that stays
unexplained by every human of IN for >= MINDUR s (MINDUR_EDGE s if the run touches the window start/end) -> candidate run M<k>.
'Explained' = matched one-to-one (Hungarian) to an IN human projected WITHOUT occlusion (box cover of the mask box or body share on the
mask >= MATCH). So a person who exists but is hidden behind furniture/wall is not a candidate (wallpull / sit branches own those).
For every candidate it also records (no decision here, only facts for the evidence pack):
  deleted: earliest/latest upstream stage (pp10 ppl.json, scene_pp, scene_r, n6f scene.pre_ppl) that had a human on the run -> 'deleted downstream'
  track:   pp_track tracklets overlapping the run masks (and whether PromptHMR ran on them, and pp_people's drop reason)
  armcov:  share of the run masks covered by 'human arm'/'hand' masks; low_edge: mask touches the bottom edge in most frames
  bridge:  IN humans with poses before and after the run, missing (no pose) inside it, total gap <= GAPMAX s, whose boundary projections
           sit on the run's first/last mask -> short-gap bridge candidates P<k>
  screen:  share of the masks inside projected display/tv/mirror/picture boxes"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, json, os, pickle, numpy as np, cv2
from scipy.optimize import linear_sum_assignment as LSA
H9 = (V2B_HV + "/help9"); PP = H9 + "/pp10"; N6 = (V2B_HV + "/e42w/n6f")
PSC = .3; MINPX = 250; MATCH = .2; MINDUR = .5; MINDUR_EDGE = .3; LINKGAP = .5; GAPMAX = 1.0; IOU = .15
SCREEN = ("display", "television", "tv", "monitor", "screen", "mirror", "picture", "painting")
def body(J):
    J = np.asarray(J, float)[:24]; a = J[[0, 0, 0, 3, 6, 9, 9, 9, 12, 16, 17, 18, 19, 1, 2, 4, 5]]; b = J[[1, 2, 3, 6, 9, 13, 14, 12, 15, 18, 19, 20, 21, 4, 5, 7, 8]]
    return np.vstack([J] + [a * (1 - s) + b * s for s in (.25, .5, .75)])
class Win:
    def __init__(s, w):
        s.w = w; s.k = w.rsplit("_", 2)[0]; s.N = f"{PP}/{w}"
        cj = json.load(open(s.N + "/cameras.json")); s.cams = cj["frames"]; s.W, s.H = cj["width"], cj["height"]; s.n = len(s.cams)
        s.T = np.array([c["c2w"] for c in s.cams], float); s.KK = np.array([c["K"] for c in s.cams], float); s.ts = np.array([c["t"] for c in s.cams], float)
        s.sd = json.load(open(f"{s.N}/sam/{s.k}.json")); s.SM = np.load(f"{s.N}/sam/{s.k}.npz")["m"]
    def mask(s, r): return np.unpackbits(s.SM[r["row"]])[:s.W * s.H].reshape(s.H, s.W).astype(bool)
    def proj(s, P, f):
        K = s.KK[f]; q = (np.asarray(P, float) - s.T[f, :3, 3]) @ s.T[f, :3, :3]; z = q[:, 2]
        u = K[0, 0] * q[:, 0] / np.maximum(z, .05) + K[0, 2]; v = K[1, 1] * q[:, 1] / np.maximum(z, .05) + K[1, 2]
        return u, v, z
    def pbox(s, P, f, pad=10):
        u, v, z = s.proj(np.asarray(P, float)[:24], f); ok = z > .05
        if ok.sum() < 3: return None
        x0, y0, x1, y1 = u[ok].min() - pad, v[ok].min() - pad, u[ok].max() + pad, v[ok].max() + pad
        b = (max(x0, 0), max(y0, 0), min(x1, s.W), min(y1, s.H)); return b if b[2] > b[0] + 2 and b[3] > b[1] + 2 else None
    def share(s, P, f, m):
        u, v, z = s.proj(body(P), f); i = (z > .12) & (u >= 0) & (u < s.W) & (v >= 0) & (v < s.H)
        return float(m[v[i].astype(int), u[i].astype(int)].mean()) if i.sum() >= 12 else 0.
def humans(S):
    return [o for o in S["objects"] if o.get("kind") == "human" and str(o.get("is_observer")) != "True" and not str(o.get("id", "")).startswith("wearer") and o.get("poses")]
def cover(b, mb):
    if b is None: return 0.
    ix = max(0, min(b[2], mb[2]) - max(b[0], mb[0])); iy = max(0, min(b[3], mb[3]) - max(b[1], mb[1])); return ix * iy / max((mb[2] - mb[0]) * (mb[3] - mb[1]), 1)
def person_dets(X):
    """per frame: list of dict(m, box, score, armcov, low_edge) exactly as pp_track keeps them (wearer low-edge pieces removed, dups merged)"""
    byf = {}
    for r in X.sd["dets"]: byf.setdefault(r["frame"], []).append(r)
    out = {}
    for f, L in byf.items():
        if f >= X.n: continue
        ha = np.zeros((X.H, X.W), bool)
        for r in L:
            if r["prompt"] != "person" and r["score"] >= .3: ha |= X.mask(r)
        res = []
        for r in sorted([r for r in L if r["prompt"] == "person" and r["score"] >= PSC], key=lambda r: -r["score"]):
            m = X.mask(r); c, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); g = np.zeros_like(m)
            for i in range(1, c):
                if st[i, 4] < 120: continue
                x, y, w, h, a = st[i]; pc = lab == i; edge = (y + h >= X.H - 6) or x <= 5 or x + w >= X.W - 6; cv = (pc & ha).sum() / a
                if edge and ((cv > .5 and y > .55 * X.H) or (y > .6 * X.H and y + h >= X.H - 6 and h < .45 * X.H and cv > .3)): continue
                g |= pc
            if g.sum() < MINPX: continue
            ys, xs = np.nonzero(g)
            if ys.max() - ys.min() < 30: continue
            if any((g & o["m"]).sum() > .6 * min(g.sum(), o["m"].sum()) for o in res): continue
            res.append(dict(row=int(r["row"]), m=g, box=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), score=float(r["score"]), armcov=float((g & ha).sum() / g.sum()),
                            low_edge=bool(ys.max() >= X.H - 6), s=cv2.resize(g.astype(np.uint8), (X.W // 4, X.H // 4), interpolation=cv2.INTER_NEAREST) > 0))
        if res: out[f] = res
    return out
def match_frame(X, f, dets, HS):
    """Hungarian between humans of HS present at f and dets; returns {det index: human id}"""
    EX = [(str(o["id"]), o["poses"][str(f)]) for o in HS if str(f) in o["poses"]]
    if not EX or not dets: return {}
    Sc = np.zeros((len(EX), len(dets)))
    for a, (hid, P) in enumerate(EX):
        b = X.pbox(P, f)
        for c, d in enumerate(dets): Sc[a, c] = max(X.share(P, f, cv2.dilate(d["m"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)), cover(b, d["box"]))
    return {int(cc): EX[rr][0] for rr, cc in maxmatch(Sc, Sc >= MATCH)}
def maxmatch(Sc, valid):
    """(checker #2): 1+score does not guarantee the largest matching; weight B+score with B > any score sum"""
    B = min(Sc.shape) + 1.; Wt = np.where(valid, B + Sc, 0.); r, c = LSA(-Wt)
    return [(int(a), int(b)) for a, b in zip(r, c) if valid[a, b]]
def link(X, free):
    """free: list of (f, det); strict mask linking as pp_track (gap <= LINKGAP s)"""
    act = []; TR = []
    for f in sorted({f for f, _ in free}):
        cs = [d for g, d in free if g == f]; act = [t for t in act if X.ts[f] - X.ts[t[-1][0]] <= LINKGAP]
        if act and cs:
            D = np.ones((len(act), len(cs))); WK = np.zeros((len(act), len(cs)), bool)
            for i, t in enumerate(act):
                for j, c in enumerate(cs):
                    a, b = t[-1][1]["s"], c["s"]; u = (a | b).sum(); it = (a & b).sum(); D[i, j] = 1 - max(it / max(u, 1), .7 * it / max(min(a.sum(), b.sum()), 1))
                    # fast pan / fast walker (Loc15 meooqs5 120.0-120.4 s: 35-140 px per frame, mask IoU < .15 so pp_track never made a tracklet):
                    # next SAM frame (<= 2 frames), centre shift <= 1.2 box widths, height ratio .6-1.6 -> weak link
                    p, q = t[-1][1]["box"], c["box"]; wp = max(p[2] - p[0], q[2] - q[0]); hp, hq = p[3] - p[1], q[3] - q[1]
                    if f - t[-1][0] <= 2 and abs((p[0] + p[2]) / 2 - (q[0] + q[2]) / 2) <= 1.2 * wp and abs((p[1] + p[3]) / 2 - (q[1] + q[3]) / 2) <= .5 * max(hp, hq) and .6 <= hq / max(hp, 1) <= 1.6:
                        WK[i, j] = True
            # (checker #3): a weak (fast-move) link only when it is the only weak option for both the track and the mask
            strong = (1 - D) >= IOU; uniq = WK & (WK.sum(1, keepdims=True) == 1) & (WK.sum(0, keepdims=True) == 1) & ~strong.any(1, keepdims=True) & ~strong.any(0, keepdims=True)
            Sv = np.where(strong, 1 - D, np.where(uniq, IOU, 0.)); used = set()
            for a_, b_ in maxmatch(Sv, strong | uniq):
                if uniq[a_, b_] and not strong[a_, b_]: c_ = dict(cs[b_]); c_["weak"] = True; cs[b_] = c_
                act[a_].append((f, cs[b_])); used.add(b_)
            cs = [c for k, c in enumerate(cs) if k not in used]
        for c in cs: t = [(f, c)]; act.append(t); TR.append(t)
    return TR
def screen_masks(X, S):
    DSP = []; UB = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    for o in S["objects"]:
        c = str(o.get("category", "")).split("__")[0].lower()
        if any(k in c for k in SCREEN):
            for b_ in (o.get("parts") or o.get("boxes") or []):
                if "center" in b_ and "size" in b_: DSP.append((np.array(b_["center"], float), np.array(b_.get("R", np.eye(3)), float), np.abs(np.array(b_["size"], float))))
    def dm(f):
        g = np.zeros((X.H, X.W), np.uint8); K = X.KK[f]
        for c, R_, sz in DSP:
            P = c + (UB * sz) @ R_.T; q = (P - X.T[f, :3, 3]) @ X.T[f, :3, :3]
            if (q[:, 2] < .1).any(): continue
            u = q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]; cv2.fillConvexPoly(g, cv2.convexHull(u.astype(np.int32)), 1)
        return g > 0
    return dm if DSP else None
def detect(w, IN):
    X = Win(w); S = json.load(open(IN)); HS = humans(S); D = person_dets(X)
    free = []; nmatch = 0; MM = {}
    for f, dets in D.items():
        mm = match_frame(X, f, dets, HS); nmatch += len(mm); MM[f] = mm
        free += [(f, d) for i, d in enumerate(dets) if i not in mm]
    runs = link(X, free); dm = screen_masks(X, S)
    # upstream stages for 'deleted downstream'
    st_paths = [("ppl", X.N + "/ppl.json"), ("scene_pp", X.N + "/scene_pp.json"), ("scene_r", X.N + "/scene_r.json"), ("n6f_pre", f"{N6}/{w}/scene.pre_ppl.json")]
    STG = [(nm, humans(json.load(open(p)))) for nm, p in st_paths if os.path.exists(p)]
    tj = json.load(open(X.N + "/tracks.json")) if os.path.exists(X.N + "/tracks.json") else {"tracks": []}
    tz = np.load(X.N + "/tracks.npz") if os.path.exists(X.N + "/tracks.npz") else None
    TKF = {}
    if tz is not None:
        for j, (q, f) in enumerate(tz["items"]): TKF.setdefault(int(f), []).append((int(q), j))
    ph = pickle.load(open(X.N + "/phmr.pkl", "rb")) if os.path.exists(X.N + "/phmr.pkl") else {"tracks": []}; PHI = {t["id"] for t in ph["tracks"]}
    rep = json.load(open(X.N + "/ppl.json.rep.json")) if os.path.exists(X.N + "/ppl.json.rep.json") else {}; DROP = {int(z[0]): z[1] for z in rep.get("dropped", [])}
    out = dict(win=w, n_frames=X.n, sam_frames=len(D), matched_dets=nmatch, free_dets=len(free), runs=[])
    k = 0
    for t in runs:
        fs = [f for f, _ in t]; dur = X.ts[fs[-1]] - X.ts[fs[0]]; edge = fs[0] <= 3 or fs[-1] >= X.n - 4
        if len(fs) < 3 or dur < (MINDUR_EDGE if edge else MINDUR): continue
        k += 1; R = dict(id=f"M{k}", f0=fs[0], f1=fs[-1], t0=round(float(X.ts[fs[0]]), 2), t1=round(float(X.ts[fs[-1]]), 2), nf=len(fs), dur=round(float(dur), 2), edge=bool(edge),
                         frames=fs, boxes={str(f): d["box"] for f, d in t}, rows={str(f): d["row"] for f, d in t}, weak=int(sum(bool(d.get("weak")) for _, d in t)), score=round(float(np.mean([d["score"] for _, d in t])), 2),
                         armcov=round(float(np.mean([d["armcov"] for _, d in t])), 2), low_edge=round(float(np.mean([d["low_edge"] for _, d in t])), 2),
                         hmax=int(max(d["box"][3] - d["box"][1] for _, d in t)))
        if dm is not None: R["screen"] = round(float(np.mean([(d["m"] & dm(f)).sum() / d["m"].sum() for f, d in t[::max(1, len(t) // 6)]])), 2)
        # deleted downstream: a human of an upstream stage lies on the run (share or box cover >= .4) in >= 50% of sampled frames
        smp = t[::max(1, len(t) // 8)]; dl = {}
        for nm, HSx in STG:
            hits = {}
            for f, d in smp:
                for o in HSx:
                    P = o["poses"].get(str(f))
                    if P is None: continue
                    sc_ = max(X.share(P, f, d["m"]), cover(X.pbox(P, f), d["box"]))
                    if sc_ >= .4: hits[str(o["id"])] = hits.get(str(o["id"]), 0) + 1
            best = [h for h, c in hits.items() if c >= .5 * len(smp)]
            if best: dl[nm] = best
        R["upstream"] = dl
        # tracklets on the run
        tk = {}
        if tz is not None:
            for f, d in t:
                for q, j in TKF.get(f, []):
                    g = np.unpackbits(tz["m"][j])[:X.W * X.H].reshape(X.H, X.W).astype(bool)
                    if (g & d["m"]).sum() >= .5 * min(g.sum(), d["m"].sum()): tk[q] = tk.get(q, 0) + 1
        R["tracklets"] = [dict(q=q, frames=c, phmr=(q + 1) in PHI, drop=DROP.get(q + 1)) for q, c in sorted(tk.items(), key=lambda x: -x[1])]
        # bridge candidates: IN human present just before and just after, absent inside, gap <= GAPMAX
        br = []
        for o in HS:
            pf = sorted(int(x) for x in o["poses"]); P0 = [x for x in pf if x < fs[0]]; P1 = [x for x in pf if x > fs[-1]]
            if not P0 or not P1: continue
            a, b = P0[-1], P1[0]
            if any(fs[0] <= x <= fs[-1] for x in pf): continue
            gap = X.ts[b] - X.ts[a]
            if gap > GAPMAX + .2: continue
            Pa, Pb = np.asarray(o["poses"][str(a)], float), np.asarray(o["poses"][str(b)], float); lp = lambda f_: Pa + (Pb - Pa) * (X.ts[f_] - X.ts[a]) / max(X.ts[b] - X.ts[a], 1e-6)
            c0 = cover(X.pbox(lp(fs[0]), fs[0]), t[0][1]["box"]); c1 = cover(X.pbox(lp(fs[-1]), fs[-1]), t[-1][1]["box"])
            br.append(dict(hid=str(o["id"]), a=a, b=b, gap=round(float(gap), 2), gap_raw=float(gap), cov0=round(c0, 2), cov1=round(c1, 2)))
        R["bridge"] = br
        ne = {}
        for o in HS:
            hid = str(o["id"]); pf = sorted(int(x) for x in o["poses"])
            if not pf: continue
            inr = [f for f, d in t if str(f) in o["poses"]]
            for f, d in t:
                if str(f) not in o["poses"]: continue
                if hid in MM.get(f, {}).values(): continue
                b_ = X.pbox(o["poses"][str(f)], f); mb = d["box"]
                if b_ is not None and cover(b_, mb) >= .2: ne[hid] = ne.get(hid, 0) + 1
            if not inr:
                for fa, fb in ((fs[0], max([x for x in pf if x < fs[0]], default=None)), (fs[-1], min([x for x in pf if x > fs[-1]], default=None))):
                    if fb is None or abs(X.ts[fb] - X.ts[fa]) > 1.0: continue
                    b_ = X.pbox(o["poses"][str(fb)], fb); mb = dict(t)[fa]["box"]
                    if b_ is None: continue
                    dc = np.hypot((b_[0] + b_[2] - mb[0] - mb[2]) / 2, (b_[1] + b_[3] - mb[1] - mb[3]) / 2)
                    if dc <= .6 * np.hypot(mb[2] - mb[0], mb[3] - mb[1]): ne[hid] = ne.get(hid, 0) + 100
        R["near_existing"] = {h: c for h, c in ne.items() if c >= 100 or c >= max(2, .3 * len(fs))}
        out["runs"].append(R)
    return out
if __name__ == "__main__":
    w, IN, OUT = sys.argv[1:4]; r = detect(w, IN); json.dump(r, open(OUT, "w"))
    print(w, "sam_frames", r["sam_frames"], "free", r["free_dets"], "runs", [(x["id"], x["t0"], x["t1"], x["nf"], x["box" if 0 else "score"], x["armcov"], x["low_edge"], list(x["upstream"]), [(y["q"], y["drop"]) for y in x["tracklets"]], [(y["hid"], y["gap"]) for y in x["bridge"]]) for x in r["runs"]], flush=True)

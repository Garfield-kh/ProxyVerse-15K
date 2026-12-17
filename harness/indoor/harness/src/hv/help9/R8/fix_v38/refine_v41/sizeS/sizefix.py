"""sizefix.py IN OUT LOG SREF.  Fix for "a person's on-screen size jumps between frames".
Only the stretches the detector (sizescan.scan_scene, |u| > UMIN) flags are touched; every other frame / person / window stays bit-identical
(OUT is written only when something was accepted).  No window / recording names; no models.
Per flagged event [f0, f1] of a person: stretch = [f0 - EXT, f1 + EXT] inside the person's run of frames (gaps <= 2), never the window's first /
last frame (weights forced to 0 there, so window seams are unchanged).  Weight w: 1 on [f0, f1], cosine ramp to 0 over the EXT frames outside.
 1 lock the body scale: S* = the person's robust median scale over the whole recording (SREF json {pid: S*}; per-window median if missing).
   Frames whose scale is off S* by > SLOCK (4 %) are rescaled to S* about the point under the pelvis at foot level (feet stay on their level) and
   their horizontal range is scaled by the same factor along the camera->pelvis horizontal direction, so the on-screen size is kept
   (monocular size and distance are one thing: locking the size moves the distance, not the size).
 2 range smoothing: log horizontal range over the stretch -> running median (+-MED frames); frames off the median by > OUTL are outliers and take
   the median; then Gaussian (SIG frames).  The change is applied with weight w along the frame's own horizontal camera->pelvis direction;
   z is kept (floor / seat heights of the chain stay), image column stays.
Gates (per stretch; a stretch that fails one is left as it was):
  det    : the detector on this person must count fewer flagged frames inside the stretch and no new event anywhere
  photo  : frames with a SAM person box (score >= .5, chest inside): median IoU of the padded joint box must not drop by > .03, <= 10 % frames drop
           by > .15, AND the size / place error (|log(height ratio)| + |box bottom diff| / sam height) must not grow (median + .03): catches
           "smaller and further" that an IoU alone lets through.  Needs >= NPH such frames, else not touched.
  collide: pelvis / knees / ankles inside a non-seat solid or a wall: not more frames than before
  seat   : a sitting frame (pelvis over a seat footprint before) must stay over it
  move   : largest horizontal move <= MAXMV (1 m)
  judge  : the refine_v41 photo judge (plib.person_runs, guard.worse: a run of >= 5 changed frames whose SAM IoU drops >= .10) finds no worse run
Frames with weight 0 (window edges, outside the ramps) are never rewritten (bit-identical, no rounding).
env SZ_UMIN(.10) SZ_EXT(15) SZ_MED(7) SZ_OUTL(.06) SZ_SIG(2) SZ_SLOCK(.04) SZ_NPH(3) SZ_MAXMV(1.0)"""
import sys, os, json, copy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sizescan as SZ
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wobfix as WB, plib
def pworse(r): return r.get("matched", 0) >= 5 and r["gone"] < 0.5 * r["n"] and r["iou_a"] - r["iou_b"] <= -0.10 and r["worse"] >= 0.4 * r["matched"]
UMIN = float(os.environ.get("SZ_UMIN", .10)); EXT = int(os.environ.get("SZ_EXT", 15)); MED = int(os.environ.get("SZ_MED", 7)); OUTL = float(os.environ.get("SZ_OUTL", .06))
SIG = float(os.environ.get("SZ_SIG", 2)); SLOCK = float(os.environ.get("SZ_SLOCK", .04)); NPH = int(os.environ.get("SZ_NPH", 3)); MAXMV = float(os.environ.get("SZ_MAXMV", 1.0)); PAD = .1
def gsmooth(x, sig):
    if sig <= 0 or len(x) < 3: return x.copy()
    r = int(3 * sig); k = np.exp(-.5 * (np.arange(-r, r + 1) / sig) ** 2); y = np.zeros_like(x); n = len(x)
    for i in range(n):
        lo, hi = max(0, i - r), min(n, i + r + 1); kk = k[lo - i + r:hi - i + r]; y[i] = (kk * x[lo:hi]).sum() / kk.sum()
    return y
def runmed(x, h):
    n = len(x); return np.array([np.median(x[max(0, i - h):min(n, i + h + 1)]) for i in range(n)])
def main(IN, OUT, LOG, SREF=None):
    s = json.load(open(IN)); F = s["frames"]; fidx = {int(f["frame"]): i for i, f in enumerate(F)}; C = np.array([f["c2w"] for f in F], float)
    K = np.array(F[0]["K"], float); W, H = s["width"], s["height"]; NF = len(F); fmin, fmax = min(fidx), max(fidx)
    Sref = json.load(open(SREF)) if SREF and os.path.exists(SREF) else {}
    Sol, Wl, Se, Oc = WB.boxes_of(s); Sol = Sol + Wl
    base = os.path.dirname(F[0]["image"]).rsplit("/frames", 1)[0]; SB = {}; sj = base + "/sam/" + str(s.get("seq")) + ".json"
    if os.path.exists(sj):
        for d in json.load(open(sj))["dets"]:
            if d["prompt"] == "person" and float(d["score"]) >= .5: SB.setdefault(int(d["frame"]), []).append([float(x) for x in d["box"]])
    def pbox(f, J):
        c = C[fidx[f]]; p = (J - c[:3, 3]) @ c[:3, :3]; ok = p[:, 2] > .05
        if ok.sum() < 6 or p[9, 2] <= .05: return None, None, None
        u = (p[ok] / p[ok, 2:3]) @ K.T; pd = PAD * K[0, 0] / max(float(np.median(p[ok, 2])), .3)
        bb = [np.clip(u[:, 0].min() - pd, 0, W), np.clip(u[:, 1].min() - pd, 0, H), np.clip(u[:, 0].max() + pd, 0, W), np.clip(u[:, 1].max() + pd, 0, H)]
        return bb, (p[9] / p[9, 2]) @ K.T, [u[:, 0].min(), u[:, 1].min(), u[:, 0].max(), u[:, 1].max()]
    def iou(a, b):
        iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
        if iw <= 0 or ih <= 0: return 0.
        return iw * ih / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih + 1e-9)
    def photo(f, J, sb=None):
        """-> (iou, size/place error, sam box) against the SAM box matched on the ORIGINAL body"""
        bb, ch, raw = pbox(f, J)
        if bb is None: return None
        if sb is None:
            if f not in SB: return None
            bs = [b for b in SB[f] if b[0] - 20 <= ch[0] <= b[2] + 20 and b[1] - 20 <= ch[1] <= b[3] + 20]
            if not bs: return None
            sb = max(bs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        hs = max(sb[3] - sb[1], 1.); hp = max(min(raw[3], H) - max(raw[1], 0), 1.)
        err = abs(np.log(hp / hs)) + abs(min(raw[3], H) - sb[3]) / hs
        return iou(bb, sb), float(err), sb
    persons = {}   # pid -> {f: (object, key)}
    for o in s["objects"]:
        if not SZ.person_ok(o): continue
        pid = str(o.get("id_before") or o["id"]); hid = set(int(x) for x in (o.get("hide_frames") or []))
        for k, v in o["poses"].items():
            if v and int(k) in fidx and int(k) not in hid and len(v) >= 22: persons.setdefault(pid, {})[int(k)] = (o, k)
    SBP = plib.sam_boxes(s)
    scan0 = {p["pid"]: p for p in SZ.scan_scene(s)}; log = dict(src=IN, persons=[]); changed = False
    def flagged(p):
        return [e for e in p["events"] if e["umax"] > UMIN] if p and p["nvis"] >= 5 else []
    def flagframes(p, lo, hi):
        return sum(1 for e in flagged(p) for h in e["hits"] if lo <= h["f"] <= hi and abs(h["u"]) > UMIN)
    for pid, D in persons.items():
        E = flagged(scan0.get(pid))
        if not E: continue
        fr = sorted(D); J = {f: np.array(D[f][0]["poses"][D[f][1]], float) for f in fr}
        Sf = {f: SZ.bscale(J[f]) for f in fr}; Sstar = float(Sref.get(pid) or np.median(list(Sf.values())))
        # runs of frames (gaps <= 2)
        runs = []; cur = [fr[0]]
        for f in fr[1:]:
            if f - cur[-1] <= 2: cur.append(f)
            else: runs.append(cur); cur = [f]
        runs.append(cur)
        segs = []
        for e in E:
            run = next((r for r in runs if r[0] <= e["f0"] <= r[-1] or r[0] <= e["f1"] <= r[-1]), None)
            if run is None or len(run) < 9: continue
            lo = max(run[0], e["f0"] - EXT); hi = min(run[-1], e["f1"] + EXT)
            if segs and segs[-1][2] is run and lo <= segs[-1][1] + 1: segs[-1] = [segs[-1][0], max(hi, segs[-1][1]), run, segs[-1][3] + [e]]
            else: segs.append([lo, hi, run, [e]])
        ent = dict(pid=pid, Sstar=round(Sstar, 4), events=len(E), segs=[])
        for lo, hi, run, ev in segs:
            ff = [f for f in run if lo <= f <= hi]; n = len(ff)
            core0 = min(e["f0"] for e in ev); core1 = max(e["f1"] for e in ev)
            w = np.ones(n)
            for i, f in enumerate(ff):
                if f < core0: w[i] = .5 - .5 * np.cos(np.pi * (f - lo) / max(core0 - lo, 1))
                elif f > core1: w[i] = .5 - .5 * np.cos(np.pi * (hi - f) / max(hi - core1, 1))
                if f <= fmin or f >= fmax: w[i] = 0.
            if lo == run[0] and lo > fmin: w[0] = w[0]   # run start inside the window: person (re)appears there, no seam to keep
            cc = np.array([C[fidx[f]][:3, 3] for f in ff]); JJ = np.array([J[f] for f in ff])
            P = JJ[:, 0]; hd = P[:, :2] - cc[:, :2]; r0 = np.linalg.norm(hd, axis=1); u = hd / np.maximum(r0, 1e-6)[:, None]; u = np.c_[u, np.zeros(len(u))]
            fz = JJ[:, [7, 8, 10, 11], 2].min(1)
            # 1 scale lock
            k = np.array([Sstar / Sf[f] for f in ff]); k = np.where(np.abs(np.log(k)) > SLOCK, k, 1.); ke = 1 + w * (k - 1)
            piv = np.c_[P[:, :2], fz]
            J1 = piv[:, None] + (JJ - piv[:, None]) * ke[:, None, None]
            r1 = r0 * ke; J1 = J1 + ((r1 - r0)[:, None] * u)[:, None, :]
            # 2 range smoothing
            lr = np.log(np.maximum(r1, .05)); md = runmed(lr, MED); tgt = np.where(np.abs(lr - md) > OUTL, md, lr); tgt = gsmooth(tgt, SIG)
            r2 = r1 + w * (np.exp(tgt) - r1)
            J2 = J1 + ((r2 - r1)[:, None] * u)[:, None, :]
            mv = np.linalg.norm((J2[:, 0] - JJ[:, 0])[:, :2], axis=1); sg = dict(lo=lo, hi=hi, n=n, mvmax=round(float(mv.max()), 3), klock=int((k != 1).sum()), fail=[])
            if mv.max() < .01 and (np.abs(ke - 1) < .005).all(): sg["fail"].append("nochange"); ent["segs"].append(sg); continue
            if mv.max() > MAXMV: sg["fail"].append("move")
            # photo gate
            pb = []; pa = []
            for i, f in enumerate(ff):
                a = photo(f, JJ[i])
                if a is None: continue
                b = photo(f, J2[i], a[2]); pb.append(a[:2]); pa.append(b[:2] if b else (0., 9.))
            sg["nph"] = len(pb)
            if len(pb) < NPH: sg["fail"].append("nophoto")
            else:
                pb = np.array(pb); pa = np.array(pa)
                sg["photo"] = [round(float(np.median(pb[:, 0])), 3), round(float(np.median(pa[:, 0])), 3), round(float(np.median(pb[:, 1])), 3), round(float(np.median(pa[:, 1])), 3)]
                if np.median(pa[:, 0]) < np.median(pb[:, 0]) - .03 or (pb[:, 0] - pa[:, 0] > .15).mean() > .10: sg["fail"].append("photo_iou")
                if np.median(pa[:, 1]) > np.median(pb[:, 1]) + .03 or (pa[:, 1] - pb[:, 1] > .2).mean() > .10: sg["fail"].append("photo_size")
            # collision / seat
            if Sol:
                nb = WB.inside(JJ[:, [0, 4, 5, 7, 8]].reshape(-1, 3), Sol).reshape(n, -1).any(1).sum(); na = WB.inside(J2[:, [0, 4, 5, 7, 8]].reshape(-1, 3), Sol).reshape(n, -1).any(1).sum()
                sg["collide"] = [int(nb), int(na)]
                if na > nb: sg["fail"].append("collide")
            if Se:
                sit = (JJ[:, 0, 2] - fz) < .75; ib = WB.inside(JJ[:, 0], Se, m=0., xy=True); ia = WB.inside(J2[:, 0], Se, m=0., xy=True)
                lost = int((sit & ib & ~ia).sum()); sg["seat_lost"] = lost
                if lost > 0: sg["fail"].append("seat")
            # detector gate (this person only, on a trial copy)
            if not sg["fail"]:
                t = copy.deepcopy(s); TO = {id(o): o2 for o, o2 in zip(s["objects"], t["objects"])}
                for i, f in enumerate(ff):
                    if w[i] <= 0: continue
                    o, kk = D[f]; TO[id(o)]["poses"][kk] = J2[i].round(4).tolist()
                p1 = next((p for p in SZ.scan_scene(t) if p["pid"] == pid), None); p0 = scan0.get(pid)
                b0 = flagframes(p0, lo, hi); b1 = flagframes(p1, lo, hi); e0 = len(flagged(p0)); e1 = len(flagged(p1))
                sg["det"] = [b0, b1, e0, e1]
                if not (b1 < b0 and e1 <= e0): sg["fail"].append("det")
                oids = set(D[f][0]["id"] for f in ff); wr = [q for q in plib.person_runs(s, t, SBP) if q["id"] in oids and pworse(q)]
                if wr: sg["fail"].append("judge"); sg["judge"] = [(q["id"], q["run"], q.get("iou_b"), q.get("iou_a")) for q in wr]
            if not sg["fail"]:
                bx = {}
                for o_ in set(id(D[f][0]) for f in ff):
                    oo = next(D[f][0] for f in ff if id(D[f][0]) == o_)
                    for b_ in oo.get("boxes", []): bx[(o_, b_.get("frame"))] = b_
                for i, f in enumerate(ff):
                    if w[i] <= 0: continue          # frames outside the stretch core / ramps stay bit-identical
                    o, kk = D[f]; o["poses"][kk] = J2[i].round(4).tolist()
                    b_ = bx.get((id(o), f))
                    if b_ is not None:
                        dxy = J2[i, 0, :2] - JJ[i, 0, :2]; c_ = b_["center"]
                        b_["center"] = [round(c_[0] + float(dxy[0]), 4), round(c_[1] + float(dxy[1]), 4), round(float(fz[i] + (c_[2] - fz[i]) * ke[i]), 4)]
                        b_["size"] = [b_["size"][0], b_["size"][1], round(float(b_["size"][2] * ke[i]), 4)]
                    o.setdefault("sizefix", dict(code="refine_v41/sizeS/sizefix.py v1", frames=0)); o["sizefix"]["frames"] += 1
                changed = True; sg["ok"] = True
                scan0 = {p["pid"]: p for p in SZ.scan_scene(s)}
            ent["segs"].append(sg)
        log["persons"].append(ent)
    log["changed"] = changed
    if changed and OUT != "-":
        os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(s, open(OUT, "w"))
    if LOG: json.dump(log, open(LOG, "w"), indent=1)
    return log
if __name__ == "__main__":
    a = sys.argv[1:]; main(a[0], a[1], a[2] if len(a) > 2 else None, a[3] if len(a) > 3 else None)

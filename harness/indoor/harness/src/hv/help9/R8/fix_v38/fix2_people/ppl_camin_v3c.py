"""ppl_camin_v3.py WIN IN.json OUT.json LOG.json [--scan]   (fix3, after the independent check of camin v2, judge10/res.jsonl)
Review of v2 (10 random windows): 5 better / 5 worse; every action was 'hide', 0 reseats; 6 windows lost a person the photo clearly shows
 (Loc04 mpxfo7n woman across the table, Loc22 m87vydu near person on the left, Loc35 mxnaxx4, Loc37 m01db8d neighbour's arm, Loc45 mie44mj,
 Loc18 md3blev woman on the right). Causes: (1) the v2 detector ('>= 15 body points within .2 m of the lens plane') also fires when a body part
 only covers a corner / a third of the picture; (2) reseat needed >= 8 stable good frames with pelvis spread <= .3 m, so it never fired;
 (3) hide never looked at the photo.
v3:
 Detector = rendered-coverage proxy: the human's body (24 joints + 6 samples on each of 17 bones, each with a limb radius) is splatted into a
  64x48 grid with the frame's K; coverage = covered fraction (1.0 when the lens is inside a limb). A frame is flagged when coverage >= COV (.6),
  i.e. one person fills most of the picture, or the v2 'lens inside the body' test fires (renders as fragments around the lens). Runs: >= MINF full frames, 1-frame dilation (only dilated frames that are themselves >= COV_D .3).
 Fix per run, in order:
  (a) reseat: target pelvis per frame from the nearest reliable frames of the same human (coverage < COV_OK .25, pelvis >= .6 m away and in front):
      median of up to 5 nearest on each side within +-WIN (60) frames, linear interpolation in time when both sides exist, else the one side.
      The frame's body is translated (pose kept). Accepted only if every frame of the run then has coverage < COV_OK and is in front.
  (b) hide (frames removed from this human) only if no frame of the run has a clear photo person (SAM 'person' score >= .6, box >= 3 % of the
      image, not the wearer's own arms: box top below .55 H and touching the bottom) that overlaps this human's projected box (>= 30 % of the
      det box) and is not explained by another drawn human (>= 40 % of the det box inside that human's projected box).
  (c) otherwise leave the frames untouched (the photo shows a person there: better a wrong-size body than a missing one).
 gt_ / wearer / observer bodies skipped as in v2; plan from the untouched input, then apply (so --scan == apply).
--scan: log only."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, json, numpy as np
PP = (V2B_HV + "/help9/pp10")
COV = .6; COV_D = .3; COV_OK = .45; NB = 15; ZC = .2; RIN = .45; MINF = 3; WIN = 60; GOODD = .6; NSIDE = 5
PSC = .6; PAREA = .03; POVL = .3; PEXPL = .4; GW, GH = 64, 48
SA = [0, 0, 0, 3, 6, 9, 9, 9, 12, 16, 17, 18, 19, 1, 2, 4, 5]; SB = [1, 2, 3, 6, 9, 13, 14, 12, 15, 18, 19, 20, 21, 4, 5, 7, 8]
SR = [.11, .11, .15, .16, .16, .11, .11, .09, .10, .06, .06, .05, .05, .09, .09, .06, .06]
JR = [.14, .10, .10, .15, .07, .07, .16, .05, .05, .16, .05, .05, .07, .08, .08, .11, .07, .07, .05, .05, .04, .04, .04, .04]
SS = np.linspace(0, 1, 8)[1:-1]
def body(J):
    J = np.asarray(J, float)[:24, :3]; a = J[SA]; b = J[SB]
    P = np.vstack([J] + [a * (1 - s) + b * s for s in SS]); R = np.array(JR + SR * len(SS)); return P, R
def body2(J):      # v2 sample set (75 points), used by the v2 'lens inside the body' test
    J = np.asarray(J, float)[:24, :3]; a = J[SA]; b = J[SB]
    return np.vstack([J] + [a * (1 - s) + b * s for s in (.25, .5, .75)])
def main():
    a = sys.argv[1:]; scan = "--scan" in a; a = [x for x in a if x != "--scan"]; w, IN, OUT, LOG = a[:4]; K = w.rsplit("_", 2)[0]
    S = json.load(open(IN)); cj = json.load(open(f"{PP}/{w}/cameras.json")); cams = cj["frames"]; n = len(cams)
    W, H = float(cj.get("width") or S.get("width")), float(cj.get("height") or S.get("height"))
    T = np.array([c["c2w"] for c in cams], float); KK = np.array([c["K"] for c in cams], float)
    gx = (np.arange(GW) + .5) * W / GW; gy = (np.arange(GH) + .5) * H / GH; GX, GY = np.meshgrid(gx, gy)
    pdets = {}; note = ""
    try:
        sp = json.load(open(f"{PP}/{w}/sam/{K}.json"))
        if int(sp.get("n", -1)) != n or (sp.get("W"), sp.get("H")) != (int(W), int(H)): note = "sam mapping differs: photo check off -> no hide"; sp = None
    except Exception: sp = None; note = note or "no sam: photo check off -> no hide"
    if sp:
        for d in sp["dets"]:
            if d.get("prompt") != "person" or d["score"] < PSC: continue
            b = d["box"]; ar = (b[2] - b[0]) * (b[3] - b[1])
            if ar < PAREA * W * H or (b[1] > .55 * H and b[3] > .95 * H): continue      # small / wearer's own arms
            pdets.setdefault(int(d["j"]), []).append(b)
    def valid(o, f):
        P = o["poses"].get(str(f))
        if P is None or not 0 <= f < n: return None
        J = np.asarray(P, float)
        return J if J.ndim == 2 and J.shape[0] >= 24 and J.shape[1] >= 3 and np.isfinite(J[:24, :3]).all() else None
    def proj(J, f):
        P, R = body(J); q = (P - T[f, :3, 3]) @ T[f, :3, :3]; return q, R
    def cover(J, f):
        q, R = proj(J, f)
        if (np.linalg.norm(q, axis=1) < R).any(): return 1.0, (0., 0., W, H)
        m = q[:, 2] > .03
        if not m.any(): return 0.0, None
        q = q[m]; R = R[m]; k = KK[f]; u = k[0, 0] * q[:, 0] / q[:, 2] + k[0, 2]; v = k[1, 1] * q[:, 1] / q[:, 2] + k[1, 2]; r = k[0, 0] * R / q[:, 2]
        on = (u + r > 0) & (u - r < W) & (v + r > 0) & (v - r < H)
        if not on.any(): return 0.0, None
        u, v, r = u[on], v[on], r[on]; G = np.zeros((GH, GW), bool)
        for i in np.argsort(-r)[:200]:
            G |= (GX - u[i]) ** 2 + (GY - v[i]) ** 2 <= r[i] ** 2
            if G.all(): break
        box = (max(0., float((u - r).min())), max(0., float((v - r).min())), min(W, float((u + r).max())), min(H, float((v + r).max())))
        return float(G.mean()), box
    def inside(J, f):      # v2 detector: the lens sits inside the body (body around the camera; renders as fragments / one colour)
        c = T[f, :3, 3]; q = (body2(J) - c) @ T[f, :3, :3]
        return int((q[:, 2] <= ZC).sum()) >= NB and np.linalg.norm(J[0, :2] - c[:2]) < RIN and J[:24, 2].min() - .1 <= c[2] <= J[15, 2] + .15
    def front(J, f): return float((J[0, :3] - T[f, :3, 3]) @ T[f, :3, 2]) > .3
    def ovl(d, b):      # fraction of det box d inside box b
        if b is None: return 0.
        ix = max(0., min(d[2], b[2]) - max(d[0], b[0])); iy = max(0., min(d[3], b[3]) - max(d[1], b[1])); return ix * iy / max(1., (d[2] - d[0]) * (d[3] - d[1]))
    hum = [o for o in S["objects"] if o.get("kind") == "human" and o.get("poses")]
    def others_boxes(o, f):
        out = []
        for h in hum:
            if h is o or str(h.get("is_observer")) == "True" or str(h.get("id", "")).startswith("wearer"): continue
            J = valid(h, f)
            if J is None: continue
            c, b = cover(J, f)
            if b is not None: out.append(b)
        return out
    log = dict(win=w, step="camin_v3c", note=note, humans={}, reseat=0, hidden=0, kept_photo=0)
    plan_all = []
    for o in hum:
        if str(o.get("is_observer")) == "True" or str(o.get("id", "")).startswith(("wearer", "gt_")): continue
        fr = sorted(int(k) for k in o["poses"] if valid(o, int(k)) is not None)
        cv = {f: cover(valid(o, f), f) for f in fr}
        full = [f for f in fr if cv[f][0] >= COV or inside(valid(o, f), f)]
        if len(full) < MINF: continue
        dil = sorted(set(full) | set(g for f in full for g in (f - 1, f + 1) if g in cv and cv[g][0] >= COV_D)); bad = set(full)
        runs = [[dil[0]]]
        for x in dil[1:]:
            if x - runs[-1][-1] <= 1: runs[-1].append(x)
            else: runs.append([x])
        runs = [r for r in runs if sum(f in bad for f in r) >= MINF]
        dset = set(dil)
        good = [f for f in fr if f not in dset and cv[f][0] < COV_OK and not inside(valid(o, f), f) and np.linalg.norm(valid(o, f)[0, :2] - T[f, :2, 3]) >= GOODD and front(valid(o, f), f)]
        rep = []
        for r in runs:
            L = [f for f in good if r[0] - WIN <= f < r[0]][-NSIDE:]; Rr = [f for f in good if r[-1] < f <= r[-1] + WIN][:NSIDE]
            pl = np.median([valid(o, f)[0, :3] for f in L], 0) if L else None; pr = np.median([valid(o, f)[0, :3] for f in Rr], 0) if Rr else None
            act = None; tg = {}
            if pl is not None or pr is not None:
                ok = True
                for f in r:
                    if pl is not None and pr is not None:
                        tl, tr = float(np.mean(L)), float(np.mean(Rr)); t = min(1., max(0., (f - tl) / max(1., tr - tl))); tgt = pl * (1 - t) + pr * t
                    else: tgt = pl if pl is not None else pr
                    J = valid(o, f).copy(); J[:, :3] += (tgt - J[0, :3])[None]
                    if cover(J, f)[0] >= COV_OK or inside(J, f) or not front(J, f): ok = False; break
                    tg[f] = tgt
                if ok and sp:      # v3c: the reseated body must land on a photo person in >= half of the run frames (Loc05 miizndy: a body
                    hit = 0        # next to the camera was reseated into an empty corridor -> worse). Otherwise fall through to hide/keep.
                    for f in r:
                        J = valid(o, f).copy(); J[:, :3] += (tg[f] - J[0, :3])[None]; bb = cover(J, f)[1]
                        if bb is not None and any(ovl(d, bb) >= POVL for d in pdets.get(f, [])): hit += 1
                    if hit * 2 < len(r): ok = False; tg = {}
                if ok: act = "reseat"
            why = ""
            if act == "reseat" and sp and max(cv[f][0] for f in r) < COV:      # v3b: low-coverage run (only the lens-inside test fired):
                for f in r:                                                      # no full-screen problem; an unexplained photo person on this
                    ob = None                                                    # body's box -> keep (Loc37: a real arm reaching in was moved away)
                    for d in pdets.get(f, []):
                        if ovl(d, cv[f][1]) < POVL: continue
                        if ob is None: ob = others_boxes(o, f)
                        if not any(ovl(d, bb) >= PEXPL for bb in ob): why = f"v3b low-cov photo person f{f}"; break
                    if why: break
                if why: act = "keep"
            if act is None:
                if not sp: act = "keep"; why = "no photo check"
                else:
                    for f in r:
                        mine = (0., 0., W, H) if inside(valid(o, f), f) else cv[f][1]; ob = None      # lens inside: the body can show anywhere
                        for d in pdets.get(f, []):
                            if ovl(d, mine) < POVL: continue
                            if ob is None: ob = others_boxes(o, f)
                            if not any(ovl(d, b) >= PEXPL for b in ob): why = f"photo person f{f} box {[round(x) for x in d]}"; break
                        if why: break
                    act = "keep" if why else "hide"
            rep.append(dict(f0=r[0], f1=r[-1], t0=round(cams[r[0]]["t"], 2), t1=round(cams[r[-1]]["t"], 2), n=len(r), act=act, why=why,
                            cov_max=round(max(cv[f][0] for f in r), 2), good_l=len(L), good_r=len(Rr)))
            log[{"reseat": "reseat", "hide": "hidden", "keep": "kept_photo"}[act]] += len(r); plan_all.append((o, r, act, tg))
        if rep: log["humans"][str(o["id"])] = rep
    if not scan:
        touched = set()
        for o, r, act, tg in plan_all:
            if act == "keep": continue
            touched.add(id(o))
            for f in r:
                if act == "reseat":
                    J = np.asarray(o["poses"][str(f)], float).copy(); d = tg[f] - J[0, :3]; J[:, :3] += d; o["poses"][str(f)] = J.tolist()
                    for b in (o.get("boxes") or []):
                        if "frame" in b and int(b["frame"]) == f and "center" in b: b["center"] = (np.asarray(b["center"], float) + d).tolist()
                else:
                    o["poses"].pop(str(f), None)
                    if o.get("boxes"): o["boxes"] = [b for b in o["boxes"] if not ("frame" in b and int(b["frame"]) == f)]
        RM = set()
        for o in hum:
            if id(o) in touched:
                o["src"] = str(o.get("src", "")) + " | camin v3"
                if not o["poses"]: RM.add(id(o)); log.setdefault("removed_ids", []).append(str(o["id"]))
        S["objects"] = [o for o in S["objects"] if id(o) not in RM]
        S.setdefault("post", {})["ppl_camin"] = "v3"; json.dump(S, open(OUT, "w"))
    json.dump(log, open(LOG, "w")); print(w, "reseat", log["reseat"], "hidden", log["hidden"], "kept_photo", log["kept_photo"], flush=True)
if __name__ == "__main__": main()

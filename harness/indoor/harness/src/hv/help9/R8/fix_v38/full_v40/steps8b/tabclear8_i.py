"""tabclear8_i.py (integ chain v8; tabclear7_i.py untouched) = tabclear7 + area gate (d): the whole-body shift may not
make the projected body box bigger (median area ratio of the matched sample frames > 1.05 = the person is pulled toward the camera,
Loc18_my7gxwk / Loc46_moj31oo type) unless the photo clearly supports it (mean IoU with the SAM person box after >= .35 and >= .05 above
before, >= 2 matched frames).  Refused -> leg-local tuck as for the other photo gates (shift_act = area_grow)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
"""tabclear7.py = tabclear6 + (only when the photo IoU dropped) at most 1 matched sample frame may have area ratio outside .7-1.4
(Loc46_moj31oo run 289-359: median 1.03 but .68 and 3.0 frames; R1 render showed the person pulled toward the camera = worse).
tabclear6.py = tabclear5 with the area check on the MEDIAN ratio of the matched sample frames (extremes are single frames clipped at the
image edge: Loc07 max 1.3 refused a shift that looked clearly better in render R1).
tabclear5.py = tabclear4 with the gate re-cut after b4: the area check (noisy, boxes clipped at the image edge) killed shifts that
IMPROVED the photo match (Loc11 .38->.50, Loc43 .39->.48, Loc26 .45->.59). Now: mean IoU may drop <= .03; only when it drops at all the
projected box area must stay .8-1.25x. Loc46_moj31oo (-.043, area .66) still refused.
tabclear4.py = tabclear3 with a tighter photo gate for the whole-body shift (render R1: Loc46_moj31oo person pulled .1 m toward the
camera, IoU -.043 passed the old -.05 gate, looked worse): mean IoU may drop <= .02 and the projected body box area may change only
.85-1.18x on matched frames; refused shifts fall back to the leg-local tuck as before.
tabclear3.py = tabclear2 + leg-local fallback ("tuck") for runs where moving the whole person is refused (photo_worse /
far_no_photo_support / too_far / no_clear_shift): the person stays where the photo has them; per leg the knee, ankle and foot move by one
horizontal vector v (24 dirs x .02-.30 m) plus an optional knee drop (0/.05/.10 m), shortest first, so that that leg's points in the table
<= 2%, the leg's points in other static objects grow <= .05, thigh length stays .7-1.15x. Per-leg offsets smoothed +-6 frames, re-checked,
10-frame ramps. Photo gate unchanged (the projected box barely moves). Run is left unchanged if < 70% of its conflict frames clear.
tabclear2.py (v2: shifts .25-.45 m allowed only with >= 3 photo-matched frames and IoU not dropping > .02) = tabclear + obstacle/table parts prefiltered to 2.5 m of the person per run (speed) + runs with gaps <= 45 frames merged
(shift interpolated across the gap, so no fix->original->fix bounce, Loc35).
tabclear.py WINDOW OUTDIR  (small test, production untouched) class: legs / knees through a table top (render looks like blocks).
Root cause (kdiag d1): the person's trajectory passes a few dm into a table-like object (table/desk/counter/island/cabinet; seats/beds = other
classes, seat3f). Detector: leg bones (thighs, shins, feet; arms ignored = hands resting on a table are contact) sampled 27 points each
(GR.posed_person_parts), leg point fraction inside table parts >= .08, runs (gap <= 6, >= 3 frames). Fix (local, smallest move): per frame the
shortest horizontal shift (24 directions x .02 m to .30 m) that leaves <= 2% leg points in the table, with constraints: whole-body overlap with
every other static object incl. walls must not grow by > .02; the shift field is smoothed over +-6 frames and re-checked, 10-frame ramps
outside the run. Reject the run (unchanged) if median |shift| > .25 m (table misplaced / seated deep under it -> other fix) or the projected
body box loses > .05 IoU against the SAM 'person' box on the matched sample frames (photo gate). Writes OUTDIR/WINDOW.json if changed + log."""
import sys, os, json, numpy as np
P = (V2B_PROJ)
for p in (f'{P}/code/blockout_gold/indoor_v30/dsh_in/eval', f'{P}/code/common/scripts', f'{P}/code/blockout_gold/blk_v17',
          f'{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd', f'{P}/data/_scout/sekai_v2b_trial/code/init_other'):
    sys.path.insert(0, p)
import gpu_render as GR, people_patch, hd_patch, other_palette
people_patch.install(GR); hd_patch.install(GR); other_palette.install(GR)
W_, OUTD = sys.argv[1:3]; os.makedirs(OUTD, exist_ok=True)
MAXT = float(os.environ.get("TC_MAXT", ".25"))
s = json.load(open(os.environ.get("INTEG_IN") or f"{os.environ['V2B_HV']}/e42w/n6f/{W_}/scene.json")); FR = s["frames"]; FI = {int(f["frame"]): i for i, f in enumerate(FR)}
TABW = ("table", "desk", "counter", "island", "cabinet", "dresser", "nightstand", "stand", "sideboard", "console")
NOT = ("chair", "stool", "sofa", "couch", "seat", "bench", "bed", "ottoman", "lamp", "light", "plant", "book", "tv")
OSKIP = ("floor", "ceiling", "rug", "window", "door", "picture", "mirror", "curtain", "textile", "human", "board", "light", "lintel", "frame")
g = np.linspace(-.4, .4, 3); U = np.array([[x, y, z] for x in g for y in g for z in g])
TAB, OBS = [], []
for o in s["objects"]:
    if o.get("kind") in ("human", "dynamic"): continue
    c = (str(o.get("category", "")) + " " + str(o.get("id", ""))).lower()
    ist = any(x in c for x in TABW) and not any(x in c for x in NOT)
    if not ist and any(x in c for x in OSKIP): continue
    for b in (o.get("parts") or [b for b in o.get("boxes", []) if b.get("frame", -1) == -1]):
        if "center" not in b: continue
        e = (o["id"], np.array(b["center"], float), np.array(b["size"], float) / 2 + 1e-3, np.array(b.get("R", np.eye(3)), float), set(o.get("hide_frames") or []))
        (TAB if ist else OBS).append(e)
def arr(L): return (np.array([x[1] for x in L]).reshape(-1, 3), np.array([x[2] for x in L]).reshape(-1, 3), np.array([x[3] for x in L]).reshape(-1, 3, 3))
TC, TS, TR = arr(TAB); OC, OS, OR = arr(OBS)
TC0, TS0, TR0, OC0, OS0, OR0, TAB0, OBS0 = TC, TS, TR, OC, OS, OR, TAB, OBS
def act(L, f): return np.array([f not in x[4] for x in L], bool)
def frac(pts, C, S, R, a, T):
    """pts (n,3); T (k,3) -> (k,) fraction of points inside any active box"""
    if len(C) == 0 or not a.any(): return np.zeros(len(T))
    C, S, R = C[a], S[a], R[a]; out = []
    for k0 in range(0, len(T), 100):
        q = pts[None, :, None, :] + T[k0:k0 + 100, None, None, :] - C[None, None]
        q = np.einsum("knfi,fij->knfj", q, R); out.append(np.all(np.abs(q) <= S[None, None], axis=3).any(2).mean(1))
    return np.concatenate(out)
def body(h, f):
    P_ = [(np.asarray(M, float)[:3, :3] @ U.T).T + np.asarray(M, float)[:3, 3] for sh_, M, col in GR.posed_person_parts(h, f)]
    return (np.concatenate(P_[:6]), np.concatenate(P_)) if len(P_) >= 12 else (None, None)
ANG = np.linspace(0, 2 * np.pi, 24, endpoint=False); MAG = np.arange(.02, .451, .02)
TT = np.concatenate([np.zeros((1, 3)), np.array([[m * np.cos(a), m * np.sin(a), 0] for m in MAG for a in ANG])])
Wd, Hd = s["width"], s["height"]; K_ = W_.rsplit("_", 2)[0]
try: SAM = json.load(open(f"{os.environ['V2B_HV']}/help9/pp10/{W_}/sam/{K_}.json"))
except Exception: SAM = {"dets": []}
def proj_box(J, fi):
    M = np.asarray(FR[fi]["c2w"], float); K = np.asarray(FR[fi]["K"], float); p = (np.linalg.inv(M) @ np.c_[J, np.ones(len(J))].T).T[:, :3]
    p = p[p[:, 2] > .1]
    if len(p) < 10: return None
    uv = (K @ p.T).T; uv = uv[:, :2] / uv[:, 2:3]; lo = uv.min(0); hi = uv.max(0)
    return [float(max(0, lo[0])), float(max(0, lo[1])), float(min(Wd, hi[0])), float(min(Hd, hi[1]))]
def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i; return i / u if u > 0 else 0.
def best_iou(J, f):
    fi = FI[f]; bx = proj_box(J, fi)
    if bx is None or bx[2] - bx[0] < 8 or bx[3] - bx[1] < 8: return None
    d = [x for x in SAM["dets"] if int(x["j"]) == fi and x["prompt"] == "person" and x["score"] >= .3]
    return max([iou(x["box"], bx) for x in d], default=None)
LEGS = ((1, 4, 7, 10), (2, 5, 8, 11))
VV = [np.zeros(3)] + [np.array([m * np.cos(a), m * np.sin(a), 0]) for m in np.arange(.02, .301, .02) for a in ANG]
CANDS = sorted([(float(np.linalg.norm(v)) + dz, v, dz) for v in VV for dz in (0., .05, .10)], key=lambda x: x[0])
def leg_pts(J, hp, kn, an, ft):
    """27 points of thigh / shin / foot boxes from joints (GR.bone_matrix, same widths as the renderer)"""
    hips = J[2] - J[1]; up = GR._nrm(J[12] - J[0]); fwd = GR._nrm(np.cross(up, hips)) if np.linalg.norm(hips) > 1e-4 else np.array([1., 0, 0])
    out = []
    for a, b, w in ((hp, kn, .16), (kn, an, .13), (an, ft, .10)):
        M = GR.bone_matrix(J[a], J[b], w, fwd); out.append((M[:3, :3] @ U.T).T + M[:3, 3])
    return np.concatenate(out)
def tuck_leg(J, leg, v, dz):
    hp, kn, an, ft = leg; Jn = J.copy(); Jn[kn] = J[kn] + v - np.array([0, 0, dz]); Jn[an] = J[an] + v; Jn[ft] = J[ft] + v; return Jn
def tuck(h, r, run_f, rec):
    bads = set(f for f in run_f if f in bad); OFF = {0: {}, 1: {}}; ok_n = 0
    for f in run_f:
        J = np.asarray(h["poses"][str(f)], float)[:24, :3]; at, ao = act(TAB, f), act(OBS, f); okf = True
        for li, leg in enumerate(LEGS):
            L0 = np.linalg.norm(J[leg[1]] - J[leg[0]]); p0 = leg_pts(J, *leg)
            if frac(p0, TC, TS, TR, at, np.zeros((1, 3)))[0] <= .02: OFF[li][f] = (np.zeros(3), 0.); continue
            o0 = frac(p0, OC, OS, OR, ao, np.zeros((1, 3)))[0]; got = None
            for c_, v, dz in CANDS:
                Jn = tuck_leg(J, leg, v, dz); L1 = np.linalg.norm(Jn[leg[1]] - Jn[leg[0]])
                if not (.7 * L0 <= L1 <= 1.15 * L0): continue
                p1 = leg_pts(Jn, *leg)
                if frac(p1, TC, TS, TR, at, np.zeros((1, 3)))[0] <= .02 and frac(p1, OC, OS, OR, ao, np.zeros((1, 3)))[0] <= o0 + .05: got = (v, dz); break
            if got is None: okf = False; OFF[li][f] = None
            else: OFF[li][f] = got
        ok_n += okf and f in bads
    rec["tuck_ok"] = f"{ok_n}/{len(bads)}"
    if ok_n < .7 * len(bads): rec["act"] = "tuck_fail"; return False
    old = {f: np.asarray(h["poses"][str(f)], float).copy() for f in h["poses"] if int(f) in FI}
    allf = sorted(int(k) for k in h["poses"]); APPLY = {}
    for li, leg in enumerate(LEGS):
        good = [f for f in run_f if OFF[li][f] is not None]
        A = []
        for f in run_f:
            if OFF[li][f] is None:
                q = min(good, key=lambda x: abs(x - f)); A.append(np.r_[OFF[li][q][0], OFF[li][q][1]])
            else: A.append(np.r_[OFF[li][f][0], OFF[li][f][1]])
        A = np.array(A); Sm = np.array([A[max(0, i - 6):i + 7].mean(0) for i in range(len(A))])
        for i, f in enumerate(run_f):     # smoothed offset must still clear; else keep the raw one if bigger
            J = old[str(f)][:24, :3]; Jn = tuck_leg(J, leg, Sm[i][:3], Sm[i][3])
            if frac(leg_pts(Jn, *leg), TC, TS, TR, act(TAB, f), np.zeros((1, 3)))[0] > .02 and np.linalg.norm(A[i]) > np.linalg.norm(Sm[i]): Sm[i] = A[i]
        D = {f: Sm[i] for i, f in enumerate(run_f)}
        for f in allf:
            if r[0] - 10 <= f < r[0]: D[f] = Sm[0] * (1 - (r[0] - f) / 11.)
            elif r[-1] < f <= r[-1] + 10: D[f] = Sm[-1] * (1 - (f - r[-1]) / 11.)
        for f, d in D.items(): APPLY.setdefault(f, []).append((leg, d))
    for f, lst in APPLY.items():
        P_ = np.asarray(h["poses"][str(f)], float); J = P_[:24, :3].copy()
        for leg, d in lst: J = tuck_leg(J, leg, d[:3], d[3])
        P_[:24, :3] = J; h["poses"][str(f)] = P_.tolist()
    smp = run_f[:: max(1, len(run_f) // 8)][:8]
    rec["leg_in_after"] = round(float(np.mean([frac(body(h, f)[0], TC, TS, TR, act(TAB, f), TT[:1])[0] for f in smp])), 3)
    mx = max(float(np.linalg.norm(d[:3])) for lst in APPLY.values() for _, d in lst); rec["tuck_max"] = round(mx, 2)
    rec["act"] = "tuck"; rec["frames"] = len(APPLY); return True
log = []; changed = False
for h in [o for o in s["objects"] if o.get("kind") == "human" and not o.get("is_observer")]:
    fs = sorted(int(k) for k in h["poses"] if int(k) in FI)
    if not fs: continue
    near = np.linalg.norm(TC[:, :2] - np.asarray(h["poses"][str(fs[len(fs) // 2])], float)[0, :2], axis=1) < 99 if len(TC) else np.zeros(0, bool)
    TC, TS, TR, OC, OS, OR, TAB, OBS = TC0, TS0, TR0, OC0, OS0, OR0, TAB0, OBS0
    bad = {}
    for f in fs:
        try: leg, allp = body(h, f)
        except Exception: continue
        if leg is None: continue
        v = float(frac(leg, TC, TS, TR, act(TAB, f), TT[:1])[0])
        if v >= .08: bad[f] = v
    runs = []
    for f in sorted(bad):
        if runs and f - runs[-1][-1] <= 6: runs[-1].append(f)
        else: runs.append([f])
    mg = []
    for r in runs:
        if mg and r[0] - mg[-1][-1] <= 45 and len(r) >= 3 and len(mg[-1]) >= 3: mg[-1] = mg[-1] + r
        else: mg.append(list(r))
    runs = mg
    for r in runs:
        rec = dict(h=h["id"], run=[r[0], r[-1]], n=len(r), leg_in=round(float(np.mean([bad[f] for f in r])), 3))
        if len(r) < 3: rec["act"] = "short"; log.append(rec); continue
        run_f = [f for f in fs if r[0] <= f <= r[-1]]; T = {}; fail = 0
        pel = np.array([np.asarray(h["poses"][str(f)], float)[0, :2] for f in run_f])
        def nearm(C, S): return (np.min(np.linalg.norm(C[:, None, :2] - pel[None], axis=2), 1) - np.linalg.norm(S[:, :2], axis=1) < 2.5) if len(C) else np.zeros(0, bool)
        TC, TS, TR, TAB = TC0[mt := nearm(TC0, TS0)], TS0[mt], TR0[mt], [x for x, m in zip(TAB0, mt) if m]
        OC, OS, OR, OBS = OC0[mo := nearm(OC0, OS0)], OS0[mo], OR0[mo], [x for x, m in zip(OBS0, mo) if m]
        for f in run_f:
            leg, allp = body(h, f); at, ao = act(TAB, f), act(OBS, f)
            lt = frac(leg, TC, TS, TR, at, TT); ob = frac(allp, OC, OS, OR, ao, TT)
            ok = (lt <= .02) & (ob <= ob[0] + .02)
            if not ok.any(): fail += 1; T[f] = None; continue
            k = np.where(ok)[0][0]; T[f] = TT[k]            # TT sorted by magnitude -> first ok = shortest
        good = [f for f in run_f if T[f] is not None and f in bad]
        rec["fail_frames"] = fail
        if len(good) < .7 * len([f for f in run_f if f in bad]): rec["shift_act"] = "no_clear_shift"; changed |= tuck(h, r, run_f, rec); log.append(rec); continue
        for f in run_f:      # gap frames (merged runs) and frames with no feasible shift: linear interpolation of the good neighbours
            if f in good: continue
            lo = [q for q in good if q < f]; hi = [q for q in good if q > f]
            if lo and hi: a_, b_ = lo[-1], hi[0]; w_ = (f - a_) / (b_ - a_); T[f] = (1 - w_) * T[a_] + w_ * T[b_]
            else: T[f] = T[lo[-1]] if lo else T[hi[0]]
        A = np.array([T[f] for f in run_f]); Sm = np.array([A[max(0, i - 6):i + 7].mean(0) for i in range(len(A))])
        mag = np.linalg.norm(A, axis=1); rec["shift_med"] = round(float(np.median(mag)), 3); rec["shift_max"] = round(float(mag.max()), 3)
        if np.median(mag) > .45: rec["shift_act"] = "too_far"; changed |= tuck(h, r, run_f, rec); log.append(rec); continue      # v2: .25-.45 m only with photo support (gate below)
        # re-check smoothed field; where it no longer clears, scale up along its own direction (<= .30) else fall back to the raw shift
        for i, f in enumerate(run_f):
            leg, allp = body(h, f); at, ao = act(TAB, f), act(OBS, f)
            d = Sm[i]; n = np.linalg.norm(d)
            if n < 1e-6: Sm[i] = A[i]; continue
            cand = np.array([d / n * m for m in np.arange(n, .4501, .02)] or [d])
            lt = frac(leg, TC, TS, TR, at, cand); ob0 = frac(allp, OC, OS, OR, ao, np.zeros((1, 3)))[0]; ob = frac(allp, OC, OS, OR, ao, cand)
            ok = np.where((lt <= .02) & (ob <= ob0 + .02))[0]
            Sm[i] = cand[ok[0]] if len(ok) else A[i]
        # photo gate
        smp = run_f[:: max(1, len(run_f) // 8)][:8]; ib, ia, ar = [], [], []
        for f in smp:
            J = np.asarray(h["poses"][str(f)], float)[:24, :3]; b0 = best_iou(J, f)
            if b0 is None: continue
            b1 = best_iou(J + Sm[run_f.index(f)], f); ib.append(b0); ia.append(b1 or 0.)
            q0, q1 = proj_box(J, FI[f]), proj_box(J + Sm[run_f.index(f)], FI[f])
            if q0 and q1: ar.append(((q1[2] - q1[0]) * (q1[3] - q1[1]) + 1) / ((q0[2] - q0[0]) * (q0[3] - q0[1]) + 1))
        rec["iou_before"] = round(float(np.mean(ib)), 3) if ib else None; rec["iou_after"] = round(float(np.mean(ia)), 3) if ia else None
        rec["area_ratio"] = [round(float(min(ar)), 2), round(float(np.median(ar)), 2), round(float(max(ar)), 2)] if ar else None
        if (len(ib) >= 2 and np.mean(ia) < np.mean(ib) - .03) or (ar and not (len(ib) >= 2 and np.mean(ia) >= np.mean(ib)) and (not (.8 <= float(np.median(ar)) <= 1.25) or sum(1 for x in ar if not (.7 <= x <= 1.4)) > 1)): rec["shift_act"] = "photo_worse"; changed |= tuck(h, r, run_f, rec); log.append(rec); continue
        if ar and float(np.median(ar)) > 1.05 and not (len(ib) >= 2 and np.mean(ia) >= .35 and np.mean(ia) >= np.mean(ib) + .05): rec["shift_act"] = "area_grow"; changed |= tuck(h, r, run_f, rec); log.append(rec); continue      # v8 (d)
        if np.median(mag) > MAXT and (len(ib) < 3 or np.mean(ia) < np.mean(ib) - .02): rec["shift_act"] = "far_no_photo_support"; changed |= tuck(h, r, run_f, rec); log.append(rec); continue
        # apply: run frames get Sm; 10-frame ramps outside the run hold the end shifts
        allf = sorted(int(k) for k in h["poses"]); D = {f: Sm[i] for i, f in enumerate(run_f)}
        for f in allf:
            if r[0] - 10 <= f < r[0]: D[f] = Sm[0] * (1 - (r[0] - f) / 11.)
            elif r[-1] < f <= r[-1] + 10: D[f] = Sm[-1] * (1 - (f - r[-1]) / 11.)
        for f, d in D.items():
            P_ = np.asarray(h["poses"][str(f)], float); P_[:, :3] += d; h["poses"][str(f)] = P_.tolist()
        for bx_ in h.get("boxes", []):
            f = int(bx_.get("frame", -1))
            if f in D: bx_["center"] = (np.asarray(bx_["center"], float) + D[f]).tolist()
        post = [float(frac(body(h, f)[0], TC, TS, TR, act(TAB, f), TT[:1])[0]) for f in smp]
        rec["leg_in_after"] = round(float(np.mean(post)), 3); rec["act"] = "shift"; rec["frames"] = len(D); changed = True; log.append(rec)
if changed: json.dump(s, open(f"{OUTD}/{W_}.json", "w"))
json.dump(log, open(f"{OUTD}/{W_}.log.json", "w"), ensure_ascii=False, indent=1)
for x in log: print(W_, json.dumps(x, ensure_ascii=False), flush=True)

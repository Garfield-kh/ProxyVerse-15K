"""ppl_rescue.py WIN IN.json OUT.json LOG.json [--scan]  (class A "person in the photo, none in the blockout")
Generic last people step. Root cause (fix_v38/fixA/trace.jsonl): real people are drawn by pp_people (pp10/WIN/scene_r.json) and then deleted by
later chain rules that read "near the camera" or "low in the picture" as the wearer (d17/merge.py 'self': pelvis <.55 m horizontally from the camera,
d10/pq5.py mask/fake rules, d17 cross/armbody/seamhand). This step puts such a person back, frame by frame, only on positive photo evidence:
  E1 a pp_track person tracklet mask (wearer edge pieces and screen people already removed by pp_track) is on the frame,
  E2 the tracklet's PromptHMR 2D keypoints see a head (max conf of nose/eyes/ears >= HEAD): the wearer's own arms and legs never show a head,
  E3 a scene_r body lies on that mask (share of projected body points inside the dilated mask >= ON),
  E4 (v2) the mask is not explained by an IN human: IN humans and head masks of the frame are matched one-to-one (Hungarian on max(body share on mask,
     projected box cover of the mask box), match >= MATCH); only unmatched masks are free (v1 per-mask share test let an IN body drawn at the wrong depth
     coexist with its rescued twin: Loc04 mpxfo7n, Loc07 mpgcodg, Loc21 m513kae 135 f); and no IN human pelvis within DUP m of the candidate pelvis,
  E5 the candidate pelvis is >= MINH m horizontally from the camera (the wearer sits under the camera).
v3: tracklet masks overlapping >= 50% (two tracklets on one person) count once; a run whose own tracklet is owned by an IN human within HAND frames
of its ends, on the same line of sight (pelvis directions < HANG deg apart) but >= DUP m away, is dropped (it would be one person jumping between two depths).
v5: E6 the scene_r body is upright or sitting (pelvis->neck within SPINE deg of vertical, head >= .2 m above pelvis); gaps <= GAPF (10) frames are filled
when the scene_r body exists there and no IN human owns the run's tracklet in the gap.
v6: E7 a tracklet mask >= SCRF inside the projected (dilated) box of a display/television/monitor/screen/mirror/picture is skipped (Loc44 mv2vqgm 270-279:
a film character on the TV, in scene_r and rightly removed later by the chain, came back in v5).
v7 (checker findings, each point verified): NaN-safe head test; per-frame K; ownership recorded from every raw tracklet mask (an IN body with share >= COVER),
shared between duplicate-tracklet aliases; Hungarian maximises the number of matches first; next-best scene_r body when the best fails a guard; new people
must not duplicate each other; gaps bridged only between frames of the same tracklet and every gap frame re-passes E4-E6; MINRUN counts evidence frames;
handoff compares positions at the same frame when scene_r has the body there; an existing 'ra_<id>' is never added twice.
v8: E8 the body's projected box (clipped to the image, +10 px) must be >= MINSZ of the mask box area (a near person drawn as a small far figure is wrong depth).
Frames passing E1-E8 form runs per scene_r id; runs with fewer than MINRUN evidence frames are dropped.
A kept run is added as a new human 'ra_<scene_r id>' with the scene_r poses/boxes/cloth for those frames. Nothing in IN is changed or removed.
--scan: write the log only."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, json, numpy as np, pickle, cv2
H9 = (V2B_HV + "/help9"); PP = H9 + "/pp10"
HEAD = .5; ON = .4; MATCH = .2; COVER = .25; DUP = .5; MINH = .3; MINRUN = 8; GAPF = 10; SPINE = 60.; SCRF = .3; SCREEN = ("display", "television", "tv", "monitor", "screen", "mirror", "picture", "painting"); HAND = 15; HANG = 12.; MINSZ = .25
def body(J):
    J = np.asarray(J, float)[:24]; a = J[[0, 0, 0, 3, 6, 9, 9, 9, 12, 16, 17, 18, 19, 1, 2, 4, 5]]; b = J[[1, 2, 3, 6, 9, 13, 14, 12, 15, 18, 19, 20, 21, 4, 5, 7, 8]]
    return np.vstack([J] + [a * (1 - s) + b * s for s in (.25, .5, .75)])
def main():
    a = sys.argv[1:]; scan = "--scan" in a; a = [x for x in a if x != "--scan"]; w, IN, OUT, LOG = a[:4]; N = f"{PP}/{w}"
    log = dict(win=w, step="rescue_v8", added=[], cand_frames=0, why={})
    S = json.load(open(IN)); R = json.load(open(N + "/scene_r.json"))
    cj = json.load(open(N + "/cameras.json")); cams = cj["frames"]; W, H = cj["width"], cj["height"]; n = len(cams)
    T = np.array([c["c2w"] for c in cams], float); KK = np.array([c["K"] for c in cams], float)      # v7: per-frame K (checker)
    tz = np.load(N + "/tracks.npz"); items = tz["items"]; Mz = tz["m"]
    ph = pickle.load(open(N + "/phmr.pkl", "rb")); PH = {t["id"]: t for t in ph["tracks"]}
    def pix(P, f):
        K = KK[f]; q = (P - T[f, :3, 3]) @ T[f, :3, :3]; z = q[:, 2]; ok = z > .12
        u = K[0, 0] * q[:, 0] / np.maximum(z, .05) + K[0, 2]; v = K[1, 1] * q[:, 1] / np.maximum(z, .05) + K[1, 2]
        i = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H); return u[i].astype(int), v[i].astype(int), int(i.sum())
    def share(J, f, m):
        u, v, c = pix(body(J), f)
        return float(m[v, u].mean()) if c >= 12 else 0.
    hum = lambda s: [o for o in s["objects"] if o.get("kind") == "human" and str(o.get("is_observer")) != "True" and o.get("poses")]
    SH = hum(S); RH = hum(R)
    why = {}
    cand = {}  # rid -> {f: J}
    k8 = np.ones((9, 9), np.uint8)
    from scipy.optimize import linear_sum_assignment as LSA
    def pbox(P, f):
        K = KK[f]; q = (np.asarray(P, float)[:24] - T[f, :3, 3]) @ T[f, :3, :3]; q = q[q[:, 2] > .05]
        if len(q) < 3: return None
        u = q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]; x0, y0 = u.min(0) - 10; x1, y1 = u.max(0) + 10
        b = (max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)); return b if b[2] > b[0] + 2 and b[3] > b[1] + 2 else None
    # v6 E7: screens, mirrors, pictures (people shown in them are not people; pp_track only knew 'display'/'tv'/'picture', not 'television'/'mirror')
    DSP = []; UB = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    for o in S["objects"]:
        c = str(o.get("category", "")).split("__")[0].lower()
        if any(k in c for k in SCREEN):
            for b_ in (o.get("parts") or o.get("boxes") or []):
                if "center" in b_ and "size" in b_: DSP.append((np.array(b_["center"], float), np.array(b_.get("R", np.eye(3)), float), np.abs(np.array(b_["size"], float))))
    def dmask(f):
        K = KK[f]; g = np.zeros((H, W), np.uint8)
        for c, R_, sz in DSP:
            P = c + (UB * sz) @ R_.T; q = (P - T[f, :3, 3]) @ T[f, :3, :3]
            if (q[:, 2] < .1).any(): continue
            u = q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]; cv2.fillConvexPoly(g, cv2.convexHull(u.astype(np.int32)), 1)
        return cv2.dilate(g, np.ones((15, 15), np.uint8)) > 0
    def bad(J, f, EX, chosen):
        """E6 / E5 / E4 (dup) guards for one scene_r body at frame f; returns the reason or None"""
        if J.shape[0] < 24 or not np.isfinite(J[:24]).all(): return "E0_nonfinite"
        sp = J[12] - J[0]
        if np.degrees(np.arccos(np.clip(sp[2] / (np.linalg.norm(sp) + 1e-9), -1, 1))) > SPINE or J[15, 2] - J[0, 2] < .2: return "E6_pose"      # v5: lying / upside-down (Loc19 mcusxmk 177 f, spine 136 deg)
        if np.linalg.norm(J[0, :2] - T[f, :2, 3]) < MINH: return "E5_undercam"
        if any(np.linalg.norm(np.asarray(P, float)[0] - J[0]) < DUP for o, P in EX): return "E4_dup"
        if any(np.linalg.norm(p - J[0]) < DUP for _, p in chosen): return "E4_dupnew"
        return None
    byf = {}; OWN = {}; QOF = {}; SIZE = []
    for j in range(len(items)): byf.setdefault(int(items[j, 1]), []).append(j)
    for f in sorted(byf):
        if f >= n: continue
        ms = []; EX = [(o, o["poses"][str(f)]) for o in SH if str(f) in o["poses"]]; raw = []
        for j in byf[f]:      # v7 (checker): ownership from every raw tracklet mask, head or not: an IN body covering it owns it
            q = int(items[j, 0]); m = np.unpackbits(Mz[j])[:W * H].reshape(H, W).astype(bool); raw.append((q, m))
            sc_ = [(share(P, f, m), np.asarray(P, float)[0]) for o, P in EX]
            if sc_ and max(sc_, key=lambda x: x[0])[0] >= COVER: OWN[(q, f)] = max(sc_, key=lambda x: x[0])[1]
        for j in byf[f]:
            q = int(items[j, 0]); pt = PH.get(q + 1)
            if pt is None: why["no_phmr"] = why.get("no_phmr", 0) + 1; continue
            fl = list(pt["frames"]); ii = fl.index(f) if f in fl else None; kp = pt.get("kp2d")
            if ii is None or kp is None or np.ndim(kp) != 3: why["no_kp"] = why.get("no_kp", 0) + 1; continue
            hc = np.asarray(kp[ii, [0, 15, 16, 17, 18], 2], float) if np.shape(kp)[1] > 18 else np.array([np.nan]); hv = np.isfinite(hc)
            if not hv.any() or hc[hv].max() < HEAD: why["E2_nohead"] = why.get("E2_nohead", 0) + 1; continue      # v7: NaN-safe (checker)
            m = np.unpackbits(Mz[j])[:W * H].reshape(H, W).astype(bool); ys, xs = np.nonzero(m)
            if not len(ys): continue
            dd = [q2 for q2, m2, _ in ms if (m & m2).sum() >= .5 * min(m.sum(), m2.sum())]
            if dd:      # v3: two tracklets on one person (Loc04 mpxfo7n 269-280); v7: the alias shares ownership both ways
                why["mask_dup"] = why.get("mask_dup", 0) + 1
                for q2 in dd:
                    if (q, f) in OWN and (q2, f) not in OWN: OWN[(q2, f)] = OWN[(q, f)]
                    if (q2, f) in OWN and (q, f) not in OWN: OWN[(q, f)] = OWN[(q2, f)]
                continue
            ms.append((q, m, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)))
        if not ms: continue
        if DSP:
            dm = dmask(f); ms2 = []
            for x in ms:
                if (x[1] & dm).sum() >= SCRF * x[1].sum(): why["E7_screen"] = why.get("E7_screen", 0) + 1; continue
                ms2.append(x)
            ms = ms2
            if not ms: continue
        # E4 v2: existing people explain at most one head mask each (Hungarian on max(body share on mask, box cover of the mask box)); a mask is free only if unmatched
        free = list(range(len(ms)))
        if EX:
            Sc = np.zeros((len(EX), len(ms)))
            for a_, (o, P) in enumerate(EX):
                b = pbox(P, f)
                for c_, (q, m, mb) in enumerate(ms):
                    cv = 0.
                    if b is not None:
                        ix = max(0, min(b[2], mb[2]) - max(b[0], mb[0])); iy = max(0, min(b[3], mb[3]) - max(b[1], mb[1])); cv = ix * iy / max((mb[2] - mb[0]) * (mb[3] - mb[1]), 1)
                    Sc[a_, c_] = max(share(P, f, m), cv)
            Sc = np.where(Sc >= MATCH, 1. + Sc, 0.)      # v7 (checker): most matches first, then score
            r_, c2 = LSA(-Sc); taken = {c for a_, c in zip(r_, c2) if Sc[a_, c] >= 1.}
            for a_, c in zip(r_, c2):
                if Sc[a_, c] >= 1.: OWN[(ms[c][0], f)] = np.asarray(EX[a_][1], float)[0]
            free = [c for c in range(len(ms)) if c not in taken]; why["E4_matched"] = why.get("E4_matched", 0) + len(taken)
        chosen = []      # v7: pelvises added at this frame (new people must not duplicate each other either)
        for c_ in sorted(free, key=lambda c: -ms[c][1].sum()):
            q, m, mb = ms[c_]; md = cv2.dilate(m.astype(np.uint8), k8).astype(bool); opts = []
            for o in RH:
                P = o["poses"].get(str(f))
                if P is None or str(o["id"]) in [x[0] for x in chosen]: continue
                s = share(P, f, md)
                if s >= ON: opts.append((s, str(o["id"]), np.asarray(P, float)))
            if not opts: why["E3_nobody"] = why.get("E3_nobody", 0) + 1; continue
            got = None
            ma = max((mb[2] - mb[0]) * (mb[3] - mb[1]), 1)
            for s, rid, J in sorted(opts, key=lambda x: -x[0]):      # v7: next best body when the best one fails a guard (checker)
                r = bad(J, f, EX, chosen)
                bb = pbox(J, f); ra = 0. if bb is None else (bb[2] - bb[0]) * (bb[3] - bb[1]) / ma
                SIZE.append(round(ra, 2))
                if r is None and ra < MINSZ: r = "E8_small"      # v8: a body far smaller on screen than its mask is at the wrong depth (Loc44 mv2vqgm 29-65: doll-size figure for the woman beside the lens, ratio .05-.12; the good near man Loc18 my7gxwk is .38-.43)
                if r: why[r] = why.get(r, 0) + 1; continue
                got = (rid, J); break
            if got is None: continue
            chosen.append((got[0], got[1][0])); cand.setdefault(got[0], {})[f] = got[1]; QOF[(got[0], f)] = q; log["cand_frames"] += 1
    log["why"] = why; log["size_ratio"] = SIZE
    RO = {str(o["id"]): o for o in RH}; new = []
    for rid, fm in cand.items():
        fs = sorted(fm); runs = [[fs[0]]]
        for x in fs[1:]:
            q0, q1 = QOF.get((rid, runs[-1][-1])), QOF.get((rid, x)); gp = range(runs[-1][-1] + 1, x)
            ok = x - runs[-1][-1] <= GAPF + 1 and q0 == q1 and all(str(g) in RO[rid]["poses"] for g in gp) and not any((q0, g) in OWN for g in gp)
            ok = ok and not any(bad(np.asarray(RO[rid]["poses"][str(g)], float), g, [(o, o["poses"][str(g)]) for o in SH if str(g) in o["poses"]], []) for g in gp)
            if ok: runs[-1].append(x)      # v5 gap fill; v7 (checker): same tracklet at both ends, every gap frame passes E4-E6 again, not owned
            else: runs.append([x])
        keep = []
        for r in runs:
            full = list(range(r[0], r[-1] + 1))
            # v3 handoff: the same tracklet is owned by an IN human within HAND frames of the run ends at another place -> one person drawn twice
            #   in a row at two depths (a jump); the run is dropped (Loc21 m513kae 112-123 then pq0x7 at 0.4-0.8 m)
            jump = False
            for g, sgn in ((r[0], -1), (r[-1], 1)):
                qq = QOF.get((rid, g))
                for d_ in range(1, HAND + 1):
                    g2 = g + sgn * d_; p_ = OWN.get((qq, g2))
                    if p_ is None or not 0 <= g2 < n: continue
                    Pg = RO[rid]["poses"].get(str(g2)); me = np.asarray(Pg, float)[0] if Pg is not None else fm[g][0]      # v7: same-time scene_r position when it exists
                    c_ = T[g2, :3, 3]; u_ = p_ - c_; v_ = me - c_
                    ang = float(np.degrees(np.arccos(np.clip(u_ @ v_ / (np.linalg.norm(u_) * np.linalg.norm(v_) + 1e-9), -1, 1))))
                    if ang < HANG and float(np.linalg.norm(p_ - me)) >= DUP: jump = True; break
            if jump: log.setdefault("handoff_drop", []).append([rid, r[0], r[-1]]); continue
            if len(r) >= MINRUN: keep += full      # v7 (checker): MINRUN counts evidence frames, not filled ones
            else: log.setdefault("short_runs", []).append([rid, r[0], r[-1]])
        if not keep: continue
        if any(str(o.get("id")) == "ra_" + rid for o in S["objects"]): log.setdefault("id_exists", []).append(rid); continue      # v7: already rescued
        src = RO[rid]; o = {k: v for k, v in src.items() if k not in ("poses", "boxes", "state", "low_conf")}
        o["id"] = "ra_" + rid; o["src"] = str(src.get("src")) + " | ppl_rescue v8 (class A)"
        o["poses"] = {str(g): src["poses"][str(g)] for g in keep}
        bx = {int(b["frame"]): b for b in (src.get("boxes") or []) if "frame" in b}
        o["boxes"] = [bx[g] for g in keep if g in bx]
        new.append(o); log["added"].append(dict(id=o["id"], frames=len(keep), f0=keep[0], f1=keep[-1], t0=round(cams[keep[0]]["t"], 2), t1=round(cams[keep[-1]]["t"], 2)))
    log["n_added"] = len(new); log["frames_added"] = sum(x["frames"] for x in log["added"])
    json.dump(log, open(LOG, "w"))
    if not scan:
        S["objects"] += new; S.setdefault("post", {})["ppl_rescue"] = "v8"; json.dump(S, open(OUT, "w"))
    print(w, "added", log["n_added"], "frames", log["frames_added"], why, flush=True)
if __name__ == "__main__": main()



import sys, os, json, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import h2_detect as D, h2_tools as TL
def iou(a, b):
    if a is None or b is None: return 0.
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1)
def runmask_idx(dets, R, f):
    j = [i for i, d in enumerate(dets) if d["row"] == R["rows"].get(str(f), -1)]
    return j[0] if len(j) == 1 else None
def check(X, PD, S_before, S_after, oid, R, only_frames=None, ALLF=None):

    HB = D.humans(S_before); HA = D.humans(S_after); oo = [h for h in HA if str(h["id"]) == oid]; res = {}
    if len(oo) != 1: return dict(ok=False, C0=dict(ok=False, why=f"id count {len(oo)}"))
    o = oo[0]; F = sorted(int(f) for f in o["poses"])
    if only_frames is not None: F = [f for f in F if f in only_frames]
    bad = [f for f in F if not (0 <= f < X.n) or np.asarray(o["poses"][str(f)], float).shape[0] < 24 or not np.isfinite(np.asarray(o["poses"][str(f)], float)).all()]
    res["C0"] = dict(bad=len(bad), ok=not bad and len(F) > 0)
    if bad or not F: res["ok"] = False; return res
    run = set(R["frames"]) if R else set(); rf = [f for f in R["frames"] if str(f) in o["poses"]] if R else []; ok1 = 0
    for f in rf:
        dets = PD.get(f, []); mm = D.match_frame(X, f, dets, HA); j = runmask_idx(dets, R, f)
        if j is not None and mm.get(j) == oid: ok1 += 1
    nr = len(R["frames"]) if R else 0
    res["C1"] = dict(run_frames=nr, drawn=len(rf), matched=ok1, ok=(R is None) or (ok1 >= .6 * nr and ok1 >= .8 * max(len(rf), 1)))
    steal = 0; chk = [f for f in F if f in PD]
    for f in chk:
        mb = D.match_frame(X, f, PD[f], HB); ma = D.match_frame(X, f, PD[f], HA)
        if any(ma.get(i) != h for i, h in mb.items()): steal += 1
    res["C2"] = dict(frames=len(chk), steal=steal, ok=steal <= .05 * max(len(chk), 1))
    dup = 0; lens = 0; inview = 0; phantom = 0; ratio = []
    for f in F:
        P = np.array(o["poses"][str(f)], float)[:24]; b = X.pbox(P, f)
        for h in HA:
            if str(h["id"]) == oid or str(f) not in h["poses"]: continue
            Q = np.array(h["poses"][str(f)], float)[:24]
            if np.linalg.norm(Q[0] - P[0]) < .5 or iou(b, X.pbox(Q, f)) > .6: dup += 1; break
        q = (D.body(P) - X.T[f, :3, 3]) @ X.T[f, :3, :3]; cz = X.T[f, 2, 3]
        if (np.linalg.norm(P[0, :2] - X.T[f, :2, 3]) < .45 and P[:, 2].min() < cz < P[:, 2].max()) or ((np.abs(q[:, 2]) < .15) & (np.hypot(q[:, 0], q[:, 1]) < .25)).any(): lens += 1
        if b is not None and (ALLF is None or f in ALLF):
            u, v, z = X.proj(P, f); vis = ((z > .1) & (u >= 0) & (u < X.W) & (v >= 0) & (v < X.H)).sum() >= 6
            if vis:
                inview += 1; mm = D.match_frame(X, f, PD.get(f, []), HA)
                if oid not in mm.values(): phantom += 1
        if R and str(f) in R["boxes"] and b is not None:
            mb = R["boxes"][str(f)]; ratio.append((b[3] - b[1]) / max(mb[3] - mb[1], 1))
    res["C3"] = dict(frames=len(F), dup=dup, ok=dup <= .05 * max(len(F), 1))
    res["C4"] = dict(lens=lens, ok=lens == 0)
    res["C5"] = dict(inview=inview, phantom=phantom, ok=phantom <= .3 * max(inview, 1))
    if R:
        okr = [.5 <= x <= 1.8 for x in ratio]; res["C6"] = dict(h_ratio=None if not ratio else round(float(np.median(ratio)), 2), in_range=round(float(np.mean(okr)), 2) if okr else None, ok=bool(okr) and np.mean(okr) >= .8)
    res["ok"] = all(v["ok"] for k, v in res.items() if k.startswith("C")); return res
def still_unexplained(X, PD, S, R):

    HS = D.humans(S); n = 0
    for f in R["frames"]:
        j = runmask_idx(PD.get(f, []), R, f)
        if j is None or j not in D.match_frame(X, f, PD.get(f, []), HS): n += 1
    return n >= .5 * len(R["frames"])
def main():
    a = sys.argv[1:]; w, IN, DET, PLAN, OUT, LOG = a[:6]; gpu = a[6] if len(a) > 6 else "7"
    IN = os.path.abspath(IN); X = D.Win(w); PD = D.person_dets(X); ALLF = set(int(r["frame"]) for r in X.sd["dets"])
    S0 = json.load(open(IN)); S = json.loads(json.dumps(S0)); det = json.load(open(DET)); RR = {r["id"]: r for r in det["runs"]}
    plan = json.load(open(PLAN)); log = dict(win=w, actions=[])
    work = os.path.dirname(os.path.abspath(OUT)) + "/work/" + w
    for ac in plan["actions"]:
        if ac["tool"] not in ("recover_track_local", "bridge_person_gap"): continue
        R = RR[ac["run"]]; L = dict(run=R["id"], tool=ac["tool"], attempts=[])
        if not still_unexplained(X, PD, S, R): L["kept"] = False; L["skip"] = "explained_by_earlier_action"; log["actions"].append(L); print(w, R["id"], "already explained", flush=True); continue
        if ac["tool"] == "bridge_person_gap":
            b = [x for x in R["bridge"] if x["hid"] == str(ac["target"])][0]
            o, tl = TL.bridge_person_gap(S, b["hid"], b["a"], b["b"])
            if o is not None:
                S2 = json.loads(json.dumps(S)); S2["objects"] = [o if str(x.get("id")) == b["hid"] else x for x in S2["objects"]]
                ck = check(X, PD, S, S2, b["hid"], R, only_frames=set(tl["frames"]), ALLF=ALLF); tl["check"] = ck
                if ck["ok"]: S = S2; L["kept"] = True
            L["attempts"].append(tl)
        else:
            cand = [t["q"] for t in R["tracklets"] if t["phmr"]]
            tq = ac.get("target")
            qs = ([int(tq)] if isinstance(tq, (int, float)) and int(tq) in cand else cand[:1]) + [None]
            for k, q in enumerate(qs[:2]):
                new, tl = TL.recover_track_local(w, IN, R, q, f"{work}/{R['id']}_a{k}", gpu)
                if not new: L["attempts"].append(tl); continue
                S2 = json.loads(json.dumps(S)); S2["objects"] += new; cks = [check(X, PD, S, S2, str(o["id"]), R, ALLF=ALLF) for o in new]
                good = [o for o, c in zip(new, cks) if c["ok"]]; tl["checks"] = {str(o["id"]): c for o, c in zip(new, cks)}
                if len(good) == 1:
                    S3 = json.loads(json.dumps(S)); S3["objects"] += good; c3 = check(X, PD, S, S3, str(good[0]["id"]), R, ALLF=ALLF); tl["commit_check"] = c3
                    if c3["ok"]: L["attempts"].append(tl); S = S3; L["kept"] = True; L["kept_id"] = str(good[0]["id"]); break
                L["attempts"].append(tl)
        L.setdefault("kept", False); log["actions"].append(L)
        print(w, R["id"], L["tool"], "kept" if L["kept"] else "reverted", [(x.get("q"), x.get("err"), {k: v["ok"] for k, v in (x.get("checks") or {}).items()} if "checks" in x else x.get("check", {}).get("ok")) for x in L["attempts"]], flush=True)
    S.setdefault("post", {})["h2_people"] = dict(code="R8/fix_v38/h2_people", kept=[x["run"] for x in log["actions"] if x["kept"]])
    json.dump(S, open(OUT, "w")); json.dump(log, open(LOG, "w"), ensure_ascii=False, indent=1, default=str)
if __name__ == "__main__": main()

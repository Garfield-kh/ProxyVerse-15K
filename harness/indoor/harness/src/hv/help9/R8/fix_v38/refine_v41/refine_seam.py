"""refine_seam.py main|gold KEY [KEY...]
Per recording, after guard (OUT/g) and wobfix (OUT/w):
  in/WIN.json = OUT/w/WIN/after.json (wobfix changed it)  else  OUT/g/WIN/final.json (guard changed it)  else  SRC/run/WIN/final.json
  No window changed by guard or wobfix -> nothing to do (rows say rerender=False).
  Else seamfix (the chain's own script) KEY out in; every out/WIN.json goes through the chain's generic check against in/WIN.json
  (failed check -> the window keeps in/WIN.json).  OUT/chain/WIN/final.json is written for every window whose new scene differs from
  SRC/run/WIN/final.json (object-level compare: same frames + chain diff empty = same) -> OUT/seam/KEY/rerender.txt, rows.json, done.
Nothing under full_v40 is written."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, os, json, shutil, subprocess, time, importlib.util
MODE = sys.argv[1]; KEYS = sys.argv[2:]; FD = (V2B_HV + "/help9/R8/fix_v38/full_v40"); RD = (V2B_HV + "/help9/R8/fix_v38/refine_v41")
if MODE == "main": SRC = FD; OUT = RD + "/full"; WINS = (V2B_HV + "/help9/R8/batch/wins"); CH = FD + "/chainJ.py"; SEAM = (V2B_HV + "/help9/R8/fix_v38/fb_v40/seamfix.py")
elif MODE == "gold": SRC = FD + "/goldB"; OUT = RD + "/fullB"; WINS = SRC + "/wins"; CH = SRC + "/chainB.py"; SEAM = SRC + "/seamfix.py"
else: sys.exit("mode")
OUT = os.environ.get("RF_OUT", OUT); WINS = os.environ.get("RF_WINS", WINS)
sp = importlib.util.spec_from_file_location("chain", CH); C = importlib.util.module_from_spec(sp); sp.loader.exec_module(C)      # only check(), diff() and PY are used
RUN = SRC + "/run"; G2 = float(os.environ.get("RF_GAP2", .15)); N2 = 15
def jl(p): return json.load(open(p))
def chg(p): 
    try: return bool(jl(p).get("changed"))
    except Exception: return False
def same(a, b):
    if os.path.getsize(a) == os.path.getsize(b) and open(a, "rb").read() == open(b, "rb").read(): return True
    A = jl(a); B = jl(b)
    if C.frames_sig(A) != C.frames_sig(B): return False
    d = C.diff(A, B); return not (d["added"] or d["removed"] or d["modified"])
for rec in KEYS:
    wf = f"{WINS}/{rec}.txt"; SD = f"{OUT}/seam/{rec}"
    if not os.path.exists(wf): print(rec, "SKIP nowins", flush=True); continue
    ws = [l.split()[0] for l in open(wf) if l.strip()]; src = {}; kind = {}
    for w in ws:
        p = f"{RUN}/{w}/final.json"; kind[w] = ""
        if chg(f"{OUT}/g/{w}/log.json") and os.path.exists(f"{OUT}/g/{w}/final.json"): p = f"{OUT}/g/{w}/final.json"; kind[w] += "g"
        if chg(f"{OUT}/w/{w}/log.json") and os.path.exists(f"{OUT}/w/{w}/after.json"): p = f"{OUT}/w/{w}/after.json"; kind[w] += "w"
        if not os.path.exists(p) or os.path.getsize(p) < 100: src = None; break
        src[w] = p
    if src is None: print(rec, "SKIP missing_input", flush=True); continue
    shutil.rmtree(SD, ignore_errors=True); os.makedirs(SD + "/in"); os.makedirs(SD + "/out"); rows = []; rc = None
    s0t = set()
    # ---- seam0: a seam next to a changed window that was continuous on site (site gap <= G2) and is open in the input
    #      (> G2 and > site + .05) is closed towards the SITE position on both sides (linear ramp over N2 frames), before the chain's seamfix sees it;
    #      so this round never moves a seam away from where it is on site.  RF_SEAM0=0 switches it off.  The result must pass the chain's check.
    if any(kind.values()) and os.environ.get("RF_SEAM0", "1") == "1":
        import numpy as np
        wso = sorted(ws, key=lambda w: int(w.rsplit("_", 2)[1])); S0 = {}; ST = {}
        def sc0(w):
            if w not in S0: S0[w] = jl(src[w])
            return S0[w]
        def st0(w):
            if w not in ST: ST[w] = {o["id"]: o for o in jl(f"{RUN}/{w}/final.json")["objects"] if "poses" in o}
            return ST[w]
        for a, b in zip(wso, wso[1:]):
            if not (kind[a] or kind[b]): continue
            try: sa, sb, oa, ob = sc0(a), sc0(b), st0(a), st0(b)
            except Exception: continue
            na = len(sa["frames"])
            if abs(sb["frames"][0]["t"] - sa["frames"][-1]["t"] - 1 / 15) > 0.05: continue
            A = {o["id"]: o for o in sa["objects"] if "poses" in o and str(na - 1) in o["poses"]}; B = {o["id"]: o for o in sb["objects"] if "poses" in o and "0" in o["poses"]}
            for i in set(A) & set(B) & set(oa) & set(ob):
                if str(na - 1) not in oa[i]["poses"] or "0" not in ob[i]["poses"]: continue
                pa, pb = np.array(A[i]["poses"][str(na - 1)])[0], np.array(B[i]["poses"]["0"])[0]; qa, qb = np.array(oa[i]["poses"][str(na - 1)])[0], np.array(ob[i]["poses"]["0"])[0]
                gn = float(np.linalg.norm((pb - pa)[:2])); go = float(np.linalg.norm((qb - qa)[:2]))
                if go > G2 or gn <= max(G2, go + .05): continue
                for o, w_, frs, off in ((A[i], a, [na - 1 - k for k in range(N2)], qa - pa), (B[i], b, list(range(N2)), qb - pb)):
                    if float(np.linalg.norm(off)) < 1e-4: continue
                    for k, f in enumerate(frs):
                        if str(f) not in o["poses"]: continue
                        d = (1 - k / N2) * off
                        o["poses"][str(f)] = np.round(np.array(o["poses"][str(f)]) + d, 4).tolist()
                        for bx in o.get("boxes", []):
                            if bx.get("frame") == f: bx["center"] = (np.array(bx["center"]) + d).tolist()
                    o.setdefault("seamfix", []).append(dict(code="refine_v41/refine_seam.py seam0", seam=[a, b], gap_m=round(gn, 3), site_gap_m=round(go, 3), mode="to_site")); s0t.add(w_)
        os.makedirs(SD + "/pre", exist_ok=True)
        for w in sorted(s0t):
            o0 = f"{SD}/pre/{w}.json"; json.dump(S0[w], open(o0, "w")); d, why = C.check(src[w], o0)
            if why: s0t.discard(w)
            else: src[w] = o0
    if any(kind.values()):
        for w, p in src.items(): os.symlink(p, f"{SD}/in/{w}.json")
        try: r = subprocess.run([C.PY, SEAM, rec, SD + "/out", SD + "/in"], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=3600); rc = r.returncode; open(SD + "/seamfix.out", "w").write(r.stdout + r.stderr)
        except Exception as e: rc = -1; open(SD + "/seamfix.out", "w").write(str(e))
    newp = {}; rowd = {}
    for w in ws:
        row = dict(w=w, kind=kind[w], seam="none" if rc is None else ("nochange" if rc == 0 else "failed"), rerender=False); rowd[w] = row; newp[w] = src[w]
        if rc is not None:
            o = f"{SD}/out/{w}.json"
            if rc == 0 and os.path.exists(o):
                d, why = C.check(src[w], o)
                if why: row.update(seam="reverted", reason=str(why)[:200])
                elif d["added"] or d["removed"] or d["modified"]: row["seam"] = "changed"; newp[w] = o
    for w in s0t: rowd[w]["seam0"] = "changed"
    # ---- seam2: a seam next to a window changed by guard / wobfix that is now wider than on site (> G2 m and > site + .05) and that seamfix left
    #      (below its .3 m threshold) is closed the way seamfix closes a seam without e18w reference: each side takes half, linear ramp over N2 frames.
    if rc is not None and G2 > 0:
        import numpy as np
        S = {}; touched = set()
        def sc(w):
            if w not in S: S[w] = jl(newp[w])
            return S[w]
        wso = sorted(ws, key=lambda w: int(w.rsplit("_", 2)[1]))      # Q: the window list is in name order (0,120,...,24,240,264,...), pair by start time
        for a, b in zip(wso, wso[1:]):
            if not (kind[a] or kind[b]): continue
            sa, sb = sc(a), sc(b); na = len(sa["frames"])
            if abs(sb["frames"][0]["t"] - sa["frames"][-1]["t"] - 1 / 15) > 0.05: continue
            try: oa = {o["id"]: o for o in jl(f"{RUN}/{a}/final.json")["objects"] if "poses" in o}; ob = {o["id"]: o for o in jl(f"{RUN}/{b}/final.json")["objects"] if "poses" in o}
            except Exception: continue
            A = {o["id"]: o for o in sa["objects"] if "poses" in o and str(na - 1) in o["poses"]}; B = {o["id"]: o for o in sb["objects"] if "poses" in o and "0" in o["poses"]}
            for i in set(A) & set(B):
                g = np.array(B[i]["poses"]["0"])[0] - np.array(A[i]["poses"][str(na - 1)])[0]; gn = float(np.linalg.norm(g[:2]))
                try: go = float(np.linalg.norm((np.array(ob[i]["poses"]["0"])[0] - np.array(oa[i]["poses"][str(na - 1)])[0])[:2]))
                except Exception: go = 0.0
                if gn <= max(G2, go + .05): continue
                for o, w_, frs, off in ((A[i], a, [na - 1 - k for k in range(N2)], -0.5 * g), (B[i], b, list(range(N2)), 0.5 * g)):
                    for k, f in enumerate(frs):
                        if str(f) not in o["poses"]: continue
                        d = -(1 - k / N2) * off
                        o["poses"][str(f)] = np.round(np.array(o["poses"][str(f)]) + d, 4).tolist()
                        for bx in o.get("boxes", []):
                            if bx.get("frame") == f: bx["center"] = (np.array(bx["center"]) + d).tolist()
                    o.setdefault("seamfix", []).append(dict(code="refine_v41/refine_seam.py seam2", seam=[a, b], gap_m=round(gn, 3), site_gap_m=round(go, 3), mode="split"))
                touched |= {a, b}
        os.makedirs(SD + "/out2", exist_ok=True)
        for w in touched:
            o2 = f"{SD}/out2/{w}.json"; json.dump(S[w], open(o2, "w")); d, why = C.check(src[w], o2)
            if why: rowd[w]["seam2"] = "reverted"
            else: rowd[w]["seam2"] = "changed"; newp[w] = o2
    for w in ws:
        row = rowd[w]
        if rc is not None:
            new = newp[w]; fin = f"{RUN}/{w}/final.json"; D = f"{OUT}/chain/{w}"; row["rerender"] = not (os.path.exists(fin) and same(new, fin))
            if row["rerender"]:
                os.makedirs(D, exist_ok=True)
                if not (os.path.exists(D + "/final.json") and same(new, D + "/final.json")): shutil.copy(new, D + "/final.json.tmp"); os.replace(D + "/final.json.tmp", D + "/final.json")
            elif os.path.exists(D + "/final.json"): os.remove(D + "/final.json")
        rows.append(row)
    json.dump(rows, open(SD + "/rows.json", "w")); open(SD + "/rerender.txt", "w").write("".join(x["w"] + "\n" for x in rows if x["rerender"]))
    open(SD + "/done", "w").write(time.strftime("%m-%d %H:%M:%S"))
    print(rec, "rc", rc, "windows", len(ws), "guard", sum("g" in x["kind"] for x in rows), "wob", sum("w" in x["kind"] for x in rows), "seam changed", sum(x["seam"] == "changed" for x in rows), "reverted", sum(x["seam"] == "reverted" for x in rows), "seam2", sum(x.get("seam2") == "changed" for x in rows), "rerender", sum(x["rerender"] for x in rows), flush=True)

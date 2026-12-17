#!/usr/bin/env python
"""hold.py IN OUT KEY...: a run ends (or starts) in the middle of the picture while the photo still shows someone there. The body is held in the world, frame by frame, as long as the SAM person mask stays under it (<= HMAX frames), no other body is at that spot and the body is in the picture. Runs after merge; the second place smooths the joins. GT bodies are not touched. Log d20/hold/KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, json, os, collections
import numpy as np
A = sys.argv; sys.argv = A[:1]
sys.path.insert(0, (V2B_HV + "/help9/d8")); import plink as L
os.chdir((V2B_HV + "/help9")); IN, OUT = A[1:3]; KEYS = A[3:]; FPS = 15; HMAX = int(os.environ.get("HMAX", 300)); COV = .35; os.makedirs("d20/hold", exist_ok=True)
def isgt(o): return "root from GT" in str(o.get("src")) or "EgoBody GT" in str(o.get("src"))
def runs(t):
    R = []
    for g in sorted(t):
        if R and g - R[-1][-1] <= 2: R[-1].append(g)
        else: R.append([g])
    return R
for k in KEYS:
    # d20: an event whose photo person is already under another drawn body (gap cov >= .6) is an id change, holding it adds a second body. Loc29 pq9, Loc25 pq3.
    gp = f"d20/gap/scene_d22_4.json_{k}.json"; GC = {(x["a"], x["t"]): x.get("cov") for x in json.load(open(gp))} if os.path.exists(gp) else {}
    EV = [x for x in json.load(open(f"d20/av/scene_d22_4.json_{k}.json")) if (GC.get((x["a"], x["t"])) is not None and GC[(x["a"], x["t"])] < .6)]; Ws = L.load(k); S = {}; wf = {}; TR = collections.defaultdict(dict); OB = {}; ALL = collections.defaultdict(list); log = []
    for w in Ws:
        S[w.a] = json.load(open(f"{w.N}/{IN}"))
        for f in range(w.n): wf[w.a * FPS + f] = (w, f)
        for o in S[w.a]["objects"]:
            if o.get("kind") == "human" and o.get("poses"):
                i = str(o["id"]); g_ = isgt(o)
                if not g_: OB[(w.a, i)] = o
                for f, J in o["poses"].items():
                    if int(f) >= w.n: continue
                    g = w.a * FPS + int(f); J = np.array(J, float); ALL[g].append((i, J[0, :2]))
                    if not g_: TR[i][g] = J
    def put(i, g, J):
        w, f = wf[g]; o = OB.get((w.a, i))
        if o is None:
            src = next(v for (a, q), v in OB.items() if q == i); o = dict({x: y for x, y in src.items() if x not in ("poses", "boxes", "low_conf")}, poses={}, boxes=[]); S[w.a]["objects"].append(o); OB[(w.a, i)] = o
        o["poses"][str(f)] = np.round(J, 4).tolist(); z = J[:24, 2]
        o["boxes"] = [b for b in o["boxes"] if int(b["frame"]) != f] + [dict(frame=f, center=[round(float(J[0, 0]), 4), round(float(J[0, 1]), 4), round(float((z.min() + z.max()) / 2), 4)], size=[.5, .5, round(float(np.ptp(z)), 4)])]; o["boxes"].sort(key=lambda b: int(b["frame"]))
    for i, t in list(TR.items()):
        for r in runs(t):
            for e, sg in ((r[-1], 1), (r[0], -1)):
                # d20: only run ends that av calls real (photo shows someone), Loc25 41.2 s: man stands there from before 40 s, drawn from 41.2.
                if not any(x["a"] == i and x["cls"] == "photo" and (x["type"] == "vanish") == (sg == 1) and abs(x["t"] * FPS - e) <= 3 for x in EV): continue
                J = t[e]; add = []; miss = 0
                for d in range(1, HMAX + 1):
                    g = e + sg * d
                    if g in t or g not in wf: break
                    w, f = wf[g]
                    if not L.sam(w, k): break
                    if any(q != i and np.linalg.norm(x - J[0, :2]) < .5 for q, x in ALL[g]): break
                    u, v, ok = L.pix(w, L.body(J[:24]), f)
                    if ok.sum() < 8: break
                    if float(L.mask(w, f)[v[ok].astype(int), u[ok].astype(int)].mean()) < COV:
                        miss += 1
                        if miss >= 2: break
                        continue
                    miss = 0; add.append(g)
                if len(add) < 3: continue
                last = add[-1]; lo, hi = sorted((e, last))
                for g in range(lo, hi + 1):
                    if g not in t and g in wf: put(i, g, J); t[g] = J; ALL[g].append((i, J[0, :2]))
                log.append(dict(id=i, t=round(e / FPS, 2), side=sg, n=abs(last - e)))
    for w in Ws:
        p = f"{w.N}/.{OUT}.tmp"; json.dump(S[w.a], open(p, "w")); os.replace(p, f"{w.N}/{OUT}")
    json.dump(log, open(f"d20/hold/{k}.json", "w")); print(k, "held", len(log), "frames", sum(x["n"] for x in log), flush=True)

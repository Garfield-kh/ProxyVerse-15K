#!/usr/bin/env python
"""av.py SCENE KEY...: is a person appear/vanish real? For each cdet event the body is held in the world on the missing side; its picture is compared with the SAM person masks for 12 frames.
photo   : mask under the held body on >= half of the frames in the picture -> the photo still shows someone, we do not draw them: real problem.
nothing : no mask there -> nobody in the photo either, no pop in the picture (door, wall, occluder or a fake body).
out     : held body leaves the picture almost at once.
nomask  : no SAM for the window, unknown.
Log d20/av/SCENE_KEY.json."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, json, os, collections
import numpy as np
A = sys.argv; sys.argv = A[:1]
sys.path.insert(0, (V2B_HV + "/help9/d8")); sys.path.insert(0, (V2B_HV + "/help9/d11"))
import plink as L
os.chdir((V2B_HV + "/help9")); os.makedirs("d20/av", exist_ok=True); SC = A[1]; FPS = 15; tot = collections.Counter()
for k in A[2:]:
    Ws = L.load(k); wf = {}; TR = collections.defaultdict(dict)
    for w in Ws:
        s = json.load(open(f"{w.N}/{SC}"))
        for f in range(w.n): wf[w.a * FPS + f] = (w, f)
        for o in s["objects"]:
            if o.get("kind") == "human" and o.get("poses"):
                for f, J in o["poses"].items():
                    if int(f) < w.n: TR[str(o["id"])][w.a * FPS + int(f)] = np.array(J, float)[:24]
    ev = json.load(open(f"d17/cd_{SC}_{k}.json"))[k]["ev"]; out = []; C = collections.Counter()
    for e in ev:
        if e["cl"] != "person": continue
        g = int(round(e["t"] * FPS)); i = str(e["a"]); t = TR.get(i, {}); sgn = 1 if e["type"] == "vanish" else -1
        c = [x for x in (g, g - sgn, g + sgn) if x in t]
        if not c: C["noid"] += 1; out.append(dict(e, cls="noid")); continue
        J = t[c[0]]; hit = seen = 0; hasm = False
        for d in range(1, 13):
            q = c[0] + sgn * d
            if q not in wf: continue
            w, f = wf[q]
            if not L.sam(w, k): continue
            hasm = True; u, v, ok = L.pix(w, L.body(J), f)
            if ok.sum() < 8: continue
            seen += 1; hit += float(L.mask(w, f)[v[ok].astype(int), u[ok].astype(int)].mean()) > .35
        cl = "nomask" if not hasm else "out" if seen < 3 else "photo" if hit >= seen / 2 else "nothing"
        C[cl] += 1; out.append(dict(e, cls=cl, hit=hit, seen=seen))
    json.dump(out, open(f"d20/av/{SC}_{k}.json", "w")); tot.update(C); print(k, dict(C), flush=True)
print("ALL", dict(tot), flush=True)

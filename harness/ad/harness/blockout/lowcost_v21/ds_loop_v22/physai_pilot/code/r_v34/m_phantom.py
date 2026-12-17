

import json, os, sys, argparse
import numpy as np, cv2
PP = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot")
sys.path.insert(0, PP + "/code/road45"); import r45_common as RC
EV = (2, 3, 4); HMIN, NHI, SKY, EVMAX = 2.5, 12, 0.3, 0.1
def units(o):

    out = []; cat = o.get("category")
    for fld in ("parts", "boxes"):
        L = o.get(fld) or []
        for i, b in enumerate(L):
            if fld == "boxes" and b.get("frame", -1) != -1: continue
            if b.get("shape", "box") != "box" or "center" not in b: continue
            c = np.array(b["center"], float); s = np.abs(np.array(b["size"], float)); R = np.array(b.get("R", np.eye(3)), float)
            t = int(np.argmin(s))
            if s[t] < 0.2:
                a0, a1 = [x for x in range(3) if x != t]; n1, n2 = max(2, int(s[a0] / .5)), max(2, int(s[a1] / .5)); A, B = np.meshgrid(np.linspace(-.5, .5, n1) * s[a0], np.linspace(-.5, .5, n2) * s[a1]); Q = np.zeros((A.size, 3)); Q[:, a0] = A.ravel(); Q[:, a1] = B.ravel()
                X = Q @ R.T + c; out.append((fld, i, X, float(X[:, 2].max() - X[:, 2].min()))); continue
            if cat == "wall":
                ax = int(np.argmax(s[:2])); n1 = max(2, int(s[ax] / .5)); n2 = max(2, int(s[2] / .5)); A, Z = np.meshgrid(np.linspace(-.5, .5, n1) * s[ax], np.linspace(-.5, .5, n2) * s[2]); Q = np.zeros((A.size, 3)); Q[:, ax] = A.ravel(); Q[:, 2] = Z.ravel()
            else:
                Q = []
                for ax in (0, 1):
                    oth = 1 - ax; n1 = max(2, int(s[ax])); n2 = max(2, int(s[2]))
                    for sg in (-.5, .5):
                        A, Z = np.meshgrid(np.linspace(-.5, .5, n1) * s[ax], np.linspace(-.5, .5, n2) * s[2]); q = np.zeros((A.size, 3)); q[:, ax] = A.ravel(); q[:, oth] = sg * s[oth]; q[:, 2] = Z.ravel(); Q.append(q)
                Q = np.vstack(Q)
            out.append((fld, i, Q @ R.T + c, float(s[2])))
        if out: return out
    p = o.get("poly")
    if p and len(p) >= 3:
        p = np.array(p, float); h = float(o.get("height") or 0)
        if p.ndim == 2 and p.shape[1] == 3 and h > 0:
            Q = []; z0 = p[:, 2].min()
            for a, b in zip(p, np.roll(p, -1, 0)):
                n1 = max(2, int(np.linalg.norm((b - a)[:2]))); n2 = max(2, int(h))
                T, Z = np.meshgrid(np.linspace(0, 1, n1), np.linspace(0, 1, n2)); Q.append(np.c_[a[0] + T.ravel() * (b - a)[0], a[1] + T.ravel() * (b - a)[1], z0 + Z.ravel() * h])
            out.append(("poly", 0, np.vstack(Q), h))
    return out
def score(k, S, step=6):
    seq = RC.seq_of(k); Kc, C = RC.cams(seq); m = json.load(open(f"{PP}/labels/_seqrun/physai/{seq}/meta.json")); IW, IH = float(m["W"]), float(m["H"]); segs = {}; res = []
    for f in range(0, len(C), step):
        q = f"{PP}/labels/_seqrun/physai/{seq}/seg/{f:05d}.png"
        if os.path.exists(q): segs[f] = cv2.imread(q, cv2.IMREAD_UNCHANGED)
    W2C = {f: np.linalg.inv(C[f]) for f in segs}
    for o in S["objects"]:
        if o.get("category") not in ("wall", "building") or o.get("kind") == "dynamic": continue
        for fld, i, X, h in units(o):
            nh = np.zeros(len(X)); sk = np.zeros(len(X)); ev = np.zeros(len(X))
            for f, sg in segs.items():
                w2c = W2C[f]; pc = X @ w2c[:3, :3].T + w2c[:3, 3]; z = pc[:, 2]; ok = (z > 2) & (z < 250) & (X[:, 2] > C[f][2, 3] + 1.0); zz = np.maximum(z, 1e-3); hh, w = sg.shape[:2]
                u = (Kc[f][0, 0] * pc[:, 0] / zz + Kc[f][0, 2]) * (w / IW); v = (Kc[f][1, 1] * pc[:, 1] / zz + Kc[f][1, 2]) * (hh / IH); ok &= (u >= 0) & (u < w - 1) & (v >= 0) & (v < hh - 1)
                if not ok.any(): continue
                idx = np.nonzero(ok)[0]; l = sg[v[ok].astype(int), u[ok].astype(int)]; nh[idx] += 1; sk[idx] += l == 10; ev[idx] += np.isin(l, EV)
            mm = nh >= 2; e = dict(id=o.get("id"), cat=o["category"], fld=fld, i=i, h=round(h, 1), hi=int(mm.sum()), sky=0.0, ev=0.0, at=[round(float(a), 1) for a in X.mean(0)])
            if mm.any(): e.update(sky=round(float((sk[mm] / nh[mm] > .5).mean()), 3), ev=round(float((ev[mm] / nh[mm] > .5).mean()), 3))
            e["ego_d"] = round(float(np.linalg.norm(C[:, :2, 3] - X.mean(0)[:2], axis=1).min()), 1); res.append(e)
    return res
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("key"); ap.add_argument("scene"); ap.add_argument("out"); a = ap.parse_args()
    S = json.load(open(a.scene)); r = score(a.key, S)
    if a.mode == "det": json.dump(r, open(a.out, "w")); sys.exit()
    os.makedirs(a.out, exist_ok=True); bad = [e for e in r if e["h"] >= HMIN and e["hi"] >= NHI and e["sky"] >= SKY and e["ev"] < EVMAX and e["ego_d"] < 150]; D = {}
    for e in bad: D.setdefault(e["id"], {}).setdefault(e["fld"], set()).add(e["i"])
    new = []
    for o in S["objects"]:
        if o.get("id") in D:
            d = D[o["id"]]
            if "poly" in d: continue
            for fld, ii in d.items(): o[fld] = [x for i, x in enumerate(o[fld]) if i not in ii]
            if "parts" in d and not o.get("parts"): continue
            if not (o.get("parts") or [x for x in o.get("boxes") or [] if x.get("frame", -1) == -1] or o.get("poly")): continue
        new.append(o)
    S["objects"] = new; json.dump(dict(key=a.key, removed=bad, n=len(bad)), open(a.out + "/phantom.json", "w"), indent=0)
    if bad: json.dump(S, open(a.out + "/scene.json", "w"))
    print("removed", len(bad), [(e["id"], e["i"], e["sky"], e["ev"]) for e in bad])

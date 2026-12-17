"""bigscan.py (bigobj): read-only scan for objects the repair layer added/showed/enlarged that dominate the view.
Generic geometry only (no names). Base = n6f scene (the auto cell), current = scene the site was rendered from
(tvghost/fix if present, else roll776/batch150/batch50 chain or full_v40/run, same rule as tvscan.scene_of).
Static candidates: objects NEW in current (tabobj4 tob items etc.), or shown on frames where base hid them, or grown >10% / moved >0.2 m.
Per candidate, over frames where it is visible in current and (new|was hidden|changed): screen bbox fraction of the 640x480 image,
camera distance, and occludes a person frames (object nearer than the person and >=30% of the object box inside the person box).
Hands: wearer_grip_* that are drawn now (max size >= 0.12, renderer min_size) but were below the cut in base; per frame gap from grip centre
to the nearer forearm end. usage: bigscan.py OUTDIR KEY [KEY ...]"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_LOCAL = _v2b_os.environ["V2B_LOCAL"]
V2B_PUB = _v2b_os.environ["V2B_PUB"]
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TV = (V2B_HV + "/help9/R8/fix_v38/refine_v41/tvghost")
if not os.path.isdir((V2B_LOCAL)): TV = TV.replace((V2B_LOCAL), (V2B_PUB))
sys.path.insert(0, TV); import tvscan
H = (V2B_HV) if os.path.isdir((V2B_LOCAL)) else (V2B_HV)
def site_scene(K, w):
    p = os.path.join(TV, "fix", w, "final.json")
    if os.path.exists(p): return p, "tvghost"
    return tvscan.scene_of(K, w)
def corners(b):
    c = np.array(b["center"]); s = np.array(b["size"]) / 2; Rm = np.array(b["R"])
    d = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
    return c + d @ Rm.T
def pts_static(o):
    bx = [x for x in (o.get("parts") or o.get("boxes") or []) if x.get("frame", -1) in (-1, None)]
    if not bx: bx = (o.get("boxes") or [])[:1]
    return np.concatenate([corners(b) for b in bx]) if bx else None
def proj(F, P, W=640, Hh=480):
    M = np.array(F["c2w"]); K = np.array(F["K"]); w2c = np.linalg.inv(M)
    pc = P @ w2c[:3, :3].T + w2c[:3, 3]; z = pc[:, 2]
    if (z < 0.05).all(): return None
    d = float(np.linalg.norm(pc, axis=1).min())
    if (z < 0.05).any():   # straddles the camera plane: treat as covering the whole view side it is on
        q = pc[z >= 0.05]; uv = q[:, :2] / q[:, 2:3] * K[0, 0] + K[:2, 2]
        u0, v0 = uv.min(0); u1, v1 = uv.max(0)
        if d < 0.5: u0, v0 = min(u0, 0), min(v0, 0); u1, v1 = max(u1, W), max(v1, Hh)   # straddles the camera plane right at the lens
    else:
        uv = pc[:, :2] / z[:, None] * K[0, 0] + K[:2, 2]; u0, v0 = uv.min(0); u1, v1 = uv.max(0)
    b = (max(0, u0), max(0, v0), min(W, u1), min(Hh, v1))
    if b[2] <= b[0] or b[3] <= b[1]: return None
    return b, d, float(z[z >= 0.05].min())
def area(b): return max(0, b[2] - b[0]) * max(0, b[3] - b[1])
def inter(a, b): return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
def hidden(o, f):
    if f in o.setdefault("_hs", set(o.get("hide_frames") or [])): return True
    sf = o.get("show_frames"); return sf is not None and f not in set(sf)
def is_h(o): return o.get("kind") == "human" or o.get("category") == "person" or str(o.get("id", "")).startswith("wearer") or "poses" in o
def scan_window(a, b, step=3):
    A = {o["id"]: o for o in a["objects"]}; F = {f["frame"]: f for f in b["frames"]}; frs = sorted(F)[::step]
    ppl = [o for o in b["objects"] if "poses" in o and o.get("category") == "person"]
    out = []
    for o in b["objects"]:
        if is_h(o) or o.get("category") in ("wall", "floor", "ceiling") or o.get("kind") == "stuff": continue
        i = o["id"]; ao = A.get(i); why = []
        if not o.get("boxes"): continue
        if ao is not None and not ao.get("boxes"): ao = None
        if ao is None: why.append("new")
        else:
            s0 = np.array(ao["boxes"][0]["size"]); s1 = np.array(o["boxes"][0]["size"])
            c0 = np.array(ao["boxes"][0]["center"]); c1 = np.array(o["boxes"][0]["center"])
            if s1.max() > 1.1 * s0.max() or np.prod(s1) > 1.2 * np.prod(s0): why.append("grow")
            if np.linalg.norm(c1 - c0) > 0.2: why.append("move")
            if len(o.get("hide_frames") or []) < len(ao.get("hide_frames") or []) or (ao.get("show_frames") is not None and o.get("show_frames") is None): why.append("shown")
        if not why: continue
        P = pts_static(o)
        if P is None: continue
        rec = dict(id=i, cat=o.get("category"), tob=bool(o.get("tob")), why=why, size=[round(x, 3) for x in o["boxes"][0]["size"]],
                   size0=[round(x, 3) for x in ao["boxes"][0]["size"]] if ao else None, n=0, fmax=0.0, fbest=None, dmin=99.0, n4=0, n8=0, n15=0, occ=0, fl=[])
        for f in frs:
            if hidden(o, f): continue
            if ao is not None and "new" not in why and "grow" not in why and "move" not in why and not hidden(ao, f): continue
            r = proj(F[f], P)
            if r is None: continue
            bb, d, zmin = r; fr_ = area(bb) / (640 * 480); rec["n"] += 1; rec["fl"].append(round(fr_, 4))
            if fr_ > rec["fmax"]: rec["fmax"], rec["fbest"] = round(fr_, 4), f
            rec["dmin"] = round(min(rec["dmin"], d), 3)
            rec["n4"] += fr_ >= .04; rec["n8"] += fr_ >= .08; rec["n15"] += fr_ >= .15
            for p in ppl:
                q = p["poses"].get(str(f))
                if q is None or hidden(p, f): continue
                rp = proj(F[f], np.array(q))
                if rp is None: continue
                if rp[2] > zmin + 0.1 and inter(bb, rp[0]) >= 0.3 * area(bb) and area(bb) >= 0.004 * 640 * 480: rec["occ"] += 1; break
        if rec["n"]:
            fl = sorted(rec.pop("fl")); rec["f50"] = fl[len(fl) // 2]; rec["f90"] = fl[int(.9 * (len(fl) - 1))]; out.append(rec)
    hands = []
    for side in "LR":
        g = next((o for o in b["objects"] if o["id"] == "wearer_grip_" + side), None)
        if g is None: continue
        g0 = A.get(g["id"]); fa = next((o for o in b["objects"] if o["id"] == "wearer_forearm_" + side), None)
        if fa is not None and not fa.get("boxes"): fa = None
        sz = max(max(x["size"]) for x in g["boxes"]) if g.get("boxes") else 0
        sz0 = max(max(x["size"]) for x in g0["boxes"]) if g0 and g0.get("boxes") else 0
        fb = {x["frame"]: x for x in (fa or {}).get("boxes", [])}; nv = nfl = 0; gaps = []; flo = []
        for x in g.get("boxes", []):
            f = x["frame"]
            if f not in F or hidden(g, f) or max(x["size"]) < 0.12: continue
            r = proj(F[f], corners(x))
            if r is None: continue
            nv += 1; c = np.array(x["center"])
            if f in fb and not hidden(fa, f):
                y = fb[f]; Rm = np.array(y["R"]); L = y["size"][0] / 2
                gap = min(np.linalg.norm(c - (np.array(y["center"]) + s_ * L * Rm[:, 0])) for s_ in (-1, 1))
            else: gap = 9.0
            if gap < 9 and proj(F[f], corners(fb[f])) is None: gap = 8.0   # forearm off screen: hand drawn alone
            gaps.append(round(float(gap), 3))
            if gap > 0.2: nfl += 1; flo.append(f)
        hands.append(dict(id=g["id"], size=round(sz, 3), size0=round(sz0, 3), newly_drawn=bool(sz >= 0.12 and sz0 < 0.12), vis=nv, float=nfl,
                          gap_med=round(float(np.median(gaps)), 3) if gaps else None, float_frames=flo))
    return out, hands
if __name__ == "__main__":
    od = sys.argv[1]; os.makedirs(od, exist_ok=True); RD = tvscan.RD
    for K in sys.argv[2:]:
        o = os.path.join(od, K + ".jsonl")
        if os.path.exists(o): continue
        L = []
        for w in open(os.path.join(RD, "wins810", K + ".txt")).read().split():
            p, src = site_scene(K, w); b0 = os.path.join(H, "e42w/n6f", w, "scene.json")
            if not (os.path.exists(p) and os.path.exists(b0)): L.append(dict(win=w, src=src, err="no scene")); continue
            try:
                objs, hands = scan_window(json.load(open(b0)), json.load(open(p)))
                L.append(dict(win=w, src=src, scene=p, objs=objs, hands=hands))
            except Exception as e: L.append(dict(win=w, src=src, err=repr(e)[:200]))
        open(o + ".tmp", "w").write("".join(json.dumps(x, ensure_ascii=False, default=lambda v: v.item()) + "\n" for x in L)); os.rename(o + ".tmp", o)

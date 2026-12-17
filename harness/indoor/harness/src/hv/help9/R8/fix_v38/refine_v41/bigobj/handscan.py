"""handscan.py OUTDIR KEY...: wearer grips per frame. new = drawn now (max size >= 0.12, renderer cut) but not drawn in the auto (n6f) scene on that frame;
 det = detached: forearm missing/hidden/off screen, or grip centre > 0.2 m from the nearer forearm end. Hit frames = new & det & on screen."""
import os, sys, json, numpy as np, bigscan as B, tvscan
def scan(a, b):
    A = {o["id"]: o for o in a["objects"]}; F = {f["frame"]: f for f in b["frames"]}; out = []
    for side in "LR":
        g = next((o for o in b["objects"] if o["id"] == "wearer_grip_" + side), None)
        if g is None or not g.get("boxes"): continue
        g0 = A.get(g["id"]); gb0 = {x["frame"]: x for x in (g0 or {}).get("boxes", [])}
        fa = next((o for o in b["objects"] if o["id"] == "wearer_forearm_" + side), None); fb = {x["frame"]: x for x in (fa or {}).get("boxes", [])}
        nnew = 0; hit = []
        for x in g["boxes"]:
            f = x["frame"]
            if f not in F or B.hidden(g, f) or max(x["size"]) < 0.12: continue
            if f in gb0 and max(gb0[f]["size"]) >= 0.12 and not B.hidden(g0, f): continue
            if B.proj(F[f], B.corners(x)) is None: continue
            nnew += 1; c = np.array(x["center"])
            if f in fb and not B.hidden(fa, f) and B.proj(F[f], B.corners(fb[f])) is not None:
                y = fb[f]; Rm = np.array(y["R"]); L = y["size"][0] / 2
                gap = min(np.linalg.norm(c - (np.array(y["center"]) + s_ * L * Rm[:, 0])) for s_ in (-1, 1))
            else: gap = 9.0
            if gap > 0.2: hit.append(f)
        out.append(dict(id=g["id"], new=nnew, hit=len(hit), frames=hit))
    return out
if __name__ == "__main__":
    od = sys.argv[1]; os.makedirs(od, exist_ok=True)
    for K in sys.argv[2:]:
        o = os.path.join(od, K + ".jsonl")
        if os.path.exists(o): continue
        L = []
        for w in open(os.path.join(tvscan.RD, "wins810", K + ".txt")).read().split():
            p, src = B.site_scene(K, w); b0 = os.path.join(B.H, "e42w/n6f", w, "scene.json")
            try: L.append(dict(win=w, src=src, scene=p, hands=scan(json.load(open(b0)), json.load(open(p)))))
            except Exception as e: L.append(dict(win=w, src=src, err=repr(e)[:200]))
        open(o + ".tmp", "w").write("".join(json.dumps(x, default=lambda v: v.item()) + "\n" for x in L)); os.rename(o + ".tmp", o)

"""wob.py OUT  (read-only scan) person near/far wobble over all full_v40 finals (fallback: n6f scene). Per window, per non-wearer
person track: world pelvis-box centre p(f). bounce = frames f where |p(f+15)-p(f)| > .4 m and |p(f+30)-p(f)| < .2 m (out and back in 2 s);
radial = displacement over 1 s > .5 m with >= 70 % along the camera ray. Also person_h_m per track."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import json, sys, os, glob, numpy as np
from multiprocessing import Pool
R = (V2B_HV + "/help9/R8/fix_v38/full_v40/run"); N = (V2B_HV + "/e42w/n6f")
def one(w):
    p = f"{R}/{w}/final.json"; src = "new"
    if not os.path.exists(p): p = f"{N}/{w}/scene.json"; src = "old"
    try: s = json.load(open(p))
    except Exception: return dict(w=w, err=1)
    cam = {int(f["frame"]): np.array(f["c2w"], float)[:3, 3] for f in s["frames"]}; out = dict(w=w, src=src, tr=[])
    for o in s["objects"]:
        if not o.get("poses") or o.get("wearer") or o.get("is_observer"): continue
        hid = set(o.get("hide_frames") or [])
        B = {b["frame"]: np.array(b["center"], float) for b in o.get("boxes", []) if b.get("frame", -1) in cam and b["frame"] not in hid}
        if len(B) < 31: continue
        nb = nr = 0; fb = []
        for f in sorted(B):
            if f + 15 in B:
                d1 = B[f + 15] - B[f]; n1 = float(np.linalg.norm(d1))
                if n1 > .5:
                    ray = B[f] - cam[f]; ray /= np.linalg.norm(ray) + 1e-9
                    if abs(float(d1 @ ray)) >= .7 * n1: nr += 1
                if f + 30 in B and n1 > .4 and np.linalg.norm(B[f + 30] - B[f]) < .2: nb += 1; fb.append(f)
        ev = 0; last = -99
        for f in fb:
            if f - last > 30: ev += 1
            last = f
        out["tr"].append(dict(id=o["id"], n=len(B), h=o.get("person_h_m"), bounce=ev, radial=nr))
    return out
if __name__ == "__main__":
    ws = sorted(os.listdir(N)); ws = [w for w in ws if w.startswith("nym_") and os.path.isdir(f"{N}/{w}")]
    with Pool(16) as P, open(sys.argv[1], "w") as F:
        for r in P.imap_unordered(one, ws, chunksize=8): F.write(json.dumps(r) + "\n")
    print("done", len(ws))

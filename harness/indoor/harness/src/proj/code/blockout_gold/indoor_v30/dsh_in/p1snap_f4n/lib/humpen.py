"""shared human metrics (p1_eval row + L6 W225 gate): person-frames floating / penetrating static furniture"""
import re, numpy as np, cv2
from tcommon import jload
SEAT = re.compile(r"seat|sofa|chair|stool|bench|bed|couch|armchair", re.I)
def corners(p):
    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float) / 2
    g = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float); return c + (g * s) @ R.T
def hum_s(s):
    H = [x for x in s["objects"] if x.get("kind") == "human"]
    fl = []
    for x in s["objects"]:
        if x.get("category") == "floor" and "poly" in x:
            q = np.asarray(x["poly"], float); fl.append((q[:, :2].astype(np.float32).reshape(-1, 1, 2), float(q[:, 2].mean())))
    st = []
    for x in s["objects"]:
        if x.get("kind") != "static" or SEAT.search(str(x.get("category", "")) + " " + str(x.get("id", ""))): continue
        ps = x.get("parts") or x.get("boxes") or []
        if not ps: continue
        try: P = np.concatenate([corners(p) for p in ps])
        except Exception: continue
        lo, hi = P.min(0), P.max(0)
        if np.prod(hi - lo) > 8: continue      # rooms / big structural pieces
        st.append((lo, hi, [(np.asarray(p["center"], float), np.asarray(p.get("R", np.eye(3)), float), np.asarray(p["size"], float) / 2) for p in ps]))
    nf = nfl = npen = npo = 0
    GR = np.stack(np.meshgrid(*[np.linspace(-0.4, 0.4, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for h in H:
        for b in h.get("boxes", []):
            c = np.asarray(b["center"], float); sz = np.asarray(b["size"], float); nf += 1
            bot = c[2] - sz[2] / 2
            if fl:
                inside = [z for poly, z in fl if cv2.pointPolygonTest(poly, (float(c[0]), float(c[1])), False) >= 0 and z < bot + 0.5]
                zf = max(inside) if inside else None
                if zf is not None and bot - zf > 0.10: nfl += 1
            lo = c - sz * 0.4; hi = c + sz * 0.4; vh = np.prod(hi - lo)
            hitA = hitO = False; Q = c + GR * sz
            for a, bb, obb in st:
                ov = np.minimum(hi, bb) - np.maximum(lo, a)
                if np.all(ov > 0) and np.prod(ov) > 0.2 * vh:
                    hitA = True
                    inside = np.zeros(len(Q), bool)
                    for pc, R, hs in obb: inside |= np.all(np.abs((Q - pc) @ R) < hs, 1)
                    if inside.mean() > 0.2: hitO = True; break
            npen += hitA; npo += hitO
    # g round: 'penetrating' = >= 20 % of the person's core box (80 %) inside the object's own oriented part boxes (the old axis-aligned
    # envelope of the whole object counted a person standing beside a diagonal kitchen counter: ego_kitchen 233 frames, 0 with oriented parts)
    return dict(n=len(H), person_frames=nf, floating=nfl, penetrating=npo, penetrating_aabb=npen)
def hum(path): return hum_s(jload(path))

"""W309 WALL_SEEN_THROUGH (EgoBody, p1_l6 lane after W303).  In ego_foodlab white wall slabs stand across the
lounge (f4 / k7 both), the photos show open floor there.  The P1 shell takes them from the scan mesh / W221 hole fill; the HoloLens2 long-throw
depth of the same recording looks THROUGH them (its rays end metres behind the slab).
detector: every wall part (thin box, >= 0.5 m x 0.5 m) is sampled on a 10 cm grid over its mid-plane; each sample is projected into every
  HoloLens depth frame (W300 alignment T from base/holofill.npz, rig2world, LUT rays): 'seen' when the measured depth is within 8 cm of the
  sample, 'through' when the measured depth is > 15 cm beyond it.  A sample is see-through when through >= 3 and through >= 3 x seen.
  Flag the part when >= 25 % of its observed samples (>= 20) are see-through, or >= 3 adjacent 10 cm columns are (>= 60 % of >= 3 observed
  samples each: a doorway / gap).  Walls and thin structure (other_structure / column / partition parts <= 60 cm thick).
fix: along the part's horizontal axis, 10 cm columns whose samples are >= 60 % see-through are removed; the remaining runs (>= 30 cm) stay as
  separate slabs (same height / thickness); nothing left -> the part is dropped (the wall object goes when it has no parts).  W200 closure
  walls (inferred footprint + height) are cut the same way; one that is >= 50 % see-through is dropped whole (the closure guess is wrong).
Votes are computed once per scene (depth frames cached in base/holo/depth_cache.npz).  Not used where HoloLens data is missing (non-EgoBody).
"""
import os, re, numpy as np
STRUCT = ("wall", "other_structure", "column", "partition")
from scipy.spatial import cKDTree


def _depth_cache(sid):
    import p1_holo as HOLO
    from tcommon import sd
    hd = f"{sd(sid)}/holo"; cp = f"{hd}/depth_cache.npz"
    lut, r2c, rw = HOLO.depth_frames(hd)
    if os.path.exists(cp):
        z = np.load(cp); return lut, r2c, rw, z["ts"], z["d"]
    T, pvts, _ = HOLO.fit_T(sid, hd); good = pvts[pvts > 0]; t0, t1 = good.min() - 3_000_000, good.max() + 3_000_000
    dts = [t for t in rw if t0 <= t <= t1]; ts, D = [], []
    for t, d, ab in HOLO.iter_depth(hd, dts): ts.append(t); D.append(d)
    ts = np.array(ts, np.int64); D = np.stack(D).astype(np.uint16); np.savez_compressed(cp, ts=ts, d=D); return lut, r2c, rw, ts, D


def _poly_box(x):
    """W200 closure wall (4-point footprint 'poly' + height) -> equivalent box part (center, size [long, thin, height], R)"""
    P = np.asarray(x["poly"], float)
    if len(P) != 4: return None
    xy = P[:, :2]; e = [xy[(i + 1) % 4] - xy[i] for i in range(4)]; k = int(np.argmax([np.linalg.norm(v) for v in e]))
    ux = e[k] / max(np.linalg.norm(e[k]), 1e-9); uy = np.array([-ux[1], ux[0]]); q = (xy - xy.mean(0)) @ np.c_[ux, uy]
    lo, hi = q.min(0), q.max(0); c2 = xy.mean(0) + np.c_[ux, uy] @ ((lo + hi) / 2); H = float(x.get("height", 2.6)); z0 = float(np.median(P[:, 2]))
    R = np.eye(3); R[:2, 0] = ux; R[:2, 1] = uy
    return dict(center=[c2[0], c2[1], z0 + H / 2], size=[float(hi[0] - lo[0]), float(max(hi[1] - lo[1], 0.02)), H], R=R.tolist(), _z0=z0)


def wall_parts(sc):
    out = []
    for x in sc["objects"]:
        if x.get("category") == "wall" and x.get("poly") and not x.get("parts"):     # W200 closure walls (footprint + height)
            b = _poly_box(x)
            if b is not None and b["size"][0] >= 0.4: out.append((x["id"], -1, b, 1, [0, 2]))
            continue
        if x.get("category") not in STRUCT and not re.search(r"(^|_)(wall|column|pillar|partition)", x["id"]): continue
        for j, b in enumerate(x.get("parts") or []):
            if "size" not in b: continue
            s = np.asarray(b["size"], float); R = np.asarray(b.get("R", np.eye(3)), float); ax = int(np.argmin(s)); o = [a for a in range(3) if a != ax]
            if s[ax] > 0.6 or min(s[o]) < 0.4: continue
            out.append((x["id"], j, b, ax, o))
    return out


class Votes:
    def __init__(self, sid, step=0.10):
        from tcommon import sd
        self.ok = os.path.exists(f"{sd(sid)}/holofill.npz") and os.path.exists(f"{sd(sid)}/holo")
        if not self.ok: return
        self.T = np.load(f"{sd(sid)}/holofill.npz")["T"]; self.lut, r2c, self.rw, self.ts, self.D = _depth_cache(sid)
        self.c2r = np.linalg.inv(r2c); self.lt = cKDTree(self.lut / np.linalg.norm(self.lut, axis=1, keepdims=True)); self.step = step

    def part(self, b, ax, o):
        """-> (local coords (n, 2) along o[h], o[v]; seen; through) for the 10 cm mid-plane samples of one wall part"""
        c = np.asarray(b["center"], float); R = np.asarray(b.get("R", np.eye(3)), float); s = np.asarray(b["size"], float)
        h, v = (o if abs(R[2, o[1]]) >= abs(R[2, o[0]]) else o[::-1])
        uh = np.arange(-s[h] / 2 + self.step / 2, s[h] / 2, self.step); uv = np.arange(-s[v] / 2 + self.step / 2, s[v] / 2, self.step)
        G = np.array([(a, b_) for a in uh for b_ in uv]); X = c + G[:, :1] * R[:, h] + G[:, 1:] * R[:, v]
        seen = np.zeros(len(X), np.int32); thr = np.zeros(len(X), np.int32); H, W = self.D.shape[1:]
        for t, d in zip(self.ts, self.D):
            if t not in self.rw: continue
            W2 = np.linalg.inv(self.T @ self.rw[t] @ self.c2r); pc = X @ W2[:3, :3].T + W2[:3, 3]; r = np.linalg.norm(pc, axis=1)
            ok = (r > 0.3) & (r < 6.0)
            if not ok.any(): continue
            ii = np.nonzero(ok)[0]; dist, pix = self.lt.query(pc[ii] / r[ii, None], distance_upper_bound=0.004); f = np.isfinite(dist); ii, pix = ii[f], pix[f]
            dm = d.ravel()[pix].astype(np.float32) / 1000.0; vld = (dm > 0.3) & (dm < 7.0)
            seen[ii[vld & (np.abs(dm - r[ii]) < 0.08)]] += 1; thr[ii[vld & (dm > r[ii] + 0.15)]] += 1
        return G, seen, thr, h


def detect(sc, VT, frac=0.25, min_seen=20):
    if not VT.ok: return []
    out = []
    for wid, j, b, ax, o in wall_parts(sc):
        G, seen, thr, h = VT.part(b, ax, o); obs = (seen + thr) > 0; st = (thr >= 3) & (thr >= 3 * seen)
        u = G[:, 0]; cols = np.unique(u); bad = np.array([((u == c) & obs).sum() >= 3 and st[(u == c) & obs].mean() >= 0.6 for c in cols])
        run = max((len(r) for r in "".join("1" if v else "0" for v in bad).split("0")), default=0)
        if obs.sum() >= min_seen and (st[obs].mean() >= frac or run >= 3):
            out.append(dict(id=wid, part=j, n=int(obs.sum()), through=round(float(st[obs].mean()), 2), G=G[:, 0].round(3).tolist(), st=st.astype(int).tolist(), h=int(h)))
    return out


def fix(sc, items, col_frac=0.6, min_run=0.30, step=0.10):
    byid = {x["id"]: x for x in sc["objects"]}; n = 0; drop_obj = set(); edits = {}
    for it in items: edits.setdefault(it["id"], []).append(it)
    for wid, its in edits.items():
        x = byid.get(wid)
        if x is None: continue
        if any(i["part"] == -1 for i in its):          # poly closure wall: kept runs -> separate poly walls
            it = its[0]; b = _poly_box(x); u = np.array(it["G"]); st = np.array(it["st"], bool); cols = np.unique(u)
            bad = np.array([st[u == cc].mean() >= col_frac for cc in cols]); c = np.asarray(b["center"], float); R = np.asarray(b["R"], float); s = np.asarray(b["size"], float)
            runs = []; k = 0
            while k < len(cols):
                if bad[k]: k += 1; continue
                k0 = k
                while k < len(cols) and not bad[k]: k += 1
                a0 = -s[0] / 2 if k0 == 0 else cols[k0] - step / 2; a1 = s[0] / 2 if k == len(cols) else cols[k - 1] + step / 2
                if a1 - a0 >= min_run: runs.append((a0, a1))
            if x.get("inferred") and it["through"] >= 0.5: runs = []      # an inferred closure wall mostly seen through: the closure guess is wrong
            for r_, (a0, a1) in enumerate(runs):
                y = dict(x); y["id"] = f"{wid}_s{r_}"
                y["poly"] = [[float(v[0]), float(v[1]), b["_z0"]] for v in (c[:2] + R[:2, 0] * aa + R[:2, 1] * bb for aa, bb in ((a0, -s[1] / 2), (a1, -s[1] / 2), (a1, s[1] / 2), (a0, s[1] / 2)))]
                y["fixed_by"] = [dict(det="W309")]; sc["objects"].append(y)
            drop_obj.add(wid); n += 1; continue
        newp = []
        for j, b in enumerate(x["parts"]):
            it = next((i for i in its if i["part"] == j), None)
            if it is None: newp.append(b); continue
            u = np.array(it["G"]); st = np.array(it["st"], bool); cols = np.unique(u); bad = np.array([st[u == cc].mean() >= col_frac for cc in cols])
            c = np.asarray(b["center"], float); R = np.asarray(b.get("R", np.eye(3)), float); s = np.asarray(b["size"], float); h = it["h"]
            k = 0
            while k < len(cols):
                if bad[k]: k += 1; continue
                k0 = k
                while k < len(cols) and not bad[k]: k += 1
                a0, a1 = cols[k0] - step / 2, cols[k - 1] + step / 2
                if k0 == 0: a0 = -s[h] / 2
                if k == len(cols): a1 = s[h] / 2
                if a1 - a0 >= min_run:
                    nb = dict(b); ss = s.copy(); ss[h] = a1 - a0; nb["size"] = ss.tolist(); nb["center"] = (c + R[:, h] * (a0 + a1) / 2).tolist(); newp.append(nb)
            n += 1
        x["parts"] = newp
        if not newp: drop_obj.add(wid)
        elif x.get("boxes"):
            C = []
            for p in newp:
                cc = np.asarray(p["center"], float); RR = np.asarray(p.get("R", np.eye(3)), float); ss = np.asarray(p["size"], float) / 2
                C += [cc + RR @ (ss * np.array([a, b_, d])) for a in (-1, 1) for b_ in (-1, 1) for d in (-1, 1)]
            C = np.array(C); x["boxes"][0].update(center=((C.min(0) + C.max(0)) / 2).tolist(), size=(C.max(0) - C.min(0)).tolist(), R=np.eye(3).tolist())
        if isinstance(x.get("fixed_by", []), list): x.setdefault("fixed_by", []).append(dict(det="W309"))
    sc["objects"] = [x for x in sc["objects"] if x["id"] not in drop_obj]
    return n

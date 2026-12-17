"""W235 OBJ_MERGED_ON_SUPPORT (local_p1: LaMAR "desk and monitor merged into one block", desk rows + monitors as one block).
detect (EgoBody / LaMAR, estimated static objects): the scan triangles (not floor / wall / ceiling plane) inside the object's own parts (+3 cm);
  its TOP support level = the highest 2 cm level of horizontal triangles with >= 0.06 m2, >= 15 cm above the floor (desk / counter / seat top);
  scan surface standing above that level + 7.5 cm INSIDE the level footprint eroded by 6 cm (edge material = chair back, cabinet side, not
  counted) with an area > the maximum of the same measure over the 10 EgoBody / LaMAR dev golds in the object's class group (W227 groups;
  python p1_w235.py --cal; e.g. table 0.002, display 0.092, shelf 0.099 m2) + 0.005 m2 -> finding.
fix: at the source the mesh-route L3 (p1_l3m.py) cuts every support level (pieces standing inside the top = own objects, 3-view VLM pair class);
  in L6 the flagged object is regenerated from its own scan voxels by p1_regen.py with the cut (lower part keeps the class, every connected piece
  above the level inside the footprint becomes its own object, class other_object for L5 (no VLM in L6)).
usage: --cal | import detect(scene, sid)"""
import sys, os, json, numpy as np, cv2
from tcommon import *
CALF = f"{OUT}/_goldfp/w235_cal.json"; DS_ON = ("egobody", "lamar"); STRUCT = ("floor", "ceiling", "wall", "door", "window", "stairs", "person", "column")
_M = {}


def scan(sid):
    if sid not in _M:
        V, F = load_mesh(sid, aug=False); lab = np.load(f"{sd(sid)}/struct_trilabel.npy"); c = V[F].mean(1); n, a = tri_normals(V, F)
        fz = jload(f"{sd(sid)}/structure.json")["info"]["floor_z"]; m = (lab == 0) & (c[:, 2] > fz + 0.03)
        _M[sid] = (c[m], np.abs(n[m, 2]) > 0.9, a[m], fz)
    return _M[sid]


def parts(x): return x.get("parts") or x.get("boxes") or []


def measure(x, C, up, A, fz, cell=0.03):
    inside = np.zeros(len(C), bool)
    for p in parts(x):
        c = np.asarray(p["center"], float); h = np.asarray(p.get("size", p.get("size_xyz")), float) / 2 + 0.03; R = np.asarray(p.get("R", np.eye(3)), float)
        lo_, hi_ = c - np.abs(R) @ h, c + np.abs(R) @ h; pre = np.all((C >= lo_) & (C <= hi_), 1)
        if pre.any(): idx = np.nonzero(pre)[0]; inside[idx[np.all(np.abs((C[idx] - c) @ R) <= h, 1)]] = True
    if inside.sum() < 30: return None
    Ci, ui, ai = C[inside], up[inside], A[inside]; z = Ci[ui, 2]; w = ai[ui]
    if not len(z): return None
    hb = np.floor((z - fz) / 0.02).astype(int); hb[hb < 0] = 0; h = np.bincount(hb, weights=w)
    lv = [b for b in range(len(h)) if h[b] >= 0.06 and fz + (b + 0.5) * 0.02 >= fz + 0.15]
    if not lv: return None
    zb = fz + (max(lv) + 0.5) * 0.02; F_ = Ci[ui][np.abs(z - zb) < 0.025][:, :2]; lo = F_.min(0) - 0.1
    ij = np.floor((F_ - lo) / cell).astype(int); shp = ij.max(0) + 4; m = np.zeros(shp, np.uint8); m[ij[:, 0], ij[:, 1]] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); e = cv2.erode(m, np.ones((5, 5), np.uint8))
    ab = Ci[:, 2] > zb + 0.075; q = np.floor((Ci[ab, :2] - lo) / cell).astype(int); ok = np.all((q >= 0) & (q < shp), 1)
    hit = np.zeros(ab.sum(), bool); hit[ok] = e[q[ok, 0], q[ok, 1]] > 0
    return dict(level=round(float(zb), 3), above_m2=round(float(ai[ab][hit].sum()), 4), fp=[(np.argwhere(e > 0) * cell + lo + cell / 2).round(3).tolist()][0][:4000])


def objs(s):
    return [x for x in s["objects"] if x.get("kind") == "static" and str(x.get("category", "")).lower() not in STRUCT and not x["id"].startswith(("adt_", "smpl"))]


def calibrate():
    import p1_w227 as W7
    keys = [l.strip() for l in open(f"{OUT}/_dev20.txt") if l.strip() and ds_of(l.strip()) in DS_ON]; mx = {}; where = {}
    for k in keys:
        C, up, A, fz = scan(k)
        for x in objs(jload(gold_scene(k))):
            r = measure(x, C, up, A, fz)
            if not r: continue
            for g in W7.groups_of(x.get("category")):
                if r["above_m2"] >= mx.get(g, -1): mx[g], where[g] = r["above_m2"], f"{k}:{x['id']}:{x.get('category')}"
        _M.pop(k, None)
    dflt = max([v for g, v in mx.items() if g != "other"] or [0.0])
    out = dict(max_above_m2={g: round(v + 0.005, 4) for g, v in mx.items()}, default=round(dflt + 0.005, 4), where=where, keys=keys,
               note="per W227 class group: gold maximum + 0.005 m2; groups without a gold object use the largest non-'other' group maximum")
    jdump(out, CALF); return out


def thr(): return jload(CALF) if os.path.exists(CALF) else calibrate()


def t_of(cat):
    import p1_w227 as W7
    t = thr(); return max(t["max_above_m2"].get(g, t["default"]) for g in W7.groups_of(cat))


def detect(s, sid):
    if ds_of(sid) not in DS_ON: return []
    C, up, A, fz = scan(sid); out = []
    for x in objs(s):
        r = measure(x, C, up, A, fz)
        if r and r["above_m2"] > t_of(x.get("category")): out.append(dict(id=x["id"], category=x.get("category"), level=r["level"], above_m2=r["above_m2"], fp=r["fp"]))
    return out


if __name__ == "__main__":
    if "--cal" in sys.argv: print(calibrate())
    else:
        for f in sys.argv[2:]: print(f, [(i["id"], i["above_m2"]) for i in detect(jload(f), sys.argv[1])])

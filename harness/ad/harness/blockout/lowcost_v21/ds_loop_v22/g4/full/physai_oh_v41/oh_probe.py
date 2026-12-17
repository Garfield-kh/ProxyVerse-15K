#!/usr/bin/env python3
"""oh_probe.py SCENE KEY OUTDIR [--nocrop] (extra floating structures above the road surface in physai_oh_v41)
Candidates (rules, no large model):
  Group G: r22_gantry gantries (crossbeam + signs with the same gantry number gt_N_*/ge2_N_* are merged into one group);
  P items: among other objects that are not trees/poles/lights/vehicles/people, a single part (or the whole poly) has bottom height above ground >=3 m, lateral size >=3 m, footprint distance from trajectory <=15 m (v3; v1/v2 used <=3 m), and no other part in the same object supports it (a board/beam/bridge deck spanning the road or floating at the roadside).
Ground = camera height - LiDAR-estimated camera height above ground. Z-buffer together with all non-ground objects (every FSTEP frames, 960x540); consider only pixels where this candidate is the nearest surface,
count the photo segmentation fractions (sky/building wall/pole sign/vegetation...); select the 2 crops (red box) with the most visibility and separated by >=10 frames. Only run in daytime (median brightness of the upper half of the photo >=70).
Output OUTDIR/cand.json, OUTDIR/crop/*.jpg"""
import json, os, sys, glob, re, copy, numpy as np, cv2
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_wall_v40')
sys.path.insert(0, D); import pwall_fix_final as PW
from shapely.geometry import MultiPoint, LineString
from scipy.spatial import cKDTree
FSTEP = int(os.environ.get("OH_FSTEP", 3)); DL = float(os.environ.get("OH_DL", 15)); MINPX = int(os.environ.get("OH_MINPX", 150))
FLAT = ("terrain", "road", "ground", "sidewalk", "marking", "curb", "crosswalk", "lane", "parking", "grass")
SKIP = FLAT + ("tree", "shrub", "bare tree", "pole", "traffic light", "street lamp", "person", "car", "vehicle", "truck", "bus",
               "rider_vehicle", "bicycle", "motorcycle", "hedge", "trailer", "train", "tram")
SEGG = {"sky": (10,), "bw": (2, 3), "fence": (4,), "signpole": (5, 6, 7), "veg": (8,), "veh": (13, 14, 15, 16, 17, 18), "flat": (0, 1, 9), "person": (11, 12)}
GRE = re.compile(r"^(gt|ge2)_(\d+)_")
def is_r22(o): return "r22_gantry" in json.dumps(o.get("provenance"))
def corners(o, parts=None):
    if o.get("parts"):
        ps = [p for p in (parts if parts is not None else o["parts"]) if p.get("center") is not None and p.get("size") is not None]
        return np.concatenate([PW.part_corners(p) for p in ps]) if ps else None
    P = np.asarray(o["poly"], float); z0 = P[:, 2].min() if P.shape[1] > 2 else 0.; z1 = z0 + float(o.get("height") or 0)
    return np.vstack([np.c_[P[:, :2], np.full(len(P), z0)], np.c_[P[:, :2], np.full(len(P), z1)]])
def ground(S, key):
    P = np.load(f"{PW.ST}/{key}/materials/points.npz")["P"]; CAM = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]])
    kd = cKDTree(P[:, :2]); h = []
    for c in CAM[::5]:
        z = P[kd.query_ball_point(c[:2], 4.0), 2]; z = z[z < c[2] - 0.5]
        if len(z) > 20: h.append(c[2] - np.median(z))
    return CAM, (float(np.median(h)) if h else 1.5)
def main(sin, key, out, nocrop=False):
    S = json.load(open(sin)); st = f"{PW.ST}/{key}/materials"; os.makedirs(out + "/crop", exist_ok=True)
    br = []
    for fp in sorted(glob.glob(st + "/frames_all/*.jpg"))[::25]:
        im = cv2.imread(fp, 0)
        if im is not None: br.append(float(np.median(im[: im.shape[0] // 2])))
    day = bool(br) and float(np.median(br)) >= 70
    CAM, camh = ground(S, key); L = LineString(CAM[:, :2])
    def rel(C):
        d = np.sqrt(((C[:, :2].mean(0)[None] - CAM[:, :2]) ** 2).sum(1)); i = int(d.argmin()); g = CAM[i, 2] - camh
        h = MultiPoint([tuple(q) for q in C[:, :2]]).convex_hull
        return float(C[:, 2].min() - g), float(C[:, 2].max() - g), float(h.distance(L)), bool(h.intersects(L)), float(d.min())
    # Split objects: each candidate part becomes a separate pseudo-object
    allo = []; cand = []; groups = {}
    for oi, o in enumerate(S["objects"]):
        cat = str(o.get("category")).lower()
        if not (o.get("poly") or o.get("parts")) or cat in FLAT: continue
        if is_r22(o):
            m = GRE.match(o["id"]); gid = f"{m.group(1)}_{m.group(2)}" if m else o["id"]
            if gid not in groups:
                groups[gid] = len(cand); cand.append(dict(kind="G", gid=gid, members=[], cat="gantry"))
            ci = groups[gid]; cand[ci]["members"].append(dict(oi=oi, id=o["id"], part=None))
            if cat in ("traffic light", "signal") or "head" in o["id"]: cand[ci]["heads"] = True
            if o.get("parts"):
                bp = [p for p in o["parts"] if not str(p.get("role", "")).startswith("post")]; pp = [p for p in o["parts"] if str(p.get("role", "")).startswith("post")]
                if bp: allo.append((dict(o, parts=bp), ci))
                if pp: allo.append((dict(o, parts=pp, id=o["id"] + "#posts"), -1))
            else: allo.append((o, ci))
            continue
        if cat in SKIP: allo.append((o, -1)); continue
        if o.get("parts"):
            rest = []; PC = [corners(o, [p]) for p in o["parts"]]
            HU = [MultiPoint([tuple(q) for q in C[:, :2]]).convex_hull if C is not None else None for C in PC]
            def supported(j):
                # Another part in the same object supports it (footprint overlap >=30%, top reaches within 0.5 m of its bottom, and bottom is lower) -> not a floating part (e.g. upper floor of a building)
                C = PC[j]; z0 = C[:, 2].min(); h = HU[j]
                if h is None or h.area < 1e-6: return False
                for i, C2 in enumerate(PC):
                    if i == j or C2 is None or HU[i] is None: continue
                    if C2[:, 2].min() < z0 - 0.3 and C2[:, 2].max() >= z0 - 0.5 and HU[i].intersection(h).area >= 0.3 * h.area: return True
                return False
            for j, p in enumerate(o["parts"]):
                C = PC[j]
                if C is None: rest.append(p); continue
                z0, z1, dl, x, dm = rel(C); ext = float(max(np.ptp(C[:, 0]), np.ptp(C[:, 1])))
                if z0 >= 3.0 and ext >= 3.0 and dl <= DL and dm <= 80 and not supported(j):
                    ci = len(cand); cand.append(dict(kind="P", id=o["id"], oi=oi, part=j, cat=cat, bot=round(z0, 1), top=round(z1, 1), ext=round(ext, 1), cross=x,
                                                     prov=str(o.get("provenance"))[:80]))
                    allo.append(({"id": o["id"] + f"#p{j}", "category": cat, "parts": [p]}, ci))
                else: rest.append(p)
            if rest: allo.append((dict(o, parts=rest), -1))
        else:
            C = corners(o); z0, z1, dl, x, dm = rel(C); ext = float(max(np.ptp(C[:, 0]), np.ptp(C[:, 1])))
            if z0 >= 3.0 and ext >= 3.0 and dl <= DL and dm <= 80:
                ci = len(cand); cand.append(dict(kind="P", id=o["id"], oi=oi, part=None, cat=cat, bot=round(z0, 1), top=round(z1, 1), ext=round(ext, 1), cross=x, prov=str(o.get("provenance"))[:80]))
                allo.append((o, ci))
            else: allo.append((o, -1))
    for c in cand:
        if c["kind"] == "G":
            CC = []
            for m in c["members"]:
                o = S["objects"][m["oi"]]
                if o.get("parts"):
                    bp = [p for p in o["parts"] if not str(p.get("role", "")).startswith("post")]
                    if bp: CC.append(corners(o, bp))
                else: CC.append(corners(o))
            C = np.concatenate([q for q in CC if q is not None]); z0, z1, dl, x, dm = rel(C)
            c.update(bot=round(z0, 1), top=round(z1, 1), cross=x, dl=round(dl, 1), span=S["objects"][c["members"][0]["oi"]]["provenance"].get("r22_gantry") if isinstance(S["objects"][c["members"][0]["oi"]].get("provenance"), dict) else None)
    res = dict(key=key, day=day, camh=round(camh, 2), src=sin, n_frames=len(S["frames"]), cands=cand)
    if not cand or not day:
        json.dump(res, open(out + "/cand.json", "w"), ensure_ascii=False, indent=1); print(key, "skip", len(cand), day); return
    objs = [a for a, _ in allo]; amap = np.array([ci for _, ci in allo] + [-1])
    W, H = 960, 540; NF = len(S["frames"]); NC = len(cand)
    PX = np.zeros((NC, NF), np.int32); HIST = np.zeros((NC, 20), np.int64); BB = {}
    for f in range(0, NF, FSTEP):
        sp = f"{st}/labels/seg/{f:05d}.png"
        if not os.path.exists(sp): continue
        ID, DZ, RX, RY, c2w = PW.zbuf(S, f, objs, W, H)
        ii = amap[np.where(ID >= 0, ID, len(objs))]; mo = (ii >= 0) & (DZ < 120)
        if not mo.any(): continue
        sg = cv2.imread(sp, -1)
        if sg.shape != (H, W): sg = cv2.resize(sg, (W, H), interpolation=cv2.INTER_NEAREST)
        sg = np.where(sg > 18, 19, sg)
        for ci in np.unique(ii[mo]):
            m = mo & (ii == ci); n = int(m.sum()); PX[ci, f] = n
            HIST[ci] += np.bincount(sg[m].ravel(), minlength=20)[:20]
            ys, xs = np.nonzero(m); BB[(int(ci), f)] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    for ci, c in enumerate(cand):
        tot = max(1, int(HIST[ci].sum())); c["seg"] = {g: round(float(sum(HIST[ci][j] for j in ids)) / tot, 3) for g, ids in SEGG.items()}
        c["pxtot"] = int(PX[ci].sum()); c["pxmax"] = int(PX[ci].max())
        order = [int(f) for f in np.argsort(-PX[ci]) if PX[ci, f] >= MINPX]; pick = []
        for f in order:
            if all(abs(f - p) >= 10 for p in pick): pick.append(f)
            if len(pick) == 3: break
        c["frames"] = pick; c["bbox"] = [BB[(ci, f)] for f in pick]
        if not nocrop:
            for j, f in enumerate(pick):
                im = cv2.imread(f"{st}/frames_all/{f:05d}.jpg")
                if im is None: continue
                sc = im.shape[1] / W; x0, y0, x1, y1 = [v * sc for v in c["bbox"][j]]
                bw, bh = x1 - x0, y1 - y0; mx = max(0.5 * bw, 160); my = max(0.8 * bh, 140)
                X0, Y0 = int(max(0, x0 - mx)), int(max(0, y0 - my)); X1, Y1 = int(min(im.shape[1], x1 + mx)), int(min(im.shape[0], y1 + my))
                cr = im[Y0:Y1, X0:X1].copy(); cv2.rectangle(cr, (int(x0 - X0), int(y0 - Y0)), (int(x1 - X0), int(y1 - Y0)), (0, 0, 255), 2)
                s2 = 768 / max(cr.shape[:2]); cr = cv2.resize(cr, None, fx=s2, fy=s2) if s2 < 1 else cr
                cv2.imwrite(f"{out}/crop/c{ci}__{f}.jpg", cr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    json.dump(res, open(out + "/cand.json.new", "w"), ensure_ascii=False, indent=1); os.replace(out + "/cand.json.new", out + "/cand.json")
    print(key, "cand", NC, [(c.get("gid") or c["id"], c["seg"]["sky"], c["pxtot"]) for c in cand])
if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3], "--nocrop" in sys.argv)

"""ghost_v42 tvscan4.py OUTDIR WINLIST [i n] : v4 of tvghost/tvscan.py (read-only), aimed at the v3 misses
('feet on the floor, body box larger than the panel'). Photo-side cue instead of the v3 'behind wall / off floor' requirement:
A frame of a person track is a T frame when, for some panel object (tv/screen/monitor/television/picture/painting/artwork/mirror; not window):
  (1) a SAM 'person' det (score>=0.4) of that frame lies >= 85% inside the panel's projected 2D box  (the photo person is ON the panel), and
  (2) that det supports this track: IoU(det, track box) >= 0.15 or the track's projected head (joint 15) lies inside the det box, and
  (3) the camera->pelvis ray (extended x3) or camera->head ray passes through the panel box (track is in line with the panel), and
  (4) the panel's projected box is not tiny (>= 1.5% of the image) and the panel faces the camera (det-in-panel test is meaningful).
Also counts v3-style 'beyond' frames (pelvis at/behind the panel face along the ray).
Writes per track: frames in view, T frames list, panel cats, real-support frames (a SAM person det with IoU>=0.3 that is NOT inside any panel)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import os, sys, json, numpy as np
sys.path.insert(0, (V2B_HV + "/help9/R8/fix_v38/refine_v41/tvghost")); from tvlib import parts_of, seg_box, corners, box2d, area, inter, iou
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from glib import *
PANEL4 = ("screen", "mirror", "picture", "tv", "monitor", "television", "painting", "artwork")
def scan(w):
    sc, src = site_scene(w)
    if not sc or not os.path.exists(sc): return [dict(win=w, err="noscene", src=src)]
    s = json.load(open(sc)); W, H = s.get("width", 640), s.get("height", 480); Fr = s["frames"]; nF = len(Fr)
    pan = [(o["id"], str(o["category"]).lower(), p, corners(p)) for o in s["objects"] if o.get("kind") != "human"
           and str(o.get("category", "")).lower() in PANEL4 for p in parts_of(o)]
    sam = sam_dets(w) or {}; out = []
    if not pan: return [dict(win=w, src=src, nopanel=1)]
    pbc = {}
    for o in people(s):
        hide = set(int(x) for x in (o.get("hide_frames") or []))
        vis, T, cats, real, beyond, front, hr = [], [], {}, [], [], [], []
        for k in sorted(o["poses"], key=int):
            f = int(k)
            if f >= nF or f in hide: continue
            J = np.asarray(o["poses"][k], float)[:, :3]; F = Fr[f]; cam = np.asarray(F["c2w"], float)[:3, 3]
            uv, z = cam_proj(F, J[[0, 15]])
            if not (z[0] > 0.1 and 0 <= uv[0, 0] < W and 0 <= uv[0, 1] < H): continue
            vis.append(f); b = box2d(F, J, W, H)
            if b is None: continue
            dets = [d for d in sam.get(f, []) if d["prompt"] == "person" and d["score"] >= 0.4]
            hit = None; inpan = set()
            for pid, cat, p, C in pan:
                kk = (f, pid, id(p))
                if kk not in pbc: pbc[kk] = box2d(F, C, W, H, 1)
                pb = pbc[kk]
                if pb is None or area(pb) < 0.015 * W * H: continue
                for di, d in enumerate(dets):
                    db = d["box"]
                    if inter(db, pb) / (area(db) + 1e-9) < 0.85: continue
                    inpan.add(di)
                    sup = iou(db, b) >= 0.15 or (z[1] > 0.1 and db[0] <= uv[1, 0] <= db[2] and db[1] <= uv[1, 1] <= db[3])
                    if not sup: continue
                    ray = seg_box(cam, cam + (J[0] - cam) * 3.0, p) or seg_box(cam, cam + (J[15] - cam) * 3.0, p)
                    if ray is None: continue
                    if hit is None:
                        hit = (pid, cat); dd = float(np.linalg.norm(J[0] - cam)); front.append(round(ray[0] * 3.0 * dd - dd, 2))
                        hr.append(round((b[3] - b[1]) / max(db[3] - db[1], 1.0), 2))
                    if ray[0] * 3.0 <= 1.0 + 0.05 / max(np.linalg.norm(J[0] - cam), 1e-3): beyond.append(f)
            if hit: T.append(f); cats[hit[1]] = cats.get(hit[1], 0) + 1
            if any(iou(d["box"], b) >= 0.3 for di, d in enumerate(dets) if di not in inpan): real.append(f)
        if vis: out.append(dict(win=w, src=src, id=o.get("id"), nvis=len(vis), vis=vis, T=T, nT=len(T), cats=cats,
                                real=len(real), real_f=real, beyond=len(set(beyond)),
                                front=float(np.median(front)) if front else None, hr=float(np.median(hr)) if hr else None))
    return out
if __name__ == "__main__":
    O = sys.argv[1]; wins = open(sys.argv[2]).read().split()
    i, n = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    os.makedirs(O, exist_ok=True); fo = open(f"{O}/part_{i:02d}.jsonl", "w")
    for j, w in enumerate(wins):
        if j % n != i: continue
        try: R_ = scan(w)
        except Exception as e: R_ = [dict(win=w, err=repr(e)[:200])]
        for r in R_: fo.write(json.dumps(r) + "\n")
        fo.flush()
    open(f"{O}/part_{i:02d}.done", "w").write("ok\n")



import json, os, sys, time
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sage_adapter as A
import rendering as RD

def canny(img, lo=20, hi=60):

    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5) if lo < 10 else (3, 3), 0)
    return cv2.Canny(g, lo, hi) > 0

def compare(ours, ref):
    if ours.sum() == 0:
        return dict(recall2=0.0, chamfer_px=999.0, band_iou=0.0)
    dt = cv2.distanceTransform((~ref).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d = dt[ours]
    k = np.ones((5, 5), np.uint8)
    a = cv2.dilate(ours.astype(np.uint8), k) > 0; b = cv2.dilate(ref.astype(np.uint8), k) > 0
    return dict(recall2=float((d <= 2.0).mean()), chamfer_px=float(np.median(d)), band_iou=float((a & b).sum() / max((a | b).sum(), 1)))

def main(out):
    t0 = time.time(); os.makedirs(out, exist_ok=True)
    sc = A.load_scene()
    meshes = [(it["V_world"], it["F"]) for it in sc["instances"]]
    G = RD.GTRenderer(meshes)
    rep = dict(glb=sc["checks"]["glb"], clips={})
    for c in range(A.n_clips()):
        cl = A.load_clip(c); cams = RD.cams_of(cl)
        bad = dict(cams, frames=[dict(K=f["K"], c2w=(np.array(f["c2w"]) @ A.FLIP_YZ).tolist()) for f in cams["frames"]])
        fr_list = list(range(0, cl["n_frames"], 10)) if c == 0 else list(range(0, cl["n_frames"], 40))
        rows = []
        for f in fr_list:
            rgb = cv2.imread(f"{cl['dir']}/rgb/{f:04d}.png")
            om_p = f"{cl['dir']}/original_mesh/{f:04d}.png"
            om = cv2.imread(om_p) if os.path.exists(om_p) else None
            d, idx, _ = G.frame(cams, f)
            e = RD.edges_from_idx_depth(idx, d)
            db, ib, _ = G.frame(bad, f)
            eb = RD.edges_from_idx_depth(ib, db)
            r = dict(frame=f, coverage=float((idx > 0).mean()))
            r["vs_rgb"] = compare(e, canny(rgb)); r["vs_rgb_wrong_convention"] = compare(eb, canny(rgb))
            if om is not None:
                r["vs_mesh"] = compare(e, canny(om, 6, 18)); r["vs_mesh_wrong_convention"] = compare(eb, canny(om, 6, 18))
            rows.append(r)
            if f in (0, 120, 230) or (c > 0 and f == fr_list[len(fr_list) // 2]):
                ov = rgb.copy(); ov[e] = (0, 0, 255)
                ov2 = (om if om is not None else rgb).copy(); ov2[e] = (0, 0, 255)
                cv2.imwrite(f"{out}/coord_clip{c:02d}_{f:04d}.jpg", np.concatenate([ov, ov2], 1))
        key = "vs_mesh" if c == 0 else "vs_rgb"
        summ = {}
        for k in ("vs_rgb", "vs_rgb_wrong_convention", "vs_mesh", "vs_mesh_wrong_convention"):
            v = [r[k] for r in rows if k in r]
            if v:
                summ[k] = {m: dict(median=float(np.median([x[m] for x in v])), worst=float(min(x[m] for x in v) if m != "chamfer_px" else max(x[m] for x in v)))
                           for m in ("recall2", "chamfer_px", "band_iou")}
        rep["clips"][f"clip_{c:02d}"] = dict(n_frames_checked=len(rows), flip_check_max_diff=cl["flip_check_max_diff"], summary=summ, frames=rows,
                                            gate_key=key)

    ok = rep["glb"]["ok"] and all(v["flip_check_max_diff"] < 1e-5 for v in rep["clips"].values())
    for v in rep["clips"].values():
        s = v["summary"]
        ok &= (s["vs_rgb"]["recall2"]["median"] >= 0.8 and s["vs_rgb"]["recall2"]["worst"] >= 0.75 and
               s["vs_rgb"]["chamfer_px"]["median"] <= 1.5 and
               s["vs_rgb"]["recall2"]["median"] - s["vs_rgb_wrong_convention"]["recall2"]["median"] >= 0.3)
    rep["pass"] = bool(ok); rep["seconds"] = time.time() - t0
    json.dump(rep, open(f"{out}/coord_check.json", "w"), indent=1)
    print(json.dumps({k: v["summary"] for k, v in rep["clips"].items()}, indent=1)); print("PASS" if ok else "FAIL", rep["seconds"])

if __name__ == "__main__":
    main(sys.argv[1])

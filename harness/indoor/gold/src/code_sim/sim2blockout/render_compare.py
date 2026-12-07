

import json, os, subprocess, sys, time
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sage_adapter as A
import rendering as RD
import v02_lib as L
import v02_render as VR
import tmpl_ext

FFMPEG = "ffmpeg"

PALETTE = {"floor": (0.55, 0.50, 0.45), "wall": (0.80, 0.80, 0.78), "ceiling": (0.92, 0.92, 0.92), "door": (0.55, 0.35, 0.20),
           "table": (0.85, 0.55, 0.20), "seat": (0.25, 0.55, 0.85), "cabinet": (0.60, 0.40, 0.70), "shelf": (0.70, 0.45, 0.75),
           "lamp": (0.95, 0.85, 0.30), "potted_plant": (0.30, 0.70, 0.30), "decor": (0.90, 0.40, 0.50), "book": (0.40, 0.75, 0.75),
           "cup": (0.95, 0.60, 0.60), "cushion": (0.35, 0.40, 0.90), "other_object": (0.65, 0.65, 0.35)}

def ffmpeg(pattern, out, fps, crf=20, gop=None):
    cmd = [FFMPEG, "-nostdin", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern, "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart"]
    if gop:
        cmd += ["-g", str(gop)]
    subprocess.run(cmd + [out], check=True)

def outline(rgb, idx, depth):
    e = RD.edges_from_idx_depth(idx, depth, rel=0.03)
    o = rgb.copy(); o[e] = (o[e] * 0.15).astype(np.uint8)
    return o

def label(img, txt):
    cv2.rectangle(img, (0, 0), (len(txt) * 8 + 8, 18), (0, 0, 0), -1)
    cv2.putText(img, txt, (4, 13), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return img

def main(out):
    T0 = time.time(); tmpl_ext.register()
    sc = json.load(open(f"{out}/scene.json")); ents = sc["entities"]
    src = {it["id"]: it for it in A.load_scene()["instances"]}

    meshes, owner = [], []
    for i, e in enumerate(ents):
        ids = [e["id"]] + ([e["id"] + "_frame"] if e["class"] == "door" and e["id"] + "_frame" in src else [])
        for k in ids:
            meshes.append((src[k]["V_world"], src[k]["F"])); owner.append(i)
    owner = np.array(owner)
    G = RD.GTRenderer(meshes)
    B = RD.BlockoutRenderer(sc)
    rd = f"{out}/render"; os.makedirs(f"{rd}/quad", exist_ok=True); os.makedirs(f"{rd}/videos", exist_ok=True)
    rendered = np.array([e.get("render_status", {}).get("status", "rendered") != "omitted" for e in ents])
    is_obj = np.array([e["layer"] == "object" for e in ents])
    times = {}

    t = time.time()
    cl = A.load_clip(0); cams = RD.cams_of(cl); n = cl["n_frames"]

    from render_styles2 import colors as _colors
    _cinst = _colors(sc)[1]; _orig = VR.ent_color
    VR.ent_color = lambda e: _cinst.get(e.get("id"), (0.7, 0.7, 0.7))
    res = RD.BlockoutRenderer(sc).frames(cams, range(n), shade=True)
    VR.ent_color = _orig
    rows = []
    for f in range(n):
        dg, ig, _ = G.frame(cams, f)
        eg = np.where(ig > 0, owner[np.maximum(ig - 1, 0)] + 1, 0)
        db, ib, rgb_b = res[f]
        ious = []
        for k in np.unique(eg[eg > 0]) - 1:
            if not is_obj[k] or not rendered[k]:
                continue
            mg = eg == k + 1
            if mg.sum() < 50:
                continue
            mb = ib == k + 1
            ious.append(float((mg & mb).sum() / (mg | mb).sum()))
        og = is_obj[np.maximum(eg - 1, 0)] & (eg > 0); ob = is_obj[np.maximum(ib - 1, 0)] & (ib > 0)
        both = (dg > 0) & (db > 0)
        ad = np.abs(db[both] - dg[both]); rel = ad / dg[both]
        rows.append(dict(frame=f, sil_iou_obj=float(np.mean(ious)) if ious else None, n_obj=len(ious),
                         sil_iou_union=float((og & ob).sum() / max((og | ob).sum(), 1)),
                         depth_med_abs=float(np.median(ad)), depth_p90_abs=float(np.percentile(ad, 90)), depth_absrel=float(rel.mean()),
                         hole=float(((dg > 0) & (db == 0)).sum() / max((dg > 0).sum(), 1))))
        rgb = cv2.imread(f"{cl['dir']}/rgb/{f:04d}.png")
        om = cv2.imread(f"{cl['dir']}/original_mesh/{f:04d}.png")
        gb = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2BGR)
        ov = cv2.addWeighted(rgb, 0.5, gb, 0.5, 0)
        ov[RD.edges_from_idx_depth(ib, db, rel=0.03)] = (0, 0, 255)
        q = np.concatenate([np.concatenate([label(rgb.copy(), "1 RGB (SAGE, Cycles)"), label(om.copy(), "2 GT mesh (colleague render)")], 1),
                            np.concatenate([label(gb.copy(), "3 blockout v0.3 (class hue + instance shade)"), label(ov, "4 blockout over RGB 50% + edges")], 1)], 0)
        cv2.imwrite(f"{rd}/quad/{f:04d}.jpg", q, [cv2.IMWRITE_JPEG_QUALITY, 85])
    ffmpeg(f"{rd}/quad/%04d.jpg", f"{rd}/videos/quad_clip_00.mp4", cl["fps"], crf=22, gop=12)
    times["quad_clip00_s"] = round(time.time() - t, 1)
    v = lambda k: [r[k] for r in rows if r[k] is not None]
    summ = {k: dict(median=float(np.median(v(k))), worst=float(np.min(v(k)) if "iou" in k else np.max(v(k))),
                    worst_frame=int(rows[int(np.argmin([r[k] if r[k] is not None else 9 for r in rows]) if "iou" in k else np.argmax([r[k] for r in rows]))]["frame"]))
            for k in ("sil_iou_obj", "sil_iou_union", "depth_med_abs", "depth_p90_abs", "depth_absrel", "hole")}

    t = time.time()
    orig_color = VR.ent_color

    for c in ([] if os.environ.get("SKIP_STYLES") == "1" else range(A.n_clips())):
        cl = A.load_clip(c); cams = RD.cams_of(cl); n = cl["n_frames"]
        for style in ("gray", "class", "outline"):
            VR.ent_color = (lambda e: PALETTE.get(e.get("class"), (0.7, 0.7, 0.7))) if style == "class" else orig_color
            B2 = RD.BlockoutRenderer(sc)
            r2 = B2.frames(cams, range(n), shade=True)
            d = f"{rd}/_frames_{c:02d}_{style}"; os.makedirs(d, exist_ok=True)
            for f in range(n):
                db, ib, rgb_b = r2[f]
                img = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2BGR)
                if style == "outline":
                    img = outline(img, ib, db)
                cv2.imwrite(f"{d}/{f:04d}.png", img)
            ffmpeg(f"{d}/%04d.png", f"{rd}/videos/clip_{c:02d}_{style}.mp4", cl["fps"])
            if c == 0:
                cv2.imwrite(f"{rd}/style_{style}_f0120.jpg", cv2.imread(f"{d}/0120.png"))
            for x in os.listdir(d):
                os.remove(f"{d}/{x}")
            os.rmdir(d)
    VR.ent_color = orig_color
    times["style_videos_s"] = round(time.time() - t, 1)
    stats = dict(entities=len(ents), structure=sum(1 for e in ents if e["layer"] == "structure"), objects=sum(1 for e in ents if e["layer"] == "object"),
                 parts=sum(sum(len(p) for p in (e.get("parts") or {}).values()) for e in ents),
                 rendered=int(rendered.sum()), omitted=int((~rendered).sum()))
    json.dump(dict(summary=summ, frames=rows, stats=stats, times=times, total_s=round(time.time() - T0, 1),
                   presets=dict(resolution="640x360", fps=24, background="室内无天空：未命中像素 (0.55,0.57,0.60) 灰", unknown_color="无 unknown 实体",
                                glass="镜子按实体画（see_through=false）", render_only="无 render_only 实体",
                                styles=dict(gray="v02_render 默认着色（头灯 + 软天光，色调曲线）", **{"class": "固定类别色表 PALETTE，同样着色"},
                                            outline="灰度 + 实例 ID / 深度跳变（3%）描边，压暗到 15%"))),
              open(f"{rd}/metrics_clip00.json", "w"), indent=1)
    print(json.dumps(summ, indent=1), stats, times)

if __name__ == "__main__":
    main(sys.argv[1])

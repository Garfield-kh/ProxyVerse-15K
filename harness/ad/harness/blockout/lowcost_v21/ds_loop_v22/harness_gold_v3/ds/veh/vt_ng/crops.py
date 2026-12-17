#!/usr/bin/env python
"""vehicle_tmpl step A: photo crops of every GT vehicle (for the VLM subtype vote).
Per GT vehicle label object (objects_merged.json, box_src gt, class vehicle.* / vehicle): the instance-mask bbox per frame
(labels/<clip>/inst_stats.json 'gt', half-res coords) -> keep frames whose bbox does not touch the image border and has mask
area >= MIN_AREA (half-res px); take up to N_VIEWS frames with the largest area, at least GAP frames apart; crop frames_all with
a 12 % margin.  python crops.py KEY [KEY ...] -> $W/crops/<key>/<uid>_<f>.jpg + $W/crops/<key>/index.json"""
import json, glob, os, sys
import numpy as np, cv2
P = os.environ["V2B_PROJ"]; ST = f"{P}/blockout/gold_seqrun_v20/v2far/_staging"
W = __import__("os").environ.get("VT_W") or f"{P}/blockout/gold_seqrun_v20/vehicle_tmpl"
MIN_AREA, N_VIEWS, GAP, MARGIN = 900, 3, 8, 0.12


def is_vehicle(c):
    return c.startswith("vehicle") or c == "vehicle"


def run(key):
    M = f"{ST}/{key}/materials"; objs = json.load(open(f"{M}/labels/objects_merged.json"))["objects"]
    out = f"{W}/crops/{key}"; os.makedirs(out, exist_ok=True); idx = {}
    stats = {}; metas = {}
    for o in objs:
        if o["box_src"] != "gt" or not is_vehicle(o["src_cls"]):
            continue
        clip = o["clip"]
        if clip not in stats:
            stats[clip] = json.load(open(f"{M}/labels/{clip}/inst_stats.json"))
            metas[clip] = json.load(open(f"{M}/labels/{clip}/meta.json"))
        st = stats[clip]; cols = st["cols_gt"]; rows = st["gt"].get(str(o["id"]), [])
        mw, mh = metas[clip]["W"] * metas[clip].get("inst_res_scale", 0.5), metas[clip]["H"] * metas[clip].get("inst_res_scale", 0.5)
        cand = []
        for r in rows:
            d = dict(zip(cols, r))
            if d["area"] < MIN_AREA or d["x0"] <= 1 or d["y0"] <= 1 or d["x1"] >= mw - 2 or d["y1"] >= mh - 2:
                continue
            cand.append(d)
        cand.sort(key=lambda d: -d["area"]); pick = []
        for d in cand:
            if all(abs(d["f"] - q["f"]) >= GAP for q in pick):
                pick.append(d)
            if len(pick) >= N_VIEWS:
                break
        views = []
        for d in pick:
            im = cv2.imread(f"{M}/frames_all/{int(d['f']):05d}.jpg")
            if im is None:
                continue
            s = im.shape[1] / mw; x0, y0, x1, y1 = d["x0"] * s, d["y0"] * s, d["x1"] * s, d["y1"] * s
            mx, my = (x1 - x0) * MARGIN, (y1 - y0) * MARGIN
            X0, Y0 = int(max(0, x0 - mx)), int(max(0, y0 - my)); X1, Y1 = int(min(im.shape[1], x1 + mx)), int(min(im.shape[0], y1 + my))
            fn = f"{out}/{o['id']}_{int(d['f'])}.jpg"; cv2.imwrite(fn, im[Y0:Y1, X0:X1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            views.append(dict(file=fn, frame=int(d["f"]), area_half=int(d["area"]), crop=[X0, Y0, X1, Y1]))
        size = np.median([t["size"] for t in o["track"]], 0).tolist()
        idx[o["uid"]] = dict(phys_id=o["phys_id"], src_cls=o["src_cls"], size=size, n_track=len(o["track"]), views=views)
    json.dump(idx, open(f"{out}/index.json", "w"), indent=1)
    print(key, len(idx), "vehicles", sum(1 for v in idx.values() if v["views"]), "with views", flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        run(k)

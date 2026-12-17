"""[indoor_v30 harness copy: + --cache DIR (shared photo-seg cache)] gold_v2b_trial coverage check (for reports/feedback, not a hard gate). Definition in data/_scout/gold_v2b_trial/COVERAGE.md.
(a) Structural coverage: fraction of building/wall/ceiling/ground/tree pixels from photo segmentation (Mask2Former COCO panoptic swin-L) covered by the same-category blockout / any entity render.
(b) Person count: photo person instances (person instances of the same panoptic model, mask bounding-box height >= 60 px) vs blockout people (person/human objects whose visible projected box height in that frame >= 60 px).
Render = gpu_render.passes(idx) + people_patch + hd_patch + other_palette (same set as the render_gv.py four-cell video); cameras use the frames of the first scene (same as render_gv);
--own_cam NAME makes a scene use its own camera (h4d auto pipeline).
python coverage_check.py --key KEY --scene gold=PATH --scene auto=PATH --out DIR [--n 24] [--minh 60]
Writes DIR/coverage.json + DIR/coverage.txt; photo segmentation cache in DIR/_cov_cache/ (keyed by image path, so rerunning with another scene version does not segment again)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import argparse, json, os, sys, time, hashlib
import numpy as np, cv2, torch
P = (V2B_PROJ)
sys.path.insert(0, f"{P}/code/common/scripts"); sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
sys.path.insert(0, f"{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd"); sys.path.insert(0, f"{P}/data/_scout/sekai_v2b_trial/code/init_other")
M2F = f"{P}/ckpt/m2f_coco_panoptic"

# ---- photo class groups (COCO panoptic label names) ----
GRP_ORDER = ["building", "wall", "ceiling", "ground", "tree"]
CN = {"building": "building", "wall": "wall", "ceiling": "ceiling", "ground": "ground", "tree": "tree"}
WALLS = {"wall-brick", "wall-stone", "wall-tile", "wall-wood", "wall-other-merged"}
BLDG = {"building-other-merged", "house", "roof"}
GROUND = {"floor-wood", "floor-other-merged", "rug-merged", "road", "pavement-merged", "grass-merged", "dirt-merged", "sand",
          "gravel", "playingfield", "platform", "railroad", "snow"}
def photo_groups(outdoor):
    g = {"ceiling": {"ceiling-merged"}, "ground": GROUND, "tree": {"tree-merged"}}
    if outdoor: g["building"] = BLDG | WALLS          # outdoor walls are facades
    else: g["wall"] = WALLS | BLDG                    # indoor: building-other/house ~ wall
    return g
# ---- blockout category -> group (token substring match on category, lower-case) ----
BK = {"building": ["building", "house", "wall", "facade", "roof", "tower", "skyscraper", "shop", "store", "column", "pillar",
                   "arcade", "door", "window", "garage", "structure", "canopy", "awning"],
      "wall": ["wall", "building", "partition", "column", "pillar", "door", "window", "glass", "facade", "curtain_wall", "panel_wall"],
      "ceiling": ["ceiling", "roof", "canopy", "beam", "truss", "duct", "soffit"],
      "ground": ["floor", "road", "sidewalk", "terrain", "ground", "grass", "crosswalk", "parking", "plaza", "rug", "carpet", "mat",
                 "lawn", "pavement", "path", "sand", "dirt", "field", "lane", "curb", "platform", "stair", "step", "court", "ramp", "track"],
      "tree": ["tree", "shrub", "palm", "vegetation", "hedge", "bush", "plant", "foliage"]}
def blk_group(cat):
    c = str(cat).lower(); return {g for g, ks in BK.items() if any(k in c for k in ks)}
def is_person(o):
    return str(o.get("category", "")).lower() in ("person", "pedestrian", "human") or o.get("kind") == "human"

WHERE = [["top-left", "top-center", "top-right"], ["left", "center", "right"], ["bottom-left", "bottom-center", "bottom-right"]]
def where(mask):
    H, W = mask.shape; tot = mask.sum()
    if tot == 0: return ""
    g = np.array([[mask[i * H // 3:(i + 1) * H // 3, j * W // 3:(j + 1) * W // 3].sum() for j in range(3)] for i in range(3)])
    cols, rows = g.sum(0) / tot, g.sum(1) / tot
    if cols.max() > 0.7: return {0: "left 1/3", 1: "middle 1/3", 2: "right 1/3"}[int(cols.argmax())]
    if rows.max() > 0.7: return {0: "top 1/3", 1: "middle band", 2: "bottom 1/3"}[int(rows.argmax())]
    i, j = np.unravel_index(g.argmax(), g.shape); return WHERE[i][j] + (" (large patch)" if (g > 0.15 * tot).sum() >= 4 else "")

# ---- photo segmentation with cache ----
class Seg:
    def __init__(self, dev):
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.proc = AutoImageProcessor.from_pretrained(M2F)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(M2F).to(dev).eval().half(); self.dev = dev
        self.id2l = self.model.config.id2label
    def __call__(self, img_bgr):
        H, W = img_bgr.shape[:2]; s = 800 / min(H, W); s = min(s, 1333 / max(H, W))
        h, w = int(round(H * s / 32)) * 32, int(round(W * s / 32)) * 32
        rgb = cv2.cvtColor(cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        inp = self.proc(images=rgb, do_resize=False, return_tensors="pt")
        with torch.no_grad():
            out = self.model(pixel_values=inp["pixel_values"].to(self.dev).half())
        out.class_queries_logits = out.class_queries_logits.float(); out.masks_queries_logits = out.masks_queries_logits.float()
        r = self.proc.post_process_panoptic_segmentation(out, threshold=0.5, target_sizes=[(H, W)], label_ids_to_fuse=set())[0]
        seg = r["segmentation"].cpu().numpy().astype(np.int32); sem = np.full((H, W), 255, np.uint8); persons = []
        for si in r["segments_info"]:
            m = seg == si["id"]; sem[m] = si["label_id"]
            if si["label_id"] == 0:
                ys, xs = np.nonzero(m)
                if len(ys): persons.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), round(float(si["score"]), 3)])
        return sem, persons

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True); ap.add_argument("--scene", action="append", required=True, help="name=path (first = camera/photo reference)")
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=24); ap.add_argument("--minh", type=int, default=60)
    ap.add_argument("--own_cam", action="append", default=[], help="scene name rendered with its own frames/K")
    ap.add_argument("--outdoor", default=None, choices=[None, "0", "1"]); ap.add_argument("--cache", default=None)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); cdir = a.cache or f"{a.out}/_cov_cache"; os.makedirs(cdir, exist_ok=True)
    scenes = [(s.split("=", 1)[0], s.split("=", 1)[1]) for s in a.scene]
    G = json.load(open(scenes[0][1])); W0, H0 = G["width"], G["height"]
    outdoor = bool(G.get("outdoor")) if a.outdoor is None else a.outdoor == "1"
    frs = G["frames"]; sel = sorted(set(np.linspace(0, len(frs) - 1, min(a.n, len(frs))).round().astype(int).tolist())); frs = [frs[i] for i in sel]
    fids = [int(f["frame"]) for f in frs]; gdir = os.path.dirname(os.path.abspath(scenes[0][1]))
    pg = photo_groups(outdoor); dev = "cuda"
    # photo seg
    seg = None; photo = {}
    for f in frs:
        im = f["image"]; im = im if os.path.isabs(im) else os.path.join(gdir, im)
        cp = f"{cdir}/{hashlib.md5(os.path.abspath(im).encode()).hexdigest()[:16]}.npz"
        if os.path.exists(cp):
            z = np.load(cp, allow_pickle=True); sem, pers = z["sem"], z["persons"].tolist()
        else:
            seg = seg or Seg(dev); img = cv2.imread(im); assert img is not None, im
            if img.shape[1] != W0 or img.shape[0] != H0: img = cv2.resize(img, (W0, H0), interpolation=cv2.INTER_AREA)
            sem, pers = seg(img); np.savez_compressed(cp, sem=sem, persons=np.array(pers, dtype=object), image=im)
        photo[int(f["frame"])] = (sem, pers)
    id2l = json.load(open(f"{M2F}/config.json"))["id2label"]; l2id = {v: int(k) for k, v in id2l.items()}
    gid = {g: np.array(sorted(l2id[n] for n in names if n in l2id)) for g, names in pg.items()}
    if seg is not None: del seg; torch.cuda.empty_cache()
    # renders
    import gpu_render as GR, people_patch, hd_patch, other_palette
    people_patch.install(GR); hd_patch.install(GR); other_palette.install(GR)
    raster = GR.Raster(dev); res = {}
    for name, path in scenes:
        S = json.load(open(path)); S2 = json.loads(json.dumps(S))
        if name not in a.own_cam: S2["frames"] = json.loads(json.dumps(G["frames"])); S2["width"], S2["height"] = W0, H0
        objs = S["objects"]; grp = [blk_group(o.get("category", "")) for o in objs]; per = np.array([is_person(o) for o in objs] + [False])
        try:
            R = {}
            for k in range(0, len(fids), 12):
                for fr_, v in GR.passes(json.loads(json.dumps(S2)), fids[k:k + 12], 1.0, raster=raster, scene_dir=os.path.dirname(os.path.abspath(path))).items():
                    idx = v[1].cpu().numpy() if torch.is_tensor(v[1]) else np.asarray(v[1])
                    if idx.shape != (H0, W0): idx = cv2.resize(idx.astype(np.int32), (W0, H0), interpolation=cv2.INTER_NEAREST)
                    idx = idx.astype(np.int32); idx[(idx < 0) | (idx > len(objs))] = 0; R[fr_] = idx
            res[name] = (R, grp, per, None)
        except Exception as e:
            res[name] = (None, grp, per, f"{type(e).__name__}: {str(e)[:120]}"); print("render failed", name, e)
    # metrics
    gsel = [g for g in GRP_ORDER if g in pg]; per_frame = []; npx = H0 * W0
    for fid in fids:
        sem, pers = photo[fid]; rec = {"frame": fid, "photo": {}, "persons_photo": sum(1 for b in pers if b[3] - b[1] + 1 >= a.minh),
                                     "persons_photo_boxes": [b for b in pers if b[3] - b[1] + 1 >= a.minh], "scenes": {}}
        masks = {g: np.isin(sem, gid[g]) for g in gsel}
        for g in gsel: rec["photo"][g] = round(float(masks[g].mean()), 4)
        for name, (R, grp, per, err) in res.items():
            if R is None: rec["scenes"][name] = {"error": err}; continue
            idx = R[fid]; hit = idx > 0; ent = {"cov_same": {}, "cov_any": {}, "uncov_share": {}, "where": {}}
            for g in gsel:
                m = masks[g]; n = int(m.sum())
                if n == 0: continue
                same_obj = np.array([False] + [g in s for s in grp]); same = same_obj[idx] & m
                ent["cov_same"][g] = round(float(same.sum() / n), 4); ent["cov_any"][g] = round(float((hit & m).sum() / n), 4)
                un = m & ~same; ent["uncov_share"][g] = round(float(un.sum() / npx), 4); ent["where"][g] = where(un)
            pids = np.nonzero(per[:-1])[0] + 1; cnt = 0; boxes = []
            for pid in pids:
                ys = np.nonzero((idx == pid).any(1))[0]
                if len(ys) and ys.max() - ys.min() + 1 >= a.minh:
                    cnt += 1; xs = np.nonzero((idx == pid).any(0))[0]; boxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
            ent["persons"] = cnt; ent["persons_boxes"] = boxes; rec["scenes"][name] = ent
        per_frame.append(rec)
    # summary
    summ = {"photo": {g: round(float(np.mean([r["photo"][g] for r in per_frame])), 4) for g in gsel},
            "persons_photo_median": float(np.median([r["persons_photo"] for r in per_frame])),
            "persons_photo_max": int(max(r["persons_photo"] for r in per_frame)), "scenes": {}}
    for name, (R, grp, per, err) in res.items():
        if R is None: summ["scenes"][name] = {"error": err}; continue
        e = {"classes": {}}
        for g in gsel:
            tot = sum(r["photo"][g] for r in per_frame)
            if tot < 1e-4: continue
            ws = [r["photo"][g] for r in per_frame]
            cs = sum(w * r["scenes"][name]["cov_same"].get(g, 0) for w, r in zip(ws, per_frame)) / tot
            ca = sum(w * r["scenes"][name]["cov_any"].get(g, 0) for w, r in zip(ws, per_frame)) / tot
            worst = sorted(per_frame, key=lambda r: -r["scenes"][name]["uncov_share"].get(g, 0))[:3]
            e["classes"][g] = {"photo_share": round(tot / len(per_frame), 4), "cov_same": round(cs, 4), "cov_any": round(ca, 4),
                               "worst": [{"frame": r["frame"], "uncov_share": r["scenes"][name]["uncov_share"].get(g, 0), "where": r["scenes"][name]["where"].get(g, "")}
                                         for r in worst if r["scenes"][name]["uncov_share"].get(g, 0) > 0.005]}
        bl = [r["scenes"][name]["persons"] for r in per_frame]; ph = [r["persons_photo"] for r in per_frame]
        ratios = [b / p for b, p in zip(bl, ph) if p > 0]
        miss = sorted(per_frame, key=lambda r: -(r["persons_photo"] - r["scenes"][name]["persons"]))[0]
        e["persons"] = {"median_ratio": round(float(np.median(ratios)), 3) if ratios else None, "blk_median": float(np.median(bl)),
                        "photo_median": float(np.median(ph)), "sum_blk": int(sum(bl)), "sum_photo": int(sum(ph)),
                        "ratio_of_sums": round(sum(bl) / sum(ph), 3) if sum(ph) else None,
                        "worst_frame": {"frame": miss["frame"], "photo": miss["persons_photo"], "blk": miss["scenes"][name]["persons"]},
                        "per_frame": [[r["frame"], p, b] for r, p, b in zip(per_frame, ph, bl)]}
        summ["scenes"][name] = e
    # one-line text
    names = [n for n, _ in scenes]; ref = names[0]; others = [n for n in names[1:] if "error" not in summ["scenes"][n]]
    parts = []
    if "error" in summ["scenes"][ref]: parts.append(f"{ref} render failed")
    else:
        for g, c in summ["scenes"][ref]["classes"].items():
            if c["photo_share"] < 0.01: continue
            s = f"{CN[g]} photos {c['photo_share']*100:.0f}% -> {ref} same-class {c['cov_same']*100:.0f}%/any {c['cov_any']*100:.0f}%"
            for o in others:
                oc = summ["scenes"][o]["classes"].get(g)
                if oc: s += f" ({o} {oc['cov_same']*100:.0f}%/{oc['cov_any']*100:.0f}%)"
            if c["worst"]: s += f", missing f{c['worst'][0]['frame']} {c['worst'][0]['where']}"
            parts.append(s)
        pp = summ["scenes"][ref]["persons"]
        wf_ = pp["worst_frame"]; wtxt = f"f{wf_['frame']} most missing {wf_['photo']}->{wf_['blk']}" if wf_["photo"] > wf_["blk"] else "no frame missing people"
        if summ["persons_photo_max"] > 0 and pp["photo_median"] == 0:
            s = f"person: few photos ({len(per_frame)} frames total {pp['sum_photo']} person instances, {ref} {pp['sum_blk']} person instances, {wtxt})"
            for o in others: s += f"({o} {summ['scenes'][o]['persons']['sum_blk']} person instances)"
            parts.append(s)
        elif summ["persons_photo_max"] > 0:
            s = f"person median ratio {pp['median_ratio']} (photo median {pp['photo_median']:g} persons/{ref} {pp['blk_median']:g} persons, {wtxt})"
            for o in others: s += f" ({o} median ratio {summ['scenes'][o]['persons']['median_ratio']})"
            parts.append(s)
        else: parts.append("person: no person >=%dpx in the photos" % a.minh)
    for o in names[1:]:
        if "error" in summ["scenes"][o]: parts.append(f"{o} render failed ({summ['scenes'][o]['error'][:50]})")
    line = f"{a.key}: " + "; ".join(parts)
    out = {"key": a.key, "scenes": dict(scenes), "own_cam": a.own_cam, "outdoor": outdoor, "frames": fids, "n_frames": len(fids),
           "image_size": [W0, H0], "min_person_h_px": a.minh, "seg_model": "Mask2Former swin-L COCO panoptic (ckpt/m2f_coco_panoptic), short side 800, thr 0.5",
           "photo_groups": {g: sorted(v) for g, v in pg.items()}, "blk_groups": {g: BK[g] for g in gsel}, "summary": summ, "per_frame": per_frame,
           "text": line, "sec": round(time.time() - t0, 1), "time": (time.strftime("%Y-%m-%d %H:%M:%S") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None)}
    json.dump(out, open(f"{a.out}/coverage.json", "w"), ensure_ascii=False, indent=1)
    # debug overlays (worst frames of each scene): red = photo structure px not covered by same group, green = photo person boxes, blue = blockout person boxes
    dd = f"{a.out}/cov_dbg"; os.makedirs(dd, exist_ok=True)
    COL = {"building": (0, 0, 255), "wall": (0, 0, 255), "ceiling": (255, 0, 255), "ground": (0, 165, 255), "tree": (0, 255, 255)}
    for name, (R, grp, per, err) in res.items():
        if R is None: continue
        e = summ["scenes"][name]; wf = {w["frame"] for c in e["classes"].values() for w in c["worst"][:1]} | {e["persons"]["worst_frame"]["frame"]}
        for fid in sorted(wf):
            f = next(x for x in frs if int(x["frame"]) == fid); im = f["image"]; im = im if os.path.isabs(im) else os.path.join(gdir, im)
            img = cv2.resize(cv2.imread(im), (W0, H0)); sem, pers = photo[fid]; idx = R[fid]; ov = img.copy()
            for g in gsel:
                same_obj = np.array([False] + [g in s_ for s_ in grp]); un = np.isin(sem, gid[g]) & ~same_obj[idx]; ov[un] = COL[g]
            img = cv2.addWeighted(img, 0.55, ov, 0.45, 0)
            rec = next(r for r in per_frame if r["frame"] == fid)
            for b in rec["persons_photo_boxes"]: cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 2)
            for b in rec["scenes"][name]["persons_boxes"]: cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (255, 80, 0), 2)
            cv2.putText(img, f"{a.key} {name} f{fid} uncovered: bld/wall=red ceil=magenta ground=orange tree=yellow | person photo=green blk=blue", (6, 18), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(f"{dd}/f{fid:04d}_{name}.jpg", img)
    open(f"{a.out}/coverage.txt", "w").write(line + "\n"); print(line); print("sec", out["sec"])

if __name__ == "__main__":
    main()

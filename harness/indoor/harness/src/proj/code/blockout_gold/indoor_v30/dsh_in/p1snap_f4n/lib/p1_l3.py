"""L3 static objects (local_p1).
ADT (object GT): the GT objects fitted to templates (glb meshes, GT 6-DoF poses; mesh/objects_adt.py run of the start chain = truth layer).
  Thin GT items are NOT dropped any more (old start dropped wall art / chopping boards): handled in p1_l7 (thicken to 5 cm / 1 L, drop only < 12 cm).
Others: L1 3-D instances (instance-split, height-layer split) -> keep pieces seen by themselves (>= 50 votes, >= 3 frames, not a fragment)
  -> class = qwen3.8 judge AND qwen3-vl-30b second checker on the same outlined crop (best frame = most visible voxels); both agree ->
     adopt; disagree -> the one agreeing with the Mask2Former vote (tie-break); none -> other_object (logged for L5); both say structure /
     nothing -> not built.  Position / size from the instance's own GT-mesh triangles (template fitter, no VLM coordinates), local frame = top-view minimum-area rectangle
  (was PCA, which runs diagonally through L-shaped counters / sectional sofas and fills the empty corner in front of the camera).
Outputs <sid>/l3_objects.json (v0.2 entities) + l3_vlm.json (3-way class table for calibration).   usage: python p1_l3.py SID [nproc]"""
import sys, os, time, json, re, numpy as np, cv2
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from tcommon import *
from objects_video import VMAP, work
from p1_l1 import mar_frame
from p1_split import split_pieces, fit_job, cut_to_cap
import p1_w227 as W227
import vlm
sys.path.insert(0, f"{P}/code/blockout_gold/indoor_v30/mesh")
# template map v2 (W228): display -> panel+stand+base, appliances -> box/cyl bands, curtain / board / picture / radiator /
# book -> one box panel (obb), as the 20 dev golds build them (p1_w227.py --cal shapes per group)
CH = {"chair": ("seat", "chair", "fit_seat_v03"), "armchair": ("seat", "armchair", "fit_sofa_p1"), "office chair": ("seat", "office_chair", "fit_seat_v03"),
      "stool": ("seat", "stool", "fit_seat_v03"), "sofa": ("seat", "sofa", "fit_sofa_p1"), "bench": ("seat", "bench", "fit_bench"),
      "table": ("table", None, "fit_table_v03"), "desk": ("table", "desk", "fit_table_v03"), "coffee table": ("table", "coffee_table", "fit_table_v03"),
      "counter": ("counter", None, "fit_small_bc"), "cabinet": ("cabinet", None, "fit_boards_v03:cabinet_open"), "shelf": ("shelf", None, "fit_boards_v03:shelf_open_v03"),
      "bookcase": ("shelf", "bookcase", "fit_boards_v03:shelf_open_v03"), "bed": ("bed", None, "obb"), "television": ("display", "tv", "fit_display"),
      "monitor": ("display", "monitor", "fit_display"), "laptop": ("appliance", "laptop", "fit_small_bc"), "refrigerator": ("appliance", "refrigerator", "fit_small_bc"),
      "oven": ("appliance", "oven", "fit_small_bc"), "microwave": ("appliance", "microwave", "fit_small_bc"), "coffee machine": ("appliance", "coffee_maker", "fit_small_bc"),
      "printer": ("appliance", "printer", "fit_small_bc"), "sink": ("sink", None, "obb"), "toilet": ("fixture", "toilet", "fit_small"),
      "lamp": ("lamp", None, "fit_small"), "potted plant": ("potted_plant", None, "fit_plant"), "pillow": ("cushion", None, "fit_small"),
      "curtain": ("textile", "curtain", "obb"), "whiteboard": ("decor", "whiteboard", "obb"), "picture": ("decor", "picture", "obb"),
      "radiator": ("fixture", "radiator", "obb"), "trash can": ("container", "trash_can", "fit_small"), "box": ("container", "box", "fit_small"),
      "bag": ("bag", None, "fit_small"), "bottle": ("bottle", None, "fit_small"), "cup": ("cup", None, "fit_small"), "bowl": ("bowl", None, "fit_small"),
      "book": ("book", None, "obb"), "clock": ("decor", "clock", "fit_small"), "vase": ("decor", "vase", "fit_small"),
      "towel": ("textile", "towel", "fit_small"), "piano": ("other_object", "instrument", "fit_small"), "stairs": ("stairs", None, "fit_split_as:slope"),
      "railing": ("railing", None, "obb"), "column": ("other_structure", "column", "obb"), "appliance": ("appliance", None, "fit_small_bc"),
      "tripod": ("other_object", "tripod", "fit_small"), "floor lamp": ("lamp", "floor_lamp", "fit_small")}
# h round: column / railing are structure (71-class list: railing, other_structure); before they became other_object (lamar_0613 arcade: 543 of 763 objects)   # g2: gold ego_kitchen tripods / lamps
STRUCTW = ("wall", "floor", "ceiling", "door", "window", "nothing", "person", "mirror")
CHOICES = list(CH) + list(STRUCTW)
PROMPT = ("The green outline marks one object in this indoor photo. What is it? Answer with exactly one item from this list and nothing else: "
          + ", ".join(CHOICES) + ". If the outline is mostly on a wall, floor, ceiling, door or window (not a separate object), answer that word.")
M2F = {"couch": "sofa", "dining table": "table", "potted plant": "potted plant", "television": "television", "tv": "television", "cabinet": "cabinet",
       "cardboard": "box", "pillow": "pillow", "towel": "towel", "shelf": "shelf", "counter": "counter", "chair": "chair", "bench": "bench", "table": "table",
       "bed": "bed", "laptop": "laptop", "refrigerator": "refrigerator", "oven": "oven", "microwave": "microwave", "sink": "sink", "toilet": "toilet",
       "book": "book", "clock": "clock", "vase": "vase", "bottle": "bottle", "cup": "cup", "bowl": "bowl", "backpack": "bag", "handbag": "bag",
       "suitcase": "bag", "curtain": "curtain", "stairs": "stairs", "lamp": "lamp", "light": "lamp", "keyboard": "appliance", "mouse": "appliance",
       "remote": "appliance", "cell phone": "appliance", "toaster": "appliance", "wine glass": "cup", "teddy bear": "pillow", "door-stuff": "door",
       "window-other": "window", "window-blind": "window", "mirror-stuff": "mirror", "fence-merged": "railing", "rug-merged": "floor"}


def canon(ans):
    a = ans.lower().strip().strip(".").strip()
    for c in sorted(CHOICES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(c) + r"\b", a):
            return c
    return None


def crop_of(sid, cm, X, frames):
    best = None; H, W = cm["height"], cm["width"]
    for f in frames:
        K = np.array(cm["frames"][f]["K"]); w2c = np.linalg.inv(np.array(cm["frames"][f]["c2w"])); pc = X @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]; ok = z > 0.2
        if ok.sum() < 5: continue
        u = pc[ok, 0] / z[ok] * K[0, 0] + K[0, 2]; v = pc[ok, 1] / z[ok] * K[1, 1] + K[1, 2]; inn = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        sc = inn.sum() - 3 * (~inn).sum()
        if best is None or sc > best[0]:
            best = (sc, f, u[inn], v[inn])
    if best is None or len(best[2]) < 5:
        return None, None
    _, f, u, v = best; im = cv2.imread(f"{sd(sid)}/frames/{f:05d}.jpg")
    pts = np.stack([u, v], 1).astype(np.int32); hull = cv2.convexHull(pts)
    cv2.polylines(im, [hull], True, (0, 255, 0), 2)
    x0, y0 = pts.min(0); x1, y1 = pts.max(0); pad = int(max(x1 - x0, y1 - y0) * 0.6 + 30)
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad); x1 = min(W, x1 + pad); y1 = min(H, y1 + pad)
    cr = im[y0:y1, x0:x1]; s = 448 / max(cr.shape[:2]); cr = cv2.resize(cr, None, fx=s, fy=s) if s < 1 or max(cr.shape[:2]) < 300 else cr
    return cr, f


def main(sid, nproc=8):
    t0 = time.time(); o = od(sid)
    if ds_of(sid) in ("lamar", "egobody") and os.environ.get("P1_L3", "mesh") == "mesh":   # f round: scan-mesh route (p1_l3m.py); P1_L3=voxel = old route
        import p1_l3m; return p1_l3m.main(sid, nproc)
    if ds_of(sid) == "adt":
        loc = f"{sd(sid)}/objects.json"     # g: ADT adapter run locally (objects_adt.py: GT glb -> part templates, sofa / armchair = seat+back+arms+legs)
        ob = jload(loc if os.path.exists(loc) else f"{GOLD}/_work_mesh/segs/{sid}/objects.json")
        ents = ob["entities"]
        jdump(dict(entities=ents, route="ADT GT objects (glb + GT pose, template fit)", n=len(ents)), f"{o}/l3_objects.json")
        print(sid, "L3 ADT GT objects", len(ents)); return
    cm = cams(sid); N = len(cm["frames"]); I = jload(f"{sd(sid)}/instances.json")["instances"]
    z = np.load(f"{sd(sid)}/points_inst.npz"); inst = z["inst"]; xyz = z["xyz"]; tri = z["tri"]; tvox = z["tvox"]
    V, F = load_mesh(sid)
    keep = []
    for r in I:
        e = np.sort(r["ext"])
        if r["votes"] < 50 or r["max_vis_frames"] < 3 or e[0] < 0.05 or np.prod(e) < 0.001 or r["n_vox"] < 8:
            continue
        keep.append(r)
    os.makedirs(f"{o}/l3_crops", exist_ok=True)
    jobs = []
    for r in keep:
        X = xyz[inst == r["iid"]].astype(np.float64); a, b = r["frames"]
        fr = sorted(set(np.linspace(a, b, 12).astype(int).tolist()))
        cr, f = crop_of(sid, cm, X, fr)
        if cr is None: continue
        cv2.imwrite(f"{o}/l3_crops/{r['iid']}.jpg", cr); jobs.append((r, cr, f))
    def q(j):
        r, cr, f = j
        return r["iid"], vlm.ask("qwen38", cr, PROMPT), vlm.ask("q30b", cr, PROMPT)
    # VLM answer cache: temperature 0, so the same instance (same iid + same extent + same crop frame) gets the same answer; reused from
    # the previous l3_vlm.json unless P1_VLM_CACHE=0 -> template / fitter changes re-run without re-asking the VLMs
    ck = lambda r, f: (int(r["iid"]), tuple(np.round(r["ext"], 3).tolist()), int(f))
    cache = {}
    if os.environ.get("P1_VLM_CACHE", "1") == "1" and os.path.exists(f"{o}/l3_vlm.json"):
        for w in jload(f"{o}/l3_vlm.json").get("rows", []):
            if w.get("frame") is not None: cache[(int(w["iid"]), tuple(np.round(w["ext"], 3).tolist()), int(w["frame"]))] = (w["qwen38"], w["q30b"])
    todo = [j for j in jobs if ck(j[0], j[2]) not in cache]
    with ThreadPoolExecutor(6) as ex:
        ans = {i: (a1, a2) for i, a1, a2 in ex.map(q, todo)}
    for r, cr, f in jobs:
        if r["iid"] not in ans: ans[r["iid"]] = cache[ck(r, f)]
    print(sid, "L3 VLM asked", len(todo), "cached", len(jobs) - len(todo), flush=True)
    rows = []; fit = []; meta = {}; ovlog = []
    for r, cr, f in jobs:
        a1, a2 = ans[r["iid"]]; c1, c2 = canon(a1), canon(a2); cm2f = M2F.get(r["label"], r["label"] if r["label"] in CH else None)
        if c1 and c1 == c2: dec, why = c1, "qwen3.8 = 30B"
        elif c1 and c1 == cm2f: dec, why = c1, "qwen3.8 = M2F (30B differs)"
        elif c2 and c2 == cm2f: dec, why = c2, "30B = M2F (qwen3.8 differs)"
        else: dec, why = "other", "no agreement -> other_object (for L5)"
        rows.append(dict(iid=r["iid"], m2f=r["label"], qwen38=a1, q30b=a2, c1=c1, c2=c2, decision=dec, why=why, frame=f, ext=r["ext"]))
        if dec in STRUCTW:
            continue
        m = CH.get(dec, ("other_object", (cm2f or r["label"]).replace(" ", "_").replace("-", "_"), "obb"))
        vs = np.nonzero(inst == r["iid"])[0]; idx = tri[np.isin(tvox, vs)]
        Fi = F[idx]; u_, invv = np.unique(Fi.ravel(), return_inverse=True); Vo = V[u_]; Fo = invv.reshape(-1, 3)
        if len(Fo) > 20000: Fo = Fo[np.random.default_rng(0).choice(len(Fo), 20000, replace=False)]
        xy = Vo[:, :2] - Vo[:, :2].mean(0); ax = mar_frame(xy)[:, 0]; yaw = np.arctan2(ax[1], ax[0])   # min-area-rect frame
        T = np.eye(4); T[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]; T[:3, 3] = Vo.mean(0)
        fit.append((f"p1_{dec.replace(' ', '_') if dec != 'other' else 'obj'}_{r['iid']}", Vo, Fo, T, m, dec)); meta[fit[-1][0]] = (vs, m, dec)
    with Pool(nproc) as pool:
        res = pool.map(work, fit, chunksize=1)
        ents = [e for _, e, _ in res if e]
        # W227 at the source: an object larger than the gold maximum of its class group (p1_w227 caps; e.g. lamar_1501 'curtain' 10 x 9 m =
        # curtain + ceiling voxels voted curtain) is re-split from its voxels (footprint + height split, p1_split) and refitted, twice at most;
        # pieces still over the cap are not built (no evidence for one object of that size)
        for rnd in range(2):
            over = [e for e in ents if W227.over_v02(e)]
            if not over: break
            jobs2 = []
            for e in over:
                vs_, m_, dec_ = meta[e["id"]]; ps = split_pieces(vs_, xyz); how = "footprint/height"
                if len(ps) <= 1: ps = cut_to_cap(vs_, xyz, W227.cap_of(e["class"])[0]); how = "least-material cut"
                ovlog.append(dict(id=e["id"], round=rnd, pieces=len(ps) if len(ps) > 1 else 0, how=how))
                for k, pv in enumerate(ps if len(ps) > 1 else []):
                    j = fit_job(f"{e['id']}_r{k}", pv, V, F, tri, tvox, m_, dec_)
                    if j: jobs2.append(j); meta[j[0]] = (pv, m_, dec_)
            ids_over = {e["id"] for e in over}
            ents = [e for e in ents if e["id"] not in ids_over] + [e for _, e, _ in (pool.map(work, jobs2, chunksize=1) if jobs2 else []) if e]
        drop = [e["id"] for e in ents if W227.over_v02(e)]
        ents = [e for e in ents if e["id"] not in drop]; ovlog.append(dict(dropped_still_over=drop))
    for e in ents:
        e["provenance"] = {k: v.replace("sam3v:", "gtmesh:") for k, v in e["provenance"].items()}; e["provenance"]["class"] = "vlm2:class"
    agree = Counter(r["why"] for r in rows)
    jdump(dict(entities=ents, n=len(ents), fails=[dict(id=i, why=w) for i, e, w in res if w]), f"{o}/l3_objects.json")
    jdump(dict(rows=rows, oversize=ovlog, agree=agree, n_kept=len(keep), n_asked=len(jobs), wall_s=round(time.time() - t0, 1)), f"{o}/l3_vlm.json")
    print(sid, "L3 inst kept", len(keep), "asked", len(jobs), "built", len(ents), dict(agree), round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)

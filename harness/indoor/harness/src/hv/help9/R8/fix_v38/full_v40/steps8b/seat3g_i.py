"""v8b: + skip_camin (env INTEG_CAMIN, runs the camin scan before seat3f will reseat/hide).
v8b: default SEAT3G_GATES=occl only (b1/b2/b3 lost good v7 shifts in the regression; their values are still logged).
seat3g_i.py = seat3f + stand_shift gates (general, no per-window rules):
(b1) skip_moved_furn: env INTEG_MOVED = ids this chain moved/rescaled before (reloc2/furnfit/chairq/absent*), INTEG_BASE = base scene.
     If, with those objects at their BASE geometry, the run's conflict is < .12 (detector threshold), the conflict was made by this chain's
     own furniture move -> the person is left alone.
(b2) stand_at_limit: best shift on the edge of the +-.45 m search grid -> not a clear smallest exit (Loc38-type: .45 m jump behind a sofa).
(b3) stand_photo_worse: on the run's sample frames the projected body box vs the SAM 'person' box (same matching as the sit votes):
     mean IoU may not drop > .03 (same tolerance as tabclear).
(b4) stand_occluded: fraction of the 24 joints visible from the camera (ray not blocked by active static furniture parts) may not drop
     by > .15 on average (Loc22-type: the standing man shifted behind chairs, legs hidden although the photo shows him whole).
"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
"""seat3d.py = seat3c + (6) votes asked per height-split run first, then consecutive runs on the same seat (gap <= 120) that are
both decided "sit" are merged into one fixed stretch (Loc35: 173|176 split gave fix->original->fix flicker); (7) fade 8 -> 12 frames;
(8) sit runs shorter than 20 frames are not changed (short_sit); standing shifts fade outside the run so keep >= 10.
"""
"""seat3c.py = seat3b + (5) runs split by pelvis height (>.65 m above floor = high, else low) before/at merging, so a stand-then-sit person gets two runs (Loc05).
seat3b.py = seat3 + (4) sit target farther than .30 m (median xy) from the original pelvis -> sit_far, unchanged. seat3.py (from seat2.py; seat2 untouched). Changes: (1) detector drops the pelvis>.65 m filter -> seated bodies sunk
into a seat are also candidates (qwen still gates); (2) sit branch needs >=2 legal votes all sitting (same as standing branch) instead of 3;
(3) floor fallback when the floor poly of this storey is missing (pelvis > 1.6 m above floor_at): lowest-quartile bottom of furniture parts
within [pelvis-1.6, pelvis-.2].
"""
"""seat2.py (= sit2 + standing branch) WINDOW OUTDIR  (small test, production untouched) standing body stuck in a seat -> sit it down.
Finding: part of the "body in blocks" class is a STANDING pose overlapping a seat (Loc26 child, Loc15 man); sitfix only took checker-
labelled moments. Detector: conflict.py measure >= .12 with a seat-like dominant object and pelvis > .75 m above the local floor, run >= 10
frames. Small question (sitcal wording, qwen3.8): the photo person matched to the projected body (SAM 'person' det, IoU >= .25) on 3
frames of the run; all 3 legal answers must be 'sitting'. Fix per frame: pelvis onto the seat cushion (pfix2 cushion part: xy clamped
into the footprint shrunk .12, z = top + .10), upper body follows, legs rebuilt as sitting along the body forward (sitfix), 8-frame fade.
Recheck: overlap after <= .06 on sample frames, else revert. Writes OUTDIR/WINDOW.json (only if changed) + .log.json."""
import sys, os, re, time, base64, urllib.request, json, numpy as np, cv2
P = (V2B_PROJ)
for p in ((V2B_PROJ + '/code/blockout_gold/indoor_v30/dsh_in/eval'), f'{P}/code/common/scripts',
          f'{P}/code/blockout_gold/blk_v17', f'{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd', f'{P}/data/_scout/sekai_v2b_trial/code/init_other'):
    sys.path.insert(0, p)
import gpu_render as GR, people_patch, hd_patch, other_palette
people_patch.install(GR); hd_patch.install(GR); other_palette.install(GR)
W_, OUTD = sys.argv[1:3]; IN = os.environ.get("INTEG_IN") or f"{os.environ['V2B_HV']}/e42w/n6f/{W_}/scene.json"; os.makedirs(OUTD + "/img", exist_ok=True)
SKIP = ("wall", "floor", "ceiling", "rug", "window", "door", "picture", "mirror", "curtain", "textile", "human", "board", "light", "lintel", "frame", "beam", "column")
g = np.linspace(-.4, .4, 3); U = np.array([[x, y, z] for x in g for y in g for z in g])
s = json.load(open(IN)); FR = s["frames"]; FI = {int(f["frame"]): i for i, f in enumerate(FR)}
furn = []
for o in s["objects"]:
    c = str(o.get("category", "")) + " " + str(o.get("id", ""))
    if o.get("kind") in ("human", "dynamic") or any(x in c.lower() for x in SKIP): continue
    for b in (o.get("parts") or [b for b in o.get("boxes", []) if b.get("frame", -1) == -1]):
        if "center" in b: furn.append((o["id"], np.array(b["center"], float), np.array(b["size"], float) / 2 + 1e-3, np.array(b.get("R", np.eye(3)), float), set(o.get("hide_frames") or []), set(o["show_frames"]) if o.get("show_frames") is not None else None))
FC = np.array([f[1] for f in furn]); FS = np.array([f[2] for f in furn]); FRm = np.array([f[3] for f in furn])
GATES = set(os.environ.get("SEAT3G_GATES", "occl").split(","))      # v8b: photo / limit / moved gates lost good v7 shifts (Loc05 Loc15 Loc43 Loc23 Loc34) -> off by default, values still logged
MOVED = set(x for x in os.environ.get("INTEG_MOVED", "").split(",") if x)
CAMIN = {}      # v8b (a): runs camin will reseat / hide (scan before seat3f): "hid:f0-f1;..." -> seat3f leaves runs overlapping them (+-12 ramp)
for x_ in os.environ.get("INTEG_CAMIN", "").split(";"):
    if ":" in x_: h_, r_ = x_.split(":"); CAMIN.setdefault(h_, []).append(tuple(int(v) for v in r_.split("-")))
BASEP = os.environ.get("INTEG_BASE") or f"{os.environ['V2B_HV']}/e42w/n6f/{W_}/scene.json"
furnB = [x for x in furn if x[0] not in MOVED]      # same furniture, moved objects at their base-scene geometry
if MOVED and os.path.exists(BASEP):
    for o in json.load(open(BASEP))["objects"]:
        if o.get("id") not in MOVED: continue
        c = str(o.get("category", "")) + " " + str(o.get("id", ""))
        if o.get("kind") in ("human", "dynamic") or any(x in c.lower() for x in SKIP): continue
        for b in (o.get("parts") or [b for b in o.get("boxes", []) if b.get("frame", -1) == -1]):
            if "center" in b: furnB.append((o["id"], np.array(b["center"], float), np.array(b["size"], float) / 2 + 1e-3, np.array(b.get("R", np.eye(3)), float), set(o.get("hide_frames") or []), set(o["show_frames"]) if o.get("show_frames") is not None else None))
def conf_base(pts, w, f, J0):
    """conflict fraction against furnB (moved objects at base geometry)"""
    if not furnB: return 0.
    C_ = np.array([x[1] for x in furnB]); S_ = np.array([x[2] for x in furnB]); R_ = np.array([x[3] for x in furnB])
    a_ = np.array([(f not in x[4]) and (x[5] is None or f in x[5]) for x in furnB]) & (np.linalg.norm(C_[:, :2] - J0[:2], axis=1) < 2.5)
    if not a_.any(): return 0.
    q = np.einsum("nfi,fij->nfj", pts[:, None, :] - C_[a_][None], R_[a_]); ins = np.all(np.abs(q) <= S_[a_][None], axis=2).any(1)
    return float((ins * w).sum() / w.sum())
def vis_frac(J, cam, f, act):
    """fraction of joints J (n,3) whose ray from cam is not blocked by an active furniture part (slab test)"""
    c, h, Rr = FC[act], FS[act], FRm[act]
    if len(c) == 0: return 1.
    vis = 0
    for p in J:
        oo = np.einsum("fi,fij->fj", cam - c, Rr); d = np.einsum("i,fij->fj", p - cam, Rr); d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        t1 = (-h - oo) / d; t2 = (h - oo) / d; tn = np.minimum(t1, t2).max(1); tf = np.maximum(t1, t2).min(1)
        vis += not np.any((tn <= tf) & (tf > .02) & (tn < .97))
    return vis / len(J)
fl = [o for o in s["objects"] if o.get("category") == "floor" and o.get("poly")]
LV = sorted(set(round(p[2], 2) for o in fl for p in o["poly"]))
def floor_at0(z):
    c = [v for v in LV if v <= z + .3]; return max(c) if c else (min(LV) if LV else -1e9)
def floor_at(z):
    v = floor_at0(z)
    if z - v <= 1.6: return v
    bt = FC[:, 2] - FS[:, 2]; bt = bt[(bt >= z - 1.6) & (bt <= z - .2)]
    return float(np.percentile(bt, 25)) if len(bt) >= 5 else v
def pts_of(h, f):
    out = []; vols = []
    for sh_, M, col in GR.posed_person_parts(h, f):
        M = np.asarray(M, float); out.append((M[:3, :3] @ U.T).T + M[:3, 3]); vols.append(abs(np.linalg.det(M[:3, :3])))
    return np.concatenate(out), np.repeat(np.array(vols) / 27., 27)
def active(f): return np.array([(f not in x[4]) and (x[5] is None or f in x[5]) for x in furn])
def conf(pts, w, idx, act, T=None):
    """pts (n,3), w (n,), idx furniture subset; T (k,3) translations -> (k,) conflict fraction"""
    if T is None: T = np.zeros((1, 3))
    idx = idx[act[idx]]
    if len(idx) == 0: return np.zeros(len(T))
    out = []
    for k0 in range(0, len(T), 150):      # chunks: k x n x F x 3 stays < 100 MB
        q = pts[None, :, None, :] + T[k0:k0 + 150, None, None, :] - FC[idx][None, None]                # k,n,F,3
        q = np.einsum("knfi,fij->knfj", q, FRm[idx]); ins = np.all(np.abs(q) <= FS[idx][None, None], axis=3).any(2)   # k,n
        out.append((ins * w[None]).sum(1) / w.sum())
    return np.concatenate(out)
SEATW = ("seat", "sofa", "couch", "chair", "armchair", "recliner", "stool", "bench", "ottoman", "loveseat")
OBJ = {o["id"]: o for o in s["objects"]}
def cushion(oid, pel, fz):
    """highest flat part of seat object oid: z-size < .6, both xy sizes >= .35, top in [fz+.30, fz+.70], footprint within .6 m of the pelvis"""
    best = None
    for p in OBJ[oid].get("parts") or [b for b in OBJ[oid].get("boxes", []) if b.get("frame", -1) == -1]:
        C = np.array(p["center"], float); S = np.array(p["size"], float); R = np.array(p.get("R", np.eye(3)), float)
        ext = np.abs(R) @ S                                  # world-axis extent
        top = C[2] + ext[2] / 2
        if ext[2] >= .6 or min(S[0], S[1]) < .35 or not (fz + .30 <= top <= fz + .70): continue
        q = (pel - C) @ R; d = float(np.linalg.norm(np.maximum(np.abs(q[:2]) - S[:2] / 2, 0)))
        if d > .6: continue
        if best is None or (d, -top) < (best[0], -best[1]): best = (d, top, C, S, R)
    return best

PP = (V2B_HV + "/help9/pp10"); QW = (V2B_QWEN_BASE + "/v1/chat/completions"); UP = np.array([0., 0., 1.])
Q = ("只判断照片中红框标出的人 P1。P1 当前的姿态属于哪项：坐着／站着或弯腰站立／蹲或跪／躺或半躺／正在起身或坐下／无法判断？"
     "不要根据附近有椅子或沙发推断姿态，只看身体本身：臀部是否落在座面上、大腿是否大致水平。"
     '输出格式：{"answer": "坐着|站着或弯腰站立|蹲或跪|躺或半躺|正在起身或坐下|无法判断", "evidence": "一句话"}')
AN = ["坐着", "站着或弯腰站立", "蹲或跪", "躺或半躺", "正在起身或坐下", "无法判断"]
def b64(im): return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
def ask(imgs):
    body = dict(model="qwen3.8", temperature=0, max_tokens=200, chat_template_kwargs=dict(enable_thinking=False),
                messages=[{"role": "system", "content": "你是照片核对员，只根据照片里看得见的东西回答。只输出一行 JSON。"},
                          {"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64(i)}} for i in imgs] + [{"type": "text", "text": Q}]}])
    for k in range(3):
        try:
            t = json.loads(urllib.request.urlopen(urllib.request.Request(QW, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=180).read())["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", t, re.S); a = str(json.loads(m.group(0)).get("answer", "")).strip() if m else ""
            return a if a in AN else None
        except Exception: time.sleep(5)
    return None
def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i; return i / u if u > 0 else 0.
K_ = W_.rsplit("_", 2)[0]
try: SAM = json.load(open(f"{PP}/{W_}/sam/{K_}.json"))
except Exception: SAM = {"dets": []}
Wd, Hd = s["width"], s["height"]
def proj_box(J, fi):
    M = np.asarray(FR[fi]["c2w"], float); K = np.asarray(FR[fi]["K"], float); p = (np.linalg.inv(M) @ np.c_[J, np.ones(len(J))].T).T[:, :3]
    p = p[p[:, 2] > .1]
    if len(p) < 10: return None
    uv = (K @ p.T).T; uv = uv[:, :2] / uv[:, 2:3]; lo = uv.min(0); hi = uv.max(0)
    return [float(max(0, lo[0])), float(max(0, lo[1])), float(min(Wd, hi[0])), float(min(Hd, hi[1]))]
log = []; changed = False
for h in [o for o in s["objects"] if o.get("kind") == "human" and not o.get("is_observer")]:
    fs = sorted(int(k) for k in h["poses"] if int(k) in FI)
    if not fs: continue
    info = {}
    for f in fs[::3]:
        try: pts, w = pts_of(h, f)
        except Exception: continue
        J = np.asarray(h["poses"][str(f)], float)[:24, :3]; near = np.where(np.linalg.norm(FC[:, :2] - J[0, :2], axis=1) < 2.5)[0]; act = active(f)
        c = float(conf(pts, w, near, act)[0])
        if c < .12: continue
        by = {}
        for i in near[act[near]]:
            q = np.einsum("ni,ij->nj", pts - FC[i], FRm[i]); m = np.all(np.abs(q) <= FS[i], axis=1)
            if m.any(): by[furn[i][0]] = by.get(furn[i][0], 0) + float((m * w).sum())
        oid = max(by, key=by.get) if by else None
        cat = (str(OBJ[oid].get("category", "")) + " " + oid).lower() if oid in OBJ else ""
        if oid and any(x in cat for x in SEATW): info[f] = (c, oid, bool(J[0, 2] - floor_at(J[0, 2]) > .65))
    runs = []
    for f in sorted(info):
        if runs and f - runs[-1][-1] <= 6 and info[f][1:] == info[runs[-1][-1]][1:]: runs[-1].append(f)
        else: runs.append([f])
    mg = []      # v4: merge runs on the same seat with gaps <= 120 frames (8 s) -> no flicker between fixed and unfixed stretches (Loc26 child)
    for r in runs:
        if mg and info[r[0]][1:] == info[mg[-1][-1]][1:] and r[0] - mg[-1][-1] <= 120: mg[-1] = mg[-1] + r
        else: mg.append(list(r))
    runs = mg
    def getvotes(r):
        votes = []
        for f in [r[0], r[len(r) // 2], r[-1]]:
            fi = FI[f]; bx = proj_box(np.asarray(h["poses"][str(f)], float)[:24, :3], fi)
            dets = [d for d in SAM["dets"] if int(d["j"]) == fi and d["prompt"] == "person" and d["score"] >= .3]
            if bx is None or not dets: votes.append(None); continue
            d = max(dets, key=lambda d: iou(d["box"], bx))
            if iou(d["box"], bx) < .25: votes.append(None); continue
            im = cv2.imread(FR[fi]["image"])
            if im is None: votes.append(None); continue
            x0, y0, x1, y1 = [int(v) for v in d["box"]]; full = im.copy(); cv2.rectangle(full, (x0, y0), (x1, y1), (0, 0, 255), 3)
            cv2.putText(full, "P1", (x0, max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
            mx, my = int(.6 * (x1 - x0)), int(.6 * (y1 - y0)); crop = full[max(0, y0 - my):min(Hd, y1 + my), max(0, x0 - mx):min(Wd, x1 + mx)]
            cv2.imwrite(f"{OUTD}/img/{W_}_{h['id']}_{f}.jpg", full); votes.append(ask([full, crop]))
        return votes
    def dec(v):
        leg = [x for x in v if x and x != "无法判断"]
        return "sit" if len(leg) >= 2 and all(x == "坐着" for x in leg) else "other"
    items = []
    for r in runs:
        if r[-1] - r[0] < 10: items.append((r, None)); continue
        v = getvotes(r)
        if items and items[-1][1] is not None and dec(v) == "sit" and dec(items[-1][1]) == "sit" and info[r[0]][1] == info[items[-1][0][-1]][1] and r[0] - items[-1][0][-1] <= 120:
            items[-1] = (items[-1][0] + r, items[-1][1] + v)
        else: items.append((r, v))
    for r, votes in items:
        a, b = r[0], r[-1]; oid = info[a][1]; rec = dict(h=h["id"], run=[a, b], obj=oid, conf_before=round(float(np.mean([info[f][0] for f in r])), 3))
        if votes is None: rec["act"] = "short"; log.append(rec); continue
        if any(a - 12 <= c1 and c0 <= b + 12 for c0, c1 in CAMIN.get(h["id"], [])): rec["act"] = "skip_camin"; log.append(rec); continue
        rec["votes"] = votes; leg = [v for v in votes if v and v != "无法判断"]
        if len(leg) >= 2 and all(v == "站着或弯腰站立" for v in leg):      # standing branch: smallest rigid shift out of the furniture (pfix v1 cost)
            run_f = [f for f in fs if a <= f <= b]; smp = run_f[:: max(1, len(run_f) // 6)][:6]; data = []
            if MOVED and "moved" in GATES:      # v8 (b1): conflict made by this chain's own furniture move?
                cb_ = []
                for f in smp:
                    try: pts_b, w_b = pts_of(h, f)
                    except Exception: continue
                    cb_.append(conf_base(pts_b, w_b, f, np.asarray(h["poses"][str(f)], float)[0, :3]))
                rec["conf_base"] = round(float(np.mean(cb_)), 3) if cb_ else None
                if cb_ and np.mean(cb_) < .12: rec["act"] = "skip_moved_furn"; log.append(rec); continue
            for f in smp:
                pts, w = pts_of(h, f); J = np.asarray(h["poses"][str(f)], float)[:24, :3]
                near = np.where(np.linalg.norm(FC[:, :2] - J[0, :2], axis=1) < 2.5)[0]; cam = np.asarray(FR[FI[f]]["c2w"], float)[:3, 3]
                data.append((pts, w, near, active(f), cam, J))
            gx = np.arange(-.45, .451, .05); TT = np.array([[x, y, 0.] for x in gx for y in gx])
            ca = np.mean([conf(d[0], d[1], d[2], d[3], TT) for d in data], 0)
            ray = np.mean([(d[5][0] - d[4])[:2] / (np.linalg.norm((d[5][0] - d[4])[:2]) + 1e-9) for d in data], 0); ray /= np.linalg.norm(ray) + 1e-9
            al_ = TT[:, :2] @ ray; pe = np.linalg.norm(TT[:, :2] - al_[:, None] * ray[None], axis=1)
            cost = ca + .25 * pe + .08 * np.abs(al_); k = int(cost.argmin()); t = TT[k]
            rec.update(t=[round(float(x), 2) for x in t], conf_after=round(float(ca[k]), 3))
            if ca[k] > .06 or not np.any(t): rec["act"] = "stand_revert"; log.append(rec); continue
            rec["at_limit"] = bool(np.max(np.abs(t[:2])) >= gx.max() - 1e-6)
            if rec["at_limit"] and "limit" in GATES: rec["act"] = "stand_at_limit"; log.append(rec); continue      # v8 (b2)
            ib_, ia_, vb_, va_ = [], [], [], []      # v8 (b3) photo IoU, (b4) joint visibility
            for (pts_, w_, near_, act_, cam_, J_), f in zip(data, smp):
                fi = FI[f]; dets = [d for d in SAM["dets"] if int(d["j"]) == fi and d["prompt"] == "person" and d["score"] >= .3]
                b0_, b1_ = proj_box(J_, fi), proj_box(J_ + t, fi)
                if dets and b0_ and b1_: ib_.append(max(iou(d["box"], b0_) for d in dets)); ia_.append(max(iou(d["box"], b1_) for d in dets))
                vb_.append(vis_frac(J_, cam_, f, act_)); va_.append(vis_frac(J_ + t, cam_, f, act_))
            rec.update(iou_b=round(float(np.mean(ib_)), 3) if ib_ else None, iou_a=round(float(np.mean(ia_)), 3) if ia_ else None,
                       vis_b=round(float(np.mean(vb_)), 3), vis_a=round(float(np.mean(va_)), 3))
            if "photo" in GATES and len(ib_) >= 2 and np.mean(ia_) < np.mean(ib_) - .03: rec["act"] = "stand_photo_worse"; log.append(rec); continue
            if "occl" in GATES and np.mean(va_) < np.mean(vb_) - .15: rec["act"] = "stand_occluded"; log.append(rec); continue
            run2 = [f for f in fs if a - 12 <= f <= b + 12]; n = len(run2)
            for i, f in enumerate(run2):
                al = min(1., (i + 1) / 12., (n - i) / 12.); P_ = np.asarray(h["poses"][str(f)], float); P_[:, :3] += al * t; h["poses"][str(f)] = P_.tolist()
            for bx_ in h.get("boxes", []):
                f = int(bx_.get("frame", -1))
                if f in run2: i = run2.index(f); al = min(1., (i + 1) / 12., (n - i) / 12.); bx_["center"] = (np.asarray(bx_["center"], float) + al * t).tolist()
            rec["act"] = "stand_shift"; rec["frames"] = n; changed = True; log.append(rec); continue
        if len(leg) < 2 or any(v != "坐着" for v in leg): rec["act"] = "qwen_unsure"; log.append(rec); continue
        if b - a < 20: rec["act"] = "short_sit"; log.append(rec); continue      # seat3d: a sit fix needs >= 20 frames (12-frame fades)
        run_f = [f for f in fs if a <= f <= b]; NEW = {}; why = ""
        seated = 0      # seat3e: already seated (thighs ~level, knees ahead of hips, pelvis within .25 m of the cushion top)
        for f in run_f:  # -> leave it (Loc25_mqvj1is: the man already sat, sunk a little into the sofa; rebuilt legs looked standing -> worse)
            J = np.asarray(h["poses"][str(f)], float)[:24, :3]; cu = cushion(oid, J[0], floor_at(J[0, 2]))
            if cu is None: continue
            fwd = np.cross(J[1] - J[2], UP); fwd[2] = 0; fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
            lev = all(abs(J[k][2] - J[hp][2]) < .15 and (J[k] - J[hp])[:2] @ fwd[:2] > .15 for hp, k in ((1, 4), (2, 5)))
            seated += lev and (J[0, 2] - cu[1]) < .25
        keep_legs = seated >= .6 * len(run_f); rec["seated_frac"] = round(seated / len(run_f), 2)   # seat3f: already sitting
        # shape -> rigid lift onto the cushion, original legs kept (seat3e skipped these and lost Loc22/Loc21 good fixes; Loc25 bad = rebuilt legs)
        for f in run_f:
            J = np.asarray(h["poses"][str(f)], float)[:24, :3]; fz = floor_at(J[0, 2]); cu = cushion(oid, J[0], fz)
            if cu is None: why = f"no cushion f{f}"; break
            d_, top, C, S_, R = cu; q = (J[0] - C) @ R; lim = np.maximum(S_[:2] / 2 - .12, .03); q[:2] = np.clip(q[:2], -lim, lim)
            tgt = C + R @ q; tgt[2] = top + .10
            back = None      # v3: front-to-back from the backrest (tall thin part nearest the cushion): pelvis = cushion centre + .03 m forward
            for p in OBJ[oid].get("parts") or []:   # along the backrest direction, nearest point kept along the seat's long side (sofas)
                pc = np.array(p["center"], float); ps = np.array(p["size"], float); pr = np.array(p.get("R", np.eye(3)), float); ex = np.abs(pr) @ ps
                if pc[2] + ex[2] / 2 > top + .2 and min(ex[0], ex[1]) < .3 and np.linalg.norm((pc - C)[:2]) < 1.2:
                    if back is None or np.linalg.norm((pc - C)[:2]) < np.linalg.norm((back - C)[:2]): back = pc
            if back is not None:
                fw = (C - back)[:2]; fw = fw / (np.linalg.norm(fw) + 1e-9); off = (tgt - C)[:2]
                tgt[:2] = C[:2] + (off - (off @ fw) * fw) + .03 * fw
            Jn = J + (tgt - J[0])[None]
            fwd = np.cross(J[1] - J[2], UP); fwd[2] = 0; nf = np.linalg.norm(fwd); fwd = fwd / nf if nf > 1e-6 else np.array([1., 0, 0])
            for hp, kn, an, ft in (() if keep_legs else ((1, 4, 7, 10), (2, 5, 8, 11))):
                th = np.linalg.norm(J[kn] - J[hp]); sh = np.linalg.norm(J[an] - J[kn])
                Jn[kn] = Jn[hp] + fwd * th; Jn[an] = Jn[kn] - UP * sh
                if Jn[an][2] < fz + .08: Jn[an][2] = fz + .08
                Jn[ft] = Jn[an] + fwd * .12; Jn[ft][2] = fz + .03
            NEW[f] = Jn
        if why: rec["act"] = "skip"; rec["why"] = why; log.append(rec); continue
        dxy = float(np.median([np.linalg.norm((NEW[f][0] - np.asarray(h["poses"][str(f)], float)[0, :3])[:2]) for f in run_f])); rec["dxy"] = round(dxy, 2)
        if dxy > .30: rec["act"] = "sit_far"; log.append(rec); continue      # seat3b: cushion of a different seat (multi-seat object) -> no jump
        old = {f: list(h["poses"][str(f)]) for f in run_f}
        for f in run_f:
            P_ = np.asarray(h["poses"][str(f)], float); P_[:24, :3] = NEW[f]; h["poses"][str(f)] = P_.tolist()
        chk = []
        for f in run_f[:: max(1, len(run_f) // 6)][:6]:
            pts, w = pts_of(h, f); J = np.asarray(h["poses"][str(f)], float)[:24, :3]; near = np.where(np.linalg.norm(FC[:, :2] - J[0, :2], axis=1) < 2.5)[0]
            fz = floor_at(J[0, 2]); cu = cushion(oid, J[0], fz); act = active(f)
            if cu is not None:      # v3: sitting ON the cushion is contact, not overlap -> the cushion parts of oid are left out of the recheck
                for i in near:
                    if furn[i][0] == oid and FC[i][2] + FS[i][2] <= cu[1] + .05: act[i] = False
            chk.append(float(conf(pts, w, near, act)[0]))
        rec["conf_after"] = round(float(np.mean(chk)), 3)
        if np.mean(chk) > .06:
            for f in run_f: h["poses"][str(f)] = old[f]
            rec["act"] = "revert"; log.append(rec); continue
        n = len(run_f)
        for i, f in enumerate(run_f):      # fade: blend new with old at both ends
            al = min(1., (i + 1) / 12., (n - i) / 12.); P_ = np.asarray(old[f], float); Pn = np.asarray(h["poses"][str(f)], float)
            P_[:24, :3] = P_[:24, :3] * (1 - al) + Pn[:24, :3] * al; h["poses"][str(f)] = P_.tolist()
        rec["act"] = "sit_lift" if keep_legs else "sit"; rec["frames"] = n; changed = True; log.append(rec)
if changed: json.dump(s, open(f"{OUTD}/{W_}.json", "w"))
json.dump(log, open(f"{OUTD}/{W_}.log.json", "w"), ensure_ascii=False, indent=1)
for x in log: print(json.dumps(x, ensure_ascii=False))

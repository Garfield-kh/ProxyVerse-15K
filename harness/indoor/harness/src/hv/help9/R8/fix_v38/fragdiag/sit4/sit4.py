"""sit4.py WINDOW OUTDIR [IN_SCENE]  (small test, production untouched)
Class: photo person SITS, model person STANDS next to (not inside) a seat -> seat3f never fires (it needs body/seat overlap >= .12).
The old sitfix_v2 fixed this (Loc13_mbggehs) but needed checker-picked moments; this is the general detector + the seat3f seating move.
Detector (sampled every 3rd frame, no window/scene names):
  standing shape: pelvis > .75 m above the local floor and > .22 m above the cushion top, knees not bent (hip-knee-ankle mean > 125, each > 115 deg, thigh drop > .5 thigh);
  slow: pelvis xy speed < .5 m/s (walking past chairs is not a candidate);
  a seat within 1 m: seat-like object (seat/sofa/couch/chair/armchair/recliner/stool/bench/ottoman/loveseat) that has a cushion part
  (flat, top .30-.70 m above floor) whose footprint is <= 1.0 m from the pelvis xy; frames where the body already overlaps that seat
  >= .12 are left to seat3f; another person's pelvis within .45 m of the cushion = occupied -> skip.
  runs: same seat, sampled gaps <= 6 frames; same-seat runs <= 120 frames apart merged; >= 20 frames.
Small question (seat3f / sitcal wording, qwen3.8, no thinking): 3 frames (start, mid, end), the SAM 'person' det matched to the projected
  body (IoU >= .20); act only when >= 2 legal answers and ALL are "sitting" (sitcal: unanimous sit 13/13 right; Loc42_mp25237_120 sit/sit/stand blocked).
Fix (seat3f seating move), two placements tried, best passing one kept (env SIT4_MODES, default centre,edge):
  centre = seat3f: pelvis onto the cushion centre +.03 m forward along the backrest direction; edge = sitfix: pelvis only pulled into the
  cushion footprint shrunk .12 (smallest move). z = top + .10; with a backrest the body is turned about the pelvis to face the seat's forward
  when it faces > 30 deg away; legs rebuilt sitting (knee = hip + fwd*thigh, ankle under the knee, foot forward on the floor); 12-frame fades.
  (inplace = sit down without moving was tried on Loc13_mbggehs: best photo IoU but the body sat behind the chair back -> dropped.)
Guards / revert: pose run >= 20 frames; pelvis move <= 1.0 m (median); recheck overlap with furniture (cushion contact excluded) <= .06;
  photo: the seated UPPER body's projected centre x inside the matched SAM box (+-25% width) on every vote frame (IoU was too strict:
  Loc13 looked right at IoU .45 -> .27, the seated body is nearer than the photo box); occupied = another SEATED pelvis within .5 m of the
  seating spot. Writes OUTDIR/WINDOW.json (only if changed) + .log.json (all candidate numbers).
"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
import sys, os, re, time, base64, urllib.request, json, numpy as np, cv2
P = (V2B_PROJ)
for p in ((V2B_PROJ + '/code/blockout_gold/indoor_v30/dsh_in/eval'), f'{P}/code/common/scripts',
          f'{P}/code/blockout_gold/blk_v17', f'{P}/code/blockout_gold/gold_seqrun_v20/v2far/hd', f'{P}/data/_scout/sekai_v2b_trial/code/init_other'):
    sys.path.insert(0, p)
import gpu_render as GR, people_patch, hd_patch, other_palette
people_patch.install(GR); hd_patch.install(GR); other_palette.install(GR)
W_, OUTD = sys.argv[1:3]; IN = sys.argv[3] if len(sys.argv) > 3 else f"{os.environ['V2B_HV']}/e42w/n6f/{W_}/scene.json"
os.makedirs(OUTD + "/img", exist_ok=True)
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
def conf(pts, w, idx, act):
    idx = idx[act[idx]]
    if len(idx) == 0: return 0.
    q = pts[:, None, :] - FC[idx][None]; q = np.einsum("nfi,fij->nfj", q, FRm[idx]); ins = np.all(np.abs(q) <= FS[idx][None], axis=2).any(1)
    return float((ins * w).sum() / w.sum())
def conf_obj(pts, w, oid, act):
    idx = np.array([i for i, x in enumerate(furn) if x[0] == oid], int)
    return conf(pts, w, idx, act) if len(idx) else 0.
SEATW = ("seat", "sofa", "couch", "chair", "armchair", "recliner", "stool", "bench", "ottoman", "loveseat")
NOTSEAT = ("table", "desk", "sink", "counter", "island", "cabinet", "bed", "toilet", "tub")
OBJ = {o["id"]: o for o in s["objects"]}
SEATS = [o["id"] for o in s["objects"] if o.get("kind") not in ("human", "dynamic") and any(x in (str(o.get("category", "")) + " " + o["id"]).lower() for x in SEATW)
         and not any(x in (str(o.get("category", "")) + " " + o["id"]).lower() for x in NOTSEAT)]      # v3: id too (h0_v_sink_7 was a seat)
def parts(oid): return OBJ[oid].get("parts") or [b for b in OBJ[oid].get("boxes", []) if b.get("frame", -1) == -1]
def cushion(oid, pel, fz, dmax=.6):
    """seat3f cushion(): highest flat part (z-size < .6, xy sizes >= .35, top in [fz+.30, fz+.70]) whose footprint is within dmax of the pelvis"""
    best = None
    for p in parts(oid):
        if "center" not in p: continue
        C = np.array(p["center"], float); S = np.array(p["size"], float); R = np.array(p.get("R", np.eye(3)), float)
        ext = np.abs(R) @ S; top = C[2] + ext[2] / 2
        if ext[2] >= .6 or min(S[0], S[1]) < .35 or not (fz + .30 <= top <= fz + .70): continue
        q = (pel - C) @ R; d = float(np.linalg.norm(np.maximum(np.abs(q[:2]) - S[:2] / 2, 0)))
        if d > dmax: continue
        if best is None or (d, -top) < (best[0], -best[1]): best = (d, top, C, S, R)
    return best
def backrest(oid, C, top):
    back = None
    for p in parts(oid):
        if "center" not in p: continue
        pc = np.array(p["center"], float); ps = np.array(p["size"], float); pr = np.array(p.get("R", np.eye(3)), float); ex = np.abs(pr) @ ps
        if pc[2] + ex[2] / 2 > top + .2 and min(ex[0], ex[1]) < .3 and np.linalg.norm((pc - C)[:2]) < 1.2:
            if back is None or np.linalg.norm((pc - C)[:2]) < np.linalg.norm((back - C)[:2]): back = pc
    return back
UP = np.array([0., 0., 1.])
def standing(J, fz):
    if J[0, 2] - fz <= .75: return False
    angs = []      # v2: Loc13_mbggehs stands with soft knees (130-157 deg) -> mean > 125, each > 115, thigh drop > .5 thigh length
    for hp, kn, an in ((1, 4, 7), (2, 5, 8)):
        a, b = J[hp] - J[kn], J[an] - J[kn]; angs.append(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1))))
        if (J[hp][2] - J[kn][2]) < .5 * np.linalg.norm(a): return False
    return min(angs) > 115 and np.mean(angs) > 125
def body_fwd(J):
    f = np.cross(J[1] - J[2], UP); f[2] = 0; n = np.linalg.norm(f); return f / n if n > 1e-6 else np.array([1., 0, 0])

PP = (V2B_HV + "/help9/pp10"); QW = (V2B_QWEN_BASE + "/v1/chat/completions")
Q = ("只判断照片中红框标出的人 P1。P1 当前的姿态属于哪项：坐着／站着或弯腰站立／蹲或跪／躺或半躺／正在起身或坐下／无法判断？"
     "不要根据附近有椅子或沙发推断姿态，只看身体本身：臀部是否落在座面上、大腿是否大致水平。"
     '输出格式：{"answer": "坐着|站着或弯腰站立|蹲或跪|躺或半躺|正在起身或坐下|无法判断", "evidence": "一句话"}')
AN = ["坐着", "站着或弯腰站立", "蹲或跪", "躺或半躺", "正在起身或坐下", "无法判断"]
NQ = [0]
def b64(im): return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
def ask(imgs):
    NQ[0] += 1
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
def body_box(h, f):
    """projected box of the posed body parts (not just joints: head/feet extents count)"""
    pts, _ = pts_of(h, f); return proj_box(pts, FI[f])

log = []; changed = False
HUM = [o for o in s["objects"] if o.get("kind") == "human" and not o.get("is_observer")]
for h in HUM:
    fs = sorted(int(k) for k in h["poses"] if int(k) in FI)
    if len(fs) < 20: continue
    PJ = {f: np.asarray(h["poses"][str(f)], float)[:24, :3] for f in fs}
    info = {}
    for i, f in enumerate(fs[::3]):
        J = PJ[f]; fz = floor_at(J[0, 2])
        if not standing(J, fz): continue
        f0, f1 = max(fs[0], f - 3), min(fs[-1], f + 3)
        if f0 in PJ and f1 in PJ and f1 > f0 and np.linalg.norm(PJ[f1][0, :2] - PJ[f0][0, :2]) / ((f1 - f0) / 15.) > .5: continue
        act = active(f); best = None
        for oid in SEATS:
            if not any(act[i_] for i_, x in enumerate(furn) if x[0] == oid): continue
            cu = cushion(oid, J[0], fz, 1.0)
            if cu and J[0, 2] - cu[1] > .22 and (best is None or cu[0] < best[1]): best = (oid, cu[0])      # pelvis well above the cushion (sitfix gate 3)
        if best is None: continue
        try:
            pts, w = pts_of(h, f)
            if conf_obj(pts, w, best[0], act) >= .12: continue      # seat3f's case (body inside the seat)
        except Exception: continue
        info[f] = best[0]
    runs = []
    for f in sorted(info):
        if runs and f - runs[-1][-1] <= 6 and info[f] == info[runs[-1][-1]]: runs[-1].append(f)
        else: runs.append([f])
    mg = []
    for r in runs:
        if mg and info[r[0]] == info[mg[-1][-1]] and r[0] - mg[-1][-1] <= 120: mg[-1] = mg[-1] + r
        else: mg.append(list(r))
    for r in mg:
        a, b = r[0], r[-1]; oid = info[a]; rec = dict(h=h["id"], run=[a, b], obj=oid)
        if b - a < 20: rec["act"] = "short"; log.append(rec); continue
        run_f = [f for f in fs if a <= f <= b]
        if len(run_f) < 20: rec["act"] = "short"; log.append(rec); continue      # v4: sparse poses (Loc? pq0 had 4 frames in 24)
        occ = False      # another person already on that cushion
        for f in run_f[::6]:
            cu = cushion(oid, PJ[f][0], floor_at(PJ[f][0, 2]), 1.0)
            if cu is None: continue
            for h2 in HUM:
                if h2 is h or str(f) not in h2["poses"]: continue
                # v3: occupied = someone else's pelvis within .5 m of THIS person's seating spot (a sofa with one person at the far end is free)
                q0 = (PJ[f][0] - cu[2]) @ cu[4]; lim = np.maximum(cu[3][:2] / 2 - .12, .03); q0[:2] = np.clip(q0[:2], -lim, lim); spot = cu[2] + cu[4] @ q0
                p2 = np.asarray(h2["poses"][str(f)], float)[0, :3]
                if np.linalg.norm((p2 - spot)[:2]) < .5 and -.15 < p2[2] - cu[1] < .30: occ = True      # v4: only a SEATED other (pelvis near the cushion top)
        if occ: rec["act"] = "occupied"; log.append(rec); continue
        votes = []; vf = []; body_box_old = {}
        for f in [a, run_f[len(run_f) // 2], b]:
            fi = FI[f]; bx = body_box(h, f)
            dets = [d for d in SAM["dets"] if int(d["j"]) == fi and d["prompt"] == "person" and d["score"] >= .3]
            if bx is None or not dets: votes.append(None); continue
            d = max(dets, key=lambda d: iou(d["box"], bx))
            if iou(d["box"], bx) < .20: votes.append(None); continue
            im = cv2.imread(FR[fi]["image"])
            if im is None: votes.append(None); continue
            x0, y0, x1, y1 = [int(v) for v in d["box"]]; full = im.copy(); cv2.rectangle(full, (x0, y0), (x1, y1), (0, 0, 255), 3)
            cv2.putText(full, "P1", (x0, max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
            mx, my = int(.6 * (x1 - x0)), int(.6 * (y1 - y0)); crop = full[max(0, y0 - my):min(Hd, y1 + my), max(0, x0 - mx):min(Wd, x1 + mx)]
            cv2.imwrite(f"{OUTD}/img/{W_}_{h['id']}_{f}.jpg", full); v = ask([full, crop]); votes.append(v); vf.append((f, d["box"], iou(d["box"], bx))); body_box_old[f] = bx
        rec["votes"] = votes; leg = [v for v in votes if v and v != "无法判断"]
        if len(leg) < 2 or any(v != "坐着" for v in leg): rec["act"] = "qwen_not_sit"; log.append(rec); continue
        def build(mode):
            """mode centre = seat3f placement (cushion centre +.03 m forward along the backrest direction, body turned to face forward);
            mode edge = sitfix placement (pelvis only pulled into the cushion footprint shrunk .12 m, smallest move; legs along the seat forward)"""
            NEW = {}
            for f in run_f:
                J = PJ[f]; fz = floor_at(J[0, 2]); cu = cushion(oid, J[0], fz, 1.0)
                if cu is None: return None, f"no cushion f{f}"
                d_, top, C, S_, R = cu; q = (J[0] - C) @ R; lim = np.maximum(S_[:2] / 2 - .12, .03); q[:2] = np.clip(q[:2], -lim, lim)
                tgt = C + R @ q; tgt[2] = top + .10; back = backrest(oid, C, top); fwd = body_fwd(J); Jn = J.copy()
                if mode == "inplace":      # sit down where the body stands (seat edge within .35 m): the seat itself may be a little off
                    if d_ > float(os.environ.get("SIT4_INPL", ".35")): return None, f"inplace: seat {d_:.2f} m away f{f}"
                    tgt = J[0].copy(); tgt[2] = top + .10; back = None
                if back is not None:
                    fw = (C - back)[:2]; fw = fw / (np.linalg.norm(fw) + 1e-9); sf = np.array([fw[0], fw[1], 0.])
                    if mode == "centre":
                        off = (tgt - C)[:2]; tgt[:2] = C[:2] + (off - (off @ fw) * fw) + .03 * fw
                    ang = np.arctan2(fwd[0] * sf[1] - fwd[1] * sf[0], fwd @ sf)
                    if abs(np.degrees(ang)) > 30:      # turn the whole body about the pelvis to face the seat's forward
                        c_, s_ = np.cos(ang), np.sin(ang); Rz = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1.]]); Jn = (Jn - J[0]) @ Rz.T + J[0]
                    fwd = sf
                Jn = Jn + (tgt - J[0])[None]
                for hp, kn, an, ft in ((1, 4, 7, 10), (2, 5, 8, 11)):
                    th = np.linalg.norm(J[kn] - J[hp]); sh = np.linalg.norm(J[an] - J[kn])
                    Jn[kn] = Jn[hp] + fwd * th; Jn[an] = Jn[kn] - UP * sh
                    if Jn[an][2] < fz + .08: Jn[an][2] = fz + .08
                    Jn[ft] = Jn[an] + fwd * .12; Jn[ft][2] = fz + .03
                NEW[f] = Jn
            return NEW, ""
        def ub_box(f):      # upper body only (points above the pelvis): the photo box is usually the visible upper body (legs behind tables)
            pts, _ = pts_of(h, f); J = np.asarray(h["poses"][str(f)], float); pts = pts[pts[:, 2] > J[0, 2] - .05]
            return proj_box(pts, FI[f]) if len(pts) >= 10 else None
        old = {f: list(h["poses"][str(f)]) for f in run_f}
        def setp(NEW):
            for f in run_f:
                P_ = np.asarray(old[f], float); P_[:24, :3] = NEW[f]; h["poses"][str(f)] = P_.tolist()
        def restore():
            for f in run_f: h["poses"][str(f)] = old[f]
        ub0 = {f: ub_box(f) for f, _, _ in vf}; ph0 = float(np.median([iou(sb, ub0[f]) if ub0[f] else 0. for f, sb, _ in vf])) if vf else 0.
        rec["photo_before"] = round(ph0, 3); cands = []
        MODES = os.environ.get("SIT4_MODES", "centre,edge").split(",")
        for mode in MODES:
            NEW, why = build(mode)
            if NEW is None: rec[mode] = why; continue
            dxy = float(np.median([np.linalg.norm((NEW[f][0] - PJ[f][0])[:2]) for f in run_f]))
            if dxy > 1.0: rec[mode] = f"too_far {dxy:.2f}"; continue
            setp(NEW); chk = []
            for f in run_f[:: max(1, len(run_f) // 6)][:6]:
                pts, w = pts_of(h, f); J = NEW[f]; near = np.where(np.linalg.norm(FC[:, :2] - J[0, :2], axis=1) < 2.5)[0]
                cu = cushion(oid, J[0], floor_at(J[0, 2]), 1.0); act = active(f)
                if cu is not None:      # sitting ON the cushion is contact, not overlap
                    for i_ in near:
                        if furn[i_][0] == oid and FC[i_][2] + FS[i_][2] <= cu[1] + .05: act[i_] = False
                chk.append(conf(pts, w, near, act))
            ph = []; inx = []
            for f, sb, _ in vf:
                bx = ub_box(f); ph.append(iou(sb, bx) if bx else 0.)
                mw = .25 * (sb[2] - sb[0]); inx.append(bool(bx) and sb[0] - mw <= (bx[0] + bx[2]) / 2 <= sb[2] + mw)
                im = cv2.imread(FR[FI[f]]["image"])      # debug picture: red SAM, green before (upper body), blue after (upper body)
                if im is not None:
                    for bb, col in ((sb, (0, 0, 255)), (ub0[f], (0, 255, 0)), (bx, (255, 0, 0))):
                        if bb: cv2.rectangle(im, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), col, 2)
                    cv2.imwrite(f"{OUTD}/img/{W_}_{h['id']}_{f}_{mode}.jpg", im)
            phm = float(np.median(ph)) if ph else 0.; ov = float(np.mean(chk)); restore()
            rec[mode] = dict(dxy=round(dxy, 2), overlap=round(ov, 3), photo=round(phm, 3), centre_in=inx)
            # v3 photo gate (Loc13_mbggehs render: the seated body is nearer and bigger than the photo box but sits at the table like the photo,
            # IoU fell .45 -> .27 although it looks right): the seated upper body's centre x must stay inside the SAM box (+-25% width) on every vote frame
            if (ov <= .06 and inx and all(inx)) or os.environ.get("SIT4_FORCE") == mode: cands.append((phm, mode, NEW))
        if not cands: rec["act"] = "revert"; log.append(rec); continue
        phm, mode, NEW = max(cands, key=lambda x: x[0]); setp(NEW); n = len(run_f)
        for i, f in enumerate(run_f):      # 12-frame fades at both ends
            al = min(1., (i + 1) / 12., (n - i) / 12.); P_ = np.asarray(old[f], float); Pn = np.asarray(h["poses"][str(f)], float)
            P_[:24, :3] = P_[:24, :3] * (1 - al) + Pn[:24, :3] * al; h["poses"][str(f)] = P_.tolist()
        rec["act"] = "sit_" + mode; rec["frames"] = n; changed = True; log.append(rec)
if changed: json.dump(s, open(f"{OUTD}/{W_}.json", "w"))
json.dump(dict(qwen_calls=NQ[0], log=log), open(f"{OUTD}/{W_}.log.json", "w"), ensure_ascii=False, indent=1)
print(W_, "qwen", NQ[0], "changed", changed)
for x in log: print(json.dumps(x, ensure_ascii=False))

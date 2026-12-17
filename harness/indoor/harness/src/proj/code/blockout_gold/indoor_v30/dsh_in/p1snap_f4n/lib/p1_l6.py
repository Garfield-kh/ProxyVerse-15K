"""L6 detectors + repair lanes + gates (local_p1). Skeleton as the AD 2h chain: every repair module is a lane; after each lane the scene is
compared with the previous one by the gate (GT-depth err_c_approx / hole, chk_in.Metric, tol 5e-4; new fragments forbidden) -> IN / OUT / NOOP in chain.tsv;
the L2 layer has two candidates (st_fit closed shell vs GT-mesh planes + W200 closure) -> BEST.
Lanes: chk_in W204 W203 W206 W205 W200 W201 W202 (gold harness, thresholds = gold) then the new indoor lanes:
  W216 OBJ_OUTSIDE_SHELL  static object (not opening / structure / hanging) centre outside every floor polygon by > 0.30 m AND the input depth never sees a surface at it but sees through it
                          in >= 2 frames (v2: objects seen through windows / doors are real)
                          fix: estimated object pushed back inside along the wall normal; GT object (ADT) -> report (the shell is wrong there)
  W217 FURN_INTERPEN      v2: two static estimated objects whose PART volumes interpenetrate > 25 % of the smaller one (p1_w217.py; openings, structure,
                          hangings excluded; chair-under-table / PC-on-desk do not count because parts, not envelopes, are tested)
                          fix: smaller one moved out along the axis of least penetration
  W218 GT_OBJ_MISSING     (object-GT datasets) GT object seen in >= 10 frames, max side >= 0.30 m (v2), no scene object within max(0.25 m, half diag) and not inside
                          any built part (+5 cm) -> fix: add GT box
  W219 MOVED_OBJ_FROZEN   (object-GT datasets) GT object moving >= 5 cm in the window (h round; was > 0.30 m) built static or not built -> fix: template parts
                          moved rigidly by the GT pose per frame (several parts -> dynamic components, gold style), not built -> GT box track; GT lane, gate reports only
  W220 PERSON_NOT_IN_LAYER  Mask2Former person mask >= 2 % of the image in >= 6 consecutive frames with no layer person projecting onto it
                          (v2: masks entering from the bottom edge that stay below the upper 40 % = the wearer's own arm / legs, ignored)
                          fix: none deterministic (needs a person fit) -> flagged for L5 with frames
  W221 STRUCT_HOLE        input depth (materials, people masked) sees a surface where the blockout renders nothing, > 12 % of a frame (gold max 10.1 %)
                          fix: floor / ceiling polygons + wall slabs rebuilt from the hole pixels of the input depth (p1_w221.py); run on every
                          L2 candidate before BEST (it is part of the room layer)
  W222 OBJ_IN_FREE_SPACE  big estimated static object (>= 2 m3) whose PARTS the input depth sees through (>= 70 % of 7^3 samples per part, >= 2 frames;
                          gold tally: gold max 0.69 among >= 2 m3) or that
                          contains the camera wearer's head path -> greedy axis cuts in the box frame (template kept), removed if < 12 % stays (p1_w222.py)
  W223 WALL_OPENING_MISSING  photo door / window (M2F) on a built wall face with no door / window entity there -> embedded door / window
                          entity, glass when the photo also labels it window (p1_w223.py). v3: built openings
                          cut out of the mask, >= 45 frames, fill >= 0.75, width >= 0.5 / 0.4 m; not on ADT (GT openings). Gold FP 0/20
  W224 FLOOR_STEP_SLAB     floor polygon 5-30 cm above the main floor, touching it, not stairs / platform -> snapped to the main level
  W225 BIG_BOX_AT_LENS     estimated static object front-most in >= 10 % of the image while the input depth sees >= 30 % of those pixels farther,
                          big-frames x see-through >= 35 (gold max 28.4) -> regenerated from the L1 voxels (p1_w225.py / p1_regen.py); GT -> report.
                          gate: err_c drop >= 0.01 and hole rise <= 0.01 also accepted (hole is already inside err_c)
usage: CUDA_VISIBLE_DEVICES=g python p1_l6.py SID"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_CONDA = _v2b_os.environ["V2B_CONDA"]
import sys, os, json, time, copy, csv, subprocess, re, numpy as np
from tcommon import *
import humpen as HP, chk_in as CK, p1_w221 as W221, p1_w222 as W222, p1_w217 as W217, p1_w223 as W223, p1_w225 as W225, p1_w227 as W227, p1_w229 as W229, p1_w230 as W230, p1_w231 as W231, p1_w232 as W232, p1_w234 as W234, p1_w235 as W235
sid = sys.argv[1]; o = od(sid); t0 = time.time(); PYO = (V2B_CONDA + "/envs/main/bin/python"); PYR = (V2B_CONDA + "/envs/rgbd/bin/python")
chain = []; pk = CK.Pkg(pkg(sid)); metric = CK.Metric(pk)


def row(lane, res, n, mb, ma, note=""):
    chain.append([lane, res, n, mb and mb["err_c_approx"], ma and ma["err_c_approx"], mb and mb["hole"], ma and ma["hole"], note])


# ---- helpers
def corners(p):
    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float) / 2
    g = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float); return c + (g * s) @ R.T
def env(x):
    Pt = np.concatenate([corners(p) for p in (x.get("parts") or x["boxes"])]); return Pt.min(0), Pt.max(0)
def is_gt(x): return x["id"].startswith("adt_") or "adt" in json.dumps(x.get("provenance", "")).lower()
def statics(s): return [x for x in s["objects"] if x.get("kind") == "static" and (x.get("parts") or x.get("boxes"))]
def move(x, d):
    for p in (x.get("parts") or []) + x.get("boxes", []):
        p["center"] = (np.array(p["center"]) + d).tolist()
import cv2
class Path:
    def __init__(self, v): self.vertices = np.asarray(v, float); self._c = self.vertices.astype(np.float32).reshape(-1, 1, 2)
    def contains_point(self, xy): return cv2.pointPolygonTest(self._c, (float(xy[0]), float(xy[1])), False) >= 0
def floors(s): return [Path(np.array(x["poly"])[:, :2]) for x in s["objects"] if x.get("category") == "floor" and "poly" in x]
def gate225(a, b, sa=None, sb=None):
    """W225 gate: err_c already counts unrendered pixels as error 1.0, so the hole term double-counts; accept when err_c
    drops >= 0.01 and hole rises <= 0.01 (or the standard gate passes). Only for W225 (+ the estfill voxels it regenerates).
    Hard condition: the person-frames penetrating static furniture (humpen.hum_s, same count as the eval row) must not increase."""
    if sa is not None and sb is not None:
        pa, pb = HP.hum_s(sa)["penetrating"], HP.hum_s(sb)["penetrating"]
        if pb > pa: print("W225 gate: person-in-furniture frames", pa, "->", pb, "-> OUT"); return True
    if not CK.worse(a, b): return False
    return not (a["err_c_approx"] - b["err_c_approx"] >= 0.01 and b["hole"] - a["hole"] <= 0.01)
def lane(name, det, fix, worse=None):
    global sc, m_cur
    worse = worse or (lambda a, b, sa=None, sb=None: CK.worse(a, b))
    items = det(sc)
    if not items: row(name, "NOOP", 0, m_cur, m_cur); return items
    if fix is None: row(name, "FLAG", len(items), m_cur, m_cur, "no deterministic fix -> L5"); return items
    trial = copy.deepcopy(sc); n = fix(trial, items)
    if not n: row(name, "FLAG", len(items), m_cur, m_cur, "nothing fixable"); return items
    mt = metric(trial, sdir)
    if worse(m_cur, mt, sc, trial): row(name, "OUT", len(items), m_cur, mt, "gate: depth metric worse"); return items
    row(name, "IN", len(items), m_cur, mt, f"fixed {n}"); sc, m_cur = trial, mt; return items
# W216
def d216(s):
    fl = floors(s); out = []
    if not fl: return out
    for x in statics(s):
        lo, hi = env(x); c = (lo + hi) / 2
        if any(p.contains_point(c[:2]) for p in fl): continue
        dist = min(np.min(np.linalg.norm(p.vertices - c[:2], axis=1)) for p in fl)
        if dist <= 0.30 or W217.EXC.search(f"{x.get('category', '')} {x['id']}"): continue      # v2 gold tally: radiator 0.25 m, railings
        # v2 (gold tally): objects seen through windows / doors are real -> only flag when the input depth never sees a surface at the object
        # (centre + corners shrunk to 60 %) and sees through it in >= 2 frames
        X = np.vstack([c, c + (corners_env(lo, hi) - c) * 0.6]); pr = pk.probe(X, pk.vis[::2])
        if (pr == 1).sum() == 0 and (pr == 2).sum() >= 2:
            out.append(dict(id=x["id"], gt=is_gt(x), c=c[:2].tolist(), d=round(float(dist), 2)))
    return out
def corners_env(lo, hi): return np.array([[a, b, d] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for d in (lo[2], hi[2])])
def f216(s, items):
    fl = floors(s); n = 0; byid = {x["id"]: x for x in s["objects"]}
    for it in items:
        if it["gt"]: continue
        c = np.array(it["c"]); best = None
        for p in fl:
            V = p.vertices; j = np.argmin(np.linalg.norm(V - c, axis=1)); dvec = V[j] - c
            if best is None or np.linalg.norm(dvec) < np.linalg.norm(best): best = dvec
        if best is not None and np.linalg.norm(best) < 1.5:
            move(byid[it["id"]], np.r_[best * (1 + 0.15 / max(np.linalg.norm(best), 1e-6)), 0]); n += 1
    return n
# W217
def d217(s): return W217.detect(statics(s), is_gt)
def f217(s, items):
    if ds_of(sid) in ("lamar", "egobody") and os.environ.get("P1_W217C", "1") == "1": return W217.carve(s, items)   # j round: scan-fitted pairs carved, not moved
    byid = {x["id"]: x for x in s["objects"]}; done = set(); n = 0
    for it in items:
        if it["small"] in done: continue
        a0, a1 = env(byid[it["small"]]); b0, b1 = env(byid[it["big"]]); best = None
        for ax in (0, 1):
            for sgn, dd in ((1, b1[ax] - a0[ax]), (-1, a1[ax] - b0[ax])):
                if best is None or dd < best[0]: best = (dd, ax, sgn)
        if best[0] < 0.6:
            d = np.zeros(3); d[best[1]] = best[2] * (best[0] + 0.01); move(byid[it["small"]], d); done.add(it["small"]); n += 1
    return n
# W218 / W219 (object GT)
OG = f"{pkg(sid)}/materials/labels/objects_gt.json"; GTO = jload(OG)["objects"] if os.path.exists(OG) else []
def d218(s):
    if not GTO: return []
    cs = [((lambda e: (e[0] + e[1]) / 2)(env(x))) for x in s["objects"] if x.get("kind") in ("static", "dynamic") and (x.get("parts") or x.get("boxes"))]
    cs = np.array(cs) if cs else np.zeros((0, 3)); out = []
    allparts = [p for x in s["objects"] if x.get("kind") in ("static", "dynamic", "stuff") for p in W217.parts(x)]
    for g in GTO:
        if g.get("frames_in_view", 0) < 3 or max(g["size"]) < 0.12 or g["category"] in ("door", "shelter"): continue
        if max(g["size"]) < 0.30 or g.get("frames_in_view", 0) < 10: continue          # v2 (gold tally): small GT items (books, magazines, cups) are not a layer defect
        c = np.array(g["center"]); r = max(0.25, 0.5 * float(np.linalg.norm(g["size"])))
        if len(cs) and np.min(np.linalg.norm(cs - c, axis=1)) <= r: continue
        if any(W217.inside(c[None], [(pc, pR, ps + 0.10)])[0] for pc, pR, ps in allparts): continue   # contained in a built object
        out.append(g)
    return out
def f218(s, items):
    for g in items:
        sz = np.maximum(np.array(g["size"], float), 0.05)
        b = dict(frame=-1, center=g["center"], size=sz.tolist(), R=g["R"])
        s["objects"].append(dict(id=g["id"] + "_p1gt", category=g["category"], kind="static", boxes=[b], parts=[dict(b, shape="box")], restored_by="W218 GT box"))
    return len(items)
SMALL_DYN = 0.35  # built envelope max side below this -> GT 3-D box track: the L7 5 cm thickening (bottom kept) of a 1 cm tablet / mug handle shifts it 2 cm toward the lens when held (work136 err 0.062 -> 0.070 with rigid parts); bigger objects keep their template parts
MOVE_MIN = 0.05   # BlackTablet: every GT object that visibly moves in the window (>= 5 cm) follows its GT pose per frame
def adt_poses(ids):
    """per window frame the GT object pose T_f (blockout frame, scene_objects.csv nearest timestamp) and T_mid (the pose objects_adt.py built the
    static object with: nearest to the middle frame) for ADT objects"""
    from scipy.spatial.transform import Rotation as Rr
    segs = jload(f"{GOLD}/_work_mesh/segs.json"); S = segs[sid]; seq = f"{P}/data/adt/{S['seq']}"
    cmw = jload(f"{GOLD}/_work_mesh/segs/{sid}/cameras.json"); spec = jload(f"{GOLD}/_work_mesh/specs/{S['spec']}.json")
    tns = [spec["frames"][f["src_index"]]["t"] for f in cmw["frames"]]; tmid = tns[len(tns) // 2]
    inst = jload(f"{seq}/instances.json"); n2u = {"adt_" + v["instance_name"]: u for u, v in inst.items()}; want = {n2u[i]: i for i in ids if i in n2u}
    rows = {}; static_row = {}
    for r in csv.DictReader(open(f"{seq}/scene_objects.csv")):
        if r["object_uid"] in want:
            if int(r["timestamp[ns]"]) == -1: static_row.setdefault(r["object_uid"], r)    # objects_adt.py builds with this row when it exists (dt = 0)
            else: rows.setdefault(r["object_uid"], []).append(r)
    box = {}
    for r in csv.DictReader(open(f"{seq}/3d_bounding_box.csv")):
        if r["object_uid"] in want:
            box[r["object_uid"]] = np.array([[float(r[f"p_local_obj_{a}min[m]"]), float(r[f"p_local_obj_{a}max[m]"])] for a in "xyz"])
    A = A_ADT; Ai = np.linalg.inv(A); out = {}
    def T_of(r):
        M = np.eye(4); M[:3, :3] = Rr.from_quat([float(r[k]) for k in ("q_wo_x", "q_wo_y", "q_wo_z", "q_wo_w")]).as_matrix()
        M[:3, 3] = [float(r[k]) for k in ("t_wo_x[m]", "t_wo_y[m]", "t_wo_z[m]")]; return A @ M @ Ai
    for u, rs in rows.items():
        ts = np.array([int(r["timestamp[ns]"]) for r in rs])
        out[want[u]] = dict(Tf=[T_of(rs[int(np.argmin(np.abs(ts - t)))]) for t in tns], Tmid=T_of(static_row[u]) if u in static_row else T_of(rs[int(np.argmin(np.abs(ts - tmid)))]), box=box.get(u),
                            Tall=([T_of(static_row[u])] if u in static_row else []) + [T_of(r) for r in rs[::max(1, len(rs) // 2000)]])
    return out
def adt_tracks(ids):
    """per-frame GT boxes (GT 3-D box moved by the per-frame pose) for moving ADT objects that have no built shape"""
    A = A_ADT; out = {}
    for i, d in adt_poses(ids).items():
        b = d["box"]
        if b is None: continue
        cl = A[:3, :3] @ ((b[:, 0] + b[:, 1]) / 2); sz = np.abs(A[:3, :3] @ (b[:, 1] - b[:, 0]))
        out[i] = [dict(frame=fi, center=(T[:3, :3] @ cl + T[:3, 3]).tolist(), size=np.maximum(sz, 0.05).tolist(), R=T[:3, :3].tolist()) for fi, T in enumerate(d["Tf"])]
    return out
def d219(s):
    """GT objects moving >= MOVE_MIN in the window that are built static, or not built at all (small hand-held items dropped by the L7 size rule)"""
    mv = [g for g in GTO if float(g.get("moved_in_window_m", 0) or 0) >= MOVE_MIN and g.get("frames_in_view", 0) >= 3 and g["category"] not in ("door", "shelter")]
    ids = {x["id"]: x for x in s["objects"]}; comp = {x.get("component_of") for x in s["objects"]}
    return [g for g in mv if (g["id"] in ids and ids[g["id"]].get("kind") == "static") or (g["id"] not in ids and g["id"] not in comp)]
def _move_box(p, D, f):
    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float)
    return dict(frame=f, center=(D[:3, :3] @ c + D[:3, 3]).tolist(), size=[max(float(v), 0.05) for v in p["size"]], R=(D[:3, :3] @ R).tolist())
def f219(s, items):
    """built shape (template parts) moved rigidly by T_f T_mid^-1 per frame; one part -> the object itself becomes dynamic, several parts -> one
    dynamic component object per part (gold style: component_of / component_role), the static parent is replaced; not built -> GT box track"""
    ids = [g["id"] for g in items]; po = adt_poses(ids); tr = None; n = 0; add = []; gone = set(); byid = {g["id"]: g for g in items}
    small = []
    for x in s["objects"]:
        if x["id"] not in po or x.get("kind") != "static": continue
        lo_, hi_ = env(x)
        if float(np.max(hi_ - lo_)) < SMALL_DYN: small.append(x["id"]); continue     # hand-held item: GT box track (below)
        # adt_bdecosk136 picture frame 0.8-1.1 m off, err 0.065 -> 0.107: the reference pose is the GT pose whose box centre
        # is nearest to the BUILT object (whatever row / time the builder used), not an assumed T_mid; no GT pose within 25 % of the box
        # diagonal (>= 10 cm) of the built shape -> the built shape is not that pose -> GT box track
        d_ = po[x["id"]]; Tm = d_["Tmid"]; b_ = d_.get("box")
        if b_ is not None:
            cl = A_ADT[:3, :3] @ ((b_[:, 0] + b_[:, 1]) / 2); cb = (lo_ + hi_) / 2; Tc = [Tm] + d_.get("Tall", [])
            dd = [float(np.linalg.norm(T[:3, :3] @ cl + T[:3, 3] - cb)) for T in Tc]; k_ = int(np.argmin(dd)); Tm = Tc[k_]
            if dd[k_] > max(0.10, 0.25 * float(np.linalg.norm(b_[:, 1] - b_[:, 0]))): small.append(x["id"]); continue
        Ds = [T @ np.linalg.inv(Tm) for T in d_["Tf"]]
        ps = x.get("parts") or x.get("boxes"); ps = [p for p in ps if "center" in p]
        if len(ps) <= 1:
            x["kind"] = "dynamic"; x["boxes"] = [_move_box(ps[0], D, f) for f, D in enumerate(Ds)]; x.pop("parts", None); x["fixed_by"] = "W219 GT trajectory"
        else:
            for k, p in enumerate(ps):
                add.append(dict(id=f"{x['id']}__p{k}", category=x.get("category"), kind="dynamic", component_of=x["id"], component_role=p.get("role", p.get("shape", "part")),
                                boxes=[_move_box(p, D, f) for f, D in enumerate(Ds)], fixed_by="W219 GT trajectory (template part)"))
            gone.add(x["id"])
        n += 1
    have = {x["id"] for x in s["objects"]}
    miss = [i for i in ids if i not in have]
    if miss or small:
        tr = adt_tracks(miss + small)
        for x in s["objects"]:
            if x["id"] in small and x["id"] in tr:
                x["kind"] = "dynamic"; x["boxes"] = tr[x["id"]]; x.pop("parts", None); x["fixed_by"] = "W219 GT box track (small hand-held item)"; n += 1
        for i in miss:
            if i in tr:
                add.append(dict(id=i, category=byid[i]["category"], kind="dynamic", boxes=tr[i], restored_by="W219 GT box track (moving, not built)")); n += 1
    s["objects"] = [x for x in s["objects"] if x["id"] not in gone] + add
    return n
# W220
def d220(s):
    pan = np.load(f"{sd(sid)}/obj_work/pan.npz")["pan"]; segs = jload(f"{sd(sid)}/obj_work/pan_segments.json"); cm = cams(sid)
    H, W = cm["height"], cm["width"]; hum = [x for x in s["objects"] if x.get("kind") == "human"]; miss = []
    for f in range(len(segs)):
        pm = np.zeros((H, W), bool)
        for sg in segs[f]:
            if sg["label"] == 0 and sg.get("score", 1) >= 0.8:
                m_ = pan[f] == sg["id"]; ys_ = np.nonzero(m_.any(1))[0]
                # v2 (gold tally): the wearer's own arm / hand / legs enter from the bottom edge and never reach the upper 40 % of the image
                if len(ys_) and ys_.max() >= m_.shape[0] - 3 and ys_.min() > 0.4 * m_.shape[0]: continue
                pm |= m_
        if pm.mean() < 0.02: continue
        K = np.array(cm["frames"][f]["K"]); w2c = np.linalg.inv(np.array(cm["frames"][f]["c2w"])); hit = False
        for h in hum:
            for b in h["boxes"]:
                if b["frame"] != f: continue
                pc = w2c[:3, :3] @ np.array(b["center"]) + w2c[:3, 3]
                if pc[2] > 0.1:
                    u, v = int(pc[0] / pc[2] * K[0, 0] + K[0, 2]), int(pc[1] / pc[2] * K[1, 1] + K[1, 2])
                    ys, xs_ = np.nonzero(pm)
                    if len(xs_) and abs(u - xs_.mean()) < max(60, np.ptp(xs_)) and 0 <= v < H * 1.5: hit = True
        if not hit: miss.append(f)
    runs = []; 
    for f in miss:
        if runs and f - runs[-1][1] <= 2: runs[-1][1] = f
        else: runs.append([f, f])
    return [dict(frames=r) for r in runs if r[1] - r[0] >= 5]   # v2 gold tally: gold max run 5 frames (nym Loc14 f71-75)
# W221 (room layer completion from the input depth)
_PAN = None
def _pan():
    global _PAN
    if _PAN is None:
        _PAN = (np.load(f"{sd(sid)}/obj_work/pan.npz")["pan"], jload(f"{sd(sid)}/obj_work/pan_segments.json"))
    return _PAN
_W221 = {}
def d221(s, scene_dir=None):
    per, Pt = W221.holes(metric.GR, metric.raster, s, scene_dir or sdir, pk, *_pan()); _W221["P"] = Pt; _W221["per"] = per
    return [dict(frame=f, share=round(v, 3)) for f, v in sorted(per.items()) if v > 0.12]   # gold tally: gold max frame share 0.101
def f221(s, items):
    fz = [float(np.mean(np.array(x["poly"])[:, 2])) for x in s["objects"] if x.get("category") == "floor" and "poly" in x]
    E = W221.build(_W221["P"], fz); n = len(E)
    for e in list(E):          # merge with an existing floor / ceiling at the same level (no coplanar seam that reads as a raised slab)
        if "poly" not in e: continue
        z = e["poly"][0][2]
        same = [x for x in s["objects"] if x.get("category") == e["category"] and "poly" in x and abs(np.mean(np.array(x["poly"])[:, 2]) - z) < 0.05]
        if not same: continue
        x = max(same, key=lambda q: len(q["poly"])); m = poly_union([x["poly"], e["poly"]])
        if m is not None: x["poly"] = [[a, b, float(np.mean(np.array(x["poly"])[:, 2]))] for a, b in m]; x.setdefault("extended_by", []).append("W221"); E.remove(e)
    s["objects"] += E; return n
def poly_union(polys, cell=0.05):
    P = [np.asarray(p, float)[:, :2] for p in polys]; A = np.vstack(P); lo = A.min(0) - 0.2; hi = A.max(0) + 0.2
    Ww, Hh = (np.ceil((hi - lo) / cell)).astype(int) + 1; m = np.zeros((Hh, Ww), np.uint8)
    for p in P: cv2.fillPoly(m, [((p - lo) / cell).astype(np.int32)], 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cs) != 1: return None
    a = cv2.approxPolyDP(cs[0], 1.0, True)[:, 0, :].astype(float); return ((a + 0.5) * cell + lo).tolist()
def d223(s): return [] if ds_of(sid) == "adt" else W223.detect(s, pk, *_pan(), pk.vis)   # ADT: openings are GT objects (truth layer)
def f223(s, items): return W223.fix(s, items)
# W224 FLOOR_STEP_SLAB: a floor polygon 5-30 cm above the main floor, touching it, not stairs / platform -> snap to the main level
def _parea(q): q = np.asarray(q, float); return abs(0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
def d224(s):
    F = [x for x in s["objects"] if x.get("category") == "floor" and "poly" in x]
    if len(F) < 2: return []
    main = max(F, key=lambda x: _parea(x["poly"])); zm = float(np.mean(np.array(main["poly"])[:, 2])); Pm = Path(np.array(main["poly"])[:, :2]); out = []
    for x in F:
        if x is main or re.search(r"stair|step|platform|stage|podium", x["id"] + str(x.get("evidence", "")), re.I): continue
        q = np.array(x["poly"]); dz = float(q[:, 2].mean()) - zm
        if 0.05 < dz < 0.30:
            dmin = min(min(np.linalg.norm(Pm.vertices - p[:2], axis=1)) for p in q)
            if dmin < 0.3 or any(Pm.contains_point(p[:2]) for p in q): out.append(dict(id=x["id"], dz=round(dz, 3)))
    return out
def f224(s, items):
    F = [x for x in s["objects"] if x.get("category") == "floor" and "poly" in x]; main = max(F, key=lambda x: _parea(x["poly"])); zm = float(np.mean(np.array(main["poly"])[:, 2]))
    byid = {x["id"]: x for x in s["objects"]}
    for it in items: x = byid[it["id"]]; x["poly"] = [[p[0], p[1], zm] for p in x["poly"]]; x.setdefault("fixed_by", []).append(dict(det="W224", dz=-it["dz"])) if isinstance(x.get("fixed_by", []), list) else None
    return len(items)
def d222(s): return W222.detect(s, pk, is_gt, pk.vis[::2])
_ID2L = None
def d225(s):
    global _ID2L
    if _ID2L is None: _ID2L = {int(k): v for k, v in jload(f"{P}/ckpt/m2f_coco_panoptic/config.json")["id2label"].items()}
    return W225.detect(metric.GR, metric.raster, s, sdir, pk, *_pan(), _ID2L, [f for f in pk.vis if f in pk.cam][::2], is_gt)
def regen(s, items, tag):
    """shared W225 / W227 / W228 fix: regenerate flagged estimated objects from their L1 voxels (p1_regen.py: footprint + height split, L3
    template fitter incl. the gold-style templates), then fit the new boxes inside the observed free space (W222 carving). -> (n, {old: [new ids]})"""
    import re as _re
    B = byid_(s); rx = r"_(\d+)(?:_r\d+)*$"
    its = [dict(id=it["id"], iids=[int(_re.search(rx, q).group(1)) for q in [it["id"]] + [m if isinstance(m, str) else str(m.get("id", "")) for m in (B[it["id"]].get("merged") or [])] if _re.search(rx, q)],
                parts=[dict(center=p["center"], size=p.get("size", p.get("size_xyz")), R=p.get("R", np.eye(3).tolist())) for p in (B[it["id"]].get("parts") or B[it["id"]].get("boxes"))],
                **({"cut": dict(level=it["level"], fp=it["fp"])} if "fp" in it else {}))
           for it in items if not it.get("gt") and it["id"].startswith("p1_") and it["id"] in B]
    its = [i for i in its if i["iids"]]
    if not its: return 0, {}
    fi, fo = f"{o}/logs/{tag}_items.json", f"{o}/logs/{tag}_regen.json"; jdump(its, fi)
    if os.path.exists(fo): os.remove(fo)
    pr = subprocess.run([PYR, "p1_regen.py", sid, fi, fo], capture_output=True, text=True); open(f"{o}/logs/{tag}_regen.log", "w").write(pr.stdout[-3000:] + pr.stderr[-3000:])
    if not os.path.exists(fo): return 0, {}
    R = jload(fo)["objects"]; n = 0; nid = []; got = {}
    for oid, new in R.items():
        got[oid] = [x["id"] for x in new]
        if not new: continue
        s["objects"] = [x for x in s["objects"] if x["id"] != oid] + new; n += 1; nid += [x["id"] for x in new]
    # the regenerated boxes are then fitted INSIDE the observed free space: axis cuts that drop input-depth see-through samples (W222 carving, same evidence)
    if nid: W222.fix(s, [dict(id=i, gt=False, free=None) for i in nid], pk, pk.vis[::2])
    return n, got
def f225(s, items): return regen(s, items, "w225")[0]
# W227 OBJ_OVERSIZE_FOR_CLASS / W228 OBJ_SHAPE_NOT_IN_GOLD (p1_w227.py; caps = gold maxima per class group, gold false positives 0)
def d227(s): return [it for it in W227.detect227(s, is_gt) if it["id"].startswith("p1_")]
def f227(s, items):
    """regenerate from the L1 voxels; a regenerated piece still over its class cap, or an oversize object with no voxels to regenerate from,
    is not built (no evidence for one object of that size)"""
    n, got = regen(s, items, "w227"); drop = set()
    left = {it["id"] for it in W227.detect227(s, is_gt)}
    for it in items:
        if it.get("gt"): continue
        new = got.get(it["id"])
        if new: drop |= {i for i in new if i in left}
        elif it["id"] in left: drop.add(it["id"])
    if drop: s["objects"] = [x for x in s["objects"] if x["id"] not in drop]
    _W227_LOG.update(regenerated=n, dropped=sorted(drop))
    return n + len(drop)
_W227_LOG = {}
# W229 slab union (layer rule, see p1_w229.py): the W221 completion slabs are joined to the touching coplanar floor / ceiling group
def d229(s): return W229.groups(s, "floor", 1)[0] + W229.groups(s, "ceiling", 1)[0]
def f229(s, items): return W229.fix(s, items)
# W230 BODY_PATH_BLOCKED (p1_w230.py): estimated furniture in the camera holder's chest column (gold max 15 frames -> >= 16)
def _cams(): return [(f, pk.cam[f][1]) for f in sorted(pk.cam)]
def d230(s): return W230.detect(s, _cams(), is_gt)
def f230(s, items): return W230.fix(s, items, _cams())
# W234 FLOOR_RAGGED (p1_w234.py, f round): saw-tooth / island floor from the W221 / W231 back-projection -> one polygon per level
def d234(s): return W234.detect(s, sid)
def f234(s, items): return W234.fix(s, items, sid)
# W235 OBJ_MERGED_ON_SUPPORT (p1_w235.py, f round): material standing inside an estimated object's top (desk + monitors) -> p1_regen cut
def d235(s): return W235.detect(s, sid)
def f235(s, items): return regen(s, items, "w235")[0]
# W231 SHELL_INSIDE_ROOM (p1_w231.py): walls the scan-anchored estimated depth sees through (scan edge), room never closed above the scan
_W231 = {}
def d231(s):
    if not os.path.exists(f"{sd(sid)}/estdepth/DONE"): return []
    PF, E = W231.per_frame(metric.GR, metric.raster, s, sdir, pk, sid, *_pan(), E=_W231.get("E")); _W231.update(PF=PF, E=E)
    return W231.detect_from(s, PF)
def f231(s, items): return W231.fix(s, items, _W231["PF"], pk)
# W232 mid-size object in observed free space (layer rule, p1_w232.py): fitted inside the free space like W222
def d232(s): return [it for it in W232.detect(s, pk, is_gt, pk.vis[::2]) if it["id"].startswith("p1_")]
def d228(s): return [it for it in W227.detect228(s, is_gt) if it["id"].startswith("p1_")]
def f228(s, items): return regen(s, items, "w228")[0]
def byid_(s): return {x["id"]: x for x in s["objects"]}
def f222(s, items): return W222.fix(s, items, pk, pk.vis[::2])
def run_best():
    global sc, sdir, m_cur, best, cands
    # ---- L2 BEST over candidates, each through the gold harness lanes
    cands = {}
    for S in ("shell", "planes"):
        f = f"{o}/cand_{S}/scene.json"
        if not os.path.exists(f): continue
        d = f"{o}/cand_{S}/chk"
        pr = subprocess.run([PYO, "chk_in.py", "--scene", f, "--start", f, "--pkg", pkg(sid), "--out", d, "--fix", "--no_cov", "--key", f"{sid}_{S}"], capture_output=True, text=True)
        open(f"{o}/logs/chk_{S}.log", "w").write(pr.stdout[-3000:] + pr.stderr[-3000:])
        if not os.path.exists(f"{d}/chk_in.json"): continue
        r = jload(f"{d}/chk_in.json"); cands[S] = r
        for st in r.get("stages", []):
            res = "IN" if st.get("adopted") else ("NOOP" if not st.get("iters") else "OUT")
            row(f"{S}:{st.get('det')}", res, len(st.get("iters") or []), st.get("metric_before"), st.get("metric_after"), str(st.get("why", ""))[:80])


    # W221 on every candidate (room layer completion), then BEST on the completed candidates
    filled = {}
    for S in cands:
        d_ = f"{o}/cand_{S}"; s0 = jload(f"{d_}/chk/scene_fix.json"); m0 = metric(s0, d_); items = d221(s0, d_)
        filled[S] = (s0, m0)
        if not items: row(f"{S}:W221", "NOOP", 0, m0, m0); continue
        tr = copy.deepcopy(s0); n = f221(tr, items); mt = metric(tr, d_)
        if n and not CK.worse(m0, mt): row(f"{S}:W221", "IN", len(items), m0, mt, f"added {n}"); filled[S] = (tr, mt)
        else: row(f"{S}:W221", "OUT" if n else "FLAG", len(items), m0, mt, "gate: depth metric worse" if n else "nothing fixable")
        _W221.setdefault("items", {})[S] = items


    def score(S):
        ca = cands[S].get("counts_after", {}); ma = filled[S][1]
        return (0 if ca.get("W200", 1) <= 0.3415 else 1, ma.get("err_c_approx", 9))


    best = min(cands, key=score)
    for s in cands:
        row(f"L2:{s}", "BEST" if s == best else "ALT", 0, None, filled[s][1], json.dumps({k: cands[s].get("counts_after", {}).get(k) for k in ("W200", "W201", "W206")}))
    sdir = f"{o}/cand_{best}"; sc, m_cur = filled[best]

if "--detect" in sys.argv:      # gold false-positive run: detectors only on a given scene
    gpath = sys.argv[sys.argv.index("--detect") + 1]; sc = jload(gpath); sdir = os.path.dirname(os.path.abspath(gpath)); out = {}
    for w, d in (("W221", d221), ("W224", d224), ("W223", d223), ("W222", d222), ("W225", d225), ("W227", d227), ("W228", d228), ("W229", d229), ("W234", d234), ("W235", d235), ("W230", d230), ("W231", d231), ("W232", d232), ("W216", d216), ("W217", d217), ("W218", d218), ("W219", d219), ("W220", d220)):
        if os.environ.get("P1_ONLY") and w not in os.environ["P1_ONLY"].split(","): continue
        try: out[w] = d(sc)
        except Exception as ex: out[w] = [f"ERR {ex}"]
    print(json.dumps(dict(sid=sid, counts={k: len(v) for k, v in out.items()}, items=out), default=str)); sys.exit(0)
cands = {}; best = None; sdir = None
run_best()
it = {"W221": (_W221.get("items") or {}).get(best, [])}
it["W231"] = lane("W231", d231, f231)
if ds_of(sid) in ("lamar", "egobody") and os.environ.get("P1_W303", "1") == "1":   # k round: wall slab room face onto the scanned surface
    import p1_w303 as W303
    _V3, _F3 = load_mesh(sid, aug=False); _Wc3 = _V3[_F3[np.load(f"{sd(sid)}/struct_trilabel.npy") == 3]].mean(1); del _V3, _F3
    _cc3 = np.array([np.array(f_["c2w"])[:3, 3] for f_ in cams(sid)["frames"]])
    it["W303"] = lane("W303", lambda s: W303.detect(s, _Wc3, _cc3), W303.fix)
if ds_of(sid) == "egobody" and os.environ.get("P1_W309", "1") == "1":   # k7: walls / closure walls the HoloLens depth looks through
    import p1_w309 as W309
    _VT9 = W309.Votes(sid)
    it["W309"] = lane("W309", lambda s: W309.detect(s, _VT9), W309.fix)
it["W219"] = lane("W219", d219, f219, worse=lambda a, b, sa=None, sb=None: False)   # h round: GT poses are truth, the gate only reports
it["W218"] = lane("W218", d218, f218)
it["W224"] = lane("W224", d224, f224)
it["W223"] = lane("W223", d223, f223)
it["W228"] = lane("W228", d228, f228)
it["W235"] = lane("W235", d235, f235)
it["W227"] = lane("W227", d227, f227)
it["W230"] = lane("W230", d230, f230)
it["W222"] = lane("W222", d222, f222)
it["W232"] = lane("W232", d232, f222)
it["W225"] = lane("W225", d225, f225, worse=gate225)
it["W216"] = lane("W216", d216, f216)
if ds_of(sid) in ("lamar", "egobody") and os.environ.get("P1_W304", "1") == "1":   # k7: part templates where the L3 fitter fell back to an envelope
    import p1_w304 as W304
    _PT4 = W304.load_points(sid); _cc4 = np.array([np.array(f_["c2w"])[:3, 3] for f_ in cams(sid)["frames"]])
    def _camc4(p):
        d_ = np.linalg.norm(_cc4 - p, axis=1); m_ = d_ < 6.0; return _cc4[m_].mean(0) if m_.any() else _cc4.mean(0)
    # relaxed gate (k7): err_c must not rise (tol 5e-4); hole may rise <= 0.005 because err_c already counts unrendered pixels as 1.0 (W225
    # precedent). ego_foodlab: one envelope 'chair' (p1_chair_21, 1.0 x 1.1 m over an olive chair + tripod + open floor) hid unbuilt structure
    # behind it -> hole +0.0026 alone, while all 22 templates together lower err_c 0.1317 -> 0.1305.
    def _g304(a, b, sa=None, sb=None): return b["err_c_approx"] > a["err_c_approx"] + 5e-4 or b["hole"] > a["hole"] + 0.005
    it["W307"] = lane("W307", lambda s: W304.detect_floor(s, is_gt), W304.fix_floor)          # floor under furniture first: W304 opens the envelopes
    it["W304"] = lane("W304", lambda s: W304.detect(s, _PT4, is_gt), lambda s, items: W304.fix(s, items, _PT4, _camc4), worse=_g304)
    it["W308"] = lane("W308", lambda s: W304.detect_specks(s, is_gt), W304.fix_specks)
if ds_of(sid) in ("lamar", "egobody") and os.environ.get("P1_W301", "1") == "1":   # k round: typed W217 sub-lanes, each with its own gate
    import p1_w301 as W301
    _cc = np.array([np.array(f_["c2w"])[:3, 3] for f_ in cams(sid)["frames"]])
    def _camc(p):
        d_ = np.linalg.norm(_cc - p, axis=1); m_ = d_ < 6.0; return _cc[m_].mean(0) if m_.any() else _cc.mean(0)
    def d301(s): return W301.detect_sibling(W217.detect(statics(s), is_gt), {x["id"]: x for x in s["objects"]})
    def d302(s): return W301.detect_container(W217.detect(statics(s), is_gt), {x["id"]: x for x in s["objects"]})
    it["W301"] = lane("W301", d301, W301.fix_sibling)
    it["W302"] = lane("W302", d302, lambda s, items: W301.fix_container(s, items, _camc))
    import p1_w305 as W305    # k7: same-word duplicates / solid container over floor-standing contents (what the carve cannot free)
    it["W305"] = lane("W305", lambda s: W305.detect_dup(W217.detect(statics(s), is_gt), {x["id"]: x for x in s["objects"]}), W305.fix_dup)
    it["W306"] = lane("W306", lambda s: W305.detect_floor_contents(W217.detect(statics(s), is_gt), {x["id"]: x for x in s["objects"]}), W305.fix_floor_contents)
it["W217"] = lane("W217", d217, f217)
it["W220"] = lane("W220", d220, None)
it["W229"] = lane("W229", d229, f229)
it["W234"] = lane("W234", d234, f234)
# final gold-harness re-pass for fragments (W206) on what the new lanes added (e.g. small W218 GT boxes)
jdump(sc, f"{o}/scene.json"); d = f"{o}/final_chk"
pr = subprocess.run([PYO, "chk_in.py", "--scene", f"{o}/scene.json", "--start", f"{o}/scene.json", "--pkg", pkg(sid), "--out", d, "--fix", "--no_cov", "--only", "W206", "--key", f"{sid}_final"], capture_output=True, text=True)
open(f"{o}/logs/chk_final.log", "w").write(pr.stdout[-3000:] + pr.stderr[-3000:])
if os.path.exists(f"{d}/chk_in.json") and os.path.exists(f"{d}/scene_fix.json"):
    r = jload(f"{d}/chk_in.json"); n0 = (r.get("counts_before") or {}).get("W206", 0); n1 = (r.get("counts_after") or {}).get("W206", 0)
    if n0:
        ma = r.get("metric_after") or m_cur
        if not CK.worse(m_cur, ma): sc = jload(f"{d}/scene_fix.json"); row("final:W206", "IN", n0, m_cur, ma, f"left {n1}"); m_cur = ma
        else: row("final:W206", "OUT", n0, m_cur, ma, "gate: depth metric worse")
    else: row("final:W206", "NOOP", 0, m_cur, m_cur)
jdump(sc, f"{o}/scene.json")
with open(f"{o}/chain.tsv", "w") as fh:
    fh.write("lane\tresult\tn_items\terr_before\terr_after\thole_before\thole_after\tnote\n")
    for r in chain: fh.write("\t".join(str(x) for x in r) + "\n")
jdump(dict(best_shell=best, metric_final=m_cur, items={k: v[:30] for k, v in it.items()}, counts={k: len(v) for k, v in it.items()},
           harness_after=cands[best].get("counts_after"), wall_s=round(time.time() - t0, 1)), f"{o}/l6.json")
print(sid, "L6 best", best, "metric", m_cur, {k: len(v) for k, v in it.items()}, round(time.time() - t0, 1), "s")

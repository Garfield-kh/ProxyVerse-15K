#!/usr/bin/env python
"""ad_smpl: hang the temporal multi-person SMPL skeletons (humans_tc_v17b, re-run at seq level for AD,
labels/_tc_v17b_ad_v22/<ds>/<seq>/humans_tc_v17b.json) on the GT person boxes of a delivered / FINAL_PICK AD scene.

Position = GT box (Waymo / nuScenes 3D labels), NOT the tc_v17b position (its Waymo xy error ~1.1 m median).
Base scene = FINAL_PICK pick_scene (79 scenes) or batch50 final scene (fbfix if one ran, else std).  Never written to.
Every non-person object stays byte-identical (asserted); every person box keeps its frame set, centre and size (asserted);
only per-frame box R (facing) and o["poses"] change.

Association (written to the report per person):
  scene person object (GT box track) -> label track (labels/<ds>/<seq>/objects_tc_v17.json person = kind human / Waymo pedestrian /
      nuScenes human.pedestrian.*, GT box_src):
      3D overlap of the two GT tracks: on the frames both have a box, median horizontal distance of the box centres;
      pairs with >= 3 common frames and median <= 0.5 m are candidates, one-to-one by Hungarian on that median.
  label track -> skeleton: the tc_v17b layer is keyed by the same objects_tc_v17 id; inside the layer the Human3R / Multi-HMR
      detections were tied to that id by pose_tc_v17.inter_ad (2D: >= 60 % of Human3R 2D joints inside the GT box projection
      expanded 15 % / 10 %, + 3D: Human3R pelvis xy within 1.5 m + 0.25 x distance of the GT box centre; then track-level votes
      >= 3 and >= 60 % fill the rest with 2D joints-inside >= 0.4), and Multi-HMR crops are run on the GT box instance masks.
Skeleton placement per frame with layer kp3d_world:
  translate only (no rotation, no rescale): pelvis xy -> GT box centre xy; z so that the LOWEST joint of the skeleton (normally a foot)
  = the chosen scene's ground / static solid top under THAT joint's xy (Support.z, same query as regression R01, level nearest to the
  GT box bottom, which fix_all_v21 already landed on that ground) + the person's foot_joint_height_m measured by the layer from Human3R
  (the layer's own value; 0.04 m where the layer had no Human3R frame for the person).  No ground under the joint -> GT box bottom.
  (v1 used the box bottom at the box centre: feet over a curb / slope then floated or sank in R01 -> v2.)
Facing: frame with skeleton -> box R = rotz(hip-axis yaw - 90 deg) (same convention as the pose_v2 posed frames already in the
  scenes: box y axis along the hip axis; applied as a rotation about world z of the GT R, so the GT box's small roll / pitch and
  hence its bottom height stay exactly the same); frame without skeleton -> yaw of the nearest skeleton frame of the same person;
  person with no skeleton frame at all -> GT box R unchanged.  No default yaw, no synthetic leg swing.
  Physical guard (regression R02): if the rotated box would put > 30 % of its sample points inside a static solid while the GT R
  does not, that frame keeps the GT R (counted as R_kept_r02).
Frames where the layer has no skeleton but the base scene already had a pose_v2 pose keep that pose (counted in the report).
  python ad_attach.py --key K --scene BASE --labels LABELDIR_MIRROR --out OUTDIR
"""
import argparse, copy, json, math, os, sys, time
import numpy as np
from scipy.optimize import linear_sum_assignment

VERSION = "ad_smpl_v22 v3 (humans_tc_v17b AD seq on GT boxes; feet on the ground under the lowest joint; R02 guard on facing)"
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/regression_v22'))
import regression_check as RC


class Support:
    """the chosen scene's own ground (its ground polygons) + static solid tops, queried exactly like regression R01:
    ground levels under (x, y) (levels > 0.6 m apart), the level nearest to zref, or a static solid top between that level + 0.05 m
    and zref + 0.30 m.  Also the R02 penetration fraction of a person box (same 3x3x5 sample grid, same solids)."""
    def __init__(self, scene_path):
        self.sc = sc = RC.Scene(scene_path, None); self.sol = sol = sc.static_solids(); self.sk = None
        if sol:
            from scipy.spatial import cKDTree
            C, BB, rmax = [], [], 0.0
            for k, kind, g, h in sol:
                if kind == "box":
                    c, R, sz = g; C.append(c[:2]); rmax = max(rmax, float(np.linalg.norm(sz[:2])) / 2); cn = RC.box_corners(*g); BB.append([*cn.min(0), *cn.max(0)])
                else:
                    C.append(g[:, :2].mean(0)); BB.append([*g[:, :2].min(0), g[:, 2].min(), *g[:, :2].max(0), g[:, 2].max() + h])
            self.sk = (cKDTree(np.array(C)), rmax + 0.05, np.array(BB))
        self.g = np.array([[x, y, z] for x in (-.35, 0, .35) for y in (-.35, 0, .35) for z in (-.4, -.2, 0, .2, .4)])

    def z(self, xy, zref):
        zs, _ = self.sc.gidx.zs(float(xy[0]), float(xy[1]))
        if not len(zs):
            return None
        lv = [zs.max()]
        for v in np.sort(zs)[::-1]:
            if lv[-1] - v > 0.6:
                lv.append(v)
        g = float(np.array(lv)[np.argmin(np.abs(np.array(lv) - zref))])
        st = RC.solid_top(self.sol, self.sk, xy, g + 0.05, zref + RC.TH["person_step_up"])
        return st if st is not None else g

    def pen(self, c, R, s):
        if self.sk is None:
            return 0.0
        Q = np.asarray(c, float) + (self.g * np.abs(np.asarray(s, float))) @ np.asarray(R, float).T
        inside = np.zeros(len(Q), bool); lo_, hi_ = Q.min(0), Q.max(0); bb = self.sk[2]
        cand = np.nonzero((bb[:, 0] <= hi_[0]) & (bb[:, 3] >= lo_[0]) & (bb[:, 1] <= hi_[1]) & (bb[:, 4] >= lo_[1]) & (bb[:, 2] <= hi_[2]) & (bb[:, 5] >= lo_[2]))[0]
        for n in cand:
            k, kind, gg, h = self.sol[n]
            if kind == "box":
                cc, Rb, sb = gg; m = np.all(np.abs((Q - cc) @ Rb) <= sb / 2, 1)
            else:
                z0 = gg[:, 2].min(); m = (Q[:, 2] >= z0) & (Q[:, 2] <= z0 + h)
                if m.any():
                    m &= RC.pip_many(Q, gg[:, :2])
            inside |= m
        return float(inside.mean())
PERSON_CLS = ("person", "pedestrian", "rider", "bicyclist")
FOOTJ = [7, 8, 10, 11]


def is_person(o):
    c = str(o.get("category", "")).lower()
    return ("person" in c or "pedestrian" in c) and bool(o.get("boxes"))


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def skel_yaw(J):
    ax = np.asarray(J[2][:2], float) - np.asarray(J[1][:2], float)
    if np.linalg.norm(ax) < 1e-6:
        return None
    return float(math.atan2(ax[1], ax[0])) - math.pi / 2


def run(key, scene, lab, out):
    t0 = time.time()
    base = json.load(open(scene))
    meta = json.load(open(f"{lab}/meta.json"))
    nfr = len(base["frames"])
    rep = dict(key=key, version=VERSION, base=scene, labels=lab, n_frames_scene=nfr, n_frames_labels=meta.get("n_frames"), persons={})
    if meta.get("n_frames") != nfr:
        raise SystemExit(f"{key}: frame count scene {nfr} != labels {meta.get('n_frames')}")
    mpu = float((base.get("scale_ref") or {}).get("metres_per_unit") or 1.0)
    assert abs(mpu - 1.0) < 1e-9, "AD scenes are metric"
    L = json.load(open(f"{lab}/humans_tc_v17b.json"))
    assert float(L.get("metric_scale_used") or 1.0) == 1.0
    O = json.load(open(f"{lab}/objects_tc_v17.json")); O = O if isinstance(O, list) else O.get("objects", [])
    lt = {o["id"]: {int(t["f"]): np.asarray(t["center"], float) for t in (o.get("track") or []) if t.get("f", -1) >= 0}
          for o in O if o.get("kind") == "human" or o.get("cls") in PERSON_CLS or str(o.get("cls", "")).startswith("human.pedestrian")}
    LP = {p["id"]: p for p in L["persons"]}
    out_sc = copy.deepcopy(base)
    SP = Support(scene); r02_keep = 0; no_ground = 0
    sp = [o for o in out_sc["objects"] if is_person(o)]
    # ---- association scene person <-> label track (3D GT box centres)
    sids, lids = [o["id"] for o in sp], sorted(lt)
    C = np.full((len(sids), len(lids)), 99.0); info = {}
    for a, o in enumerate(sp):
        sb = {int(b["frame"]): np.asarray(b["center"], float) for b in o["boxes"]}
        for b_, lid in enumerate(lids):
            com = sorted(set(sb) & set(lt[lid]))
            if len(com) < 3:
                continue
            d = float(np.median([np.linalg.norm(sb[f][:2] - lt[lid][f][:2]) for f in com]))
            info[(a, b_)] = (len(com), d)
            if d <= 0.5:
                C[a, b_] = d
    match = {}
    if len(sids) and len(lids):
        ra, cb = linear_sum_assignment(C)
        for a, b_ in zip(ra, cb):
            if C[a, b_] <= 0.5:
                match[a] = lids[b_]
    tot = posed_new = posed_keep_old = posed_old = 0; yaw_changed = 0; foot_res = []; pel_shift = []; hratio = []
    for a, o in enumerate(sp):
        boxes = o["boxes"]; fr = [int(b["frame"]) for b in boxes]
        old_poses = {int(k): v for k, v in (o.get("poses") or {}).items()}
        posed_old += sum(1 for f in fr if f in old_poses)
        tot += len(fr)
        r = dict(n_frames=len(fr), old_posed=sum(1 for f in fr if f in old_poses))
        lid = match.get(a)
        if lid is None:
            cand = sorted(((info[k][1], lids[k[1]], info[k][0]) for k in info if k[0] == a))[:1]
            r.update(label=None, note="no label track within 0.5 m median (>= 3 common frames)", nearest=cand)
            rep["persons"][o["id"]] = r; posed_keep_old += r["old_posed"]; continue
        n_com, dmed = info[(a, lids.index(lid))]
        r.update(label=lid, assoc_common_frames=n_com, assoc_median_xy_m=round(dmed, 3))
        p = LP.get(lid)
        if p is None or (p.get("height_flag") or "").startswith("implausible"):
            r["note"] = "no tc_v17b person for this label track" if p is None else f"tc_v17b height flag {p['height_flag']} -> skeleton not used"
            rep["persons"][o["id"]] = r; posed_keep_old += r["old_posed"]; continue
        foff = float((p.get("shape") or {}).get("foot_joint_height_m") or 0.0)
        r.update(height_m=p.get("height_m"), foot_joint_height_m=foff, tiers={})
        K = {int(x["f"]): x for x in p["frames"] if x.get("kp3d_world")}
        BB = {int(b["frame"]): b for b in boxes}
        newp, yaws = {}, {}
        for f, x in K.items():
            if f not in BB:
                continue
            b = BB[f]; J = np.asarray(x["kp3d_world"], float)
            c = np.asarray(b["center"], float); H = float(b["size"][2]); bottom = c[2] - H / 2
            d = np.zeros(3); d[:2] = c[:2] - J[0, :2]
            jl = int(np.argmin(J[:, 2])); xy = J[jl, :2] + d[:2]
            gz = SP.z(xy, bottom + foff)
            if gz is None:
                gz = bottom; no_ground += 1
            d[2] = (gz + foff) - J[jl, 2]
            Jn = J + d
            newp[f] = np.round(Jn, 5).tolist()
            ya = skel_yaw(Jn)
            if ya is not None:
                yaws[f] = ya
            pel_shift.append(float(np.linalg.norm(d[:2])))
            foot_res.append(float(Jn[:, 2].min() - bottom))
            hratio.append(float((Jn[:, 2].max() - Jn[FOOTJ, 2].min()) / H))
            r["tiers"][x.get("tier")] = r["tiers"].get(x.get("tier"), 0) + 1
        yf = sorted(yaws)
        for b in boxes:
            f = int(b["frame"])
            if f in yaws:
                ya = yaws[f]
            elif yf:
                ya = yaws[min(yf, key=lambda k: (abs(k - f), k))]
            else:
                continue                       # no skeleton for this person at all -> GT box R kept
            R0 = np.asarray(b["R"], float)
            Rn = (np.asarray(rotz(ya - math.atan2(R0[1, 0], R0[0, 0]))) @ R0).tolist()   # yaw about world z only: the GT box's small tilt (row 3 of R) is kept exactly
            if np.abs(np.asarray(Rn) - R0).max() <= 1e-9:
                continue
            if SP.pen(b["center"], Rn, b["size"]) > RC.TH["person_pen_frac"] and SP.pen(b["center"], b["R"], b["size"]) <= RC.TH["person_pen_frac"]:
                r02_keep += 1; continue
            yaw_changed += 1
            b["R"] = Rn
        merged = {}
        for f in fr:
            if f in newp:
                merged[str(f)] = newp[f]
            elif f in old_poses:
                merged[str(f)] = old_poses[f]; posed_keep_old += 1
        posed_new += len([f for f in fr if f in newp])
        if merged:
            o["poses"] = merged; o["kind"] = "human"; o["pose_units_to_m"] = 1.0
            o["body_pose"] = "measured_temporal"; o["synthetic_glyph"] = False
            o["pose_src"] = ("humans_tc_v17b AD seq (Human3R temporal multi-person + tc_v17 pose tiers), translated onto the GT box "
                             "(pelvis xy = box centre, lowest foot joint = box bottom + foot_joint_height); frames without it keep pose_v2 tier A/B")
            o["ad_smpl"] = dict(label_id=lid, skeleton_frames=len(newp), kept_pose_v2_frames=len(merged) - len(newp))
        r.update(skeleton_frames=len(newp), facing_from_skeleton=len(yaws), kept_old=len(merged) - len(newp))
        rep["persons"][o["id"]] = r
    # ---- invariants
    st0 = [json.dumps(o, sort_keys=True) for o in base["objects"] if not is_person(o)]
    st1 = [json.dumps(o, sort_keys=True) for o in out_sc["objects"] if not is_person(o)]
    assert st0 == st1, "non-person objects changed"
    b0 = [(o["id"], [(b["frame"], b["center"], b["size"]) for b in o["boxes"]]) for o in base["objects"] if is_person(o)]
    b1 = [(o["id"], [(b["frame"], b["center"], b["size"]) for b in o["boxes"]]) for o in out_sc["objects"] if is_person(o)]
    assert b0 == b1, "person box frame / centre / size changed"
    out_sc["converted_from"] = dict(base.get("converted_from") or {}, ad_smpl=VERSION, ad_smpl_base=scene)
    os.makedirs(out, exist_ok=True)
    tmp = f"{out}/scene.json.tmp"; json.dump(out_sc, open(tmp, "w")); os.replace(tmp, f"{out}/scene.json")
    posed_after = sum(len(set(int(k) for k in (o.get("poses") or {})) & {int(b["frame"]) for b in o["boxes"]}) for o in out_sc["objects"] if is_person(o))
    rep.update(person_objects=len(sp), matched=len(match), person_frames=tot, posed_before=posed_old, posed_after=posed_after,
               posed_share_before=round(posed_old / tot, 4) if tot else None, posed_share_after=round(posed_after / tot, 4) if tot else None,
               skeleton_frames_new=posed_new, kept_pose_v2_frames=posed_keep_old, box_R_changed=yaw_changed, R_kept_r02=r02_keep,
               skeleton_frames_no_ground_under_lowest_joint=no_ground,
               pelvis_xy_shift_m=dict(med=round(float(np.median(pel_shift)), 3), p90=round(float(np.percentile(pel_shift, 90)), 3)) if pel_shift else None,
               lowest_joint_minus_box_bottom_m=dict(med=round(float(np.median(foot_res)), 3), max=round(float(max(foot_res)), 3)) if foot_res else None,
               skeleton_height_over_box_h=dict(med=round(float(np.median(hratio)), 3), p10=round(float(np.percentile(hratio, 10)), 3),
                                               p90=round(float(np.percentile(hratio, 90)), 3)) if hratio else None,
               secs=round(time.time() - t0, 1), when=(time.strftime("%F %T") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None))
    json.dump(rep, open(f"{out}/attach_report.json", "w"), indent=1, ensure_ascii=False)
    print(key, "persons", len(sp), "matched", len(match), "frames", tot, "posed", posed_old, "->", posed_after,
          f"({rep['posed_share_before']} -> {rep['posed_share_after']})", "Rchg", yaw_changed, rep["secs"], "s", flush=True)
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True)
    ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.key, a.scene, a.labels, a.out)

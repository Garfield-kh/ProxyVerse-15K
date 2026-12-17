#!/usr/bin/env python3
"""tc_v17 fix 6: Human3R TRACK-level association for pose v2 -> humans_pose_v2_tc_v17.json (new layer; humans_pose_v2.json untouched).

pose_v2 (AD) and weak_v2 associate Human3R detections to our person tracks frame by frame: Hungarian on the fraction of
Human3R 2D joints inside the person box (>= 0.6) plus a POSITION gate (AD: world pelvis xy within 1.5 m + 0.25 dist of the GT box;
weak: |Human3R depth - instance depth| <= 1.5 m + 0.25 dist).  Human3R roots float (0.5-0.9 m median, 1.4-6.5 m at 25-30 m),
so the position gate drops many frames whose 2D pose is fine.  Here:
  1. per-frame strict association exactly as before -> votes (our id, Human3R track id `pid`);
     plus relaxed votes: mutual-best 2D joint-inside >= 0.7 (no position gate);
  2. link pid -> our id when it has >= 3 votes and >= 60 % of that pid's votes (one id may own several pids: Human3R re-identifies);
  3. fill every frame where a linked pid is detected and our id has a box / mask: 2D joint-inside >= 0.4, one detection per id per frame
     (Hungarian on 1 - inside), no position gate.  `assoc_mode` = frame | track.
Human3R is used for POSE only: positions still come from our boxes (AD: GT box anchoring) / instance depth (weak); its raw root only
enters the root_xy agreement term (A needs root_xy <= 1 m (1 + 0.05 dist); B does not use it).  Tiers are re-derived with the
unchanged calib_v2.json thresholds (pose_v2.tier_of / weak_v2.tier_of).
Weak clips use the tc_v17 identities: objects_tc_v17.json + the inst layer named in tc_v17_meta.json (Oxford ids changed by fix 3);
Multi-HMR crops are re-run on those identities when needed (weak_mh_infer on the tc_v17 layer, GPU) -> _tc_v17/pose/mh_raw/.
python pose_tc_v17.py --list LIST (ds clip per line) [--stage inter|write|all]
"""
import os, sys, json, argparse, pickle, time
from collections import Counter, defaultdict
import numpy as np
P = (__import__("os").environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/labelpack/pose_v2")
sys.path.insert(0, f"{P}/code/labelpack/pose")
import pose_v2 as PV
import weak_v2 as WV
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation as Rot

LB = f"{P}/labels"
OUT = f"{LB}/_tc_v17/pose"
VTAG = "tc_v17 fix6 track-level Human3R association"


def safe_jdump(o, p):
    """never overwrite humans_pose_v2.json: redirect to the _tc_v17 layer."""
    if p.endswith("/humans_pose_v2.json"):
        p = p[:-len(".json")] + "_tc_v17.json"
        o["version"] = str(o.get("version")) + "+tc_v17"
        o["tc_v17"] = dict(fix="fix6", note=VTAG, base_layer="humans_pose_v2.json",
                           association="per-frame strict (as pose_v2) + track-level fill, see code/labelpack/tc_v17/pose_tc_v17.py")
    assert not p.endswith("/humans_pose_v2.json")
    tmp = p + ".tmp"
    with open(tmp, "w") as f: json.dump(o, f)
    os.replace(tmp, p)


PV.jdump = safe_jdump
WV.jdump = safe_jdump
ORIG_MH = f"{WV.W}/mh_raw"
WV.W = f"{OUT}/weakW"          # weak_v2.write_clip reads {W}/mh_raw/<ds>/<clip>.npz -> symlink to the mh_raw actually used


def track_fill(cands, strict, pid_of, min_ins=0.4):
    """cands: {f: [(oid, det_i, ins, gated_cost or None)]}; strict: {(oid,f): det_i}. returns ({(oid,f): (det_i, mode)}, link, votes)."""
    votes = Counter(); ptot = Counter()
    for (oid, f), i in strict.items():
        votes[(oid, pid_of[i])] += 1; ptot[pid_of[i]] += 1
    for f, L in cands.items():
        bo, bd = {}, {}
        for oid, i, ins, _ in L:
            if ins > bo.get(oid, (-1, None))[0]: bo[oid] = (ins, i)
            if ins > bd.get(i, (-1, None))[0]: bd[i] = (ins, oid)
        for oid, (ins, i) in bo.items():
            if ins >= 0.7 and bd[i][1] == oid and (oid, f) not in strict:
                votes[(oid, pid_of[i])] += 1; ptot[pid_of[i]] += 1
    link = {}
    for (oid, pid), v in sorted(votes.items(), key=lambda x: -x[1]):
        if pid in link: continue
        if v >= 3 and v >= 0.6 * ptot[pid]: link[pid] = oid
    out = {k: (i, "frame") for k, i in strict.items()}
    for f, L in cands.items():
        used = {i for (o, ff), (i, _) in out.items() if ff == f}
        cand = [(oid, i, ins) for oid, i, ins, _ in L if link.get(pid_of[i]) == oid and ins >= min_ins and (oid, f) not in out and i not in used]
        if not cand: continue
        oids = sorted({c[0] for c in cand}); dets = sorted({c[1] for c in cand})
        Cm = np.full((len(oids), len(dets)), 9.0)
        for oid, i, ins in cand: Cm[oids.index(oid), dets.index(i)] = 1 - ins
        ra, cb = linear_sum_assignment(Cm)
        for a, b in zip(ra, cb):
            if Cm[a, b] < 9: out[(oids[a], f)] = (dets[b], "track")
    return out, link, votes


# ---------------------------------------------------------------- AD (copy of pose_v2.inter_clip with the new association)
def inter_ad(ds, clip, fk, body):
    d = f"{LB}/{ds}/{clip}"
    meta = PV.jload(f"{d}/meta.json"); cams = PV.jload(f"{d}/cameras.json")
    z = dict(np.load(f"{PV.O2}/h3r_raw/{ds}/{clip}.npz", allow_pickle=True)); geo = json.loads(str(z["geo"]))
    s_t, ssrc, nv = PV.frame_scale(z, d, meta, geo)
    Hw = PV.h3r_world(z, cams, s_t, geo, body)
    ob_file = "objects_tc_v17.json" if os.path.exists(f"{d}/objects_tc_v17.json") else "objects.json"
    objs = {o["id"]: o for o in PV.human_objects(PV.jload(f"{d}/{ob_file}"))}
    boxes = {oid: {b["f"]: b for b in o["track"] if b["f"] >= 0} for oid, o in objs.items()}
    hp = PV.jload(f"{d}/humans_pose.json") if os.path.exists(f"{d}/humans_pose.json") else None
    mh = {p["id"]: {fr["f"]: fr for fr in p["frames"]} for p in hp["persons"]} if hp else {}
    strict, amet, cands, feats = {}, {}, defaultdict(list), {}
    nF = len(cams)
    for f in range(nF):
        c2w = np.array(cams[f]["c2w"]); K = np.array(cams[f]["K"])
        gts = []
        for oid, bx in boxes.items():
            if f not in bx: continue
            ft = PV.person_frame_feats(bx[f], c2w, K, meta["W"], meta["H"])
            if ft is not None: gts.append((oid, ft)); feats[(oid, f)] = ft
        dets = np.where(z["f"] == f)[0] if Hw is not None else np.array([], int)
        if not gts or not len(dets): continue
        C = np.full((len(gts), len(dets)), 9.0)
        for a, (oid, ft) in enumerate(gts):
            bb = np.array(ft["bb"]); w, h = bb[2] - bb[0], bb[3] - bb[1]
            e = np.array([bb[0] - .15 * w, bb[1] - .1 * h, bb[2] + .15 * w, bb[3] + .1 * h])
            c = np.array(boxes[oid][f]["center"])
            for b, i in enumerate(dets):
                uv = Hw["uv"][i][PV.BODY]
                ins = float(((uv[:, 0] >= e[0]) & (uv[:, 0] <= e[2]) & (uv[:, 1] >= e[1]) & (uv[:, 1] <= e[3])).mean())
                dxy = float(np.linalg.norm(Hw["root"][i, :2] - c[:2]))
                amet[(oid, int(i))] = (ins, dxy)
                ok = ins >= 0.6 and dxy <= 1.5 + 0.25 * ft["dist"]
                if ok: C[a, b] = (1 - ins) + 0.5 * dxy / (1.5 + 0.25 * ft["dist"])
                cands[f].append((oid, int(i), ins, C[a, b] if ok else None))
        ra, cb = linear_sum_assignment(C)
        for a, b in zip(ra, cb):
            if C[a, b] < 9: strict[(gts[a][0], f)] = int(dets[b])
    pid_of = {int(i): int(z["pid"][i]) for i in range(len(z["f"]))}
    assoc, link, votes = track_fill(cands, strict, pid_of)
    by_oid = {}
    for (oid, f), (i, _) in assoc.items(): by_oid.setdefault(oid, {})[f] = i
    anc = PV.anchored_h3r(fk, by_oid, boxes, Hw, z) if by_oid else {}
    G = PV.Ground(d, meta)
    recs = {}
    keys = set(assoc) | {(oid, f) for oid, fr in mh.items() for f in fr if oid in boxes and f in boxes[oid]}
    for oid, f in sorted(keys):
        m = mh.get(oid, {}).get(f); ai = assoc.get((oid, f)); i = ai[0] if ai else None
        r = dict(oid=oid, f=f, has_mh=m is not None, has_h3r=i is not None)
        b = boxes[oid][f]
        c, hbox, bottom, _ = PV.box_info(b)
        r["box_bottom_z"] = float(bottom[2]); r["box_h"] = float(hbox)
        if m is not None:
            r["J_mh"] = np.array(m["kp3d_world"]); r["mh_conf"] = m["conf"]; r["mh_filled"] = m["filled"]
            r["h_px"] = m["h_px"]; r["dist"] = m["dist"]; r["occ"] = m["occ"]; r["trunc"] = m["trunc"]
        if i is not None:
            r["assoc_mode"] = ai[1]
            r["det_i"] = i; r["h3r_track"] = int(z["pid"][i]); r["J_h3r_raw"] = Hw["Jw"][i]; r["h3r_vmin_z"] = float(Hw["Vmin"][i])
            r["h3r_depth_m"] = float(Hw["depth_m"][i]); r["scale_t"] = float(s_t[f]); r["assoc_inside"], r["assoc_dxy"] = amet[(oid, i)]
            a = anc[oid][f]; r["J_h3r_anc"] = a["J"]
            r["h3r_smplx"] = dict(global_orient_world=Rot.from_matrix(Hw["Rw"][i]).as_rotvec(), body_pose=z["rotvec"][i, 1:22].reshape(-1),
                                  betas=z["shape"][i], anchored_global_orient_world=a["rv_root"], anchored_scale=a["scale"], anchored_transl=a["transl"])
            if "h_px" not in r:
                ft = feats.get((oid, f)) or PV.person_frame_feats(b, np.array(cams[f]["c2w"]), np.array(cams[f]["K"]), meta["W"], meta["H"])
                r["h_px"] = ft["h_px"]; r["dist"] = ft["dist"]; r["trunc"] = ft["trunc"]; r["occ"] = None
        if m is not None and i is not None:
            Jm, Jh = r["J_mh"][PV.BODY], r["J_h3r_raw"][PV.BODY]
            r["ag_pa"] = PV.pa_err(Jh, Jm) * 100
            r["ag_rr"] = float(np.linalg.norm((Jh - Jh[0]) - (Jm - Jm[0]), axis=1).mean() * 100)
            r["ag_anc"] = float(np.linalg.norm(r["J_h3r_anc"][PV.BODY] - Jm, axis=1).mean() * 100)
            r["ag_root_xy"] = float(np.linalg.norm(Jh[0, :2] - Jm[0, :2]) * 100)
            r["ag_root_3d"] = float(np.linalg.norm(Jh[0] - Jm[0]) * 100)
        gz, gsrc = G.z_at(float(c[0]), float(c[1]), float(bottom[2]), f)
        r["ground_z"] = gz; r["ground_src"] = gsrc
        recs[(oid, f)] = r
    return dict(ds=ds, clip=clip, recs=recs, gt={}, scale=dict(src=ssrc, s_t=s_t.tolist(), n_valid=nv.tolist()),
                n_h3r_dets=int(len(z["f"])), n_frames=nF, n_persons=len(objs), objs_cls={k: o["cls"] for k, o in objs.items()},
                tc_v17=dict(n_strict=len(strict), n_track_filled=sum(1 for v in assoc.values() if v[1] == "track"),
                            link={str(k): v for k, v in link.items()}, objects_file=ob_file))


# ---------------------------------------------------------------- weak (copy of weak_v2.inter_clip with tc_v17 identities + new association)
class ClipTC(WV.Clip):
    def __init__(self, ds, clip):
        super().__init__(ds, clip)
        d = self.d
        if os.path.exists(f"{d}/objects_tc_v17.json"):
            self.objs = WV.jload(f"{d}/objects_tc_v17.json")
            self.pids = [o["id"] for o in self.objs if o.get("cls") in WV.PERSON]
            self.gids = [o["id"] for o in self.objs if any(k in o.get("cls", "") for k in WV.GROUND_KEYS)]
        self.inst_layer = "inst"
        if os.path.exists(f"{d}/tc_v17_meta.json"):
            self.inst_layer = WV.jload(f"{d}/tc_v17_meta.json").get("inst_layer") or "inst"
        self._I = {}

    def inst(self, f):
        import cv2
        if f not in self._I:
            I = cv2.imread(f"{self.d}/{self.inst_layer}/{f:05d}.png", cv2.IMREAD_UNCHANGED)
            D, _ = self.depth(f)
            if D is not None and I.shape != D.shape:
                I = cv2.resize(I, (D.shape[1], D.shape[0]), interpolation=cv2.INTER_NEAREST)
            self._I[f] = I
        return self._I[f]


def mh_raw_path(ds, clip):
    p = f"{OUT}/mh_raw/{ds}/{clip}.npz"
    p = p if os.path.exists(p) else f"{ORIG_MH}/{ds}/{clip}.npz"
    ln = f"{WV.W}/mh_raw/{ds}/{clip}.npz"; os.makedirs(os.path.dirname(ln), exist_ok=True)
    if os.path.islink(ln) and os.readlink(ln) != p: os.replace(ln, ln + ".old_link")
    if not os.path.lexists(ln): os.symlink(p, ln)
    return p


def inter_weak(ds, clip, fk, body):
    C = ClipTC(ds, clip); ms = C.ms; cams = C.cams; nF = len(cams)
    R = dict(np.load(mh_raw_path(ds, clip), allow_pickle=True))
    IB = {}
    for row in R["inst_boxes"]:
        IB.setdefault(int(row[0]), {})[int(row[1])] = dict(bb=row[2:6], area=float(row[6]), border=bool(row[7]))
    pidset = set(C.pids)
    mh = {}
    for i in range(len(R["oid"])):
        oid, f = int(R["oid"][i]), int(R["frame"][i])
        if oid not in pidset or f not in IB or oid not in IB[f]: continue
        bb = IB[f][oid]["bb"]
        ins = WV.ins_frac(R["j2d_full"][i][WV.BODY], bb)
        if R["match"][i] <= WV.MAX_MATCH and R["score"][i] >= WV.MIN_SCORE and ins >= 0.6:
            mh[(oid, f)] = (i, ins)
    z = dict(np.load(f"{WV.O2}/h3r_raw/{ds}/{clip}.npz", allow_pickle=True)); geo = json.loads(str(z["geo"]))
    s_t, nv = WV.frame_scale(C, z, geo)
    n = len(z["f"]); H = None
    if n:
        f_ = z["f"]; J = z["j24_cam"]; pel = J[:, 0]
        u = pel[:, 0] / pel[:, 2] * z["focal"][f_] + z["pp"][f_][:, 0]; v = pel[:, 1] / pel[:, 2] * z["focal"][f_] + z["pp"][f_][:, 1]
        uo = (u + geo["x0"]) / geo["s"]; vo = (v + geo["y0"]) / geo["s"]; zw = pel[:, 2] * s_t[f_]
        rel_j, rel_v = body.rel(z["rotvec"], z["shape"])
        H = dict(root=np.zeros((n, 3)), Jw=np.zeros((n, 24, 3)), Vmin=np.zeros(n), Rw=np.zeros((n, 3, 3)), uv=np.zeros((n, 24, 2)),
                 rel_world_m=np.zeros((n, 24, 3)), depth=zw)
        for i in range(n):
            K = np.array(cams[int(f_[i])]["K"]); c2w = np.array(cams[int(f_[i])]["c2w"])
            Xc = np.linalg.inv(K) @ np.array([uo[i], vo[i], 1.0]) * zw[i]
            H["rel_world_m"][i] = rel_j[i] @ c2w[:3, :3].T
            H["Jw"][i] = (Xc + rel_j[i] / ms) @ c2w[:3, :3].T + c2w[:3, 3]
            H["Vmin"][i] = ((Xc + rel_v[i] / ms) @ c2w[:3, :3].T + c2w[:3, 3])[:, 2].min()
            H["root"][i] = H["Jw"][i, 0]
            H["Rw"][i] = c2w[:3, :3] @ Rot.from_rotvec(z["rotvec"][i, 0]).as_matrix()
            jj = J[i]; uu = jj[:, :2] / jj[:, 2:3] * z["focal"][f_[i]] + z["pp"][f_[i]]
            H["uv"][i] = (uu + [geo["x0"], geo["y0"]]) / geo["s"]
    idep = {}
    for f, L in IB.items():
        for oid in L:
            if oid in pidset: idep[(oid, f)] = C.inst_depth(f, oid)
    strict, M, cands = {}, {}, defaultdict(list)
    if H is not None:
        for f in range(nF):
            gts = [(oid, b) for oid, b in IB.get(f, {}).items() if idep.get((oid, f))]
            dets = np.where(z["f"] == f)[0]
            if not gts or not len(dets): continue
            Cm = np.full((len(gts), len(dets)), 9.0)
            for a, (oid, b) in enumerate(gts):
                dm = idep[(oid, f)]["z"] * ms; gate = 1.5 + 0.25 * dm
                for k, i in enumerate(dets):
                    ins = WV.ins_frac(H["uv"][i][WV.BODY], b["bb"])
                    dz = abs(H["depth"][i] * ms - dm)
                    uv = H["uv"][i][WV.BODY]; jb = [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]
                    M[(oid, int(i))] = (ins, dz, WV.box_iou(jb, b["bb"]))
                    ok = ins >= 0.6 and dz <= gate
                    if ok: Cm[a, k] = (1 - ins) + 0.5 * dz / gate
                    cands[f].append((oid, int(i), float(ins), Cm[a, k] if ok else None))
            ra, cb = linear_sum_assignment(Cm)
            for a, k in zip(ra, cb):
                if Cm[a, k] < 9: strict[(gts[a][0], f)] = int(dets[k])
    pid_of = {int(i): int(z["pid"][i]) for i in range(n)}
    assoc, link, votes = track_fill(cands, strict, pid_of) if H is not None else ({}, {}, Counter())
    h3 = {k: (i, *M[(k[0], i)]) for k, (i, _) in assoc.items()}
    mode = {k: m for k, (_, m) in assoc.items()}
    keys = sorted(set(mh) | set(h3)); recs = {}
    for oid, f in keys:
        dd = idep.get((oid, f))
        if dd is None: continue
        r = dict(oid=oid, f=f, has_mh=(oid, f) in mh, has_h3r=(oid, f) in h3)
        b = IB[f][oid]; K = np.array(cams[f]["K"]); c2w = np.array(cams[f]["c2w"])
        r["h_px"] = round(float(b["bb"][3] - b["bb"][1]), 1); r["dist"] = round(dd["z"] * ms, 2); r["mask_bb"] = b["bb"]; r["inst_depth"] = dd
        p2 = []
        if r["has_mh"]:
            i, ins = mh[(oid, f)]; r["mh_i"] = i; r["mh_inside"] = ins
            p2.append(R["j2d_full"][i][0]); Rc = c2w[:3, :3]
            jc = R["j3d_cam"][i].astype(np.float64); r["mh_rel_world_m"] = (jc - jc[0]) @ Rc.T
            tp = R["transl_pelvis_cam"][i].astype(np.float64)
            r["mh_root_raw"] = (tp / ms) @ Rc.T + c2w[:3, 3]; r["mh_depth_raw_m"] = float(tp[2])
            r["mh_Rw"] = Rc @ Rot.from_rotvec(R["rotvec"][i][0]).as_matrix()
        if r["has_h3r"]:
            i, ins, dz, iou = h3[(oid, f)]; r["h3r_i"] = i; r["assoc_inside"] = ins; r["assoc_dz_m"] = dz; r["assoc_iou"] = iou
            r["assoc_mode"] = mode[(oid, f)]
            p2.append(H["uv"][i][0]); r["h3r_track"] = int(z["pid"][i]); r["scale_t"] = float(s_t[f])
            r["J_h3r_raw"] = H["Jw"][i]; r["h3r_vmin_z"] = float(H["Vmin"][i]); r["h3r_depth_m"] = float(H["depth"][i] * ms)
            r["h3r_rel_world_m"] = H["rel_world_m"][i]
        # position stays ours: pelvis 2D from Multi-HMR when available (Human3R 2D only when it is the only model), depth = instance depth
        u2 = p2[0] if r["has_mh"] else np.mean(p2, 0)
        r["pelvis2d_src"] = "mhmr" if r["has_mh"] else "human3r"
        zp = dd["z"] + WV.SURF / ms
        r["root_anchor"] = (np.linalg.inv(K) @ np.array([u2[0], u2[1], 1.0]) * zp) @ c2w[:3, :3].T + c2w[:3, 3]
        recs[(oid, f)] = r
    for src in ("mh", "h3r"):
        by = {}
        for (oid, f), r in recs.items():
            if r[f"has_{src}"]: by.setdefault(oid, []).append(f)
        for oid, fr in by.items():
            for run in WV.runs_of(fr):
                Q = []
                for f in run:
                    r = recs[(oid, f)]
                    if src == "mh":
                        Rw = r["mh_Rw"]; body_rv = R["rotvec"][r["mh_i"]][1:22]
                    else:
                        Rw = H["Rw"][r["h3r_i"]]; body_rv = z["rotvec"][r["h3r_i"], 1:22]
                        if r["has_mh"]:
                            Rw = WV.rotz((WV.yaw_of(r["mh_Rw"]) - WV.yaw_of(Rw) + np.pi) % (2 * np.pi) - np.pi) @ Rw
                    Q.append(np.concatenate([Rot.from_matrix(Rw).as_quat()[None], Rot.from_rotvec(body_rv).as_quat()], 0))
                Qs = WV.gauss_smooth_quats(np.stack(Q), 1.0)
                Mx = Rot.from_quat(Qs.reshape(-1, 4)).as_matrix().reshape(len(run), 22, 3, 3)
                Jr, Vz = fk(Mx[:, 0], Mx[:, 1:])
                for k, f in enumerate(run):
                    r = recs[(oid, f)]
                    r[f"J_{src}_anc_rel_m"] = Jr[k]; r[f"J_{src}_anc"] = Jr[k] / ms + r["root_anchor"]
                    r[f"{src}_anc_vmin_z"] = float(Vz[k].min() / ms + r["root_anchor"][2])
                    r[f"{src}_anc_smplx"] = dict(global_orient_world=Rot.from_matrix(Mx[k, 0]).as_rotvec(), body_pose=Rot.from_matrix(Mx[k, 1:]).as_rotvec().reshape(-1))
    G = WV.Ground(C.d, C.meta) if C.meta.get("structure") or os.path.exists(f"{C.d}/points_static.npz") else None
    for (oid, f), r in recs.items():
        if r["has_mh"] and r["has_h3r"]:
            Jm, Jh = r["mh_rel_world_m"][WV.BODY], r["h3r_rel_world_m"][WV.BODY]
            r["ag_pa"] = WV.pa_err(Jh, Jm) * 100
            r["ag_rr"] = float(np.linalg.norm(Jh - Jm, axis=1).mean() * 100)
            r["ag_anc"] = float(np.linalg.norm(r["J_h3r_anc_rel_m"][WV.BODY] - r["J_mh_anc_rel_m"][WV.BODY], axis=1).mean() * 100)
        if r["has_h3r"]:
            dv = (r["J_h3r_raw"][0] - r["root_anchor"]) * ms
            r["ag_root_xy"] = float(np.linalg.norm(dv[:2]) * 100); r["ag_root_3d"] = float(np.linalg.norm(dv) * 100)
        if r["has_mh"]:
            dv = (r["mh_root_raw"] - r["root_anchor"]) * ms
            r["mh_root_xy_vs_anchor_cm"] = float(np.linalg.norm(dv[:2]) * 100)
        sole = r.get("mh_anc_vmin_z", r.get("h3r_anc_vmin_z"))
        x, y = r["root_anchor"][:2]
        gz, gsrc = (G.z_at(float(x), float(y), float(sole), f) if G is not None else (None, None))
        dg, ndg = C.depth_ground(f, r["root_anchor"][:2])
        r["ground_depth"] = dg; r["ground_depth_n"] = ndg
        if gz is None and dg is not None: gz, gsrc = dg, "fused_depth_ground_instances"
        if gz is None and not C.metric: gz, gsrc = 0.0, "world_ground_plane_z0"
        r["ground_z"] = gz; r["ground_src"] = gsrc
    return dict(ds=ds, clip=clip, recs=recs, ms=ms, metric=C.metric, scale=dict(s_t=s_t.tolist(), n_valid=nv.tolist()),
                n_h3r_dets=int(n), n_mh_dets=int(len(R["oid"])), n_mh_kept=len(mh), n_frames=nF,
                persons={o["id"]: o["cls"] for o in C.objs if o["id"] in C.pids},
                tc_v17=dict(n_strict=len(strict), n_track_filled=sum(1 for v in assoc.values() if v[1] == "track"),
                            link={str(k): v for k, v in link.items()}, mh_raw=mh_raw_path(ds, clip), inst_layer=C.inst_layer))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--stage", default="all")
    ap.add_argument("--calib", default=f"{PV.O2}/calib/calib_v2.json")
    a = ap.parse_args()
    items = [l.split()[:2] for l in open(a.list) if l.strip()]
    cal = PV.jload(a.calib)
    fk, body = PV.FK(), PV.Body()
    for ds, clip in items:
        t0 = time.time()
        os.makedirs(f"{OUT}/inter/{ds}", exist_ok=True)
        pk = f"{OUT}/inter/{ds}/{clip}.pkl"
        weak = ds in ("dl3dv", "spatialvid", "oxspires")
        if a.stage in ("inter", "all"):
            I = inter_weak(ds, clip, fk, body) if weak else inter_ad(ds, clip, fk, body)
            pickle.dump(I, open(pk, "wb"))
        if a.stage in ("write", "all"):
            I = pickle.load(open(pk, "rb"))
            if weak:
                mh_raw_path(ds, clip)
                s = WV.write_clip(I, cal, 110)
            else:
                s, _ = PV.write_clip(I, cal)
            print(ds, clip, "strict", I["tc_v17"]["n_strict"], "track_filled", I["tc_v17"]["n_track_filled"],
                  json.dumps(s.get("tiers") if isinstance(s, dict) else s)[:300], round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()

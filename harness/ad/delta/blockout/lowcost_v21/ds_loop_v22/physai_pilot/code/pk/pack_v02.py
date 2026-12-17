#!/usr/bin/env python
"""teacher v0.2 materials packager: one pick (scene) -> an teacher workdir + a server-only referee dir.

  python pack_v02.py --key waymo_3577352947946244999_3980_000_4000_000 [--out $P/blockout/gold/expert_v02/_staging]
  python pack_v02.py --first-round            # the 8 first-round picks of docs/reports/EXPERT_REDO_PICKS_v16.md

<out>/<key>/materials/   -> copied into the teacher box (no old teacher blockout, no held-out sensor depth)
<out>/<key>/referee/     -> tool server only (sensor depth of every frame, frame sets)
<out>/<key>/MANIFEST.json   label file mtimes / sizes (version binding), sizes of everything written

Reads the labelpack as it is at packaging time (labels/<ds>/<clip>/...): nuScenes clips with
meta.structure.z_corrected=true are already in the structure frame; with only dz_per_frame the zfix-rev16b rigid
per-frame correction is applied here. Re-running is cheap and overwrites the staging dir of that key.
"""
import argparse, glob, json, math, os, shutil, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v02_lib as L
import classmap as CM

P = (__import__("os").environ['V2B_PROJ'])
LB = f"{P}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/labels/_seqrun"
OUT = f"{P}/blockout/gold/expert_v02/_staging"
FIRST_ROUND = ["waymo_3577352947946244999_3980_000_4000_000", "nuscenes_scene-0916", "ca1m_45261179", "scannetpp_7bc286c1b6",
               "dronescapes_barsana_2580_121", "oxspires_2024-03-13-observatory-quarter-02_c013", "dl3dv_8K_0341e71a8f_s000",
               "spatialvid_e107736a-ab0b"]
OLD_EXPERT = ("waymo", "nuscenes", "ca1m", "scannetpp", "dronescapes")
MAX_W = 1024            # package image width cap (frames_all / cameras.json resolution)
REF_W = 512             # referee render width
N_KEY = 16
SENSOR = {"physai": ("depth_lidar", None, "PhysicalAI-AV lidar_top_360fov (128 beams) projected per frame, motion compensated", "GT"),   # dataset -> (layer, mask rule, description, is_gt)
    "waymo": ("depth_lidar", None, "Waymo LiDAR (5 sensors) projected per frame", "GT"),
    "nuscenes": ("depth_lidar", None, "nuScenes LIDAR_TOP sweep projected per frame (sparse, 32 beams)", "GT"),
    "ca1m": ("depth_laser", None, "Faro laser scan rendered into each camera", "GT (static scan; may disagree with the video where things moved)"),
    "scannetpp": ("depth_mesh", None, "ScanNet++ laser mesh ray-cast into each camera", "GT (mesh; edges bleed +-4 px)"),
    "oxspires": ("depth", "src1", "TLS map rendered into each camera (depth_src==1 pixels)", "GT geometry (static TLS map)"),
    "dronescapes": ("depth", "src1", "official SfM/MVS depth (depth_src==1 pixels)", "semi-GT (reconstruction, not laser)"),
    "dl3dv": ("depth", "conf3", "PSEUDO depth (3-model median, conf 3 pixels), dataset units", "PSEUDO - not ground truth"),
    "spatialvid": ("depth", "conf3", "PSEUDO depth (3-model median, conf 3 pixels), dataset units", "PSEUDO - not ground truth"),
}


def jdump(x, p, indent=None):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(x, f, indent=indent, ensure_ascii=False, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v))


def jload(p, default=None):
    try:
        return json.load(open(p))
    except Exception:
        return default


# ------------------------------------------------------------------ pick -> clips
def resolve(key):
    ds, rest = key.split("_", 1)
    D = f"{LB}/{ds}"
    if os.path.isdir(f"{D}/{rest}"):
        clips = [f"{D}/{rest}"]
    else:
        clips = sorted(c for c in glob.glob(f"{D}/{rest}_c*") if os.path.isdir(c) and os.path.exists(f"{c}/cameras.json"))
        if not clips and ds == "ca1m":
            clips = sorted(glob.glob(f"{D}/_gold/{rest}_c*"))
    if not clips:
        raise SystemExit(f"no labelpack clips for {key}")
    return ds, rest, clips


# ------------------------------------------------------------------ nuScenes zfix (only if the clip is not corrected yet)
def zfix_T(meta, cams):
    st = meta.get("structure") or {}; z = st.get("z_correction") or {}
    if not z or str(st.get("z_corrected")) in ("True", "true") or z.get("rule", "").startswith("ALREADY APPLIED"):
        return None
    dz = z.get("dz_per_frame") or z.get("dz_per_frame_applied")
    if not dz:
        return None
    Ts = []
    for f, c in enumerate(cams):
        A, gx, gy = dz[min(f, len(dz) - 1)]; e = np.array(c["c2w"])[:3, 3]
        n = np.array([-gx, -gy, 1.0]); n /= np.linalg.norm(n); zax = np.array([0, 0, 1.0])
        v = np.cross(zax, n); s = np.linalg.norm(v); cth = zax @ n
        if s < 1e-12:
            R = np.eye(3)
        else:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R = np.eye(3) + vx + vx @ vx * ((1 - cth) / s ** 2)
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = e + np.array([0, 0, A + gx * e[0] + gy * e[1]]) - R @ e
        Ts.append(T)
    return Ts


def apply_T(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


# ------------------------------------------------------------------ main packager
class Pack:
    def __init__(self, key, out):
        self.key = key; self.ds, self.scene, self.clips = resolve(key)
        self.root = f"{out}/{key}"; self.M = f"{self.root}/materials"; self.R = f"{self.root}/referee"
        self.log = []

    def say(self, *a):
        s = " ".join(str(x) for x in a); print(f"[{self.key}] {s}", flush=True); self.log.append(s)

    def run(self):
        t0 = time.time()
        for d in (self.M, self.R):
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.makedirs(d)
        self.load()
        self.frames_and_cams()
        self.points()
        self.labels()
        self.scene_init()
        self.docs()
        self.manifest(time.time() - t0)

    # -------------------------------------------------------------- load clips
    def load(self):
        self.C = []
        for cd in self.clips:
            m = jload(f"{cd}/meta.json", {}); cams = jload(f"{cd}/cameras.json")
            Ts = zfix_T(m, cams) if self.ds == "nuscenes" else None
            if Ts is not None:
                self.say(f"{os.path.basename(cd)}: applying zfix-rev16b per-frame rigid correction (clip not yet corrected)")
            self.C.append(dict(dir=cd, name=os.path.basename(cd), meta=m, cams=cams, T=Ts))
        m0 = self.C[0]["meta"]
        self.W0, self.H0 = int(m0["W"]), int(m0["H"])
        self.metric = bool(m0.get("metric", True))
        self.outdoor = self.ds in ("waymo", "nuscenes", "physai", "oxspires", "dronescapes", "spatialvid") or (self.ds == "dl3dv" and False)
        if self.ds == "dl3dv":
            self.outdoor = None    # unknown per clip: decided by the annotator (affects shading only)

    def out_depth_unit(self):
        """Metres per uint16 step of the packaged sensor_depth PNGs.
        Relative (non-metric) datasets: 1e-4 dataset units. Metric: millimetres, unless the labelpack's own
        meta.json depth_scale is coarser than 1 cm (mm uint16 would clip beyond 65 m, e.g. Dronescapes 0.05 m/step),
        in which case that native step is kept. Fallback when meta has no depth_scale: the old hardcoded rule
        (Dronescapes 0.05, otherwise mm)."""
        if not self.metric:
            return 1e-4
        scs = [float(c["meta"].get("depth_scale") or 0) for c in self.C]
        sc = max(scs) if scs else 0.0
        if sc <= 0:
            return 0.05 if self.ds == "dronescapes" else 0.001
        return sc if sc >= 0.01 else 0.001

    def Tf(self, c, f):
        return None if c["T"] is None or f < 0 else c["T"][min(f, len(c["T"]) - 1)]

    # -------------------------------------------------------------- frames, cameras, sensor depth
    def frames_and_cams(self):
        s = min(1.0, MAX_W / self.W0); self.s = s
        self.W, self.H = int(round(self.W0 * s)), int(round(self.H0 * s))
        G = []; tofs = 0.0; last_t = None
        for ci, c in enumerate(self.C):
            ts = [float(x["t"]) for x in c["cams"]]
            off = 0.0
            if last_t is not None and ts[0] <= last_t:
                off = last_t - ts[0] + (ts[1] - ts[0] if len(ts) > 1 else 0.1)
            c["g0"] = len(G)
            for f, cam in enumerate(c["cams"]):
                K = np.array(cam["K"], float).copy(); K[:2] *= s
                c2w = np.array(cam["c2w"], float)
                T = self.Tf(c, f)
                if T is not None:
                    c2w = T @ c2w
                G.append(dict(frame=len(G), clip=c["name"], clip_frame=f, t=round(ts[f] + off, 6), K=K.tolist(), c2w=c2w.tolist()))
            last_t = ts[-1] + off
        n = len(G); self.G = G
        self.sets = dict(referee=[g for g in range(n) if g % 8 == 4], final_test=[g for g in range(n) if g % 8 == 6])
        held = set(self.sets["referee"]) | set(self.sets["final_test"])
        self.visible = [g for g in range(n) if g not in held]
        kf = sorted(set(int(round(x)) for x in np.linspace(0, n - 1, min(N_KEY, n))))
        self.key_frames = [min(self.visible, key=lambda v: abs(v - k)) for k in kf]
        self.key_frames = sorted(set(self.key_frames))
        os.makedirs(f"{self.M}/frames_all"); os.makedirs(f"{self.M}/frames")
        for g in G:
            c = next(c for c in self.C if c["name"] == g["clip"])
            im = cv2.imread(f"{c['dir']}/frames/{g['clip_frame']:05d}.jpg")
            if im is None:
                raise RuntimeError(f"missing frame {c['dir']} {g['clip_frame']}")
            if im.shape[1] != self.W:
                im = cv2.resize(im, (self.W, self.H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(f"{self.M}/frames_all/{g['frame']:05d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if g["frame"] in self.key_frames:
                shutil.copy(f"{self.M}/frames_all/{g['frame']:05d}.jpg", f"{self.M}/frames/{g['frame']:05d}.jpg")
        # sensor depth: all frames to referee/, visible frames to materials/
        layer, rule, desc, gt = SENSOR[self.ds]
        self.sensor = dict(layer=layer, rule=rule, desc=desc, status=gt)
        os.makedirs(f"{self.R}/sensor_depth"); os.makedirs(f"{self.M}/sensor_depth")
        cov = []
        for g in G:
            c = next(c for c in self.C if c["name"] == g["clip"]); f = g["clip_frame"]
            sc_ = float(c["meta"].get("depth_scale") or 0.001)
            d = cv2.imread(f"{c['dir']}/{layer}/{f:05d}.png", cv2.IMREAD_UNCHANGED)
            if d is None:
                d = np.zeros((self.H, self.W), np.uint16)
            d = d.astype(np.float32) * sc_
            if rule == "src1":
                sr = cv2.imread(f"{c['dir']}/depth_src/{f:05d}.png", cv2.IMREAD_UNCHANGED)
                d[sr != 1] = 0
            elif rule == "conf3":
                cf = cv2.imread(f"{c['dir']}/depth_conf/{f:05d}.png", cv2.IMREAD_UNCHANGED)
                d[cf < 3] = 0
            if d.shape[1] > REF_W:
                d = cv2.resize(d, (REF_W, int(round(d.shape[0] * REF_W / d.shape[1]))), interpolation=cv2.INTER_NEAREST)
            cov.append(float((d > 0).mean()))
            # store in mm (metric) or 1e-4 dataset units (relative), uint16 / uint32-safe as 16-bit png when possible
            unit = self.out_depth_unit()
            q = np.clip(np.round(d / unit), 0, 65535).astype(np.uint16)
            cv2.imwrite(f"{self.R}/sensor_depth/{g['frame']:05d}.png", q)
            if g["frame"] in self.visible:
                cv2.imwrite(f"{self.M}/sensor_depth/{g['frame']:05d}.png", q)
        self.sensor.update(unit=unit, coverage_mean=round(float(np.mean(cov)), 4), hw=list(q.shape))
        ref_s = REF_W / self.W
        clips_info = [dict(clip=c["name"], first_frame=c["g0"], n_frames=len(c["cams"]),
                           zfix_applied_here=c["T"] is not None) for c in self.C]
        cams = dict(width=self.W, height=self.H, up="z", units="m" if self.metric else "dataset units (relative scale)",
                    camera_axes="OpenCV: x right, y down, z forward; c2w = camera-to-world 4x4; K for the frames_all/ image size",
                    original_size=[self.W0, self.H0], image_scale=self.s, clips=clips_info, frames=G,
                    held_out=dict(referee=self.sets["referee"], final_test=self.sets["final_test"],
                                  note="no sensor depth / pseudo depth is given for held-out frames; their photos are in frames_all/"),
                    key_frames=self.key_frames,
                    sensor_depth=dict(dir="sensor_depth/<frame>.png (visible frames only)", unit_per_step=unit, size_hw=list(q.shape),
                                      source=desc, status=gt))
        jdump(cams, f"{self.M}/cameras.json")
        jdump(dict(width=self.W, height=self.H, frames=G, sets=self.sets, visible=self.visible, ref_scale=ref_s,
                   sensor=self.sensor, outdoor=self.outdoor, metric=self.metric, dataset=self.ds, key=self.key,
                   clips=clips_info), f"{self.R}/frames.json")
        self.say(f"{len(G)} frames ({len(self.C)} clips), image {self.W}x{self.H}, referee {len(self.sets['referee'])} / final_test "
                 f"{len(self.sets['final_test'])}, sensor '{layer}' coverage {self.sensor['coverage_mean']:.3f}")

    # -------------------------------------------------------------- points
    def unproject(self, d, K, c2w, step=4, extra=None):
        h, w = d.shape; v, u = np.mgrid[0:h:step, 0:w:step]; z = d[v, u]; m = z > 0
        # K is for the package image (W x H); depth may be another size
        sx = w / self.W; sy = h / self.H
        uf = (u[m] + 0.5) / sx - 0.5; vf = (v[m] + 0.5) / sy - 0.5; z = z[m]
        X = np.stack([(uf - K[0, 2]) / K[0, 0] * z, (vf - K[1, 2]) / K[1, 1] * z, z], 1)
        X = X @ c2w[:3, :3].T + c2w[:3, 3]
        ex = None if extra is None else extra[v, u][m]
        return X.astype(np.float32), ex

    def points(self):
        ds = self.ds; vis = set(self.visible); out = {}; note = ""
        dyn_boxes = self.dynamic_boxes()
        if ds in ("waymo", "nuscenes", "physai"):
            Xs, Ls = [], []
            for g in self.G:
                if g["frame"] not in vis:
                    continue
                c = next(c for c in self.C if c["name"] == g["clip"]); f = g["clip_frame"]
                fp = f"{c['dir']}/points/{f:05d}.npz"
                if not os.path.exists(fp):
                    continue
                z = np.load(fp); X = z["xyz_cm"].astype(np.float32) * 0.01 + z["origin"]
                T = self.Tf(c, f)
                if T is not None:
                    X = apply_T(T, X)
                keep = np.ones(len(X), bool)
                for (cc, ss, RR) in dyn_boxes.get(g["frame"], []):
                    l = (X - cc) @ RR; keep &= ~np.all(np.abs(l) <= ss / 2 + 0.15, 1)
                Xs.append(X[keep]); Ls.append(z["lab"][keep] if "lab" in z.files else np.full(keep.sum(), -1, np.int8))
            X = np.concatenate(Xs); lab = np.concatenate(Ls); vox = 0.05
            out = dict(P=X, lidar_seg=lab); note = (f"LiDAR sweeps of the visible frames, world frame, points inside moving-object boxes "
                                                   f"(+15 cm) removed, voxel {vox} m. lidar_seg = Waymo lidar_segmentation class (-1 = none)")
        elif ds in ("oxspires",):
            z = np.load(f"{self.C[0]['dir']}/points_static.npz"); out = dict(P=z["xyz"], rgb=z["rgb"]); vox = 0.05
            note = "TLS map (static laser scan, 3 cm voxels, points visible somewhere in the clip); GT geometry, may miss people / moved objects"
        else:
            layer, rule, _, _ = SENSOR[ds]
            if ds in ("dl3dv", "spatialvid"):
                layer, rule = "depth", "conf2"
            Xs, Es = [], []
            for g in self.G:
                if g["frame"] not in vis:
                    continue
                c = next(c for c in self.C if c["name"] == g["clip"]); f = g["clip_frame"]
                d = cv2.imread(f"{c['dir']}/{layer}/{f:05d}.png", cv2.IMREAD_UNCHANGED)
                if d is None:
                    continue
                d = d.astype(np.float32) * float(c["meta"].get("depth_scale") or 0.001)
                if rule == "src1":
                    d[cv2.imread(f"{c['dir']}/depth_src/{f:05d}.png", cv2.IMREAD_UNCHANGED) != 1] = 0
                if rule == "conf2":
                    d[cv2.imread(f"{c['dir']}/depth_conf/{f:05d}.png", cv2.IMREAD_UNCHANGED) < 2] = 0
                inst = None
                if ds == "scannetpp":
                    inst = cv2.imread(f"{c['dir']}/inst/{f:05d}.png", cv2.IMREAD_UNCHANGED)
                    if inst is not None and inst.shape != d.shape:
                        inst = cv2.resize(inst, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
                X, e = self.unproject(d, np.array(g["K"]), np.array(g["c2w"]), step=4 if d.shape[1] > 600 else 2, extra=inst)
                for (cc, ss, RR) in dyn_boxes.get(g["frame"], []):
                    l = (X - cc) @ RR; k = ~np.all(np.abs(l) <= ss / 2 + 0.1, 1); X = X[k]; e = None if e is None else e[k]
                Xs.append(X); Es.append(e)
            X = np.concatenate(Xs); out = dict(P=X)
            if ds == "scannetpp":
                out["instance"] = np.concatenate(Es).astype(np.int32)
            vox = 0.02 if ds in ("ca1m", "scannetpp") else (0.25 if ds == "dronescapes" else 0.002)
            note = {"ca1m": "Faro laser depth of the visible frames unprojected (GT)",
                    "scannetpp": "laser-mesh depth of the visible frames unprojected (GT); instance = ScanNet++ objectId (GT, = objects.json id; >= 60000 = wall/floor/ceiling regions)",
                    "dronescapes": "official SfM depth (depth_src==1) of the visible frames unprojected (semi-GT reconstruction, not laser)",
                    "dl3dv": "PSEUDO: 3-model median depth (conf >= 2) of the visible frames unprojected; relative scale (dataset units); NOT ground truth",
                    "spatialvid": "PSEUDO: 3-model median depth (conf >= 2) of the visible frames unprojected; relative scale (dataset units); NOT ground truth"}[ds]
            if ds in ("dl3dv", "spatialvid"):
                vox = 0.002 * float(np.median(np.linalg.norm(X - X.mean(0), axis=1)))
        X = out["P"]
        if len(X):
            q = np.floor(X / vox).astype(np.int64); _, first = np.unique(q, axis=0, return_index=True)
            if len(first) > 4_000_000:
                first = np.random.default_rng(0).choice(first, 4_000_000, replace=False)
            first.sort(); out = {k: v[first] for k, v in out.items()}
        name = "points_pseudo.npz" if ds in ("dl3dv", "spatialvid") else "points.npz"
        np.savez_compressed(f"{self.M}/{name}", **{k: (v.astype(np.float32) if k == "P" else v) for k, v in out.items()})
        self.points_info = dict(file=name, n=int(len(out["P"])), voxel=round(float(vox), 4), note=note)
        self.say(f"{name}: {len(out['P'])} points (voxel {vox:.3g})")

    def dynamic_boxes(self):
        """{global frame: [(center, size, R)]} of moving objects (to drop their points from the static cloud)."""
        out = {}
        for c in self.C:
            objs = jload(f"{c['dir']}/objects.json", []); objs = objs if isinstance(objs, list) else objs.get("objects", [])
            for o in objs:
                if o.get("static") or not o.get("track") or str(o.get("moving")) == "False" and self.ds in ("waymo", "nuscenes", "physai"):
                    if not (o.get("kind") in ("human",) or str(o.get("cls", "")).startswith("human")):
                        continue
                for b in o["track"]:
                    f = b.get("f", -1)
                    if f is None or f < 0:
                        continue
                    g = c["g0"] + f; cc = np.array(b["center"], float); RR = np.array(b["R"], float)
                    T = self.Tf(c, f)
                    if T is not None:
                        cc = apply_T(T, cc[None])[0]; RR = T[:3, :3] @ RR
                    out.setdefault(g, []).append((cc, np.array(b["size"], float), RR))
        return out

    # -------------------------------------------------------------- labels
    def labels(self):
        LD = f"{self.M}/labels"; os.makedirs(LD)
        vis = set(self.visible); self.lab_files = {}
        # structure (scene level)
        st_path = None
        for c in self.C:
            s = c["meta"].get("structure")
            if s and s.get("path"):
                st_path = os.path.normpath(os.path.join(c["dir"], s["path"])); break
        self.structure = jload(st_path) if st_path else None
        if self.structure:
            shutil.copy(st_path, f"{LD}/structure.json"); self.lab_files["structure.json"] = st_path
            for im in ("check_topdown.png", "check_views.jpg"):
                p = os.path.join(os.path.dirname(st_path), im)
                if os.path.exists(p):
                    shutil.copy(p, f"{LD}/structure_{im}")
        # per-clip json layers
        for c in self.C:
            cd = f"{LD}/{c['name']}"; os.makedirs(cd)
            for fn in ("meta.json", "qc.json", "objects.json", "objects_gt.json", "humans.json", "humans_pose_v2.json",
                       "objects_boxcheck_v16.json", "objects_boxcheck_dyn_v16.json", "inst_stats.json", "zfix_clip_v16.json"):
                p = f"{c['dir']}/{fn}"
                if os.path.exists(p):
                    shutil.copy(p, f"{cd}/{fn}"); self.lab_files[f"{c['name']}/{fn}"] = p
        # per-frame image layers, renamed to the GLOBAL frame index
        layers = [("depth", True), ("depth_conf", True), ("depth_src", True), ("inst", False), ("inst_conf", False), ("seg", False),
                  ("seg8_segprop", False)]
        for lay, visible_only in layers:
            n = 0
            for g in self.G:
                if visible_only and g["frame"] not in vis:
                    continue
                c = next(c for c in self.C if c["name"] == g["clip"])
                p = f"{c['dir']}/{lay}/{g['clip_frame']:05d}.png"
                if os.path.exists(p):
                    os.makedirs(f"{LD}/{lay}", exist_ok=True); dst = f"{LD}/{lay}/{g['frame']:05d}.png"
                    if lay.startswith("depth"):
                        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
                        if im.shape[1] > REF_W:
                            im = cv2.resize(im, (REF_W, int(round(im.shape[0] * REF_W / im.shape[1]))), interpolation=cv2.INTER_NEAREST)
                        cv2.imwrite(dst, im)
                    else:
                        shutil.copy(p, dst)
                    n += 1
            if n:
                self.lab_files[f"{lay}/"] = f"{n} frames"
        self.merge_objects(LD)

    def merge_objects(self, LD):
        """objects_merged.json: every labelpack object of every clip with GLOBAL frame indices, class mapping and the
        box-check verdicts attached (static: objects_boxcheck_v16, dynamic: objects_boxcheck_dyn_v16)."""
        M = []; cmap = {}
        for c in self.C:
            objs = jload(f"{c['dir']}/objects.json", []); objs = objs if isinstance(objs, list) else objs.get("objects", [])
            bc = {str(o["id"]): o for o in (jload(f"{c['dir']}/objects_boxcheck_v16.json", {}) or {}).get("objects", [])}
            bd = {str(o["id"]): o for o in (jload(f"{c['dir']}/objects_boxcheck_dyn_v16.json", {}) or {}).get("objects", [])}
            for o in objs:
                cls, sub, rule = CM.map_class(o.get("cls"), self.ds)
                cmap[str(o.get("cls"))] = dict(cls=cls, subtype=sub, rule=rule)
                tr = []
                for b in o.get("track", []):
                    f = b.get("f", -1); f = -1 if f is None else int(f)
                    cc = np.array(b["center"], float); RR = np.array(b["R"], float)
                    T = self.Tf(c, f if f >= 0 else len(c["cams"]) // 2)
                    if T is not None:
                        cc = apply_T(T, cc[None])[0]; RR = T[:3, :3] @ RR
                    e = dict(frame=(c["g0"] + f) if f >= 0 else -1, center=[round(float(x), 4) for x in cc], size=[round(float(x), 4) for x in b["size"]],
                             R=[[round(float(x), 6) for x in r] for r in RR])
                    if f >= 0:
                        e["t"] = self.G[c["g0"] + f]["t"]
                    for k in ("key", "interp"):
                        if k in b:
                            e[k] = b[k]
                    tr.append(e)
                pid = o.get("src_id") or o.get("gt_object_id")
                rec = dict(uid=f"{c['name']}:{o.get('id')}", phys_id=(f"{self.ds}:{pid}" if pid is not None else None), clip=c["name"], id=o.get("id"), src_id=o.get("src_id"),
                           src_cls=o.get("cls"), cls_v02=cls, subtype_v02=sub, cls_src=o.get("cls_src"), cls_conf=o.get("cls_conf"),
                           box_src=o.get("box_src"), static=bool(o.get("static")), moving=o.get("moving"), kind=o.get("kind"),
                           inst_conf_mean=o.get("inst_conf_mean"), fit_q=o.get("fit_q"), conf=o.get("conf"), track=tr)
                if o.get("cls_src") in ("vlm_qwen38", "vlm") and o.get("cls_votes"):
                    nv = len(o["cls_votes"]); rec["cls_votes"] = o["cls_votes"]
                    rec["cls_tier"] = {3: "T1", 5: "T3", 10: "T4"}.get(nv, f"{nv}votes") if o.get("cls_src") == "vlm_qwen38" else f"397B {nv}votes"
                    rec["cls_prev"] = o.get("cls_prev")
                k = str(o.get("id"))
                if k in bc:
                    b = bc[k]; rec["boxcheck"] = {kk: b.get(kk) for kk in ("conf_tier", "recommended", "agreement_cat", "agreement_main",
                                                                           "flags_hard", "flags_soft", "fit_q_for_tier", "why")}
                    rec["boxcheck"]["alt_boxes"] = b.get("boxes")
                    rec["boxcheck"]["physical"] = b.get("physical")
                if k in bd:
                    b = bd[k]; rec["boxcheck_dyn"] = {kk: b.get(kk) for kk in ("track_tier", "recommended", "frame_tiers", "smoothed_frame_tiers",
                                                                               "recommended_per_frame", "temporal")}
                M.append(rec)
        jdump(dict(note=("All labelpack objects of this scene; frame = GLOBAL frame index (cameras.json), -1 = static. cls_v02 is a "
                         "keyword DRAFT mapping of src_cls (class_mapping.json); check it against the photos. box_src gt = dataset "
                         "annotation, fit = our fitted box (pseudo), none = no box. boxcheck = independent second-source check "
                         "(tiers A/B/C/U, see SOURCES.md)."), objects=M), f"{LD}/objects_merged.json")
        jdump(dict(note="DRAFT keyword mapping raw class -> classes-0.2 (code: classmap.py); not reviewed", dataset=self.ds,
                   classes_version=L.CLASSES_VERSION, mapping=cmap), f"{self.M}/class_mapping.json", indent=1)
        self.objects = M
        self.say(f"objects_merged: {len(M)} objects ({sum(1 for o in M if not o['static'])} dynamic)")

    # -------------------------------------------------------------- v0.2 start scene from labels
    def scene_init(self):
        srcs = {"lbl_annotation": dict(kind="annotation", ref=f"labelpack {self.ds} dataset GT boxes / annotation", inputs=["labels/objects_merged.json"]),
                "lbl_fit": dict(kind="fitted", ref="labelpack fitted boxes (box_src=fit) / structure fits", inputs=["labels/objects_merged.json", "labels/structure.json"]),
                "lbl_observed": dict(kind="observed", ref="structure layer sensor measurement", inputs=["labels/structure.json"]),
                "lbl_inferred": dict(kind="inferred", ref="structure layer inference", inputs=["labels/structure.json"]),
                "tmpl_prior": dict(kind="prior", ref=f"{L.TEMPLATE_LIB} procedural default / display default (not a measurement)", inputs=[]),
                "lbl_class_draft": dict(kind="inferred", ref="classmap.py keyword mapping of the raw class (draft)", inputs=["class_mapping.json"]),
                "lbl_vlm_class": dict(kind="inferred", ref="labelpack VLM class vote (cls_src vlm / vlm_qwen38, cls_conf + tier in objects_merged.json)", inputs=["labels/objects_merged.json"])}
        PV = {"sensor": "lbl_observed", "dataset_annotation": "lbl_annotation", "fit": "lbl_fit", "inferred": "lbl_inferred",
              "dataset_annotation+fit": "lbl_fit", "display_default": "tmpl_prior"}
        E = []
        for se in (self.structure or {}).get("entities", []):
            e = self.conv_structure(se, PV)
            if e:
                E.append(e)
        best = {}
        for o in self.objects:      # one entity per physical instance: GT ids (src_id / gt_object_id) repeat across clips
            k = o.get("phys_id") or o["uid"]
            n = len(o["track"]) if not o["static"] else (o.get("inst_conf_mean") or 0) + len(str(o.get("track")))
            if o["static"] and k in best and best[k][0] >= n:
                continue
            if not o["static"] and k in best:     # moving: concatenate the per-clip tracks
                best[k][1]["track"] = best[k][1]["track"] + o["track"]; continue
            best[k] = (n, dict(o))
        for _, o in best.values():
            e = self.conv_object(o)
            if e:
                E.append(e)
        sc = dict(format=L.FORMAT, template_lib_version=L.TEMPLATE_LIB, classes_version=L.CLASSES_VERSION, scene_id=self.key,
                  dataset=self.ds, clips=[c["name"] for c in self.C], scale_mode="metric" if self.metric else "relative",
                  source_to_scene=np.eye(4).tolist(), cameras="cameras.json", outdoor=self.outdoor, sources=srcs, entities=E,
                  notes=dict(origin="scene_init: mechanical conversion of the labelpack (structure layer + label boxes); NOT a gold "
                                    "blockout, every entity may be rebuilt, merged, degraded or removed (with a reason)."))
        jdump(sc, f"{self.M}/scene_init.json")
        shutil.copy(f"{self.M}/scene_init.json", f"{self.M}/scene.json")
        self.say(f"scene_init: {len(E)} entities")

    def conv_structure(self, se, PV):
        cls0 = se.get("cls"); cls, sub, _ = CM.map_class(cls0, self.ds)
        if cls == "road" and str(cls0) in ("parking",):
            sub = "parking"
        tpl = {"wall_slab": "wall", "floor_slab": "floor_slab", "ceiling_slab": "ceiling_slab", "slab_chain": "surface_region",
               "curb_sweep": "curb_sweep", "facade_plane": "facade_plane", "opening": "opening", "opening+leaf": "opening"}.get(se.get("template"))
        if tpl is None:
            return None
        pv = {}
        for k, v in (se.get("provenance") or {}).items():
            sid = PV.get(v, "lbl_inferred")
            pv["class" if k == "cls" else ("geom" if k in ("pose", "extent", "shape", "path") else f"geom.{k}")] = sid
        pv.setdefault("geom", "lbl_fit"); pv.setdefault("class", "lbl_annotation")
        e = dict(id=str(se["id"]), layer="structure", template=tpl, src_cls=se.get("src_cls") or cls0, provenance=pv,
                 presence=se.get("presence", "present"), extent=se.get("extent") or {"scope": "observed_only"})
        e["class"] = cls
        if sub:
            e["subtype"] = sub
        if tpl == "facade_plane" and cls not in ("building", "wall"):
            e["class"] = "building"
        if tpl == "surface_region" and cls not in L.TEMPLATES["surface_region"]["classes"]:
            e["class"] = "ground"; e["subtype"] = str(cls0)
        miss = {k: ("not_observed" if "not_observed" in str(v) else "not_annotated") for k, v in (se.get("missing") or {}).items()}
        if miss:
            e["missing"] = miss
        g = se.get("geometry")
        if tpl == "opening":
            op = se.get("opening") or {}; ob = se.get("obb_world")
            if op.get("corners_world"):
                e["geom"] = dict(type="opening", corners_world=op["corners_world"])
            elif ob:
                e["geom"] = dict(type="opening", corners_world=None, obb_world=dict(center=ob["center"], R=ob["R_cols"], size_xyz=ob["size_xyz"]))
            else:
                return None
            if se.get("host_wall"):
                e["host_wall"] = str(se["host_wall"])
            parts = {}
            lf = se.get("leaf")
            if lf:
                parts["leaf"] = [dict(shape="box", center=lf["center"], R=lf["R_cols"], size_xyz=lf["size_xyz"])]
                pv["parts.leaf"] = PV.get((se.get("provenance") or {}).get("leaf"), "lbl_fit")
            if cls == "window" and ob and not op.get("corners_world"):
                parts["glass"] = [dict(shape="box", center=ob["center"], R=ob["R_cols"], size_xyz=ob["size_xyz"])]
                pv["parts.glass"] = "lbl_annotation"; e["see_through"] = True; e["blocks_motion"] = True
                pv["see_through"] = "tmpl_prior"; pv["blocks_motion"] = "tmpl_prior"
            if parts:
                e["parts"] = parts
            e["variant"] = "door_leaf" if lf else ("window_glass" if cls == "window" else "open_passage" if cls == "door" else "frame_only")
            e["state"] = "unknown"
            return e
        if not g:
            return None
        g = json.loads(json.dumps(g))
        if g.get("type") == "extruded_polygon" and g.get("thickness") is None:
            pv["geom.thickness"] = "tmpl_prior"
        e["geom"] = g
        return e

    def conv_object(self, o):
        cls, sub = o["cls_v02"], o["subtype_v02"]
        if cls in ("sky",) or not o["track"]:
            return None
        if cls in ("road", "sidewalk", "ground", "terrain", "crosswalk", "road_marking", "curb", "water", "floor", "ceiling", "wall",
                   "door", "window") and self.structure:
            return None        # surfaces come from the structure layer when it exists
        st = o["static"] and o["track"][0]["frame"] == -1
        src = "lbl_annotation" if (o.get("box_src") in ("gt", "gt_anno_obb") or self.ds == "ca1m") else "lbl_fit"   # CA-1M: every box is a laser-registered annotation
        if o.get("box_src") in ("none",):
            return None
        tmpl = {"car": "car", "vehicle": "car", "other_vehicle": "car", "truck": "truck", "trailer": "truck", "bus": "bus",
                "bicycle": "two_wheeler", "motorcycle": "two_wheeler", "person": "person_mannequin", "rider_vehicle": "person_mannequin",
                "tree": "tree", "pole": "pole", "street_light": "pole_assembly", "traffic_sign": "pole_assembly",
                "traffic_light": "pole_assembly", "traffic_cone": "cone"}.get(cls, "obb")
        e = dict(id=str(o.get("phys_id") or o["uid"]).replace(":", "__"), layer="object", template=tmpl, src_cls=o["src_cls"], label_uid=o["uid"])
        e["class"] = cls
        if sub:
            e["subtype"] = sub
        if L.TEMPLATES[tmpl]["variants"]:
            e["variant"] = L.TEMPLATES[tmpl]["variants"][0]
        def fix(size, R):
            size = list(size); R = np.array(R, float)
            if cls in L.VEHICLES and size[0] < size[1]:
                size[0], size[1] = size[1], size[0]; R = np.stack([R[:, 1], -R[:, 0], R[:, 2]], 1)
            return size, R.tolist()
        if st:
            b = o["track"][0]; s, R = fix(b["size"], b["R"])
            e.update(motion="S", pose=dict(center=b["center"], R=R), size_xyz=s)
            e["provenance"] = {"pose": src, "size_xyz": src, "class": self.cls_source(o)}
        else:
            tr = []
            for b in o["track"]:
                if b["frame"] < 0:
                    continue
                s, R = fix(b["size"], b["R"]); tr.append(dict(frame=b["frame"], t=b.get("t", 0.0), center=b["center"], R=R, size_xyz=s))
            if not tr:
                return None
            e.update(motion="R", track=tr, size_xyz=tr[0]["size_xyz"])
            if tmpl not in ("car", "truck", "bus", "two_wheeler", "person_mannequin", "obb"):
                e["template"] = "obb"; e.pop("variant", None)
            e["provenance"] = {"track": src, "size_xyz": src, "class": self.cls_source(o)}
        if sub == "mirror" or "glass" in str(o.get("src_cls", "")).lower():
            e["see_through"] = sub != "mirror"; e["blocks_motion"] = True
            e["provenance"]["see_through"] = "tmpl_prior"; e["provenance"]["blocks_motion"] = "tmpl_prior"
        if e["template"] == "person_mannequin":
            e.update(body_pose="unknown", synthetic_glyph=True)
        if e["template"] in ("car", "truck", "bus", "two_wheeler", "tree", "pole", "pole_assembly", "cone", "person_mannequin"):
            e["provenance"]["parts"] = "tmpl_prior"
        bc = o.get("boxcheck") or {}
        if bc.get("conf_tier"):
            e["notes"] = dict(boxcheck=f"tier {bc.get('conf_tier')}, recommended {bc.get('recommended')}")
        return e

    @staticmethod
    def cls_source(o):
        cs = o.get("cls_src")
        return "lbl_annotation" if cs in ("gt", "gt_anno") else "lbl_vlm_class" if cs in ("vlm", "vlm_qwen38") else "lbl_class_draft"

    # -------------------------------------------------------------- docs (FORMAT / TASK / SOURCES / blk)
    def docs(self):
        kit = f"{HERE}/kit"
        shutil.copy(f"{kit}/FORMAT.md", f"{self.M}/FORMAT.md")
        shutil.copy(f"{kit}/blk", f"{self.M}/blk"); os.chmod(f"{self.M}/blk", 0o755)
        jdump(L.template_table(), f"{self.M}/templates.json", indent=1)
        jdump(dict(version=L.CLASSES_VERSION, groups=L.CLASS_GROUPS), f"{self.M}/classes.json", indent=1)
        import sources_md as SM
        open(f"{self.M}/SOURCES.md", "w").write(SM.render(self))
        import task_md as TM
        open(f"{self.M}/TASK.md", "w").write(TM.render(self))

    def manifest(self, secs):
        def du(p):
            t = 0; n = 0
            for r, _, fs in os.walk(p):
                for f in fs:
                    t += os.path.getsize(os.path.join(r, f)); n += 1
            return t, n
        sz = {}
        for d in sorted(os.listdir(self.M)):
            p = f"{self.M}/{d}"; sz[d] = du(p)[0] if os.path.isdir(p) else os.path.getsize(p)
        mt, mn = du(self.M); rt, rn = du(self.R)
        files = {k: (dict(path=v, mtime=time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(v))), bytes=os.path.getsize(v))
                     if isinstance(v, str) and os.path.exists(v) else v) for k, v in self.lab_files.items()}
        jdump(dict(key=self.key, dataset=self.ds, clips=[c["dir"] for c in self.C], packed=(time.strftime("%Y-%m-%d %H:%M:%S") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None),
                   secs=round(secs, 1), materials_bytes=mt, materials_files=mn, referee_bytes=rt, referee_files=rn,
                   materials_breakdown=sz, label_files=files, points=self.points_info, sensor=self.sensor, log=self.log),
              f"{self.root}/MANIFEST.json", indent=1)
        self.say(f"materials {mt / 1e6:.1f} MB ({mn} files), referee {rt / 1e6:.1f} MB, {secs:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", action="append"); ap.add_argument("--first-round", action="store_true"); ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    keys = (a.key or []) + (FIRST_ROUND if a.first_round else [])
    bad = []
    for k in keys:
        try:
            Pack(k, a.out).run()
        except Exception as e:
            import traceback; traceback.print_exc(); bad.append(k)
    if bad:
        print("FAILED:", bad); sys.exit(1)


if __name__ == "__main__":
    main()

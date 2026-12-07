

import argparse, base64, copy, io, json, os, sys, time, traceback
import numpy as np
import cv2

P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/archive/workspace_v14/harness_gt_v33"); sys.path.insert(0, f"{P}/code/common/scripts")
OUT = sys.stdout; sys.stdout = sys.stderr
import hg_core as C
import hg_referee as REF
import schema as SCH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drone_adapter as DA
C.ADAPTERS["dronescapes"] = DA.DroneAdapter
import nodepth_adapter as ND
C.ADAPTERS["kitti360"] = ND.Kitti360NoDepth
C.ADAPTERS["rich"] = ND.RichNoDepth

GROUND = ("road", "sidewalk", "ground", "terrain", "crosswalk", "drivable_area", "lane", "walkway", "path", "carpark",
          "parking", "ped_crossing", "marking", "curb", "grass", "water")
PANEL_W = 256
VERTICAL = ("tree", "pole", "sign", "lamp", "light", "hydrant")

def jdef(x):
    return x.item() if hasattr(x, "item") else (x.tolist() if hasattr(x, "tolist") else float(x))

def Rz(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]

def yaw_of(R):
    R = np.array(R); up = int(np.argmax(np.abs(R[2])))
    hz = [i for i in range(3) if i != up][0]
    return float(np.degrees(np.arctan2(R[1, hz], R[0, hz])))

def r2(x, n=2):
    return [round(float(v), n) for v in x]

def enc(im, q=80):
    if im.shape[1] > 768:
        im = cv2.resize(im, (768, int(im.shape[0] * 768 / im.shape[1])), interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()).decode()

def label(im, txt, xy, s=0.38, col=(255, 255, 255)):
    x, y = int(xy[0]), int(xy[1])
    cv2.putText(im, txt, (x, y), 0, s, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(im, txt, (x, y), 0, s, col, 1, cv2.LINE_AA)

class Server:
    def __init__(self, a):
        self.key = a.key; self.ds, self.seq = a.key.split("_", 1); self.out = a.out; self.refscene = a.refscene
        os.makedirs(a.out, exist_ok=True)
        self.ad = C.ADAPTERS[self.ds](self.seq)
        sc = json.load(open(a.base)); self.base_path = a.base
        assert len(sc["frames"]) == len(self.ad.sc["frames"]), "frame list mismatch"
        self.sc0 = copy.deepcopy(sc)
        self.outdoor = bool(sc.get("outdoor")) or bool(getattr(self.ad, "outdoor", False))
        self.fs = self.ad.frame_sets()
        self.ref = REF.Referee(self.ad, sc, self.fs["referee"], scale=getattr(self.ad, "ref_scale", 0.25), nproc=2)
        self.g0 = C.summarize(self.ref.total())
        self.resumed = False
        if getattr(a, "resume", None) and os.path.exists(a.resume):
            S = json.load(open(a.resume))
            self.ref = REF.Referee(self.ad, S, self.fs["referee"], scale=getattr(self.ad, "ref_scale", 0.25), nproc=2)
            self.resumed = True
        self.c0 = self.counts(sc)
        self.d0 = self.ad.drone_stats(self.ref.passes, sc, self.fs["referee"]) if hasattr(self.ad, "drone_stats") else None
        self.stack = []
        self._pts = None; self._lab = None
        rng = np.random.default_rng(7); self.pal = rng.integers(60, 255, (200000, 3)).astype(np.uint8); self.pal[0] = 0

    def points(self):
        if self._pts is None:
            if self.ds == "scannetpp":
                z = np.load(f"{P}/data/_unused/gt_blockout/scannetpp/{self.seq}/_cache/points.npz")
                self._pts = z["P"].astype(np.float32); self._lab = z["lab"]
            else:
                self._pts = np.asarray(self.ad.points(), np.float32)
        return self._pts

    def obj(self, oid, sc=None):
        sc = sc or self.ref.sc
        return next((o for o in sc["objects"] if str(o["id"]) == str(oid)), None)

    def prims(self, o):
        return [] if "poly" in o else C.obj_boxes(o)

    def counts(self, sc):
        nb = nfrag = nobj = 0
        for o in sc["objects"]:
            if "poly" in o or not o.get("boxes") or o["kind"] in ("dynamic", "human"):
                continue
            nobj += 1
            for b in self.prims(o):
                nb += 1; s = np.sort(np.array(b["size"], float))
                if (not self.outdoor and max(s) < C.MIN_SIZE):
                    continue
                if np.prod(s) < 0.002 or s[1] * s[2] < 0.012:
                    nfrag += 1
        npoly = sum(1 for o in sc["objects"] if "poly" in o)
        return dict(objects=nobj, boxes=nb, small_fragments=nfrag, poly_surfaces=npoly)

    def scale_for(self, w=PANEL_W):
        return w / self.ref.sc["width"]

    def render(self, sc, f, scale):
        return C.render_passes(sc, [f], scale, nproc=1, tag="view")[f]

    def shade(self, dep, idx, fr, scale, by_id=False):
        h, w = dep.shape
        K = np.array(fr["K"]); v, u = np.mgrid[0:h, 0:w]
        uf = (u + 0.5) / scale - 0.5; vf = (v + 0.5) / scale - 0.5
        X = np.stack([(uf - K[0, 2]) / K[0, 0] * dep, (vf - K[1, 2]) / K[1, 1] * dep, dep], -1)
        n = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        lam = np.clip(np.abs(n @ np.array([0.3, -0.5, -0.8]) / 1.0), 0, 1)
        lam = np.nan_to_num(lam, nan=0.6)
        base = self.pal[idx % len(self.pal)].astype(np.float32) if by_id else np.full((h, w, 3), 200, np.float32)
        im = (base * (0.3 + 0.7 * lam[..., None])).astype(np.uint8); im[idx == 0] = (40, 25, 25)
        return im

    def errmap(self, dep, idx, gd):
        ev = gd > 0.1; geo = (idx > 0) & (dep > 0); both = ev & geo
        r = np.zeros_like(gd); r[both] = np.abs(dep[both] - gd[both]) / gd[both]
        im = np.zeros(gd.shape + (3,), np.uint8); im[geo & ~ev] = (70, 70, 70)
        c = cv2.applyColorMap((np.clip(r / 0.2, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        im[both] = c[both]; im[ev & ~geo] = (255, 0, 255)
        if ev.mean() < 0.5:
            d = cv2.dilate(im, np.ones((3, 3), np.uint8)); im = np.where(im.any(-1, keepdims=True), im, d)
        return im, r, ev, geo

    def rgb(self, f, w, h):
        im = self.ad.rgb(f)
        return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) if im is not None else np.zeros((h, w, 3), np.uint8)

    def scored(self, S, touched, what):

        bad = SCH.validate(S)
        if bad:
            return False, f"rejected (schema): {bad[:3]}"
        reg = None
        tb = set()
        bx = []
        for s in (self.ref.sc, S):
            for o in s["objects"]:
                if str(o["id"]) not in touched:
                    continue
                if "poly" in o:
                    q = np.array(o["poly"], float)
                    bx.append((q.min(0) - [0, 0, 0.3], q.max(0) + [0, 0, 0.3 + float(o.get("height", 0) or 0)]))
                elif C.obj_boxes(o):
                    bx.append(C.obj_aabb(o)); tb.add(str(o["id"]))
        if bx:
            reg = dict(aabb=[np.min([b[0] for b in bx], 0).tolist(), np.max([b[1] for b in bx], 0).tolist()])
        self.stack.append((self.ref.sc, dict(self.ref.passes), dict(self.ref.fs)))
        if len(self.stack) > 12:
            self.stack.pop(0)
        if reg is None:
            self.ref.sc = S; return True, f"{what}: committed (nothing renderable touched)."

        hb = C.summarize(self.ref.total())["hole"]
        res, cand = self.ref.evaluate(S, tb, reg)
        weak = (not cand) or res["local_before"]["n_ev"] < REF.MIN_LOCAL_EV or res["n_frames"] < REF.MIN_FRAMES
        aux_txt = ""
        if weak:
            ok, aux_txt = self.aux_check(S, tb, reg)
            if not ok:
                self.stack.pop()
                return False, f"{what}: REJECTED, not applied. Too few referee pixels see this region, and the extra laser check on other frames failed: {aux_txt}"
            aux_txt = f" Few/no referee pixels here; extra laser check on non-held-out frames passed: {aux_txt}."
        if not cand:
            self.ref.commit(S, dict(passes={}, fs=self.ref.fs)); self.save_cur()
            return True, f"{what}: committed.{aux_txt}"
        self.ref.commit(S, cand); self.save_cur()
        lb, la, ga = res["local_before"], res["local_after"], res["global_after"]
        warn = ""
        if ga["hole"] > hb + 0.0003:
            warn = f" WARNING: global hole rate rose {hb:.4f}->{ga['hole']:.4f}; holes are the worst defect - fix the gap or undo."
        return True, (f"{what}: committed. local (referee px near the edit, {res['n_frames']} frames, {lb['n_ev']} px): "
                      f"err_c {lb['err_c']:.4f}->{la['err_c']:.4f}, hole {lb['hole']:.4f}->{la['hole']:.4f}. "
                      f"global err_c {ga['err_c']:.4f} absrel {ga['absrel']:.4f} hole {ga['hole']:.4f} "
                      f"(start {self.g0['err_c']:.4f}/{self.g0['absrel']:.4f}/{self.g0['hole']:.4f}).{aux_txt}{warn}")

    def aux_check(self, S, tb, reg):

        held = set(self.fs["referee"]) | set(self.fs.get("audit", [])) | set(self.fs.get("final_test", []))
        aux = [f for f in range(len(self.ref.sc["frames"])) if f not in held]
        boxes = [C.obj_aabb(o) for s in (self.ref.sc, S) for o in s["objects"] if str(o["id"]) in tb]
        rlo, rhi = np.array(reg["aabb"][0]), np.array(reg["aabb"][1])
        lo = np.min([b[0] for b in boxes] + [rlo], 0); hi = np.max([b[1] for b in boxes] + [rhi], 0)
        aff = C.visible_frames(self.ref.sc, aux, lo, hi, self.ref.scale)
        if not aff:
            return True, "no camera frame sees this region at all"
        aff = [aff[i] for i in np.linspace(0, len(aff) - 1, min(10, len(aff))).round().astype(int)]
        aff = sorted(set(aff))
        pb = C.render_passes(self.ref.sc, aff, self.ref.scale, nproc=1, tag="auxb")
        pa = C.render_passes(S, aff, self.ref.scale, nproc=1, tag="auxa")
        ids_b = {i + 1 for i, o in enumerate(self.ref.sc["objects"]) if str(o["id"]) in tb}
        ids_a = {i + 1 for i, o in enumerate(S["objects"]) if str(o["id"]) in tb}
        loc_b = np.zeros(5); loc_a = np.zeros(5)
        for f in aff:
            db, ib = pb[f]; da, ia = pa[f]
            gd = self.ad.gt_depth(f, db.shape[1], db.shape[0]); ev = gd > 0.1
            Xw, v, u = C.unproject(gd, S["frames"][f], self.ref.scale, ev)
            m = np.zeros_like(ev); inreg = C.in_aabb(Xw, rlo, rhi, 0.15)
            for b in boxes:
                inreg |= C.in_aabb(Xw, b[0], b[1], 0.05)
            m[v[inreg], u[inreg]] = True
            m |= np.isin(ib, list(ids_b)) | np.isin(ia, list(ids_a))
            loc_b += C.frame_stats(db, ib, gd, m); loc_a += C.frame_stats(da, ia, gd, m)
        lb, la = C.summarize(loc_b), C.summarize(loc_a)
        txt = (f"{len(aff)} extra frames, {lb['n_ev']} px: err_c {lb['err_c']:.4f}->{la['err_c']:.4f}, "
               f"hole {lb['hole']:.4f}->{la['hole']:.4f}")
        if lb["n_ev"] < 50:
            return True, txt + " (almost no laser there)"
        return (la["err_c"] <= lb["err_c"] + 0.003 and la["hole"] <= lb["hole"] + 0.002), txt

    def t_check_done(self):
        g = C.summarize(self.ref.total()); bad = []
        if g["hole"] > self.g0["hole"] + 0.0003:
            bad.append(f"global hole {g['hole']:.4f} is above the start value {self.g0['hole']:.4f}")
        if g["err_c"] > self.g0["err_c"] + 0.003:
            bad.append(f"global err_c {g['err_c']:.4f} is clearly above the start value {self.g0['err_c']:.4f}")
        return "; ".join(bad), []

    def ground_z(self, x, y, r=2.0):
        X = self.points(); m = (np.abs(X[:, 0] - x) < r) & (np.abs(X[:, 1] - y) < r)
        if m.sum() < 20:
            return None
        return float(np.percentile(X[m, 2], 3))

    def save_cur(self):
        tmp = f"{self.out}/scene_cur.json.tmp"; json.dump(self.ref.sc, open(tmp, "w"), default=jdef); os.replace(tmp, f"{self.out}/scene_cur.json")

    def t_info(self):
        sc = self.ref.sc; n = len(sc["frames"])
        P_ = self.points()
        if len(P_):
            lo = np.percentile(P_, 1, 0); hi = np.percentile(P_, 99, 0)
        else:
            cams_ = np.array([np.array(f["c2w"])[:3, 3] for f in sc["frames"]]); lo = cams_.min(0) - 30; hi = cams_.max(0) + 30
        cats = {}
        for o in sc["objects"]:
            k = o["category"] + (" (ground tile)" if "poly" in o and o["category"] in GROUND else "")
            cats[k] = cats.get(k, 0) + 1
        cats = dict(sorted(cats.items(), key=lambda kv: -kv[1])[:30])
        cams = np.array([np.array(f["c2w"])[:3, 3] for f in sc["frames"]])
        return dict(key=self.key, outdoor=self.outdoor, n_frames=n, width=sc["width"], height=sc["height"],
                    referee_frames=self.fs["referee"], laser_points_p1_p99=[r2(lo), r2(hi)],
                    camera_path_start_end=[r2(cams[0]), r2(cams[-1])], categories=cats, counts=self.c0,
                    referee=self.g0, description=sc.get("description", ""),
                    no_depth_sensor=bool(getattr(self.ad, "no_depth", False)))

    def t_metrics(self):
        g = C.summarize(self.ref.total()); c = self.counts(self.ref.sc)
        return (f"referee frames ({len(self.fs['referee'])}): err_c {g['err_c']:.4f} absrel {g['absrel']:.4f} hole {g['hole']:.4f}  "
                f"[start {self.g0['err_c']:.4f} / {self.g0['absrel']:.4f} / {self.g0['hole']:.4f}]\n"
                f"objects {c['objects']} boxes(primitives) {c['boxes']} small_fragments {c['small_fragments']} poly_surfaces {c['poly_surfaces']}  "
                f"[start {self.c0['objects']} / {self.c0['boxes']} / {self.c0['small_fragments']} / {self.c0['poly_surfaces']}]" + self.drone_txt()), []

    def drone_txt(self):
        if not hasattr(self.ad, "drone_stats"):
            return ""
        d = self.ad.drone_stats(self.ref.passes, self.ref.sc, self.fs["referee"])
        return (f"\nground (semantic land/road/water/hill px): absrel_gnd {d['absrel_gnd']:.4f} hole_gnd {d['hole_gnd']:.4f}  "
                f"road IoU (rendered road vs semantic road) {d['road_iou']:.3f}  [start {self.d0['absrel_gnd']:.4f} / {self.d0['hole_gnd']:.4f} / {self.d0['road_iou']:.3f}]")

    def t_view(self, frame=0, mode="all", region=None):
        sc = self.ref.sc; f = int(frame)
        if mode == "top":
            return self.top(region)
        if not 0 <= f < len(sc["frames"]):
            return f"frame must be in 0..{len(sc['frames']) - 1}", []
        pw = PANEL_W if mode == "all" else 384
        s = self.scale_for(pw); fr = sc["frames"][f]
        dep, idx = self.render(sc, f, s); h, w = dep.shape
        gd = self.ad.gt_depth(f, w, h)
        rgb = self.rgb(f, w, h); em, r, ev, geo = self.errmap(dep, idx, gd)
        st = C.summarize(C.frame_stats(dep, idx, gd))

        rows = []
        for i in np.unique(idx[ev & geo]):
            m = (idx == i) & ev & geo
            if m.sum() < 0.002 * h * w:
                continue
            o = sc["objects"][i - 1]
            rows.append((float(np.minimum(r[m], 1).mean()), int(m.sum()), str(o["id"]), o["category"]))
        rows.sort(key=lambda x: -x[0] * x[1])
        txt = (f"frame {f} ({'referee' if f in self.fs['referee'] else 'other'}): err_c {st['err_c']:.3f} absrel {st['absrel']:.3f} "
               f"hole {st['hole']:.3f} (laser px {st['n_ev']}). worst objects (mean clipped rel err, px): " +
               ", ".join(f"{oid}({cat}) {e:.2f}/{n}" for e, n, oid, cat in rows[:8]))
        if mode == "ids":
            mdl = self.shade(dep, idx, fr, s, by_id=True); lab = rgb.copy()
            done = 0
            for i in sorted(np.unique(idx[idx > 0]), key=lambda i: -(idx == i).sum()):
                o = sc["objects"][i - 1]
                if "poly" in o and o["category"] in GROUND:
                    continue
                m = idx == i
                if m.sum() < 0.003 * h * w or done >= 40:
                    continue
                vv, uu = np.nonzero(m); k = len(vv) // 2; o_ = np.argsort(vv * w + uu)[k]
                for im in (mdl, lab):
                    label(im, str(o["id"])[:14], (uu[o_] - 10, vv[o_]))
                done += 1
            im = np.hstack([lab, mdl])
            return txt + " | left: photo with ids, right: blockout coloured by object (ids at a pixel of each object).", [enc(im)]
        mdl = self.shade(dep, idx, fr, s)
        im = np.hstack([rgb, mdl, em])
        return txt + " | panels: photo | current blockout (shaded) | laser error (blue 0 -> red >=20% rel; magenta = laser sees a surface but blockout has nothing (hole); grey = blockout where laser has no return; black = neither).", [enc(im)]

    def top(self, region):
        X = self.points(); sc = self.ref.sc
        if region:
            lo = np.array(region[:3], float); hi = np.array(region[3:], float)
        elif len(X):
            lo = np.percentile(X, 1, 0) - 0.2; hi = np.percentile(X, 99, 0) + 0.2
        else:
            cams_ = np.array([np.array(f["c2w"])[:3, 3] for f in sc["frames"]]); lo = cams_.min(0) - [30, 30, 5]; hi = cams_.max(0) + [30, 30, 15]
        X = X[np.all((X >= lo) & (X <= hi), 1)]
        span = max(hi[0] - lo[0], hi[1] - lo[1], 1e-3); s = 760 / span
        W = int((hi[0] - lo[0]) * s) + 1; H = int((hi[1] - lo[1]) * s) + 1
        im = np.zeros((H, W, 3), np.uint8)
        if len(X):
            if len(X) > 3_000_000:
                X = X[np.random.default_rng(0).choice(len(X), 3_000_000, replace=False)]
            zc = np.clip((X[:, 2] - lo[2]) / max(hi[2] - lo[2], 1e-3), 0, 1); o_ = np.argsort(zc)
            u = ((X[o_, 0] - lo[0]) * s).astype(int).clip(0, W - 1); v = (H - 1 - (X[o_, 1] - lo[1]) * s).astype(int).clip(0, H - 1)
            im[v, u] = (cv2.applyColorMap((zc[o_] * 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0] * 0.6).astype(np.uint8)
        nl = 0
        for o in sc["objects"]:
            if o["kind"] in ("dynamic", "human"):
                continue
            if "poly" in o:
                q = np.array(o["poly"], float)
                if q[:, 2].max() < lo[2] - 0.5 or q[:, 2].min() > hi[2] + 0.5:
                    continue
                pts = np.c_[(q[:, 0] - lo[0]) * s, H - 1 - (q[:, 1] - lo[1]) * s].astype(np.int32)
                col = (90, 90, 90) if o["category"] in GROUND else (200, 200, 255)
                cv2.polylines(im, [pts], True, col, 1)
                continue
            for b in self.prims(o):
                c = C.box_corners(b)
                if c[:, 2].max() < lo[2] or c[:, 2].min() > hi[2] or np.any(c.max(0)[:2] < lo[:2]) or np.any(c.min(0)[:2] > hi[:2]):
                    continue
                q = c[[0, 2, 6, 4]] if True else c
                hull = cv2.convexHull(np.c_[(c[:, 0] - lo[0]) * s, H - 1 - (c[:, 1] - lo[1]) * s].astype(np.float32)).astype(np.int32)
                col = (255, 255, 255) if b.get("shape", "box") == "box" else (0, 255, 255)
                cv2.polylines(im, [hull], True, col, 1)
            if nl < 60 and o.get("boxes"):
                cx = (o["boxes"][0]["center"][0] - lo[0]) * s; cy = H - 1 - (o["boxes"][0]["center"][1] - lo[1]) * s
                if 0 <= cx < W and 0 <= cy < H:
                    label(im, str(o["id"])[:12], (cx - 8, cy), 0.33, (180, 255, 180)); nl += 1
        step = 0.5 if span < 8 else 1.0 if span < 30 else 10.0
        for t in np.arange(np.ceil(lo[0] / step) * step, hi[0], step):
            label(im, f"x{t:g}", ((t - lo[0]) * s, H - 4), 0.3, (255, 255, 0))
        for t in np.arange(np.ceil(lo[1] / step) * step, hi[1], step):
            label(im, f"y{t:g}", (2, H - 1 - (t - lo[1]) * s), 0.3, (255, 255, 0))
        return (f"top view x[{lo[0]:.1f},{hi[0]:.1f}] y[{lo[1]:.1f},{hi[1]:.1f}] z[{lo[2]:.1f},{hi[2]:.1f}], {s:.0f} px/m: laser points "
                f"coloured by height (blue low -> red high), white = box outlines, cyan = cyl/tray/cup, grey = ground tiles, "
                f"lilac = other poly surfaces; ticks every {step:g} m."), [enc(im)]

    def t_list_objects(self, frame=None, region=None, category=None, limit=40):
        sc = self.ref.sc; vis = {}
        if frame is not None:
            f = int(frame); s = self.scale_for(PANEL_W)
            dep, idx = self.render(sc, f, s)
            ii, cnt = np.unique(idx[idx > 0], return_counts=True)
            vis = {int(i) - 1: c / idx.size for i, c in zip(ii, cnt)}
            cand = sorted(vis, key=lambda k: -vis[k])
        else:
            cand = list(range(len(sc["objects"])))
        lo = hi = None
        if region:
            lo = np.array(region[:3], float); hi = np.array(region[3:], float)
        lines, tiles = [], {}
        for k in cand:
            o = sc["objects"][k]
            if category and category.lower() not in o["category"].lower():
                continue
            if "poly" in o:
                q = np.array(o["poly"], float); a, b = q.min(0), q.max(0) + [0, 0, o.get("height", 0)]
            elif o.get("boxes"):
                a, b = C.obj_aabb(o) if C.obj_boxes(o) else (np.array(o["boxes"][0]["center"]),) * 2
            else:
                continue
            if lo is not None and not C.aabb_overlap((a, b), (lo, hi)):
                continue
            if "poly" in o and o["category"] in GROUND and not category:
                t = tiles.setdefault(o["category"], [0, 0.0]); t[0] += 1; t[1] += vis.get(k, 0); continue
            if len(lines) >= int(limit):
                continue
            if "poly" in o:
                desc = f"poly {len(o['poly'])} verts, z {a[2]:.2f}, height {o.get('height', 0):.1f}, xy [{a[0]:.1f},{a[1]:.1f}]-[{b[0]:.1f},{b[1]:.1f}]"
            else:
                bb = o["boxes"][0]; pr = self.prims(o)
                shapes = {}
                for p in pr:
                    shapes[p.get("shape", "box")] = shapes.get(p.get("shape", "box"), 0) + 1
                mov = "" if (len(o["boxes"]) == 1 and bb["frame"] == -1) else f" MOVING({len(o['boxes'])} boxes, not editable)"
                desc = (f"{len(pr)} prims {shapes}, envelope size {r2(bb['size'])} centre {r2(bb['center'])} yaw {yaw_of(bb['R']):.0f}{mov}")
            pv = f", {100 * vis[k]:.1f}% of view" if k in vis else ""
            lines.append(f"{o['id']} | {o['category']} | {o['kind']} | {desc}{pv}")
        for c, (n, v) in tiles.items():
            lines.append(f"[{n} {c} ground tiles (poly slabs){f', {100 * v:.0f}% of view' if frame is not None else ''}]")
        return "\n".join(lines) or "no objects", []

    def build(self, oid, prims, category, kind, old):

        def part(p):
            sh = p.get("shape", "box")
            if "lo" in p and "hi" in p:
                lo, hi = np.array(p["lo"], float), np.array(p["hi"], float)
                c, sz, R = (lo + hi) / 2, np.abs(hi - lo), Rz(p.get("yaw_deg", 0.0))
                if p.get("yaw_deg"):
                    raise ValueError("lo/hi boxes are axis-aligned; use center/size/yaw_deg for rotated ones")
            else:
                c, sz, R = np.array(p["center"], float), np.array(p["size"], float), p.get("R") or Rz(p.get("yaw_deg", 0.0))
            if np.any(sz <= 0.005) or np.any(sz > 200):
                raise ValueError(f"bad size {sz.tolist()}")
            q = dict(center=c.tolist(), size=sz.tolist(), R=np.array(R, float).tolist())
            if sh != "box":
                if sh not in SCH.PART_SHAPES:
                    raise ValueError(f"unknown shape {sh}")
                q["shape"] = sh
                if sh == "cyl":
                    q["axis"] = int(p.get("axis", 2))
                if sh in ("tray", "cup"):
                    q["t"] = float(p.get("t", 0.03)); q["floor"] = float(p.get("floor", 0.03))
            return q

        base = {k: v for k, v in (old or {}).items() if k not in ("parts", "boxes", "poly", "height", "thickness", "solid_from_parts")}
        base.update(id=oid, category=category or (old or {}).get("category") or "object", kind=kind or (old or {}).get("kind") or "static",
                    src="teacher")
        if base["kind"] in ("dynamic", "human"):
            base["kind"] = "static"
        slabs = [p for p in prims if p.get("shape") == "slab"]
        if slabs:
            if len(prims) != 1:
                raise ValueError("a slab (poly surface) must be the only primitive of its object")
            p = slabs[0]; z = float(p["z"]); poly = [[float(v[0]), float(v[1]), float(v[2]) if len(v) > 2 else z] for v in p["poly"]]
            o = dict(base, poly=poly, thickness=float(p.get("thickness", 0.1)), kind="stuff")
            if p.get("height"):
                o["height"] = float(p["height"])
            return [o]
        parts = [part(p) for p in prims]
        def env(ps):
            yaws = {round(yaw_of(q["R"]) % 90, 1) for q in ps}
            R = np.array(ps[0]["R"]) if len(yaws) == 1 else np.eye(3)
            Cc = np.concatenate([C.box_corners(q) for q in ps]) @ R
            lo, hi = Cc.min(0), Cc.max(0)
            return dict(frame=-1, center=(R @ ((lo + hi) / 2)).tolist(), size=(hi - lo).tolist(), R=R.tolist())
        if self.outdoor:
            out = []
            for k, (p, q) in enumerate(zip(prims, parts)):
                o = dict(base, boxes=[dict(frame=-1, center=q["center"], size=q["size"], R=q["R"])])
                if k:
                    o["id"] = f"{oid}_p{k}"; o["group"] = oid
                if p.get("category"):
                    o["category"] = p["category"]
                cat = o["category"].lower()
                if any(w in cat for w in VERTICAL):
                    b = o["boxes"][0]; zb = b["center"][2] - b["size"][2] / 2; zt = zb + b["size"][2]
                    g = self.ground_z(b["center"][0], b["center"][1])
                    if g is not None and zb > g + 0.4 and zt > g + 1.0:
                        b["center"][2] = (g + zt) / 2; b["size"][2] = zt - g
                        self.notes.append(f"{o['id']}: bottom snapped from z={zb:.2f} to the ground z={g:.2f} ({cat} stands on the ground)")
                out.append(o)
            return out
        o = dict(base, boxes=[env(parts)])
        if len(parts) > 1 or parts[0].get("shape", "box") != "box":
            o["parts"] = parts
        return [o]

    def t_set_object(self, id, primitives, category=None, kind=None):
        oid = str(id); sc = self.ref.sc; old = self.obj(oid)
        if old is not None and old.get("boxes") and not (len(old["boxes"]) == 1 and old["boxes"][0]["frame"] == -1):
            return f"{oid} is a moving object (per-frame boxes); it is not editable here.", []
        if old is None and not category:
            return f"no object {oid}; to create a new object give its category.", []
        if not primitives:
            return "primitives is empty (use delete to remove an object)", []
        self.notes = []
        try:
            new = self.build(oid, primitives, category, kind, old)
        except Exception as e:
            return f"rejected: {e}", []
        grp = {str(o["id"]) for o in sc["objects"] if str(o.get("group", "")) == oid}
        rm = {oid} | grp
        S = dict(sc); objs = [o for o in sc["objects"] if str(o["id"]) not in rm]
        k = next((i for i, o in enumerate(sc["objects"]) if str(o["id"]) == oid), len(objs))
        S["objects"] = objs[:k] + new + objs[k:]
        ok, txt = self.scored(S, rm | {str(o["id"]) for o in new}, f"set_object {oid} -> {len(new)} object(s), {len(primitives)} primitive(s)")
        if self.notes:
            txt += " NOTE: " + "; ".join(self.notes)
        return txt, []

    def t_delete(self, id):
        oid = str(id); sc = self.ref.sc
        rm = {str(o["id"]) for o in sc["objects"] if str(o["id"]) == oid or str(o.get("group", "")) == oid}
        if not rm:
            return f"no object {oid}", []
        S = dict(sc); S["objects"] = [o for o in sc["objects"] if str(o["id"]) not in rm]
        ok, txt = self.scored(S, rm, f"delete {oid} ({len(rm)} object(s))")
        return txt, []

    def t_undo(self):
        if not self.stack:
            return "nothing to undo", []
        self.ref.sc, self.ref.passes, self.ref.fs = self.stack.pop(); self.save_cur()
        g = C.summarize(self.ref.total())
        return f"undone. global err_c {g['err_c']:.4f} absrel {g['absrel']:.4f} hole {g['hole']:.4f}", []

    def t_fit_from_points(self, shape, id=None, region=None):
        X = self.points(); src = ""
        if id is not None:
            o = self.obj(str(id))
            if o is None:
                return f"no object {id}", []
            if self._lab is not None and o.get("ins_id") is not None and (self._lab == o["ins_id"]).sum() > 30:
                Q = X[self._lab == o["ins_id"]]; src = f"instance-labelled laser points of {id}"
            elif "poly" in o:
                q = np.array(o["poly"], float); lo = q.min(0) - [0.3, 0.3, 0.5]; hi = q.max(0) + [0.3, 0.3, 0.5 + o.get("height", 0)]
                Q = X[np.all((X >= lo) & (X <= hi), 1)]; src = f"laser points in the xy footprint of {id}"
            else:
                pad = 0.05 if not self.outdoor else 0.2
                Q = X[C.inside_obj(X, o, pad)] if C.obj_boxes(o) else X[:0]; src = f"laser points inside {id} (+{pad} m)"
        elif region:
            lo = np.array(region[:3], float); hi = np.array(region[3:], float)
            Q = X[np.all((X >= lo) & (X <= hi), 1)]; src = "laser points in region"
        else:
            return "give id or region [x0,y0,z0,x1,y1,z1]", []
        if len(Q) < 20:
            return f"only {len(Q)} points ({src}); nothing to fit", []
        if len(Q) > 300000:
            Q = Q[np.random.default_rng(0).choice(len(Q), 300000, replace=False)]
        Q = Q.astype(np.float64)
        zlo, zhi = np.percentile(Q[:, 2], [1, 99])
        xy = Q[:, :2]
        if shape in ("box", "tray"):
            (cx, cy), (w, h), ang = cv2.minAreaRect(xy.astype(np.float32))

            R = np.array(Rz(ang))[:2, :2]; L = (xy - [cx, cy]) @ R
            a, b = np.percentile(L, 1, 0), np.percentile(L, 99, 0); c2 = (a + b) / 2
            cen = np.array([cx, cy]) + R @ c2; sz = b - a
            p = dict(shape=shape, center=r2([cen[0], cen[1], (zlo + zhi) / 2], 3), size=r2([sz[0], sz[1], zhi - zlo], 3), yaw_deg=round(float(ang), 1))
            if shape == "tray":
                inn = np.all(np.abs(L - c2) < 0.3 * sz, 1)
                zf = np.percentile(Q[inn, 2], 30) if inn.sum() > 10 else zlo + 0.05
                p.update(t=0.03, floor=round(float(max(zf - zlo, 0.02)), 3))
            res = float(np.mean(np.minimum(np.abs(np.abs(L - c2) - sz / 2).min(1), 0.2)))
            thin = " NOTE: thinner than 8 cm in plan - probably only the visible face was scanned." if min(sz) < 0.08 else ""
            return f"{src}: n={len(Q)}; fitted primitive (outer-face residual {res:.3f} m, z from 1st-99th percentile):{thin}\n{json.dumps(p)}", []
        if shape in ("cyl", "cup"):
            A = np.c_[2 * xy, np.ones(len(xy))]; bb = (xy ** 2).sum(1)
            sol = np.linalg.lstsq(A, bb, rcond=None)[0]; cxy = sol[:2]; rr = np.linalg.norm(xy - cxy, axis=1)
            rad = float(np.percentile(rr, 95)); res = float(np.median(np.abs(rr - np.median(rr))))
            p = dict(shape=shape, center=r2([cxy[0], cxy[1], (zlo + zhi) / 2], 3), size=r2([2 * rad, 2 * rad, zhi - zlo], 3), axis=2)
            if shape == "cup":
                inn = rr < 0.5 * rad
                zf = np.percentile(Q[inn, 2], 30) if inn.sum() > 10 else zlo + 0.03
                p.pop("axis"); p.update(t=0.02, floor=round(float(max(zf - zlo, 0.02)), 3))
            return f"{src}: n={len(Q)}; circle fit radial MAD {res:.3f} m (small = round):\n{json.dumps(p)}", []
        if shape in ("plane", "slab"):
            rng = np.random.default_rng(1); best = (0, None)
            for _ in range(200):
                s3 = Q[rng.choice(len(Q), 3, replace=False)]; n = np.cross(s3[1] - s3[0], s3[2] - s3[0])
                if np.linalg.norm(n) < 1e-9:
                    continue
                n /= np.linalg.norm(n); inl = np.abs((Q - s3[0]) @ n) < 0.03
                if inl.sum() > best[0]:
                    best = (inl.sum(), (n, s3[0]))
            n, p0 = best[1]; inl = np.abs((Q - p0) @ n) < 0.03
            Qi = Q[inl]; cen = Qi.mean(0); n = np.linalg.svd(Qi - cen, full_matrices=False)[2][2]
            if n[2] < 0:
                n = -n
            frac = inl.mean()
            if abs(n[2]) > 0.9:
                (cx, cy), (w, h), ang = cv2.minAreaRect(Qi[:, :2].astype(np.float32))
                z = float(np.median(Qi[:, 2]))
                if shape == "slab":
                    pts = cv2.boxPoints(((cx, cy), (w, h), ang))
                    p = dict(shape="slab", z=round(z, 3), thickness=0.1, poly=[r2(q, 2) for q in pts])
                else:
                    p = dict(shape="box", center=r2([cx, cy, z - 0.05], 3), size=r2([w, h, 0.1], 3), yaw_deg=round(float(ang), 1))
                kind = f"horizontal plane z={z:.3f}"
            else:
                yaw = np.degrees(np.arctan2(n[1], n[0])) + 90; R = np.array(Rz(yaw))
                L = (Qi - cen) @ R; a, b = np.percentile(L, 1, 0), np.percentile(L, 99, 0)
                c = cen + R @ ((a + b) / 2)
                p = dict(shape="box", center=r2(c, 3), size=r2([b[0] - a[0], 0.1, b[2] - a[2]], 3), yaw_deg=round(float(yaw), 1))
                kind = f"vertical plane, normal {r2(n)} (panel 0.1 m thick centred on the plane)"
            return f"{src}: n={len(Q)}, {100 * frac:.0f}% inliers within 3 cm, {kind}:\n{json.dumps(p)}", []
        return "shape must be box | cyl | tray | cup | plane | slab", []

    def t_finalize(self):
        sc = self.ref.sc
        json.dump(sc, open(f"{self.out}/scene.json", "w"), default=jdef)
        vers = [("start", self.sc0), ("teacher", sc)]
        if self.refscene and os.path.exists(self.refscene):
            vers.append(("refscene", json.load(open(self.refscene))))
        ft = self.fs["final_test"]; scale = getattr(self.ad, "ref_scale", 0.25)
        res = dict(key=self.key, frames="final_test", n_frames=len(ft), referee_start=self.g0, referee_end=C.summarize(self.ref.total()),
                   versions={})
        for name, s in vers:
            ps = C.render_passes(s, ft, scale, nproc=1, tag=f"fin_{name}"); tot = np.zeros(5)
            for f in ft:
                d, i = ps[f]; tot += C.frame_stats(d, i, self.ad.gt_depth(f, d.shape[1], d.shape[0]))
            res["versions"][name] = dict(final_test=C.summarize(tot), **self.counts(s))
            if hasattr(self.ad, "drone_stats"):
                res["versions"][name]["drone"] = self.ad.drone_stats(ps, s, ft)
        json.dump(res, open(f"{self.out}/metrics.json", "w"), indent=1, default=jdef)

        n = len(sc["frames"]); frs = [int(n * q) for q in (0.15, 0.5, 0.85)]
        rows = []; pw = 240 if len(vers) > 2 else 300; s = self.scale_for(pw)
        for f in frs:
            ims = []
            for name, v in vers:
                d, i = self.render(v, f, s); im = self.shade(d, i, v["frames"][f], s)
                label(im, f"{name} f{f}", (4, 14), 0.45, (0, 255, 255)); ims.append(im)
            h, w = ims[0].shape[:2]; rgb = self.rgb(f, w, h); label(rgb, "photo", (4, 14), 0.45, (0, 255, 255))
            rows.append(np.hstack([rgb] + ims))
        cv2.imwrite(f"{self.out}/compare.png", np.vstack(rows))
        return json.dumps(res["versions"]), []

    def t_eval_scene(self, scene, what, frame=0, mode="all", region=None, out=None):
        if len(scene.get("frames", [])) != len(self.ref.sc["frames"]):
            return f"scene must keep the {len(self.ref.sc['frames'])} frames of the original scene.json unchanged", []
        bad = SCH.validate(scene)
        if bad:
            return f"schema problems: {bad[:5]}", []
        for o in scene["objects"]:
            if "poly" not in o and (not o.get("boxes") or any(k not in o["boxes"][0] for k in ("center", "size", "R"))):
                return f"object {o.get('id')}: needs boxes[0] with center/size/R (or a poly)", []
        saved, savedp, savedf = self.ref.sc, self.ref.passes, self.ref.fs
        self.ref.sc = scene
        try:
            if what == "view":
                return self.t_view(frame, mode, region)
            if what == "top":
                return self.top(region)
            if what == "list":
                return self.t_list_objects(frame=frame, region=region)
            if what == "metrics":
                fr = self.fs["referee"]
                ps = C.render_passes(scene, fr, self.ref.scale, nproc=1, tag="free"); tot = np.zeros(5)
                for f in fr:
                    d, i = ps[f]; tot += C.frame_stats(d, i, self.ad.gt_depth(f, d.shape[1], d.shape[0]))
                g = C.summarize(tot); c = self.counts(scene)
                txt = (f"referee frames ({len(fr)}): err_c {g['err_c']:.4f} absrel {g['absrel']:.4f} hole {g['hole']:.4f}  "
                       f"[automatic start: {self.g0['err_c']:.4f} / {self.g0['absrel']:.4f} / {self.g0['hole']:.4f}]\n"
                       f"objects {c['objects']} primitives {c['boxes']} small_fragments {c['small_fragments']} poly_surfaces {c['poly_surfaces']}  "
                       f"[start {self.c0['objects']} / {self.c0['boxes']} / {self.c0['small_fragments']} / {self.c0['poly_surfaces']}]")
                if hasattr(self.ad, "drone_stats"):
                    d = self.ad.drone_stats(ps, scene, fr)
                    txt += (f"\nground: absrel_gnd {d['absrel_gnd']:.4f} hole_gnd {d['hole_gnd']:.4f} road IoU {d['road_iou']:.3f}  "
                            f"[start {self.d0['absrel_gnd']:.4f} / {self.d0['hole_gnd']:.4f} / {self.d0['road_iou']:.3f}]")
                return txt, []
            return f"unknown command {what}", []
        finally:
            self.ref.sc, self.ref.passes, self.ref.fs = saved, savedp, savedf

    def t_export(self, out):

        os.makedirs(f"{out}/frames", exist_ok=True)
        X = self.points(); extra = {}
        if self._lab is not None:
            extra["instance"] = self._lab
        np.savez_compressed(f"{out}/points.npz", P=X.astype(np.float32), **extra)
        sc = self.sc0; n = len(sc["frames"])
        cams = dict(width=sc["width"], height=sc["height"], up="z", camera_axes=sc.get("camera_axes", "opencv: x right, y down, z forward"),
                    note="K = 3x3 intrinsics for the full image size; c2w = 4x4 camera-to-world (OpenCV camera axes); world in metres, z up",
                    frames=[dict(frame=i, K=f["K"], c2w=f["c2w"]) for i, f in enumerate(sc["frames"])],
                    held_out_referee_frames=self.fs["referee"])
        if self._lab is not None:
            cams["instance_to_object"] = {str(o["ins_id"]): [str(o["id"]), o["category"]] for o in sc["objects"] if o.get("ins_id") is not None}
        json.dump(cams, open(f"{out}/cameras.json", "w"))
        kf = sorted(set(int(round(x)) for x in np.linspace(0, n - 1, 16)))
        for f in kf:
            im = self.ad.rgb(f)
            if im is None:
                continue
            if im.shape[1] > 960:
                im = cv2.resize(im, (960, int(im.shape[0] * 960 / im.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.imwrite(f"{out}/frames/frame_{f:04d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        json.dump(sc, open(f"{out}/scene_auto.json", "w"), default=jdef)
        return json.dumps(dict(keyframes=kf, n_points=int(len(X)))), []

    def t_final_free(self, scene, out, tool=None, refscene=None):

        os.makedirs(out, exist_ok=True)
        json.dump(scene, open(f"{out}/scene.json", "w"), default=jdef)
        vers = [("start", self.sc0), ("free", scene)]
        for name, p in (("tool", tool), ("refscene", refscene)):
            if p and os.path.exists(p):
                vers.append((name, json.load(open(p))))
        ft = self.fs["final_test"]; res = dict(key=self.key, frames="final_test", n_frames=len(ft), versions={})
        for name, s in vers:
            ps = C.render_passes(s, ft, self.ref.scale, nproc=1, tag=f"ff_{name}"); tot = np.zeros(5)
            for f in ft:
                d, i = ps[f]; tot += C.frame_stats(d, i, self.ad.gt_depth(f, d.shape[1], d.shape[0]))
            res["versions"][name] = dict(final_test=C.summarize(tot), **self.counts(s))
            if hasattr(self.ad, "drone_stats"):
                res["versions"][name]["drone"] = self.ad.drone_stats(ps, s, ft)
        json.dump(res, open(f"{out}/metrics.json", "w"), indent=1, default=jdef)
        return json.dumps(res["versions"]), []

    def t_compare5(self, scenes, out, frames=None):

        vers = [(n, json.load(open(p))) for n, p in scenes if p and os.path.exists(p)]
        n = len(self.sc0["frames"]); frs = frames or [int(n * q) for q in (0.15, 0.5, 0.85)]
        pw = 768 // (len(vers) + 1) * 2 if len(vers) < 4 else 240; s = self.scale_for(pw); rows = []
        for f in frs:
            ims = []
            for name, v in vers:
                d, i = self.render(v, f, s); im = self.shade(d, i, v["frames"][f], s)
                label(im, f"{name} f{f}", (4, 14), 0.45, (0, 255, 255)); ims.append(im)
            h, w = ims[0].shape[:2]; rgb = self.rgb(f, w, h); label(rgb, "photo", (4, 14), 0.45, (0, 255, 255))
            rows.append(np.hstack([rgb] + ims))
        cv2.imwrite(out, np.vstack(rows))
        return out, []

MEM_CAP_GB = float(os.environ.get("TEACHER_MEM_CAP_GB", "60"))

def _rss_gb(pid):
    try:
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("VmRSS:"):
                return int(l.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0

def mem_guard():

    import threading

    def run():
        while True:
            w = C._TW.get("proc") if hasattr(C, "_TW") else None
            tot = _rss_gb(os.getpid()) + (_rss_gb(w.pid) if w is not None and w.poll() is None else 0.0)
            if tot > MEM_CAP_GB:
                msg = f"MEMORY GUARD: tool server + render worker RSS {tot:.1f} GB > cap {MEM_CAP_GB:.0f} GB; exiting"
                print(msg, file=sys.stderr, flush=True)
                try:
                    OUT.write(json.dumps(dict(ok=False, text=msg, images=[], fatal=True)) + "\n"); OUT.flush()
                except Exception:
                    pass
                if w is not None:
                    w.kill()
                os._exit(3)
            if int(time.time()) % 60 == 0:
                print(f"[mem] {time.strftime('%H:%M:%S')} rss {tot:.1f} GB", file=sys.stderr, flush=True)
            time.sleep(0.5)
    threading.Thread(target=run, daemon=True).start()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--refscene", default=None); ap.add_argument("--resume", default=None)
    a = ap.parse_args()
    mem_guard()
    t0 = time.time(); srv = Server(a)
    print(f"ready {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    OUT.write(json.dumps(dict(ok=True, text="ready", images=[])) + "\n"); OUT.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        t = time.time()
        try:
            q = json.loads(line); fn = getattr(srv, "t_" + q["tool"], None)
            if fn is None:
                rep = dict(ok=False, text=f"unknown tool {q['tool']}", images=[])
            elif q["tool"] == "info":
                rep = dict(ok=True, text=json.dumps(fn(), default=jdef), images=[])
            else:
                txt, ims = fn(**(q.get("args") or {}))
                rep = dict(ok=True, text=txt, images=ims[:2])
        except TypeError as e:
            rep = dict(ok=False, text=f"bad arguments: {e}", images=[])
        except Exception as e:
            traceback.print_exc()
            rep = dict(ok=False, text=f"error: {type(e).__name__}: {str(e)[:300]}", images=[])
        rep["secs"] = round(time.time() - t, 1)
        OUT.write(json.dumps(rep, default=jdef) + "\n"); OUT.flush()

if __name__ == "__main__":
    main()

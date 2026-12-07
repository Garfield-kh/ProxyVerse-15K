#!/usr/bin/env python
"""teacher v0.2 tool server: one process per staged scene, JSON lines on stdin / stdout (same protocol as
gt_gold_expert/blk_srv_free.py, so srvconn.Srv / the blk file-queue daemon work unchanged).

  python srv_v02.py --stage $P/blockout/gold/expert_v02/_staging/<key> [--out DIR]
request {"tool": name, "args": {...}}  ->  reply {"ok": bool, "text": str, "images": [b64 jpeg, ...], "secs": s}
Tools: info | eval_scene(scene, what=view|metrics|top|list|check, frame, mode, region) | final(scene, out, extra=[[name, path]])
       | compare(scenes=[[name, path|dict]], out, frames=None)
GPU: CUDA_VISIBLE_DEVICES=<card> (torch rasteriser); without a GPU the same code runs on CPU torch (slower).
"""
import argparse, base64, json, os, sys, time, traceback
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = sys.stdout; sys.stdout = sys.stderr          # library prints must not corrupt the reply channel
import v02_lib as L
import v02_render as VR

PANEL_W = 320


def enc(im, q=80):
    if im.shape[1] > 1024:
        im = cv2.resize(im, (1024, int(im.shape[0] * 1024 / im.shape[1])), interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()).decode()


def label(im, txt, xy, s=0.38, col=(255, 255, 255)):
    x, y = int(xy[0]), int(xy[1])
    cv2.putText(im, txt, (x, y), 0, s, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(im, txt, (x, y), 0, s, col, 1, cv2.LINE_AA)


def frame_stats(dep, idx, gd, mask=None):
    ev = gd > 1e-6
    if mask is not None:
        ev &= mask
    geo = (idx > 0) & (dep > 0); both = ev & geo
    r = np.abs(dep[both] - gd[both]) / gd[both]; hole = ev & ~geo
    return np.array([r.sum(), both.sum(), np.minimum(r, 1).sum() + hole.sum(), ev.sum(), hole.sum()], np.float64)


def summarize(s):
    return dict(absrel=round(s[0] / max(s[1], 1), 5), err_c=round(s[2] / max(s[3], 1), 5), hole=round(s[4] / max(s[3], 1), 5), n_ev=int(s[3]))


class Server:
    def __init__(self, a):
        self.stage = a.stage; self.out = a.out or f"{a.stage}/server_out"; os.makedirs(self.out, exist_ok=True)
        self.F = json.load(open(f"{a.stage}/referee/frames.json")); self.M = f"{a.stage}/materials"
        self.key = self.F["key"]; self.ds = self.F["dataset"]; self.n = len(self.F["frames"])
        self.cams = dict(width=self.F["width"], height=self.F["height"], frames=self.F["frames"], outdoor=bool(self.F.get("outdoor")))
        self.ref_s = float(self.F["ref_scale"]); self.unit = float(self.F["sensor"]["unit"])
        self.R = VR.Renderer(); self._gd = {}; self._pts = None
        self.sc0 = json.load(open(f"{self.M}/scene_init.json"))
        self.cc = np.array([np.array(f["c2w"])[:3, 3] for f in self.F["frames"]])
        rng = np.random.default_rng(7); self.pal = rng.integers(60, 255, (100000, 3)).astype(np.uint8); self.pal[0] = 0
        self.g0 = self.metrics_of(self.sc0, self.F["sets"]["referee"])

    # -------------------------------------------------------------- data
    def gt(self, f, w, h):
        k = (f, w, h)
        if k not in self._gd:
            d = cv2.imread(f"{self.stage}/referee/sensor_depth/{f:05d}.png", cv2.IMREAD_UNCHANGED)
            d = np.zeros((h, w), np.float32) if d is None else d.astype(np.float32) * self.unit
            if d.shape != (h, w):
                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
            self._gd[k] = d
        return self._gd[k]

    def rgb(self, f, w, h):
        im = cv2.imread(f"{self.M}/frames_all/{f:05d}.jpg")
        return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) if im is not None else np.zeros((h, w, 3), np.uint8)

    def points(self):
        if self._pts is None:
            for fn in ("points.npz", "points_pseudo.npz"):
                p = f"{self.M}/{fn}"
                if os.path.exists(p):
                    self._pts = np.load(p)["P"].astype(np.float32); break
            else:
                self._pts = np.zeros((0, 3), np.float32)
        return self._pts

    def ctx(self):
        return dict(dataset=self.ds, outdoor=bool(self.F.get("outdoor")), cams=self.cc, n_frames=self.n,
                    cam_frames=list(range(self.n)))

    # -------------------------------------------------------------- metrics
    def metrics_of(self, sc, frames, comp=None):
        ps = self.R.passes(sc, self.cams, frames, self.ref_s, comp=comp); tot = np.zeros(5)
        for f in frames:
            d, i, _ = ps[f]; tot += frame_stats(d, i, self.gt(f, d.shape[1], d.shape[0]))
        return summarize(tot)

    def counts(self, sc):
        E = sc.get("entities", [])
        return dict(entities=len(E), structure=sum(1 for e in E if e.get("layer") == "structure"),
                    objects=sum(1 for e in E if e.get("layer") == "object"), moving=sum(1 for e in E if e.get("motion", "S") != "S"),
                    parts=sum(sum(len(v) for v in (e.get("parts") or {}).values() if isinstance(v, list)) for e in E))

    # -------------------------------------------------------------- views
    def shade(self, sc, f, s, by_id=False, comp=None):
        d, idx, rgb = self.R.passes(sc, self.cams, [f], s, shade=not by_id, comp=comp)[f]
        if by_id:
            im = self.pal[idx % len(self.pal)].copy(); im[idx == 0] = (40, 25, 25)
        else:
            im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return d, idx, im

    def errmap(self, dep, idx, gd):
        ev = gd > 1e-6; geo = (idx > 0) & (dep > 0); both = ev & geo
        r = np.zeros_like(gd); r[both] = np.abs(dep[both] - gd[both]) / gd[both]
        im = np.zeros(gd.shape + (3,), np.uint8); im[geo & ~ev] = (70, 70, 70)
        c = cv2.applyColorMap((np.clip(r / 0.2, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        im[both] = c[both]; im[ev & ~geo] = (255, 0, 255)
        if ev.mean() < 0.5:
            dl = cv2.dilate(im, np.ones((3, 3), np.uint8)); im = np.where(im.any(-1, keepdims=True), im, dl)
        return im, r, ev, geo

    def t_view(self, sc, frame, mode="all"):
        f = int(frame)
        if not 0 <= f < self.n:
            return f"frame must be in 0..{self.n - 1}", []
        comp = L.Compiled(sc); pw = PANEL_W if mode == "all" else 480; s = pw / self.F["width"]
        d, idx, mdl = self.shade(sc, f, s, by_id=(mode == "ids"), comp=comp); h, w = d.shape
        gd = self.gt(f, w, h); rgb = self.rgb(f, w, h); em, r, ev, geo = self.errmap(d, idx, gd)
        st = summarize(frame_stats(d, idx, gd)); E = sc["entities"]; rows = []
        for i in np.unique(idx[ev & geo]):
            m = (idx == i) & ev & geo
            if m.sum() < 0.002 * h * w:
                continue
            rows.append((float(np.minimum(r[m], 1).mean()), int(m.sum()), str(E[i - 1].get("id")), E[i - 1].get("class")))
        rows.sort(key=lambda x: -x[0] * x[1])
        held = "referee" if f in self.F["sets"]["referee"] else "final_test (no depth shown)" if f in self.F["sets"]["final_test"] else "visible"
        if f in self.F["sets"]["final_test"]:
            em[:] = 0; st = dict(err_c=float("nan"), absrel=float("nan"), hole=float("nan"), n_ev=0); rows = []
        txt = (f"frame {f} ({held}): err_c {st['err_c']:.3f} absrel {st['absrel']:.3f} hole {st['hole']:.3f} (sensor px {st['n_ev']}). "
               f"worst entities (mean clipped rel err, px): " + ", ".join(f"{oid}({c}) {e:.2f}/{n}" for e, n, oid, c in rows[:8]))
        if comp.errors:
            txt += f" | {len(comp.errors)} entities could not be compiled (see blk check)"
        if mode == "ids":
            lab = rgb.copy(); done = 0
            for i in sorted(np.unique(idx[idx > 0]), key=lambda i: -(idx == i).sum()):
                e = E[i - 1]
                if e.get("class") in L.GROUND_SURF:
                    continue
                m = idx == i
                if m.sum() < 0.003 * h * w or done >= 40:
                    continue
                vv, uu = np.nonzero(m); k = np.argsort(vv * w + uu)[len(vv) // 2]
                for im in (mdl, lab):
                    label(im, str(e.get("id"))[:16], (uu[k] - 10, vv[k]))
                done += 1
            return txt + " | left: photo with ids, right: blockout coloured by entity.", [enc(np.hstack([lab, mdl]))]
        return txt + (" | panels: photo | blockout (shaded) | sensor error (blue 0 -> red >=20% rel; magenta = sensor sees a "
                      "surface, blockout has nothing (hole); grey = blockout where the sensor has no return)."), [enc(np.hstack([rgb, mdl, em]))]

    def t_top(self, sc, region=None):
        X = self.points(); comp = L.Compiled(sc)
        if region:
            lo = np.array(region[:3], float); hi = np.array(region[3:], float)
        elif len(X):
            lo = np.percentile(X, 1, 0) - 0.2; hi = np.percentile(X, 99, 0) + 0.2
        else:
            lo = self.cc.min(0) - [30, 30, 5]; hi = self.cc.max(0) + [30, 30, 15]
        Xs = X[np.all((X >= lo) & (X <= hi), 1)]
        span = max(hi[0] - lo[0], hi[1] - lo[1], 1e-3); s = 900 / span
        W = int((hi[0] - lo[0]) * s) + 1; H = int((hi[1] - lo[1]) * s) + 1; im = np.zeros((H, W, 3), np.uint8)
        if len(Xs):
            if len(Xs) > 3_000_000:
                Xs = Xs[np.random.default_rng(0).choice(len(Xs), 3_000_000, replace=False)]
            zc = np.clip((Xs[:, 2] - lo[2]) / max(hi[2] - lo[2], 1e-3), 0, 1); o = np.argsort(zc)
            u = ((Xs[o, 0] - lo[0]) * s).astype(int).clip(0, W - 1); v = (H - 1 - (Xs[o, 1] - lo[1]) * s).astype(int).clip(0, H - 1)
            im[v, u] = (cv2.applyColorMap((zc[o] * 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0] * 0.6).astype(np.uint8)
        E = sc["entities"]; labelled = set()
        for p in comp.static:
            e = E[p["ent"]]
            c = L.prim_corners(p)
            if c[:, 2].max() < lo[2] or c[:, 2].min() > hi[2] or np.any(c.max(0)[:2] < lo[:2]) or np.any(c.min(0)[:2] > hi[:2]):
                continue
            if p["shape"] == "prism" and abs(p["w"][2]) > 0.7:
                ring = p["o"] + p["outer"][:, :1] * p["u"] + p["outer"][:, 1:2] * p["v"]
                pts = np.c_[(ring[:, 0] - lo[0]) * s, H - 1 - (ring[:, 1] - lo[1]) * s].astype(np.int32)
                cv2.polylines(im, [pts], True, (90, 90, 90) if e.get("class") in L.GROUND_SURF else (200, 200, 255), 1)
            else:
                hull = cv2.convexHull(np.c_[(c[:, 0] - lo[0]) * s, H - 1 - (c[:, 1] - lo[1]) * s].astype(np.float32)).astype(np.int32)
                col = (255, 255, 255) if p["shape"] in ("box", "prism") else (0, 255, 255)
                cv2.polylines(im, [hull], True, col, 1)
            if p["ent"] not in labelled and len(labelled) < 80 and e.get("class") not in L.GROUND_SURF:
                cx = (c[:, 0].mean() - lo[0]) * s; cy = H - 1 - (c[:, 1].mean() - lo[1]) * s
                if 0 <= cx < W and 0 <= cy < H:
                    label(im, str(e.get("id"))[:14], (cx - 8, cy), 0.33, (180, 255, 180)); labelled.add(p["ent"])
        cam = self.cc; u = ((cam[:, 0] - lo[0]) * s).astype(int); v = (H - 1 - (cam[:, 1] - lo[1]) * s).astype(int)
        for x, y in zip(u, v):
            if 0 <= x < W and 0 <= y < H:
                cv2.circle(im, (x, y), 1, (0, 0, 255), -1)
        step = 0.5 if span < 8 else 1.0 if span < 30 else 10.0 if span < 300 else 100.0
        for t in np.arange(np.ceil(lo[0] / step) * step, hi[0], step):
            label(im, f"x{t:g}", ((t - lo[0]) * s, H - 4), 0.3, (255, 255, 0))
        for t in np.arange(np.ceil(lo[1] / step) * step, hi[1], step):
            label(im, f"y{t:g}", (2, H - 1 - (t - lo[1]) * s), 0.3, (255, 255, 0))
        return (f"top view x[{lo[0]:.1f},{hi[0]:.1f}] y[{lo[1]:.1f},{hi[1]:.1f}] z[{lo[2]:.1f},{hi[2]:.1f}], {s:.0f} px/unit: points by height "
                f"(blue low -> red high), white = box / slab outlines, cyan = cyl / tray / cup / ell / cone, grey = ground surfaces, "
                f"lilac = other horizontal surfaces, red dots = camera path; static entities only; ticks every {step:g}."), [enc(im)]

    def t_list(self, sc, frame):
        f = int(frame); s = PANEL_W / self.F["width"]; comp = L.Compiled(sc)
        d, idx, _ = self.R.passes(sc, self.cams, [f], s, comp=comp)[f]
        ii, cnt = np.unique(idx[idx > 0], return_counts=True); E = sc["entities"]; lines = []
        for i, c in sorted(zip(ii, cnt), key=lambda x: -x[1])[:60]:
            e = E[i - 1]
            pr = sum(len(v) for v in (e.get("parts") or {}).values() if isinstance(v, list))
            lines.append(f"{e.get('id')} | {e.get('class')} | {e.get('template')}{'/' + e['variant'] if e.get('variant') else ''} | "
                         f"motion {e.get('motion', 'S')} | {pr} parts | {100 * c / idx.size:.1f}% of view")
        return "\n".join(lines) or "nothing visible", []

    def t_check(self, sc):
        rep = L.validate(sc, self.ctx(), tris_fn=VR.prims_to_tris)
        txt = (f"v0.2 check: {len(rep['hard'])} HARD failures, {len(rep['warn'])} warnings. stats {json.dumps(rep['stats'])}\n" +
               "\n".join(f"HARD: {h}" for h in rep["hard"][:80]) + ("\n" if rep["hard"] else "") +
               "\n".join(f"warn: {w}" for w in rep["warn"][:40]) + (f"\n... ({len(rep['hard']) - 80} more hard)" if len(rep["hard"]) > 80 else ""))
        return txt, rep

    # -------------------------------------------------------------- entry points
    def basic(self, scene):
        if not isinstance(scene, dict) or not isinstance(scene.get("entities"), list):
            return "scene.json must be a v0.2 scene with an entities list (see FORMAT.md)"
        return None

    def t_eval_scene(self, scene, what, frame=0, mode="all", region=None, out=None):
        bad = self.basic(scene)
        if bad:
            return bad, []
        if what == "view":
            return self.t_view(scene, frame, mode)
        if what == "top":
            return self.t_top(scene, region)
        if what == "list":
            return self.t_list(scene, frame)
        if what == "check":
            return self.t_check(scene)[0], []
        if what == "metrics":
            comp = L.Compiled(scene); g = self.metrics_of(scene, self.F["sets"]["referee"], comp=comp); c = self.counts(scene)
            rep = L.validate(scene, self.ctx(), tris_fn=VR.prims_to_tris); c0 = self.counts(self.sc0)
            pseudo = " (PSEUDO depth, dataset units: consistency hint only)" if self.ds in ("dl3dv", "spatialvid") else ""
            return (f"referee frames ({len(self.F['sets']['referee'])}){pseudo}: err_c {g['err_c']:.4f} absrel {g['absrel']:.4f} hole {g['hole']:.4f}  "
                    f"[scene_init: {self.g0['err_c']:.4f} / {self.g0['absrel']:.4f} / {self.g0['hole']:.4f}]\n"
                    f"entities {c['entities']} (structure {c['structure']}, objects {c['objects']}, moving {c['moving']}), parts {c['parts']}  "
                    f"[scene_init {c0['entities']} / {c0['structure']} / {c0['objects']} / {c0['moving']}, {c0['parts']}]\n"
                    f"v0.2 check: {len(rep['hard'])} hard failures, {len(rep['warn'])} warnings (blk check lists them)"), []
        return f"unknown command {what}", []

    def t_info(self):
        return dict(key=self.key, dataset=self.ds, n_frames=self.n, width=self.F["width"], height=self.F["height"],
                    outdoor=self.F.get("outdoor"), metric=self.F.get("metric"), referee=self.F["sets"]["referee"],
                    final_test=self.F["sets"]["final_test"], sensor=self.F["sensor"], scene_init=self.g0,
                    counts=self.counts(self.sc0), no_depth_sensor=self.ds in ("dl3dv", "spatialvid"))

    def t_final(self, scene, out, extra=None):
        """scene.json + metrics.json (final_test frames: scene_init / new [+ extra old-format scenes]) + check.json into out."""
        os.makedirs(out, exist_ok=True)
        json.dump(scene, open(f"{out}/scene.json", "w"))
        ft = self.F["sets"]["final_test"]; res = dict(key=self.key, frames="final_test", n_frames=len(ft), versions={})
        for name, sc in (("scene_init", self.sc0), ("expert_v02", scene)):
            res["versions"][name] = dict(final_test=self.metrics_of(sc, ft), referee=self.metrics_of(sc, self.F["sets"]["referee"]), **self.counts(sc))
        txt, rep = self.t_check(scene)
        res["check"] = dict(hard=len(rep["hard"]), warn=len(rep["warn"]), stats=rep["stats"])
        json.dump(rep, open(f"{out}/check.json", "w"), indent=1, ensure_ascii=False)
        json.dump(res, open(f"{out}/metrics.json", "w"), indent=1)
        return json.dumps(res), []

    def t_compare(self, scenes, out, frames=None):
        """Same-frame strip rows: photo | each v0.2 scene (path or dict) -> out png."""
        vers = []
        for n, p in scenes:
            sc = p if isinstance(p, dict) else (json.load(open(p)) if p and os.path.exists(p) else None)
            if sc is not None:
                vers.append((n, sc))
        frs = frames or [int(self.n * q) for q in (0.15, 0.5, 0.85)]; s = 320 / self.F["width"]; rows = []
        for f in frs:
            ims = []
            for name, sc in vers:
                _, _, im = self.shade(sc, f, s); label(im, f"{name} f{f}", (4, 14), 0.45, (0, 255, 255)); ims.append(im)
            h, w = ims[0].shape[:2]; rgb = self.rgb(f, w, h); label(rgb, "photo", (4, 14), 0.45, (0, 255, 255))
            rows.append(np.hstack([rgb] + ims))
        cv2.imwrite(out, np.vstack(rows))
        return out, []


MEM_CAP_GB = float(os.environ.get("EXPERT_MEM_CAP_GB", "60"))


def mem_guard():
    import threading

    def rss():
        try:
            for l in open(f"/proc/{os.getpid()}/status"):
                if l.startswith("VmRSS:"):
                    return int(l.split()[1]) / 1e6
        except OSError:
            pass
        return 0.0

    def run():
        while True:
            if rss() > MEM_CAP_GB:
                msg = f"MEMORY GUARD: tool server RSS {rss():.1f} GB > cap {MEM_CAP_GB:.0f} GB; exiting"
                print(msg, flush=True)
                try:
                    OUT.write(json.dumps(dict(ok=False, text=msg, images=[], fatal=True)) + "\n"); OUT.flush()
                except Exception:
                    pass
                os._exit(3)
            time.sleep(1.0)
    threading.Thread(target=run, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    mem_guard()
    t0 = time.time(); srv = Server(a)
    print(f"ready {time.time() - t0:.0f}s device {srv.R.dev} scene_init {srv.g0}", flush=True)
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
                rep = dict(ok=True, text=json.dumps(fn()), images=[])
            else:
                txt, ims = fn(**(q.get("args") or {}))
                rep = dict(ok=True, text=txt, images=ims[:2])
        except TypeError as e:
            traceback.print_exc(); rep = dict(ok=False, text=f"bad arguments: {e}", images=[])
        except Exception as e:
            traceback.print_exc(); rep = dict(ok=False, text=f"error: {type(e).__name__}: {str(e)[:300]}", images=[])
        rep["secs"] = round(time.time() - t, 1)
        OUT.write(json.dumps(rep) + "\n"); OUT.flush()


if __name__ == "__main__":
    main()

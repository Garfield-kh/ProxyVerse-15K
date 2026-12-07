

import json, os, re
import vol_check as VC
import numpy as np, cv2

RES = 0.25; TILE = 5.0; DASH_P = 12.2; DASH_D = 3.05
TH = dict(road_iou=0.85, sidewalk_iou=0.75, line_cov=0.80, cw_cov=0.85, mark_dist=0.25, gnd_p50=0.03, gnd_p90=0.06, gnd_side=0.05, pole_cov=0.80)
TH_GEOM = dict(gnd_p50=0.05, gnd_p90=0.20)
MARK = re.compile(r"mark|lane_line|lane line|laneline|stripe|stop_line|stop line|divider|zebra|crosswalk|ped_crossing|paint")
CW = re.compile(r"crosswalk|ped_crossing|zebra")
ROADC = re.compile(r"road|drivable|carpark|parking|driveway|^lane$|lane_surface")
SIDEC = re.compile(r"sidewalk|walkway|footpath|^path|plaza|pavement")
GROUNDC = re.compile(r"road|sidewalk|ground|terrain|crosswalk|drivable|lane|walkway|path|carpark|parking|ped_crossing|marking|curb|grass|"
                     r"driveway|plaza|median|island|pavement|footpath|lawn|soil|gravel")
POLEC = re.compile(r"pole|lamp|light|sign|signal")
SUBPART = re.compile(r"head|arm|board|panel|bracket|lens|box")

def earclip(xy):
    n = len(xy)
    if n == 3:
        return [(0, 1, 2)]
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    tris = []; guard = 0
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1; m = len(idx); ok = False
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = xy[i0], xy[i1], xy[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = xy[j]
                if cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0:
                    inside = True; break
            if inside:
                continue
            tris.append((i0, i1, i2)); idx.pop(k); ok = True; break
        if not ok:
            tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]; idx = idx[:3]; break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris

class ADCheck:
    def __init__(self, ref_dir):
        self.ref = R = json.load(open(f"{ref_dir}/adref.json")); self.G = np.load(f"{ref_dir}/ground.npz")["G"].astype(np.float64)
        allxy = np.concatenate([np.array(s["poly"])[:, :2] for s in R["surfaces"]] + [self.G[:, :2]])
        self.lo = np.percentile(allxy, 0.2, 0) - 8; hi = np.percentile(allxy, 99.8, 0) + 8
        self.W, self.H = (np.ceil((hi - self.lo) / RES).astype(int) + 1)
        cls = np.zeros((self.H, self.W), np.uint8)
        for s in sorted(R["surfaces"], key=lambda s: s["cls"] == "sidewalk"):
            cv2.fillPoly(cls, [self.px(s["poly"])], 1 if s["cls"] == "road" else 2)
        park = np.zeros_like(cls)
        for s in R["surfaces"]:
            if s.get("src_cls") == "parking":
                cv2.fillPoly(park, [self.px(s["poly"])], 1)
        self.park = park > 0
        curb = np.zeros_like(cls)
        for c in R["curbs"]:
            cv2.polylines(curb, [self.px(c)], False, 1, 3)
        self.rcls = cls; self.curb = curb > 0
        self.roi = (cv2.dilate((cls > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~self.curb
        near = cv2.dilate((cls > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        ln = np.zeros_like(cls)
        for l in R["map_lines"]:
            cv2.polylines(ln, [self.px(l["pts"])], False, 1, 1)
        self.line_cells = (ln > 0) & near
        self.lsamp = []
        for l in R["map_lines"]:
            q = np.asarray(l["pts"], float)[:, :2]
            if len(q) < 2:
                continue
            seg = np.linalg.norm(np.diff(q, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]
            if cum[-1] <= 0:
                continue
            t = np.arange(0, cum[-1], RES); xy = np.c_[np.interp(t, cum, q[:, 0]), np.interp(t, cum, q[:, 1])]
            ij = self.ij(xy); ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.H) & (ij[:, 1] >= 0) & (ij[:, 1] < self.W)
            inn = np.zeros(len(ij), bool); inn[ok] = near[ij[ok, 0], ij[ok, 1]]
            self.lsamp.append(("BROKEN" in str(l.get("type", "")).upper(), np.clip(ij, 0, [self.H - 1, self.W - 1]), inn))
        cw = np.zeros_like(cls)
        for c in R["map_crosswalks"]:
            cv2.fillPoly(cw, [self.px(c)], 1)
        self.cw_cells = (cw > 0) & near
        refm = (ln > 0) | (cw > 0)
        for q in R.get("lidar_lane_marker_pts", []):
            i, j = self.ij(np.array([q[:2]]))[0]
            if 0 <= i < self.H and 0 <= j < self.W:
                refm[i, j] = True
        self.dist_ref = cv2.distanceTransform((~refm).astype(np.uint8), cv2.DIST_L2, 5) * RES
        from scipy.spatial import cKDTree
        cam = np.array(R["camera_path_xy"], float); dc = cKDTree(cam).query(self.G[:, :2])[0]; self.G = self.G[dc <= 30.0]
        if not R.get("lidar_lane_marker_pts"):
            g0 = self.ij(self.G[:, :2]); okk = (g0[:, 0] >= 0) & (g0[:, 0] < self.H) & (g0[:, 1] >= 0) & (g0[:, 1] < self.W); self.G = self.G[okk]; g0 = g0[okk]
            self.G = self.G[cls[g0[:, 0], g0[:, 1]] > 0]
        g = self.ij(self.G[:, :2]); ok = (g[:, 0] >= 0) & (g[:, 0] < self.H) & (g[:, 1] >= 0) & (g[:, 1] < self.W)
        self.G, self.gij = self.G[ok], g[ok]
        t = np.floor((self.G[:, :2] - self.lo) / TILE).astype(int); self.tkey = t[:, 0] * 100000 + t[:, 1]
        self.clus = [c for c in R["pole_clusters"] if c["supported"]]
        self.th = dict(TH, **({} if R.get("lidar_lane_marker_pts") else TH_GEOM))
        self.init_ents = None
        self.vc = VC.VolCheck(ref_dir, self) if os.path.exists(f"{ref_dir}/lidar_rays.npz") else None

    def set_init(self, sc0):
        self.init_ents = self.pole_entities(self.raster(sc0)[4])
        if self.vc is not None:
            self.vc.set_init(sc0)

    def zsurf_fn(self, z):
        def zs(fp):
            m = np.zeros(z.shape, np.uint8); cv2.fillPoly(m, [self.px(fp)], 1); v = z[(m > 0) & np.isfinite(z)]
            return float(np.percentile(v, 10)) if len(v) else None
        return zs

    @staticmethod
    def pole_entities(poles):
        ents = []
        for c, gid, cat in poles:
            for e in ents:
                if np.linalg.norm(e[0] - c) < 1.0:
                    break
            else:
                ents.append([c, gid])
        return ents

    def px(self, q):
        q = np.asarray(q, float)[:, :2]
        return np.c_[(q[:, 0] - self.lo[0]) / RES, (self.H - 1) - (q[:, 1] - self.lo[1]) / RES].round().astype(np.int32)

    def ij(self, xy):
        p = self.px(xy); return np.c_[p[:, 1], p[:, 0]]

    def line_cov_dash(self, dm):
        num = den = 0.0; nb = nsol = 0; solid_over = 0; nwin = 0
        for broken, ij, inn in self.lsamp:
            cov = dm[ij[:, 0], ij[:, 1]] <= 0.5
            if not broken:
                num += float((cov & inn).sum()) * RES; den += float(inn.sum()) * RES; nsol += int(inn.sum()); continue

            k = np.nonzero(inn)[0]
            if not len(k):
                continue
            runs = np.split(k, np.nonzero(np.diff(k) > 1)[0] + 1); per = int(round(DASH_P / RES))
            for run in runs:
                for a in range(0, len(run), per):
                    w = run[a:a + per]; Lw = len(w) * RES
                    if Lw < 3.0:
                        continue
                    exp = DASH_D * min(1.0, Lw / DASH_P); c = float(cov[w].sum()) * RES
                    num += min(1.0, c / exp) * exp; den += exp; nb += 1; nwin += 1
                    solid_over += int(c > 0.6 * Lw)
        return dict(line_cov=(num / den) if den > 0 else None, line_broken_windows=nb, line_solid_samples=nsol, broken_painted_solid=solid_over)

    def raster(self, sc):
        H, W = self.H, self.W; z = np.full((H, W), -np.inf, np.float32); cl = np.zeros((H, W), np.uint8)
        mline = np.zeros((H, W), np.uint8); mcw = np.zeros((H, W), np.uint8); poles = []
        def put(tri3, c):
            pp = self.px(tri3); x0, y0 = np.maximum(pp.min(0), 0); x1, y1 = np.minimum(pp.max(0), [W - 1, H - 1])
            if x1 < x0 or y1 < y0:
                return
            m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8); cv2.fillPoly(m, [pp - [x0, y0]], 1)
            vv, uu = np.nonzero(m)
            if not len(vv):
                return
            X = self.lo[0] + (uu + x0) * RES; Y = self.lo[1] + ((H - 1) - (vv + y0)) * RES
            A = np.c_[tri3[:, 0], tri3[:, 1], np.ones(3)]
            try:
                cf = np.linalg.solve(A, tri3[:, 2])
            except np.linalg.LinAlgError:
                cf = np.array([0, 0, tri3[:, 2].mean()])
            zz = (cf[0] * X + cf[1] * Y + cf[2]).astype(np.float32); ii, jj = vv + y0, uu + x0
            up = zz > z[ii, jj]; z[ii[up], jj[up]] = zz[up]; cl[ii[up], jj[up]] = c
        for o in sc["objects"]:
            if o.get("kind") in ("dynamic", "human"):
                continue
            cat = str(o.get("category", "")).lower()
            if "poly" not in o and o.get("boxes"):
                b = o["boxes"][0]
                if POLEC.search(cat) and not GROUNDC.search(cat):
                    if not SUBPART.search(cat):
                        poles.append((np.array(b["center"][:2], float), str(o.get("group") or o["id"]), cat))
                    continue
                if not (GROUNDC.search(cat) or MARK.search(cat)):
                    continue
                Rm = np.array(b["R"], float); s = np.array(b["size"], float) / 2; c0 = np.array(b["center"], float)
                corners = np.array([c0 + Rm @ (s * [sx, sy, sz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
                ztop = c0[2] + np.abs(Rm[2]) @ s
                from scipy.spatial import ConvexHull
                try:
                    hull = corners[ConvexHull(corners[:, :2]).vertices]
                except Exception:
                    continue
                poly = np.c_[hull[:, :2], np.full(len(hull), ztop)]
            elif "poly" in o:
                if cat == "building" or not (GROUNDC.search(cat) or MARK.search(cat)) or float(o.get("height", 0) or 0) > 0.5:
                    continue
                poly = np.array(o["poly"], float)
                if len(poly) < 3:
                    continue
            else:
                continue
            if MARK.search(cat):
                cv2.fillPoly(mcw if CW.search(cat) else mline, [self.px(poly)], 1)
                if CW.search(cat):
                    pass
                else:
                    continue
            c = 1 if (ROADC.search(cat) or CW.search(cat)) else 2 if SIDEC.search(cat) else 3
            for t in earclip(poly[:, :2]):
                put(poly[list(t)], c)
        return z, cl, mline > 0, mcw > 0, poles

    def check(self, sc, n_init_poles=None, image=False):
        z, cl, ml, mc, poles = self.raster(sc); r = {}
        roi = self.roi
        for name, k in (("road", 1), ("sidewalk", 2)):
            A = (cl == k) & roi; B = (self.rcls == k) & roi
            r[f"{name}_iou"] = float((A & B).sum() / max((A | B).sum(), 1))
        mark = ml | mc
        dm = cv2.distanceTransform((~mark).astype(np.uint8), cv2.DIST_L2, 5) * RES
        r["line_cov_old"] = float((dm[self.line_cells] <= 0.5).mean()) if self.line_cells.any() else None
        r.update(self.line_cov_dash(dm))
        mcd = cv2.dilate(mc.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        r["cw_cov"] = float(mcd[self.cw_cells].mean()) if self.cw_cells.sum() > 20 else None
        mk = mark & ~self.park
        dref = self.dist_ref[mk]; mt = dref <= 2.0
        r["mark_dist"] = float(dref[mt].mean()) if mt.any() else 2.0
        r["mark_offref"] = float((~mt).mean()) if mk.any() else 0.0
        r["n_map_line_cells"] = int(self.line_cells.sum()); r["n_map_cw_cells"] = int(self.cw_cells.sum())
        zt = z[self.gij[:, 0], self.gij[:, 1]]
        err = np.where(np.isfinite(zt), np.minimum(np.abs(zt - self.G[:, 2]), 1.0), 1.0)
        u, inv, cnt = np.unique(self.tkey, return_inverse=True, return_counts=True)
        o = np.argsort(inv); st = np.r_[0, np.cumsum(cnt)[:-1]]; tm = []; tc = []
        es = err[o]; Gs = self.G[o]
        for a, n in zip(st, cnt):
            if n >= 30:
                tm.append(float(np.median(es[a:a + n]))); tc.append(Gs[a:a + n, :2].mean(0))
        tm = np.array(tm); w = int(np.argmax(tm))
        r.update(gnd_p50=float(np.median(tm)), gnd_p90=float(np.percentile(tm, 90)), gnd_worst=float(tm[w]), gnd_worst_xy=[round(float(v), 1) for v in tc[w]],
                 gnd_n_tiles=int(len(tm)), gnd_pts_p50=float(np.median(err)), gnd_pts_p90=float(np.percentile(err, 90)),
                 gnd_uncovered=float((~np.isfinite(zt)).mean()))
        sw = self.rcls[self.gij[:, 0], self.gij[:, 1]] == 2
        r["gnd_side"] = float(np.median(err[sw])) if sw.sum() >= 200 else None
        r["gnd_road"] = float(np.median(err[self.rcls[self.gij[:, 0], self.gij[:, 1]] == 1])) if (self.rcls[self.gij[:, 0], self.gij[:, 1]] == 1).sum() >= 200 else None
        ents = self.pole_entities(poles)
        r["n_poles"] = len(ents); r["n_clusters"] = len(self.clus)
        exy = np.array([e[0] for e in ents]) if ents else np.zeros((0, 2))
        hit = [bool(len(exy)) and float(np.min(np.linalg.norm(exy - np.array(c["xy"]), axis=1))) <= 1.5 for c in self.clus]
        r["pole_cov"] = float(np.mean(hit)) if self.clus else None
        r["missing_clusters"] = [c["xy"] for c, h in zip(self.clus, hit) if not h]
        if self.init_ents is not None:
            n_init_poles = len(self.init_ents)
            lost = [e for e in self.init_ents if not len(exy) or float(np.min(np.linalg.norm(exy - e[0], axis=1))) > 1.0]
            r["init_poles_lost"] = [[round(float(v), 1) for v in e[0]] for e in lost]
        r["n_init_poles"] = n_init_poles
        need = max(n_init_poles or 0, len(self.clus)); r["poles_need"] = need
        TH = self.th; P_ = {}
        P_["a"] = r["road_iou"] >= TH["road_iou"] and r["sidewalk_iou"] >= TH["sidewalk_iou"]
        P_["b"] = (r["line_cov"] is None or r["line_cov"] >= TH["line_cov"]) and (r["cw_cov"] is None or r["cw_cov"] >= TH["cw_cov"]) and r["mark_dist"] <= TH["mark_dist"]
        P_["c"] = r["gnd_p50"] <= TH["gnd_p50"] and r["gnd_p90"] <= TH["gnd_p90"] and (r["gnd_side"] is None or r["gnd_side"] <= TH["gnd_side"])
        P_["d"] = r["n_poles"] >= need and (r["pole_cov"] is None or r["pole_cov"] >= TH["pole_cov"])
        if self.vc is not None:
            r.update(self.vc.check(sc, self.zsurf_fn(z))); P_["e"] = r["vol_pass"]
        r["pass"] = P_; r["all_pass"] = all(P_.values())
        img = self.image(cl, ml, mc, err, ents, hit) if image else None
        return r, img

    def text(self, r):
        TH = self.th
        f = lambda x: "n/a" if x is None else f"{x:.3f}"
        pf = lambda k: "PASS" if r["pass"][k] else "FAIL"
        return "\n".join([
            f"AD (a) surfaces  road IoU {f(r['road_iou'])} (>= {TH['road_iou']})  sidewalk IoU {f(r['sidewalk_iou'])} (>= {TH['sidewalk_iou']})  -> {pf('a')}",
            f"AD (b) markings  map-line coverage {f(r['line_cov'])} (>= {TH['line_cov']})  crosswalk coverage {f(r['cw_cov'])} (>= {TH['cw_cov']})  "
            f"mean dist {r['mark_dist']:.2f} m (<= {TH['mark_dist']})  [dashed map lines scored per dash period ({r.get('line_broken_windows', 0)} periods; {r.get('broken_painted_solid', 0)} painted solid over a dashed line: paint dashes where the photo shows dashes)]  [off-reference paint {100 * r['mark_offref']:.0f} % of marking area: photo-confirm + log]  -> {pf('b')}",
            f"AD (c) terrain   per-area |dz| p50 {r['gnd_p50']:.3f} m (<= {TH['gnd_p50']})  p90 {r['gnd_p90']:.3f} m (<= {TH['gnd_p90']})  "
            f"sidewalk-area median {f(r['gnd_side'])} m (<= {TH['gnd_side']})  [road-area median {f(r['gnd_road'])}]  "
            f"worst area {r['gnd_worst']:.2f} m at xy {r['gnd_worst_xy']}  ({r['gnd_n_tiles']} areas of 5 m; LiDAR ground pts without surface {100 * r['gnd_uncovered']:.1f} %)  -> {pf('c')}",
            f"AD (d) poles     pole/lamp/sign/light entities {r['n_poles']} (need >= {r['poles_need']} = max(start {r['n_init_poles']}, supported LiDAR clusters {r['n_clusters']}))  "
            f"cluster coverage {f(r['pole_cov'])} (>= {TH['pole_cov']})  -> {pf('d')}"
            + (f"\n       uncovered supported pole clusters (xy): {r['missing_clusters'][:20]}" if r["missing_clusters"] else "")
            + (f"\n       start poles NOT kept (no entity within 1 m), each needs a decisions.jsonl line with change \"removed_pole\" + photo frame + LiDAR evidence: {r['init_poles_lost']}"
               if r.get("init_poles_lost") else ""),
            *([VC.VolCheck.text(r)] if "vol_pass" in r else []),
            f"AD all: {'PASS' if r['all_pass'] else 'FAIL'}"])

    def line(self, r):
        f = lambda x: "n/a" if x is None else f"{x:.2f}"
        TH = self.th
        return (f"AD: roadIoU {f(r['road_iou'])} sideIoU {f(r['sidewalk_iou'])} | lines cov {f(r['line_cov'])} cw {f(r['cw_cov'])} dist {r['mark_dist']:.2f} | "
                f"ground p50 {r['gnd_p50']:.3f} p90 {r['gnd_p90']:.3f} side {f(r['gnd_side'])} | poles {r['n_poles']}/{r['poles_need']} cov {f(r['pole_cov'])} | "
                + (f"volumes {r['vol_n'] - r['vol_bad']}/{r['vol_n']} ok | " if "vol_pass" in r else "")
                + " ".join(f"{k}:{'PASS' if v else 'FAIL'}" for k, v in r["pass"].items()) + f" -> AD {'PASS' if r['all_pass'] else 'FAIL'}")

    def image(self, cl, ml, mc, err, ents, hit):
        H, W = self.H, self.W; im = np.zeros((H, W, 3), np.uint8)
        im[cl == 1] = (80, 80, 80); im[cl == 2] = (40, 120, 200); im[cl == 3] = (40, 90, 60)
        for k, col in ((1, (255, 255, 0)), (2, (0, 200, 255))):
            e = cv2.morphologyEx((self.rcls == k).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0; im[e] = col
        im[self.line_cells] = (255, 255, 255); im[ml] = (255, 0, 255); im[mc] = (200, 120, 255)
        for c, h in zip(self.clus, hit):
            cv2.circle(im, tuple(self.px([c["xy"]])[0]), 6, (0, 255, 0) if h else (0, 0, 255), 2)
        for e in ents:
            cv2.drawMarker(im, tuple(self.px([e[0]])[0]), (0, 255, 255), cv2.MARKER_CROSS, 7, 1)

        g = np.zeros((H, W, 3), np.uint8); t = np.floor((self.G[:, :2] - self.lo) / TILE).astype(int)
        u, inv = np.unique(t[:, 0] * 100000 + t[:, 1], return_inverse=True)
        med = np.array([np.median(err[inv == i]) if (inv == i).sum() >= 30 else np.nan for i in range(len(u))])
        for i, key in enumerate(u):
            if np.isnan(med[i]):
                continue
            tx, ty = key // 100000, key % 100000; x0 = self.lo[0] + tx * TILE; y0 = self.lo[1] + ty * TILE
            col = cv2.applyColorMap(np.uint8([[min(med[i] / 0.3, 1) * 255]]), cv2.COLORMAP_TURBO)[0, 0].tolist()
            p = self.px([[x0, y0], [x0 + TILE, y0 + TILE]]); cv2.rectangle(g, tuple(p[0]), tuple(p[1]), col, -1)
        im = np.hstack([im, g]); s = min(1.0, 1500 / im.shape[1])
        if s < 1:
            im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_NEAREST)
        cv2.putText(im, f"x[{self.lo[0]:.0f}..] y[{self.lo[1]:.0f}..] {RES / s:.2f} m/px", (5, 15), 0, 0.45, (255, 255, 255), 1)
        return im

LEGEND = ("left: blockout top class (grey road, orange sidewalk, dark green other), reference outlines (cyan road, yellow sidewalk), "
          "white = official map lines, magenta = your line markings, pink = your crosswalks, circles = supported LiDAR pole clusters "
          "(green covered / red missing), yellow crosses = your pole entities. right: ground |dz| per 5 m area (blue 0 -> red >= 0.3 m). "
          "North up; x to the right.")

#!/usr/bin/env python
"""4th owner variant E street prior: forbidden zone = adref road + map crosswalks + adref sidewalk + camera corridor.
camera corridor = camera path (adref camera_path_xy, extended forward along the last heading until it meets an observed gold
building footprint, <= 200 m), half width = median local road half width measured perpendicular to the path on the road raster.
Road edge segments = boundary of (road + crosswalk + sidewalk), simplified (cv2.approxPolyDP 0.5 m), segments >= 3 m."""
import os
import json, math, numpy as np, cv2

P = os.environ["V2B_PROJ"]
GSD = f"{P}/blockout/gold_seqrun_v20"
RZ = 0.25


def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d


def pip(poly, pts):
    poly = np.asarray(poly, float); x, y = pts[:, 0], pts[:, 1]; ins = np.zeros(len(pts), bool); j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]; xj, yj = poly[j]
        ins ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi); j = i
    return ins


def parts_of(o):
    if o.get("parts"):
        return o["parts"]
    if "poly" in o:
        Q = np.asarray(o["poly"], float); return [dict(poly=Q[:, :2].tolist(), z0=float(Q[:, 2].min()), z1=float(Q[:, 2].min()) + float(o.get("height") or 0))]
    return o.get("boxes") or []


def part_rect(p):
    if "poly" in p:
        return np.asarray(p["poly"], float), p["z0"], p["z1"]
    cc = np.asarray(p["center"], float); sz = np.abs(np.asarray(p["size"], float)); R = np.asarray(p["R"], float)
    hx = R[:2, 0] * sz[0] / 2; hy = R[:2, 1] * sz[1] / 2; zh = abs(R[2]) @ sz / 2
    return np.array([cc[:2] - hx - hy, cc[:2] + hx - hy, cc[:2] + hx + hy, cc[:2] - hx + hy]), cc[2] - zh, cc[2] + zh


class Zone:
    def __init__(self, key, bld_polys=None, res=RZ, lo=None, hi=None):
        A = jl(f"{GSD}/v2far/_adref/{key}/adref.json", {}) or {}
        self.roads = [np.array(s["poly"], float)[:, :2] for s in A.get("surfaces", []) if s.get("cls") == "road"]
        self.roads += [np.array(c.get("poly") if isinstance(c, dict) else c, float)[:, :2] for c in A.get("map_crosswalks", [])
                       if len(c.get("poly") if isinstance(c, dict) else c) >= 3]
        self.side = [np.array(s["poly"], float)[:, :2] for s in A.get("surfaces", []) if s.get("cls") == "sidewalk"]
        cp = np.array(A.get("camera_path_xy") or [], float)
        self.cp = cp
        allp = np.concatenate([r for r in self.roads + self.side] + ([cp] if len(cp) else []) + [np.zeros((1, 2))])
        self.lo = np.asarray(lo, float) if lo is not None else allp.min(0) - 220
        self.hi = np.asarray(hi, float) if hi is not None else allp.max(0) + 220
        self.res = res; self.n = np.ceil((self.hi - self.lo) / res).astype(int) + 1
        self.road = np.zeros(self.n, np.uint8); self.sw = np.zeros(self.n, np.uint8); self.corr = np.zeros(self.n, np.uint8)
        for r in self.roads:
            self._fill(self.road, r)
        for r in self.side:
            self._fill(self.sw, r)
        self.bld = np.zeros(self.n, np.uint8)
        for q in (bld_polys or []):
            self._fill(self.bld, q)
        # local road half width along the camera path
        hw = []
        if len(cp) >= 2:
            for k in range(len(cp)):
                a = cp[max(0, k - 1)]; b = cp[min(len(cp) - 1, k + 1)]; t = b - a
                if np.linalg.norm(t) < 1e-6:
                    continue
                t = t / np.linalg.norm(t); nrm = np.array([-t[1], t[0]])
                if not self.at(self.road, cp[k]):
                    continue
                for s in (1, -1):
                    d = 0.0
                    while d < 40 and self.at(self.road, cp[k] + nrm * s * (d + res)):
                        d += res
                    hw.append(d)
        self.road_hw = float(np.median(hw)) if hw else 0.0
        self.road_w = 2 * self.road_hw
        self.ext = None
        if len(cp) >= 2 and self.road_hw > 0:
            path = [p for p in cp]
            t = cp[-1] - cp[max(0, len(cp) - 6)]
            if np.linalg.norm(t) > 1e-6:
                t = t / np.linalg.norm(t); nrm = np.array([-t[1], t[0]]); L = 0.0
                while L < 200:
                    L += 1.0; q = cp[-1] + t * L
                    if any(self.at(self.bld, q + nrm * s) for s in np.linspace(-self.road_hw, self.road_hw, 5)):
                        L -= 1.0; break
                if L > 0:
                    path.append(cp[-1] + t * L)
                self.ext = round(L, 1)
            pts = self.pix(np.array(path))
            cv2.polylines(self.corr, [pts], False, 1, thickness=max(1, int(round(2 * self.road_hw / res))), shift=3)
        import os as _os
        if int(_os.environ.get("E_SWREACH", 0)) and self.sw.any():
            # sidewalk = walkable reachable from the carriageway / corridor without crossing an observed building footprint
            # (walkable cells BEHIND an observed facade = courtyards / plazas / arcade walks, not street sidewalk)
            k3 = np.ones((3, 3), np.uint8)
            bar = cv2.dilate(self.bld, k3) > 0
            free = ((self.sw > 0) | (self.road > 0) | (self.corr > 0)) & ~bar
            n_, lab = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
            seed = np.unique(lab[((self.road > 0) | (self.corr > 0)) & free]); seed = seed[seed > 0]
            reach = np.isin(lab, seed)
            self.sw_all = self.sw.copy(); self.sw = ((self.sw > 0) & (reach | bar)).astype(np.uint8)
        self.forb = ((self.road > 0) | ((self.sw > 0) if int(_os.environ.get("E_SIDEW", 1)) else False) | (self.corr > 0)).astype(np.uint8)
        self.forb_inf = ((self.road > 0) | (self.corr > 0)).astype(np.uint8) if int(_os.environ.get("E_SWBEHIND", 1)) else self.forb
        self.street = ((self.road > 0) | (self.sw > 0)).astype(np.uint8)
        self.segs = self._edges()
        # distance (m) of every cell to the forbidden zone (for 'within 15 m of the curb')
        self.dist = cv2.distanceTransform((1 - self.forb).astype(np.uint8), cv2.DIST_L2, 5) * res

    def pix(self, xy):
        q = (np.asarray(xy)[:, :2] - self.lo) / self.res - 0.5
        return np.round(q[:, ::-1] * 8).astype(np.int32)

    def _fill(self, R, poly):
        cv2.fillPoly(R, [self.pix(poly)], 1, shift=3)

    def ij(self, xy):
        return np.floor((np.asarray(xy, float) - self.lo) / self.res).astype(int)

    def at(self, R, xy):
        i, j = self.ij(xy)
        return bool(0 <= i < self.n[0] and 0 <= j < self.n[1] and R[i, j])

    def sample(self, R, X):
        ij = self.ij(X); ok = (ij >= 0).all(1) & (ij[:, 0] < self.n[0]) & (ij[:, 1] < self.n[1]); out = np.zeros(len(X), R.dtype)
        out[ok] = R[ij[ok, 0], ij[ok, 1]]; return out

    def _edges(self):
        cs, _ = cv2.findContours(self.forb.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        segs = []
        for c in cs:
            a = cv2.approxPolyDP(c, 0.5 / self.res, True).reshape(-1, 2)
            if len(a) < 2:
                continue
            xy = (a[:, ::-1].astype(float) + 0.5) * self.res + self.lo
            for k in range(len(xy)):
                p, q = xy[k], xy[(k + 1) % len(xy)]
                if np.linalg.norm(q - p) >= 3.0:
                    segs.append((p, q))
        return segs

    def nearest_edge(self, xy):
        """-> (dist, unit dir) of the nearest road-edge segment (>= 3 m) or (inf, None)"""
        best = (math.inf, None)
        for p, q in self.segs:
            ab = q - p; t = np.clip(np.dot(xy - p, ab) / max(1e-9, ab @ ab), 0, 1); d = float(np.linalg.norm(xy - (p + t * ab)))
            if d < best[0]:
                best = (d, ab / np.linalg.norm(ab))
        return best

    def part_overlap(self, p, step=0.25):
        q, z0, z1 = part_rect(p); lo, hi = q.min(0), q.max(0)
        g = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1e-6, step), np.arange(lo[1], hi[1] + 1e-6, step)), -1).reshape(-1, 2)
        ins = pip(q, g); g = g[ins]; a = len(g) * step * step; h = max(0.0, z1 - z0)
        r = self.sample(self.road, g) > 0; s = (self.sample(self.sw, g) > 0) & ~r; c = (self.sample(self.corr, g) > 0) & ~r & ~s
        return dict(vol=a * h, road=r.sum() * step * step * h, sidewalk=s.sum() * step * step * h, corr=c.sum() * step * step * h)

    def render(self, sc=None):
        img = np.full(tuple(self.n) + (3,), 255, np.uint8)
        img[self.sw > 0] = (200, 230, 200); img[self.road > 0] = (190, 190, 190); img[(self.corr > 0) & (self.road == 0)] = (150, 200, 255)
        if len(self.cp):
            cv2.polylines(img, [self.pix(self.cp)[:, :] ], False, (255, 0, 0), 1, shift=3)
        return img

    def draw_part(self, img, p, col, inferred=False):
        q, _, _ = part_rect(p)
        cv2.polylines(img, [self.pix(q)], True, col, 1, shift=3)
        if inferred:
            ov = img.copy(); cv2.fillPoly(ov, [self.pix(q)], col, shift=3); img[:] = (0.7 * img + 0.3 * ov).astype(np.uint8)

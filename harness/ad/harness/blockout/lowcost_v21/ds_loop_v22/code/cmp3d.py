

import argparse, hashlib, json, os, sys, time
import numpy as np
P = (__import__('os').environ['V2B_PROJ'])
D = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22")
sys.path.insert(0, f"{P}/code/common/scripts"); sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
sys.path.insert(0, f"{P}/blockout/lowcost_v21/relay_v21/srv_am_v21/hd")
import torch, cv2
import gpu_render as GR, people_patch, hd_patch
people_patch.install(GR); hd_patch.install(GR)
GR.find_poses = lambda sc, scene_dir: None
from scipy.spatial import cKDTree

CLS = ["empty", "road", "side", "terr", "bld", "veg", "pole", "veh", "other"]
KW = [(1, ("road", "drivable", "lane", "crosswalk", "ped_crossing", "marking", "carpark", "parking")),
      (2, ("sidewalk", "walkway", "path", "curb")),
      (3, ("terrain", "grass", "ground", "water", "sand", "soil")),
      (6, ("pole", "lamp", "light", "luminaire", "sign", "beam", "post", "board", "fixture", "mast", "arm")),
      (5, ("tree", "veget", "hedge", "bush", "palm", "shrub", "plant", "crown")),
      (4, ("building", "wall", "facade", "tower", "house", "canopy", "shelter", "far", "skyline")),
      (7, ("car", "truck", "bus", "bicycle", "bike", "motorcycle", "van", "trailer", "vehicle", "person", "pedestrian", "rider", "cyclist"))]
GROUND = (1, 2, 3); SOLID = (4, 5, 6, 7, 8)
FO = os.environ.get("DSL_BLD_FACADE_ONLY", "0") == "1"
SOLID_FO = (5, 6, 7, 8)
R_ALL, R_NEAR, FAR_PX = 100.0, 60.0, 60.0
NFR, WPX, DENS, CAP, FTH = 20, 512, 8.0, 10.0, 0.5
BEV = 0.25

def cls_of(o):
    c = str(o.get("category", "")).lower().replace(" ", "").replace("street", "")
    k = next((i for i, ks in KW if any(x in c for x in ks)), 8)
    if "poly" in o and float(o.get("height", 0.0) or 0.0) < 0.3 and k in (4, 5, 6, 7, 8):
        k = 3 if k == 5 else k
    return k

def is_flat(o):
    return "poly" in o and float(o.get("height", 0.0) or 0.0) < 0.3

class Scene:
    def __init__(self, sc, frames, raster):
        sc = dict(sc); sc["frames"] = frames; self.sc = sc
        self.L0, self.outdoor, objs = GR._prep(sc, "L1", 0.12, None)
        self.objs = objs; self.cache = {}
        self.cls = np.array([cls_of(o) for o in sc["objects"]], np.int64)
        self.st = raster.scene_tris(*GR._collect(objs, ("surf", "stat"), -1, self.outdoor, self.L0, self.cache))
        self.inst, self.slabs = GR._collect(objs, ("surf", "stat"), -1, self.outdoor, self.L0, self.cache)
        dyn = [o for (i, k, o) in objs if k == "dyn"]
        self.dyn_ids = sorted((str(o.get("id")), str(o.get("category"))) for o in dyn)
        self.dyn_hash = hashlib.md5(json.dumps(sorted([[str(o.get("id")), o.get("category"), o.get("boxes")] for o in dyn], key=lambda x: x[0]),
                                               sort_keys=True, default=float).encode()).hexdigest()
        self.n_dyn = len(dyn)

def render_cmp(raster, A, G, frames_idx, scale):
    cA = torch.tensor(np.r_[0, A.cls]); cG = torch.tensor(np.r_[0, G.cls])
    acc = {}
    def add(k, v):
        acc[k] = acc.get(k, 0) + v
    for f in frames_idx:
        da, ia, _ = GR._render_frame(raster, A.sc, f, *A.st, scale, False)
        dg, ig, _ = GR._render_frame(raster, G.sc, f, *G.st, scale, False)
        ga = (ia > 0) & (da > 0); gg = (ig > 0) & (dg > 0)
        la = cA[torch.from_numpy(ia.astype(np.int64))].numpy() * ga; lg = cG[torch.from_numpy(ig.astype(np.int64))].numpy() * gg
        for pre, m in (("", np.ones_like(gg)), ("far_", gg & (dg > FAR_PX))):
            both = ga & gg & m; e = np.abs(da - dg)[both]; g_ = dg[both]
            add(pre + "n", int(m.sum())); add(pre + "both", int(both.sum())); add(pre + "relsum", float((e / np.maximum(g_, 1e-3)).sum()))
            add(pre + "acc05", int((e < 0.5).sum())); add(pre + "miss", int((gg & ~ga & m).sum())); add(pre + "extra", int((ga & ~gg & m).sum()))
            any_ = (ga | gg) & m; add(pre + "any", int(any_.sum())); add(pre + "agree", int(((la == lg) & any_).sum()))
            mg = lambda l: np.where(np.isin(l, GROUND), 1, l)
            add(pre + "agree_g", int(((mg(la) == mg(lg)) & any_).sum()))
            if pre == "":
                for c in range(1, 9):
                    add(f"I{c}", int(((la == c) & (lg == c)).sum())); add(f"U{c}", int(((la == c) | (lg == c)).sum()))
                for c, cs in (("ground", GROUND),):
                    a_, g2 = np.isin(la, cs), np.isin(lg, cs); add("Ig", int((a_ & g2).sum())); add("Ug", int((a_ | g2).sum()))
    r = {}
    for pre in ("", "far_"):
        b = max(acc[pre + "both"], 1); n = max(acc[pre + "n"], 1); a = max(acc[pre + "any"], 1)
        r.update({pre + "absrel": acc[pre + "relsum"] / b, pre + "acc05": acc[pre + "acc05"] / b, pre + "oneside": (acc[pre + "miss"] + acc[pre + "extra"]) / n,
                  pre + "miss": acc[pre + "miss"] / n, pre + "extra": acc[pre + "extra"] / n, pre + "cls_agree": acc[pre + "agree"] / a,
                  pre + "cls_agree_g": acc[pre + "agree_g"] / a, pre + "px_share": acc[pre + "n"] / max(acc["n"], 1)})
        if pre == "far_" and acc["far_n"] == 0:
            r.update({k: None for k in list(r) if k.startswith("far_") and k != "far_px_share"})
    r["cls_iou"] = {CLS[c]: (acc[f"I{c}"] / acc[f"U{c}"] if acc[f"U{c}"] else None) for c in range(1, 9)}
    r["cls_iou"]["ground"] = acc["Ig"] / acc["Ug"] if acc["Ug"] else None
    return r

class Grid:
    def __init__(self, frames):
        C = np.array([np.array(f["c2w"], float)[:3, 3] for f in frames]); self.C = C
        lo = C[:, :2].min(0) - R_ALL - 12; hi = C[:, :2].max(0) + R_ALL + 12
        self.lo = lo; self.W, self.H = [int(np.ceil(x)) for x in (hi - lo) / BEV]
        img = np.full((self.H, self.W), 255, np.uint8)
        pts = np.round((C[:, :2] - lo) / BEV - 0.5).astype(np.int32)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, 0, 1)
        self.dist = cv2.distanceTransform(img, cv2.DIST_L2, 5).astype(np.float32) * BEV
        self.zg = float(np.median(C[:, 2])) - 1.6
        self.dist_t = None

    def d(self, xy):
        t = torch.is_tensor(xy)
        if t:
            if self.dist_t is None or self.dist_t.device != xy.device:
                self.dist_t = torch.tensor(self.dist, device=xy.device)
            ij = torch.floor((xy - torch.tensor(self.lo, device=xy.device, dtype=xy.dtype)) / BEV).long()
            ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.W) & (ij[:, 1] >= 0) & (ij[:, 1] < self.H)
            out = torch.full((len(xy),), float("inf"), device=xy.device)
            out[ok] = self.dist_t[ij[ok, 1], ij[ok, 0]]
            return out
        ij = np.floor((xy - self.lo) / BEV).astype(np.int64)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.W) & (ij[:, 1] >= 0) & (ij[:, 1] < self.H)
        out = np.full(len(xy), np.inf, np.float32); out[ok] = self.dist[ij[ok, 1], ij[ok, 0]]
        return out

UBOX = {"box": ([-.5] * 3, [.5] * 3), "cyl20": ([-1, -1, -.5], [1, 1, .5]), "cyl12": ([-1, -1, -.5], [1, 1, .5]),
        "cone16": ([-1, -1, -.5], [1, 1, .5]), "sph": ([-1] * 3, [1] * 3)}

def inside_unit(mesh, q):
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    if mesh == "box":
        return (q.abs() <= 0.5).all(1)
    if mesh in ("cyl20", "cyl12") or (isinstance(mesh, tuple) and mesh[0] == "tube"):
        return (x * x + y * y <= 1) & (z.abs() <= 0.5)
    if mesh == "cone16":
        r = 0.5 - z; return (z.abs() <= 0.5) & (x * x + y * y <= r * r)
    if mesh == "sph":
        return (q * q).sum(1) <= 1
    return (q.abs() <= 0.5).all(1)

PACK = 1 << 20
SUB = [(a, b, c) for a in (-.25, .25) for b in (-.25, .25) for c in (-.25, .25)]

def pack(ijk):
    ijk = ijk + PACK
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]

def lattice(lo, hi, r, dev):
    i0 = torch.floor(torch.tensor(lo, device=dev) / r).long(); i1 = torch.floor(torch.tensor(hi, device=dev) / r).long()
    n = (i1 - i0 + 1)
    if int(n.prod()) > 60_000_000 or (n <= 0).any():
        return None
    ax = [torch.arange(int(i0[k]), int(i1[k]) + 1, device=dev) for k in range(3)]
    ijk = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return ijk

def voxelize(S, grid, dev):

    out = {}
    def push(res, c, keys):
        out.setdefault((res, c), []).append(keys)
    jobs = []
    for mesh, (Ms, oid, col) in S.inst.items():
        for M, i in zip(Ms, oid):
            jobs.append((int(S.cls[i]), mesh, M))
    for i, k, o in S.objs:
        if k == "surf" and not is_flat(o) and len(o["poly"]) >= 3:
            jobs.append((int(S.cls[i]), "poly", o))
    for c, mesh, M in jobs:
        if mesh == "poly":
            Pp = np.array(M["poly"], float); z0 = Pp[:, 2].mean() - float(M.get("thickness", 0.0) or 0.0); z1 = Pp[:, 2].mean() + float(M.get("height", 0.0))
            lo = np.r_[Pp[:, :2].min(0), z0]; hi = np.r_[Pp[:, :2].max(0), z1]
        else:
            ul, uh = UBOX.get(mesh, ([-1, -1, -.5], [1, 1, .5]))
            cor = np.array([[a, b, cc, 1] for a in (ul[0], uh[0]) for b in (ul[1], uh[1]) for cc in (ul[2], uh[2])]) @ np.asarray(M).T
            lo, hi = cor[:, :3].min(0), cor[:, :3].max(0)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            continue
        cen = (lo + hi) / 2; hd = float(np.linalg.norm((hi - lo)[:2])) / 2
        dc = float(grid.d(cen[None, :2])[0])
        if dc - hd > R_ALL:
            continue
        for res in (0.25, 0.5):
            if res == 0.25 and dc - hd > R_NEAR:
                continue
            if res == 0.5 and dc + hd <= R_NEAR:
                continue
            if mesh == "poly":
                i0 = np.floor(lo / res).astype(np.int64); i1 = np.floor(hi / res).astype(np.int64)
                if np.prod(i1[:2] - i0[:2] + 1) > 20_000_000:
                    continue
                nx, ny = int(i1[0] - i0[0] + 1), int(i1[1] - i0[1] + 1); pm = np.zeros((ny, nx), np.uint8)
                cv2.fillPoly(pm, [np.round((Pp[:, :2] / res - i0[:2] - 0.5) * 16).astype(np.int32).reshape(-1, 1, 2)], 1, cv2.LINE_8, 4)
                gy, gx = np.nonzero(pm); ij2 = np.stack([gx + i0[0], gy + i0[1]], 1); xy = (ij2 + 0.5) * res
                dd = grid.d(xy); m2 = (dd <= R_NEAR) if res == 0.25 else ((dd > R_NEAR) & (dd <= R_ALL))
                if not m2.any():
                    continue
                ij2 = torch.tensor(ij2[m2], device=dev); kz = torch.arange(int(i0[2]), int(i1[2]) + 1, device=dev)
                ijk = torch.cat([ij2.repeat_interleave(len(kz), 0), kz.repeat(len(ij2))[:, None]], 1)
                push(res, c, pack(ijk)); continue
            ijk = lattice(lo, hi, res, dev)
            if ijk is None:
                continue
            q = (ijk.double() + 0.5) * res
            try:
                Mi = torch.tensor(np.linalg.inv(np.asarray(M)), device=dev, dtype=torch.float64)
            except np.linalg.LinAlgError:
                continue
            inn = torch.zeros(len(q), dtype=torch.bool, device=dev)
            for o_ in SUB:
                qs = q + torch.tensor(o_, device=dev, dtype=torch.float64) * res
                inn |= inside_unit(mesh, qs @ Mi[:3, :3].T + Mi[:3, 3])
            dd = grid.d(q[:, :2].float())
            keep = inn & ((dd <= R_NEAR) if res == 0.25 else ((dd > R_NEAR) & (dd <= R_ALL)))
            if keep.any():
                push(res, c, pack(ijk[keep]))
    return {k: torch.unique(torch.cat(v)) for k, v in out.items()}

def vox_cmp(VA, VG, dev):
    w = {0.25: 0.25 ** 3, 0.5: 0.5 ** 3}; r = {"vox_iou": {}, "vox_vol_gold": {}, "vox_vol_ds": {}}
    def iou(ka, kg):
        I = U = va = vg = 0.0
        for res in (0.25, 0.5):
            a = torch.unique(torch.cat([VA[(res, c)] for c in ka if (res, c) in VA] or [torch.zeros(0, dtype=torch.long, device=dev)]))
            g = torch.unique(torch.cat([VG[(res, c)] for c in kg if (res, c) in VG] or [torch.zeros(0, dtype=torch.long, device=dev)]))
            i = int(torch.isin(a, g).sum()) if len(a) and len(g) else 0
            I += i * w[res]; U += (len(a) + len(g) - i) * w[res]; va += len(a) * w[res]; vg += len(g) * w[res]
        return (I / U if U > 0 else None), va, vg
    for c in SOLID:
        r["vox_iou"][CLS[c]], r["vox_vol_ds"][CLS[c]], r["vox_vol_gold"][CLS[c]] = iou([c], [c])
    r["vox_iou_all"], r["vox_vol_ds_all"], r["vox_vol_gold_all"] = iou(SOLID, SOLID)
    v = [x for x in r["vox_iou"].values() if x is not None]; r["vox_miou"] = float(np.mean(v)) if v else None
    if FO:
        r["vox_iou_all_full"], r["vox_miou_full"] = r["vox_iou_all"], r["vox_miou"]
        r["vox_iou_all"], r["vox_vol_ds_all"], r["vox_vol_gold_all"] = iou(SOLID_FO, SOLID_FO)
        v = [r["vox_iou"][CLS[c]] for c in SOLID_FO if r["vox_iou"][CLS[c]] is not None]; r["vox_miou"] = float(np.mean(v)) if v else None
    return r

def ground_bev(raster, S, grid, dev):
    keep = [(V, F, o, c) for (V, F, o, c) in S.slabs if is_flat(S.sc["objects"][o]) and S.cls[o] in GROUND]
    if not keep:
        return np.zeros((grid.H, grid.W), np.int8), np.zeros((grid.H, grid.W), np.float32)
    s, Hc = 0.01, 1000.0
    tri = torch.tensor(np.concatenate([V[F] for V, F, _, _ in keep]), device=dev, dtype=torch.float64)
    oid = torch.tensor(np.concatenate([np.full(len(F), o) for _, F, o, _ in keep]), device=dev)
    tri[..., 2] = grid.zg + (tri[..., 2] - grid.zg) * s
    cx_w, cy_w = grid.lo + np.array([grid.W, grid.H]) * BEV / 2; cz = grid.zg + Hc
    c2w = np.eye(4); c2w[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float).T; c2w[:3, 3] = [cx_w, cy_w, cz]
    fx = Hc / BEV
    cls_t = torch.tensor(S.cls, device=dev)

    lab = torch.zeros(grid.H, grid.W, dtype=torch.int8, device=dev); best = torch.full((grid.H, grid.W), float("inf"), dtype=torch.float64, device=dev)
    for c in GROUND:
        m = cls_t[oid] == c
        if not m.any():
            continue
        dc, _, hc = raster.render(tri[m], oid[m], np.linalg.inv(c2w), fx, fx, grid.W / 2, grid.H / 2, grid.W, grid.H, near=1.0, far=Hc + 500)
        better = hc & (dc < best - 1e-9)
        lab[better] = c; best[better] = dc[better]
    hgt = torch.where(torch.isfinite(best), grid.zg + ((cz - best) - grid.zg) / s, torch.zeros_like(best))
    lab = torch.flip(lab, [0]).cpu().numpy(); hgt = torch.flip(hgt, [0]).float().cpu().numpy()
    return lab, hgt

def bev_cmp(LA, HA, LG, HG, grid):
    m = grid.dist <= R_ALL; r = {"bev_iou": {}}
    for c in GROUND:
        a, g = (LA == c) & m, (LG == c) & m; u = int((a | g).sum())
        r["bev_iou"][CLS[c]] = int((a & g).sum()) / u if u else None
    a, g = (LA > 0) & m, (LG > 0) & m; u = int((a | g).sum()); b = a & g
    r["bev_iou_ground"] = int(b.sum()) / u if u else None
    r["bev_agree"] = float((LA[b] == LG[b]).mean()) if b.any() else None
    dz = np.abs(HA[b] - HG[b]); r["bev_dz_med"] = float(np.median(dz)) if b.any() else None; r["bev_dz02"] = float((dz < 0.2).mean()) if b.any() else None
    r["bev_area_gold"] = float(g.sum() * BEV * BEV); r["bev_area_ds"] = float(a.sum() * BEV * BEV)
    return r

def surf_points(S, grid, seed):
    tri, oid, col = S.st
    if not len(tri):
        return np.zeros((0, 3)), np.zeros(0, np.int64)
    dev = tri.device
    bld = torch.tensor([("poly" in o and o.get("category") == "building") for o in S.sc["objects"]], device=dev)
    band = bld[oid] & ((col - torch.tensor(GR.POLE, device=dev)).abs().max(-1).values < 1e-4)
    tri, oid = tri[~band], oid[~band]
    fin = torch.isfinite(tri).all(2).all(1); tri, oid = tri[fin], oid[fin]
    cen = tri.mean(1); dd = grid.d(cen[:, :2].float()); k = dd <= R_ALL + 15; tri, oid = tri[k], oid[k]
    A = torch.nan_to_num(0.5 * torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1), 0.0).clamp(0, 1e6)
    g = torch.Generator(device=dev); g.manual_seed(seed)
    n = torch.floor(A * DENS + torch.rand(len(A), generator=g, device=dev, dtype=torch.float64)).long()
    ti = torch.repeat_interleave(torch.arange(len(A), device=dev), n)
    u = torch.rand(len(ti), generator=g, device=dev, dtype=torch.float64); v = torch.rand(len(ti), generator=g, device=dev, dtype=torch.float64)
    f = u + v > 1; u = torch.where(f, 1 - u, u); v = torch.where(f, 1 - v, v)
    T = tri[ti]; p = T[:, 0] + u[:, None] * (T[:, 1] - T[:, 0]) + v[:, None] * (T[:, 2] - T[:, 0])
    c = torch.tensor(S.cls, device=dev)[oid[ti]]
    return p.cpu().numpy(), c.cpu().numpy()

def chamfer(PA, CA, PG, CG, grid):
    dA = grid.d(PA[:, :2]); dG = grid.d(PG[:, :2]); r = {"cd": {}, "fs": {}, "npts_gold": {}, "npts_ds": {}}
    def one(ka, kg):
        a = PA[np.isin(CA, ka) & (dA <= R_ALL)]; g = PG[np.isin(CG, kg) & (dG <= R_ALL)]
        a_ref = PA[np.isin(CA, ka) & (dA <= R_ALL + 10)]; g_ref = PG[np.isin(CG, kg) & (dG <= R_ALL + 10)]
        if len(a) == 0 and len(g) == 0:
            return None, None, 0, 0
        if len(a) == 0 or len(g) == 0 or len(a_ref) == 0 or len(g_ref) == 0:
            return CAP, 0.0, len(g), len(a)
        d1 = np.minimum(cKDTree(g_ref).query(a, k=1, workers=2)[0], CAP); d2 = np.minimum(cKDTree(a_ref).query(g, k=1, workers=2)[0], CAP)
        pr, rc = float((d1 < FTH).mean()), float((d2 < FTH).mean())
        return float((d1.mean() + d2.mean()) / 2), (2 * pr * rc / (pr + rc) if pr + rc > 0 else 0.0), len(g), len(a)
    for c in list(GROUND) + list(SOLID):
        r["cd"][CLS[c]], r["fs"][CLS[c]], r["npts_gold"][CLS[c]], r["npts_ds"][CLS[c]] = one([c], [c])
    r["cd"]["ground"], r["fs"]["ground"], _, _ = one(list(GROUND), list(GROUND))
    r["cd"]["solid"], r["fs"]["solid"], _, _ = one(list(SOLID), list(SOLID))
    r["cd_all"], r["fs_all"], r["npts_gold_all"], r["npts_ds_all"] = one(list(range(1, 9)), list(range(1, 9)))
    if FO:
        r["cd_all_full"], r["fs_all_full"] = r["cd_all"], r["fs_all"]
        k = [c for c in range(1, 9) if c != 4]; r["cd_all"], r["fs_all"], r["npts_gold_all"], r["npts_ds_all"] = one(k, k)
    return r

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--scene")
    ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    key, arm = a.key, a.arm; t0 = time.time()
    NS = os.environ.get("DSL_NS", "")
    gp = json.load(open(f"{D}/gold121{NS}.json"))[key]["gold"]
    sp = a.scene or (gp if arm == "gold" else f"{D}/aligned{NS}/{arm}/{key}/scene.json")
    out = f"{D}/cmp3d{NS}/{key}/{arm}.json"
    if not os.path.exists(sp):
        print(key, arm, "MISSING", sp); return 2
    stamp = dict(scene=sp, scene_mtime=os.path.getmtime(sp), gold=gp, gold_mtime=os.path.getmtime(gp))
    if FO:
        stamp["bld_facade_only"] = True
    if not a.force and os.path.exists(out):
        try:
            o = json.load(open(out))
            if all(o.get(k) == v for k, v in stamp.items()):
                print(key, arm, "cached"); return 0
        except Exception:
            pass
    dev = "cuda"; raster = GR.Raster(dev)
    scG = json.load(open(gp)); scA = json.load(open(sp)); frames = scG["frames"]
    same_cam = len(scA["frames"]) == len(frames) and all(np.allclose(np.array(x["c2w"], float), np.array(y["c2w"], float), atol=1e-4) for x, y in zip(scA["frames"], frames))
    G = Scene(scG, frames, raster); A = Scene(scA, frames, raster)
    grid = Grid(frames); n = len(frames)
    fi = sorted(set(np.linspace(0, n - 1, NFR).round().astype(int).tolist())); scale = WPX / float(scG["width"])
    r = dict(key=key, arm=arm, **stamp, same_cam_as_gold=bool(same_cam), dyn_same=A.dyn_ids == G.dyn_ids, dyn_boxes_same=A.dyn_hash == G.dyn_hash, n_dyn=(A.n_dyn, G.n_dyn),
             n_frames_cmp=len(fi), render_w=WPX, identical_scene=open(sp, "rb").read() == open(gp, "rb").read())
    t1 = time.time(); r["render"] = render_cmp(raster, A, G, fi, scale); r["t_render"] = round(time.time() - t1, 1)
    t1 = time.time(); VA = voxelize(A, grid, dev); VG = voxelize(G, grid, dev); r["vox"] = vox_cmp(VA, VG, dev); r["t_vox"] = round(time.time() - t1, 1)
    del VA, VG
    t1 = time.time(); LA, HA = ground_bev(raster, A, grid, dev); LG, HG = ground_bev(raster, G, grid, dev); r["bev"] = bev_cmp(LA, HA, LG, HG, grid); r["t_bev"] = round(time.time() - t1, 1)
    t1 = time.time(); PA, CA = surf_points(A, grid, 0); PG, CG = surf_points(G, grid, 0); r["surf"] = chamfer(PA, CA, PG, CG, grid); r["t_surf"] = round(time.time() - t1, 1)
    r["secs"] = round(time.time() - t0, 1); r["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(r, open(out + ".tmp", "w"), indent=1, default=float); os.replace(out + ".tmp", out)
    R, V, B, S = r["render"], r["vox"], r["bev"], r["surf"]
    print(key, arm, f"absrel {R['absrel']:.4f} acc05 {R['acc05']:.3f} oneside {R['oneside']:.3f} cls {R['cls_agree']:.3f} | vox_all {V['vox_iou_all']} miou {V['vox_miou']} | "
          f"bev {B['bev_iou_ground']} dz {B['bev_dz_med']} | cd {S['cd_all']} fs {S['fs_all']} | {r['secs']} s, {r['gpu_peak_gb']} GB", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())

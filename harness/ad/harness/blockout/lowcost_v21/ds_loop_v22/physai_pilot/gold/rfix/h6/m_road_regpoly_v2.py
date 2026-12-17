

import argparse, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union
import shapely
from shapely import STRtree
CODE = os.environ.get("ROAD45_CODE", (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/road45"))
sys.path.insert(0, CODE)
from r45_common import smooth_ref
import road_reg2 as R2
import m_road45_v5 as V5
TILE = V5.TILE

def earclip(xy):

    n = len(xy)
    if n == 3: return [(0, 1, 2)]
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    tris = []; guard = 0
    def cross(o, a, b): return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1; m = len(idx); ok = False
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = xy[i0], xy[i1], xy[i2]
            if cross(a, b, c) <= 1e-12: continue
            if any(cross(a, b, xy[j]) >= 0 and cross(b, c, xy[j]) >= 0 and cross(c, a, xy[j]) >= 0 for j in idx if j not in (i0, i1, i2)): continue
            tris.append((i0, i1, i2)); idx.pop(k); ok = True; break
        if not ok:
            tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]; idx = idx[:3]; break
    if len(idx) == 3: tris.append(tuple(idx))
    return tris

class Surf:

    def __init__(self, polys):
        T = []
        for P in polys:
            P = np.asarray(P, float)
            if len(P) >= 3: T += [P[list(t)] for t in earclip(P[:, :2])]
        T = np.array(T, float).reshape(-1, 3, 3)
        a = 0.5 * np.abs(np.cross(T[:, 1, :2] - T[:, 0, :2], T[:, 2, :2] - T[:, 0, :2])) if len(T) else np.zeros(0)
        self.T = T[a > 1e-9]; self.tree = STRtree(shapely.polygons(self.T[:, [0, 1, 2, 0], :2])) if len(self.T) else None

    def __call__(self, q):
        q = np.atleast_2d(np.asarray(q, float)); z = np.full(len(q), np.nan); dist = np.full(len(q), np.inf)
        if self.tree is None: return z, dist
        (ip, it), d = self.tree.query_nearest(shapely.points(q), return_distance=True, all_matches=True)
        A, B, C = self.T[it, 0], self.T[it, 1], self.T[it, 2]; p = q[ip]
        v0 = B[:, :2] - A[:, :2]; v1 = C[:, :2] - A[:, :2]; v2 = p - A[:, :2]; den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den; b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        w = np.clip(np.stack([1 - b1 - b2, b1, b2], 1), 0, 1); w /= w.sum(1, keepdims=True)
        zz = w[:, 0] * A[:, 2] + w[:, 1] * B[:, 2] + w[:, 2] * C[:, 2]
        z[:] = -np.inf; np.maximum.at(z, ip, zz); np.minimum.at(dist, ip, d)
        return z, dist

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--skirt", type=float, default=0.3); ap.add_argument("--clamp", type=float, default=0.5); a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); S = json.load(open(a.inp))
    GR = ("road", "terrain", "curb", "sidewalk"); isg = lambda o, cs=GR: o.get("kind") == "stuff" and o.get("category") in cs and len(o.get("poly") or []) >= 3
    road = [o for o in S["objects"] if isg(o, ("road",))]
    if not road:
        json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(dict(skip="no road"), open(f"{a.out}/regpoly.json", "w")); return
    U = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in road]).buffer(0.05).buffer(-0.05)
    cams = np.array([np.array(f["c2w"])[:3, 3] for f in S["frames"]])
    R, info = R2.regularize(U, smooth_ref(cams[:, :2], step=0.5, sigma_m=15.0, extend_m=80.0))
    s_road = Surf([o["poly"] for o in road]); s_other = Surf([o["poly"] for o in S["objects"] if isg(o, ("terrain", "curb", "sidewalk"))])
    s_old = Surf([o["poly"] for o in S["objects"] if isg(o)])

    def z_road(q):
        zr, dr = s_road(q); zo, do = s_other(q)
        grown = (dr > 0.02) & (do <= 0.02)
        return np.where(dr <= 0.02, zr, np.where(grown, np.clip(zo, zr - a.clamp, zr + a.clamp), zr))
    surf_of = lambda P3, s=None: (lambda q: Surf([P3])(q)[0])

    Bd = R.boundary; new = []; clipped = conv = 0; side = dict(n=0, max=0.0)

    def skirt(t, base):

        P = np.array(t["poly"], float); th = max(base, a.skirt)
        on = shapely.distance(Bd, shapely.points(P[:, :2])) < 0.05
        if on.any():
            st = float((P[on, 2] - z_road(P[on, :2])).max())
            if st + 0.05 > th: th = min(st + 0.05, 3.0); side["n"] += 1; side["max"] = max(side["max"], round(st, 3))
        return th

    for o in S["objects"]:
        c = o.get("category")
        if o.get("kind") == "stuff" and c == "road" and o.get("poly"):
            pg = Polygon(np.array(o["poly"])[:, :2]).buffer(0); rest = pg.difference(R); P3 = np.array(o["poly"], float); sf = surf_of(P3)
            for k, g in enumerate(getattr(rest, "geoms", [rest])):
                if g.geom_type != "Polygon" or g.is_empty or g.area < 0.2: continue
                for t_ in V5.tiles(g, f"{o['id']}_rpt{k}", "terrain", 0.3, sf):
                    t_["thickness"] = skirt(t_, 0.3); t_["provenance"] = dict(module="m_road_regpoly_v2", note="road area outside the regularized road -> terrain, z kept"); new.append(t_)
                conv += 1
            continue
        if o.get("kind") == "stuff" and c in ("terrain", "sidewalk", "curb") and o.get("poly") and len(o["poly"]) >= 3:
            P3 = np.array(o["poly"], float); pg = Polygon(P3[:, :2]).buffer(0)
            if not pg.intersects(R): new.append(o); continue
            rest = pg.difference(R); clipped += 1; sf = surf_of(P3)
            for k, g in enumerate(getattr(rest, "geoms", [rest])):
                if g.geom_type != "Polygon" or g.is_empty or g.area < 0.01: continue
                for t_ in V5.tiles(g, f"{o['id']}_rp{k}", c, o.get("thickness", 0.3), sf):
                    new.append(dict(o, id=t_["id"], poly=t_["poly"], thickness=skirt(t_, o.get("thickness", 0.3))))
            continue
        new.append(o)
    rtl = V5.tiles(R, "rp_road", "road", max(0.15, a.skirt), z_road)
    for t_ in rtl: t_["provenance"] = dict(module="m_road_regpoly_v2", note="regularized road edges (road_reg2); z = old road surface, grown part = old ground surface clamped")
    oldg = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in S["objects"] if isg(o)])
    cover = unary_union([R] + [Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in new if isg(o, ("terrain", "curb", "sidewalk"))])
    gap = oldg.difference(cover); gp = [g.buffer(0.02, join_style="mitre") for g in getattr(gap, "geoms", [gap]) if g.geom_type == "Polygon" and g.area > 0.01]
    gap = unary_union([g for g in gp if g.is_valid and g.area > 0.02]).difference(R) if gp else shapely.Polygon()
    gt = V5.tiles(gap, "rp_gap", "terrain", 0.3, lambda q: s_old(q)[0]) if not gap.is_empty else []
    out = dict(S); out["objects"] = new + rtl + gt
    s_new = Surf([o["poly"] for o in out["objects"] if isg(o)])
    f_old = lambda q: s_old(q)[0]; f_new = lambda q: s_new(q)[0]
    nm = sum(V5.carry(o, f_old, f_new) for o in out["objects"] if o.get("kind") in ("static", "dynamic"))
    log = dict(module="m_road_regpoly_v2", reg=info, road_m2_old=round(U.area, 1), road_m2_new=round(R.area, 1), road_tiles=len(rtl), terrain_clipped=clipped,
               road_to_terrain=conv, gap_tiles=len(gt), carried=nm, side_walls=side, skirt=a.skirt, clamp=a.clamp, secs=round(time.time() - t0, 1))
    json.dump(out, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/regpoly.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != "reg"}), json.dumps(info.get("edge")))

if __name__ == "__main__":
    main()

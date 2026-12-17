

import argparse, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union
import shapely
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r45_common import smooth_ref
import road_reg2 as R2
import m_road45_v5 as V5

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); S = json.load(open(a.inp))
    GR = ("road", "terrain", "curb", "sidewalk")
    road = [o for o in S["objects"] if o.get("kind") == "stuff" and o.get("category") == "road" and len(o.get("poly") or []) >= 3]
    if not road:
        json.dump(S, open(f"{a.out}/scene.json", "w")); json.dump(dict(skip="no road"), open(f"{a.out}/regpoly.json", "w")); return
    U = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in road]).buffer(0.05).buffer(-0.05)
    cams = np.array([np.array(f["c2w"])[:3, 3] for f in S["frames"]])
    R, info = R2.regularize(U, smooth_ref(cams[:, :2], step=0.5, sigma_m=15.0, extend_m=80.0))
    RV = np.array([p for o in road for p in o["poly"]], float); rt = cKDTree(RV[:, :2]); zroad = lambda q: RV[rt.query(q)[1], 2]
    told, zold = V5.old_ground_z(S); f_old = lambda q: zold[told.query(q)[1]]
    new = []; clipped = conv = 0
    for o in S["objects"]:
        c = o.get("category")
        if o.get("kind") == "stuff" and c == "road" and o.get("poly"):
            pg = Polygon(np.array(o["poly"])[:, :2]).buffer(0); rest = pg.difference(R)
            P3 = np.array(o["poly"], float); tz = cKDTree(P3[:, :2])
            for k, g in enumerate(getattr(rest, "geoms", [rest])):
                if g.geom_type != "Polygon" or g.is_empty or g.area < 0.2: continue
                for t_ in V5.tiles(g, f"{o['id']}_rpt{k}", "terrain", 0.3, lambda q, P3=P3, tz=tz: P3[tz.query(q)[1], 2]):
                    t_["provenance"] = dict(module="m_road_regpoly", note="road area outside the regularized road -> terrain, z kept"); new.append(t_)
                conv += 1
            continue
        if o.get("kind") == "stuff" and c in ("terrain", "sidewalk", "curb") and o.get("poly") and len(o["poly"]) >= 3:
            pg = Polygon(np.array(o["poly"])[:, :2]).buffer(0)
            if not pg.intersects(R): new.append(o); continue
            rest = pg.difference(R); clipped += 1
            P3 = np.array(o["poly"], float); tz = cKDTree(P3[:, :2])
            for k, g in enumerate(getattr(rest, "geoms", [rest])):
                if g.geom_type != "Polygon" or g.is_empty or g.area < 0.01: continue
                for t_ in V5.tiles(g, f"{o['id']}_rp{k}", c, o.get("thickness", 0.3), lambda q, P3=P3, tz=tz: P3[tz.query(q)[1], 2]):
                    new.append(dict(o, id=t_["id"], poly=t_["poly"]))
            continue
        new.append(o)
    rtl = V5.tiles(R, "rp_road", "road", 0.15, zroad)
    for t_ in rtl: t_["provenance"] = dict(module="m_road_regpoly", note="regularized road edges (road_reg2); z = nearest original road vertex")
    oldg = unary_union([Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in S["objects"] if o.get("kind") == "stuff" and o.get("category") in GR and len(o.get("poly") or []) >= 3])
    cover = unary_union([R] + [Polygon(np.array(o["poly"])[:, :2]).buffer(0) for o in new if o.get("kind") == "stuff" and o.get("category") in ("terrain", "curb", "sidewalk") and len(o.get("poly") or []) >= 3])
    gap = oldg.difference(cover); gp = [g.buffer(0.02, join_style="mitre") for g in getattr(gap, "geoms", [gap]) if g.geom_type == "Polygon" and g.area > 0.01]
    gap = unary_union([g for g in gp if g.is_valid and g.area > 0.02]).difference(R) if gp else shapely.Polygon()
    gt = V5.tiles(gap, "rp_gap", "terrain", 0.3, f_old) if not gap.is_empty else []
    out = dict(S); out["objects"] = new + rtl + gt
    gv = np.array([p for o in out["objects"] if o.get("kind") == "stuff" and o.get("category") in GR and o.get("poly") for p in o["poly"]], float)
    tn = cKDTree(gv[:, :2]); f_new = lambda q: gv[tn.query(q)[1], 2]
    nm = sum(V5.carry(o, f_old, f_new) for o in out["objects"] if o.get("kind") in ("static", "dynamic"))
    log = dict(module="m_road_regpoly", reg=info, road_m2_old=round(U.area, 1), road_m2_new=round(R.area, 1), road_tiles=len(rtl), terrain_clipped=clipped,
               road_to_terrain=conv, gap_tiles=len(gt), carried=nm, secs=round(time.time() - t0, 1))
    json.dump(out, open(f"{a.out}/scene.json", "w")); json.dump(log, open(f"{a.out}/regpoly.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in log.items() if k != "reg"}), json.dumps(info.get("edge")))

if __name__ == "__main__":
    main()

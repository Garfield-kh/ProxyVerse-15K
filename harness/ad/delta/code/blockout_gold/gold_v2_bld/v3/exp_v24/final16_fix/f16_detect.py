

import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f16_ground as FG
import gclib as G
import f16_post as FP

def detect(path, key):
    S = json.load(open(path)); sup = FG.Support(S); lgd = FG.LidarGround(key)
    c = dict(TRACK_FLOAT=0, STATIC_FLOAT=0, FLOAT_LARGE=0, GROUND_LIDAR=0, NO_GROUND=0, CYCLIST_GLYPH=0, BARE_ENVELOPE=0, SLANTED_PLATE=0)
    ids = {k: [] for k in c}
    items = []
    for o in S["objects"]:
        if G.is_flat_poly(o) or str(o.get("kind", "")).lower() == "stuff":
            continue
        if FG.cat(o) in FG.CYCL and o.get("lparts") and not any(str(p.get("role", "")) == "wheel" for p in o["lparts"]):
            c["CYCLIST_GLYPH"] += 1; ids["CYCLIST_GLYPH"].append(o["id"])
        if any(FP.is_twigs(p) for p in (o.get("parts") or [])):
            c["BARE_ENVELOPE"] += 1; ids["BARE_ENVELOPE"].append(o["id"])
        if FG.is_bld(o):
            continue
        if FG.track(o):
            oo = json.loads(json.dumps(o)); r = FG.land_track(oo, sup, [], lgd)
            if r and r["action"] in ("track_landed", "ground_suspect_track"):
                c["TRACK_FLOAT"] += 1; ids["TRACK_FLOAT"].append(o["id"])
            continue
        ps = FG._static_prims(o)
        if ps:
            items.append((o, ps))
    for cl in FG.clusters(items):
        mem = [items[i] for i in cl]; skip = {o["id"] for o, _ in mem}
        gaps = [FG.entity_gap(ps, sup, skip) for _, ps in mem]
        fin = [g for g, _ in gaps if g is not None]
        if not fin:
            c["NO_GROUND"] += 1; ids["NO_GROUND"].append(mem[0][0]["id"]); continue
        gap = min(fin); zmin = min(z for _, z in gaps)
        if gap <= FG.GAP:
            continue
        if any(FG.mounted(o) for o, _ in mem) and FG.touches_other([p for _, ps in mem for p in ps], sup, skip):
            continue
        c["STATIC_FLOAT"] += 1; ids["STATIC_FLOAT"].append(mem[0][0]["id"])
        if gap > FG.MAXDROP:
            c["FLOAT_LARGE"] += 1
        V = np.vstack([G.prim_vertices(p) for _, ps in mem for p in ps]); g = lgd.lg(V[:, :2].mean(0))
        if g is not None and zmin - g <= FG.LGUARD:
            c["GROUND_LIDAR"] += 1; ids["GROUND_LIDAR"].append(mem[0][0]["id"])
        if len(mem) == 1 and len(mem[0][1]) == 1 and FG.slanted_plate(mem[0][1]):
            c["SLANTED_PLATE"] += 1; ids["SLANTED_PLATE"].append(mem[0][0]["id"])

    for k in ("TRACK_NO_GROUND", "NOT_VEG", "CROWN_OVER", "THIN_SHEET", "CYCLIST_THIN"):
        c[k] = 0; ids[k] = []
    for o in S["objects"]:
        if G.is_flat_poly(o) or FG.is_bld(o) or not FG.track(o) or str(o.get("kind", "")).lower() == "human":
            continue
        r = FG.land_track(json.loads(json.dumps(o)), sup, [], lgd)
        if r and r["action"] == "no_ground":
            c["TRACK_NO_GROUND"] += 1; ids["TRACK_NO_GROUND"].append(o["id"])
        if FG.cat(o) in FG.CYCL and any(str(p.get("role", "")) == "wheel" and abs(float(p["size"][1])) < 0.10 - 1e-6 for p in (o.get("lparts") or []) if p.get("size")):
            c["CYCLIST_THIN"] += 1; ids["CYCLIST_THIN"].append(o["id"])
    pts = FP.load_pts(key)
    if pts is not None:
        for o in S["objects"]:
            if not FP.static(o) or FP.cat(o) not in FP.VEG:
                continue
            lg = []; FP.crown_cap(json.loads(json.dumps(o)), pts, lg)
            for r in lg:
                if r["action"] == "not_vegetation_removed":
                    c["NOT_VEG"] += 1; ids["NOT_VEG"].append(o["id"])
                elif r["action"].startswith("crown_") and r["action"] != "crown_kept_no_lidar_evidence":
                    c["CROWN_OVER"] += 1; ids["CROWN_OVER"].append(o["id"]); break
    lg = []; FG.thin_sheets(json.loads(json.dumps(S)), lg)
    for r in lg:
        if r.get("action") in ("thin_entity_removed", "thin_parts_removed"):
            c["THIN_SHEET"] += 1; ids["THIN_SHEET"].append(r.get("id"))
    return dict(counts=c, ids={k: v[:20] for k, v in ids.items()})

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="+"); ap.add_argument("--out", required=True); ap.add_argument("--keys", default="")
    ap.add_argument("-j", type=int, default=8)
    a = ap.parse_args()
    keys = a.keys.split(",") if a.keys else [os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(p)))) for p in a.scenes]
    from multiprocessing import Pool
    with Pool(min(a.j, len(a.scenes))) as pool:
        res = pool.starmap(detect, list(zip(a.scenes, keys)))
    out = {k: r for k, r in zip(keys, res)}
    tot = {}
    for r in res:
        for k, v in r["counts"].items():
            tot[k] = tot.get(k, 0) + v
    json.dump(dict(total=tot, scenes=out), open(a.out, "w"), indent=1)
    print(json.dumps(tot))



import argparse, collections, copy, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_common as C
import sv_vehfix as VF
import traj_replay_check as TR
GROUNDLIKE = {"road", "sidewalk", "curb", "terrain", "ground", "crosswalk", "marking", "parking", "driveway", "lane", "grass", "path",
              "road_marking", "puddle", "manhole"}
CODE_VERSION = "sv_vehobst_v25a"

def obstacles(S):
    out = []
    for o in S["objects"]:
        c = C.cat(o)
        if c in GROUNDLIKE or C.is_block_obj(o) or C.is_vehicle_obj(o) or C.is_rider_obj(o) or o.get("kind") in ("human", "dynamic"):
            continue
        VEGC = ("tree", "palm", "vegetation")
        if any(t in c for t in VEGC):

            tp = [p for p in (o.get("parts") or []) if "center" in p and (p.get("role") == "trunk" or (
                p.get("shape") == "cyl" and int(p.get("axis", 2)) == 2 and p["size"][2] >= 1.5 * max(p["size"][0], p["size"][1])))]
            sl = [(p.get("shape", "box"), np.asarray(p["center"], float), np.asarray(p["R"], float), np.asarray(p["size"], float), p.get("axis")) for p in tp]
            if not o.get("parts") and o.get("boxes") and C.is_static_box(o):

                b = o["boxes"][0]; sz = np.abs(np.asarray(b["size"], float)); cc = np.asarray(b["center"], float); H = sz[2]
                if H >= 4:
                    r = max(0.12, 0.05 * min(sz[0], sz[1]))
                    sl = [("cyl", np.array([cc[0], cc[1], cc[2] - H / 2 + 0.2 * H]), np.eye(3), np.array([2 * r, 2 * r, 0.4 * H]), 2)]
        else:
            try:
                sl = TR.solids(o)
            except Exception:
                continue
        if not sl:
            continue
        bbs = [TR.s_aabb(s) for s in sl]
        out.append(dict(o=o, id=o["id"], cat=c, S=sl, sbb=bbs, lo=np.min([b[0] for b in bbs], 0), hi=np.max([b[1] for b in bbs], 0)))
    return out

def veh_obst_hits(S, only_added=False):
    obs = obstacles(S); res = []
    for v in S["objects"]:
        if not VF.is_veh(v) or (only_added and not v.get("sv_add")):
            continue
        for f in (VF.frames_of(v) or [-1])[::2]:
            G = VF.geom(v, f)
            if not G:
                continue
            lo, hi = VF.gaabb(G); vol = VF.gvol(G)
            for ob in obs:
                if np.any(ob["lo"] > hi) or np.any(ob["hi"] < lo):
                    continue
                ov = 0.0
                for (c, R, s) in G:
                    X = c + (VF.grid() * s) @ R.T; m = np.zeros(len(X), bool)
                    for sl in ob["S"]:
                        m |= TR.inside(sl, X)
                    ov += float(np.prod(s)) * float(m.mean())
                if C.viol(ov, vol):
                    res.append(dict(veh=v["id"], added=bool(v.get("sv_add")), obst=ob["id"], obst_cat=ob["cat"], frame=f, ov_m3=round(ov, 3),
                                    prism="poly" in ob["o"]))

    best = {}
    for r in res:
        k = (r["veh"], r["obst"])
        if k not in best or r["ov_m3"] > best[k]["ov_m3"]:
            best[k] = dict(r, n_frames=0)
        best[k]["n_frames"] += 1
    return list(best.values())

def shift(o, d):
    o2 = copy.deepcopy(o)
    for p in o2.get("parts") or []:
        if "center" in p:
            p["center"] = (np.asarray(p["center"], float) + d).tolist()
    for b in o2.get("boxes") or []:
        b["center"] = (np.asarray(b["center"], float) + d).tolist()
    if "poly" in o2:
        o2["poly"] = [[v[0] + d[0], v[1] + d[1]] + list(v[2:]) for v in o2["poly"]]
    o2["sv_vehobst"] = dict(version=CODE_VERSION, shift=[float(d[0]), float(d[1])])
    return o2

def detect(S):
    h = veh_obst_hits(S)
    return dict(VEH_OBST_pairs=len(h), VEH_OBST_added=sum(1 for x in h if x["added"]),
                by_cat=dict(collections.Counter(x["obst_cat"] for x in h)), hits=h)

def fix(S, key):
    import f16_traj as FT
    t0 = time.time(); d0 = detect(S); S1 = copy.deepcopy(S); log = []
    hit_added = [x for x in d0["hits"] if x["added"] and x["prism"]]

    trunk_hits = collections.defaultdict(set)
    for x in d0["hits"]:
        if any(t in x["obst_cat"] for t in ("tree", "palm", "vegetation")):
            trunk_hits[x["obst"]].add(x["veh"])
    n_tree = 0
    if trunk_hits:
        O1 = {o["id"]: o for o in S1["objects"]}
        for tid, vids in trunk_hits.items():
            t = O1[tid]; ok = None
            for r in np.arange(0.1, 1.51, 0.1):
                for ang in np.arange(0, 2 * np.pi, np.pi / 4):
                    d = np.array([r * np.cos(ang), r * np.sin(ang), 0.0]); t2 = shift(t, d)
                    S1["objects"] = [t2 if o is t else o for o in S1["objects"]]
                    hh = [x for x in veh_obst_hits(dict(S1, objects=[o for o in S1["objects"] if o is t2 or VF.is_veh(o)])) if x["obst"] == tid]
                    S1["objects"] = [t if o is t2 else o for o in S1["objects"]]
                    if not hh:
                        ok = (d, t2); break
                if ok:
                    break
            if ok:
                S1["objects"] = [ok[1] if o is t else o for o in S1["objects"]]; n_tree += 1
                log.append(dict(step="tree_yield_vehicle", id=tid, shift=[round(float(v), 2) for v in ok[0][:2]], vehicles=sorted(vids)[:5]))
            else:
                log.append(dict(step="tree_yield_vehicle", id=tid, result="kept_no_shift", vehicles=sorted(vids)[:5]))
    if not hit_added and not n_tree:
        return S1, dict(summary=dict(key=key, code=CODE_VERSION, before=d0["VEH_OBST_pairs"], before_added=d0["VEH_OBST_added"],
                                     after=d0["VEH_OBST_pairs"], changed=False, secs=round(time.time() - t0, 1)), log=log)
    ids = {x["veh"] for x in hit_added}; B = []
    for o in S1["objects"]:
        if o["id"] in ids:
            for b in o["boxes"]:
                B.append((b.get("frame", -1), "sv:" + str(o["id"]), "vehicle", np.asarray(b["center"], float), np.asarray(b["R"], float),
                          np.abs(np.asarray(b["size"], float))))
    rep = FT.fix_barriers(S1, FT.pack(B, 0.0), FT.load_sem(key), log) if B else dict(n_cut=0, n_observed=0, n_removed=0)
    d1 = detect(S1)
    return S1, dict(summary=dict(key=key, code=CODE_VERSION, before=d0["VEH_OBST_pairs"], before_added=d0["VEH_OBST_added"], after=d1["VEH_OBST_pairs"],
                                 after_added=d1["VEH_OBST_added"], barrier=rep, changed=rep["n_cut"] > 0 or n_tree > 0, trees_moved=n_tree, by_cat_before=d0["by_cat"],
                                 by_cat_after=d1["by_cat"], secs=round(time.time() - t0, 1)), log=log, hits_after=d1["hits"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", default="")
    a = ap.parse_args(); S = json.load(open(a.inp))
    if not a.out:
        d = detect(S); print(a.key, json.dumps({k: v for k, v in d.items() if k != "hits"}))
        for h in d["hits"][:20]:
            print("  ", h)
    else:
        S2, lg = fix(S, a.key); json.dump(S2, open(a.out, "w")); C.jdump(lg, os.path.splitext(a.out)[0] + "_vehobst.json"); print(json.dumps(lg["summary"]))

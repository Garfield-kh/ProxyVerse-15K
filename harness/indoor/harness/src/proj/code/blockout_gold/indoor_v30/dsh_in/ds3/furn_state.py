#!/usr/bin/env python
"""furn_state.py (ds3): is this piece of furniture in THIS recording, and where. Evidence = this recording's sensor rays (MPS semidense depth + GT cameras).
 Per ray through an object's box: hit (measurement on the box, not already explained by wall/floor), thru (measurement clearly BEHIND the box = the space was empty), front (measurement in front = occluded = unknown).
 Occluded or never-seen never counts as absent. Verdict: present / absent / mixed / unknown.
 python furn_state.py KEY SCENE --out OUT.json [--pool home.json,gold2.json,...] [--t0 0 --t1 1e9] [--step 2]
 --pool: other scenes of the same home; objects not already in SCENE become candidates (moved / missing here)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys, os, json, re, glob, argparse
import numpy as np, cv2, torch
P = (V2B_PROJ); GOLD = f"{P}/data/indoor_v30/gold"
STRUCT = re.compile(r"wall|floor|ceiling|ground|column|partition|stair|step|beam|roof|person|human|hand|door|window|rug|carpet|mat\b|curtain|blanket|towel|pillow|cushion|picture|mirror|poster|painting|frame|outlet|switch|vent|baseboard", re.I)
WALLS = re.compile(r"wall|floor|ceiling|ground|column|partition|stair|step|beam|roof", re.I)
def boxes_of(o):
    """[(c,h,R)] static boxes of an object; parts win when they carry geometry"""
    out = []
    for b in (o.get("parts") if any(isinstance(p, dict) and "center" in p for p in o.get("parts") or []) else o.get("boxes")) or []:
        if not isinstance(b, dict) or "center" not in b or "size" not in b: continue
        if b.get("frame", -1) not in (-1, None): continue
        R = np.asarray(b.get("R") or np.eye(3), float)
        if R.shape != (3, 3): R = np.eye(3)
        out.append((np.asarray(b["center"], float), np.abs(np.asarray(b["size"], float)) / 2, R))
    if not out:
        for b in o.get("boxes") or []:   # animated: first pose only
            if "center" in b and "size" in b:
                out.append((np.asarray(b["center"], float), np.abs(np.asarray(b["size"], float)) / 2, np.asarray(b.get("R") or np.eye(3), float))); break
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("scene"); ap.add_argument("--out", required=True); ap.add_argument("--pool", default=""); ap.add_argument("--t0", type=float, default=0); ap.add_argument("--t1", type=float, default=1e9); ap.add_argument("--step", type=int, default=2); ap.add_argument("--pkg", default=None); ap.add_argument("--maxr", type=int, default=9000); ap.add_argument("--only", default=""); ap.add_argument("--struct", type=int, default=1)
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    pk = a.pkg or f"{GOLD}/_pkgs/{a.key}"; cam = json.load(open(f"{pk}/materials/cameras.json")); si = {}
    try: si = json.load(open(f"{pk}/materials/SCENE_INFO.json"))
    except Exception: pass
    unit = float((cam.get("sensor_depth") or {}).get("unit_per_step", 0.001)) if isinstance(cam.get("sensor_depth"), dict) else 0.001
    T = None
    if isinstance(si.get("world_transform"), list): T = np.asarray(si["world_transform"], float)
    fr = [f for f in cam["frames"] if a.t0 <= f.get("t", 0) <= a.t1 and os.path.exists(f"{pk}/materials/sensor_depth/{int(f['frame']):05d}.png")][::a.step]
    sc = json.load(open(a.scene)); objs = [dict(o, _src="scene") for o in sc["objects"] if o.get("kind") != "human"]
    # candidates from the pool: same category, nothing of it within 0.4 m in the scene
    def ctr(o):
        b = boxes_of(o); return np.mean([x[0] for x in b], 0) if b else None
    have = [(str(o.get("category")), ctr(o)) for o in objs if not STRUCT.search(str(o.get("category")))]
    cand = []
    for pf in [x for x in a.pool.split(",") if x]:
        for o in json.load(open(pf)).get("objects", []):
            c = str(o.get("category")); m = ctr(o)
            if o.get("kind") == "human" or STRUCT.search(c) or m is None: continue
            if any(np.linalg.norm(m - h[1]) < .4 for h in have + [(x.get("category"), ctr(x)) for x in cand] if h[1] is not None): continue
            cand.append(dict(o, _src=os.path.basename(pf)[:-5]))
    allo = objs + cand; Bc, Bh, BR, Bo = [], [], [], []; wall = []
    for i, o in enumerate(allo):
        for c, h, R in boxes_of(o): Bc.append(c); Bh.append(h); BR.append(R); Bo.append(i)
    Bc = torch.tensor(np.array(Bc), device=dev, dtype=torch.float32); Bh = torch.tensor(np.array(Bh), device=dev, dtype=torch.float32); BR = torch.tensor(np.array(BR), device=dev, dtype=torch.float32); Bo_t = torch.tensor(Bo, device=dev)
    nS = len(objs); isw = torch.tensor([bool(WALLS.search(str(allo[i].get("category")))) and i < nS for i in Bo], device=dev)
    ev_ids = [i for i, o in enumerate(allo) if (not STRUCT.search(str(o.get("category"))) or (a.struct and i < nS and WALLS.search(str(o.get("category"))))) and boxes_of(o)]
    if a.only: ev_ids = [i for i in ev_ids if re.search(a.only, str(allo[i].get("id")) + " " + str(allo[i].get("category")))]
    A = {i: dict(hit=0, thru=0, front=0, fh=[], ft=[], fv=[]) for i in ev_ids}
    box_of_obj = {i: torch.tensor([k for k, b in enumerate(Bo) if b == i], device=dev) for i in ev_ids}
    rng = np.random.default_rng(0)
    for f in fr:
        d = cv2.imread(f"{pk}/materials/sensor_depth/{int(f['frame']):05d}.png", -1)
        if d is None: continue
        s = d.astype(np.float32) * unit; ys, xs = np.nonzero((s > .15) & (s < 12))
        if len(ys) < 50: continue
        if len(ys) > a.maxr: k = rng.choice(len(ys), a.maxr, replace=False); ys, xs = ys[k], xs[k]
        K = np.asarray(f["K"], float); c2w = np.asarray(f["c2w"], float); sv = torch.tensor(s[ys, xs], device=dev)
        rd = np.c_[(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones(len(xs))] @ c2w[:3, :3].T
        rd = torch.tensor(rd, device=dev, dtype=torch.float32); o = torch.tensor(c2w[:3, 3], device=dev, dtype=torch.float32)
        # box frame: local = R^T (x-c)
        ol = torch.einsum("mji,mj->mi", BR, o[None] - Bc)            # M,3
        dl = torch.einsum("mji,nj->nmi", BR, rd)                      # N,M,3
        dl = torch.where(dl.abs() < 1e-6, torch.full_like(dl, 1e-6), dl)
        def slab(h):
            t1 = (-h[None] - ol[None]) / dl; t2 = (h[None] - ol[None]) / dl
            return torch.minimum(t1, t2).amax(-1), torch.maximum(t1, t2).amin(-1)
        tin, tout = slab(Bh + .02); ok = (tout > tin) & (tout > .05)
        sh = (Bh - .03).clamp_min(.01); tin2, tout2 = slab(sh); ok2 = (tout2 > tin2) & (tout2 > .05)
        tol = (.03 * sv).clamp_min(.07)[:, None]
        if isw.any():
            ts = torch.where(ok[:, isw], tin[:, isw].clamp_min(.05), torch.full_like(tin[:, isw], 1e9)).amin(1)
            expl = (sv - ts).abs() < tol[:, 0]
        else: expl = torch.zeros_like(sv, dtype=torch.bool)
        isS = torch.tensor([b < nS for b in Bo], device=dev)
        tall = torch.where(ok[:, isS], tin[:, isS].clamp_min(.05), torch.full_like(tin[:, isS], 1e9)).amin(1); expl2 = (sv - tall).abs() < tol[:, 0]
        fv = int(f["frame"]); tt = round(float(f.get("t", 0)), 1)
        for i in ev_ids:
            b = box_of_obj[i]; m = ok[:, b]
            if not m.any(): continue
            ti = torch.where(m, tin[:, b], torch.full_like(tin[:, b], 1e9)).amin(1).clamp_min(.05); to = torch.where(m, tout[:, b], torch.full_like(tin[:, b], -1e9)).amax(1); any_ = m.any(1)
            hit = any_ & (sv >= ti - tol[:, 0]) & (sv <= to + tol[:, 0]) & ~expl
            front = any_ & (sv < ti - tol[:, 0])
            m2 = ok2[:, b]; to2 = torch.where(m2, tout2[:, b], torch.full_like(tin[:, b], -1e9)).amax(1)
            thru = m2.any(1) & (sv > to2 + tol[:, 0] + .03)
            nh, nt, nf = int(hit.sum()), int(thru.sum()), int(front.sum())
            r = A[i]; r["hit"] += nh; r["thru"] += nt; r["front"] += nf
            if i >= nS: r["new"] = r.get("new", 0) + int((hit & ~expl2).sum())
            if nh + nt >= 4: r["fv"].append(tt)
            if nh >= 3: r["fh"].append(tt)
            if nt >= max(4, .25 * (nh + nt)): r["ft"].append(tt)
    rows = []
    for i in ev_ids:
        r = A[i]; o = allo[i]; tot = r["hit"] + r["thru"]; ratio = r["thru"] / tot if tot else 0
        if tot < 10 or len(r["fv"]) < 2: v = "unknown"
        elif ratio >= .6 and len(r["ft"]) >= 3: v = "absent"
        elif ratio <= .3 and len(r["fh"]) >= 2: v = "present"
        else: v = "mixed"
        b = boxes_of(o); c = np.mean([x[0] for x in b], 0)
        rows.append(dict(id=o.get("id"), cat=o.get("category"), src=o["_src"], struct=bool(WALLS.search(str(o.get("category")))), verdict=v, new=r.get("new"), size=[round(float(x), 2) for x in (np.max([q[0] + np.abs(q[2]) @ q[1] for q in b], 0) - np.min([q[0] - np.abs(q[2]) @ q[1] for q in b], 0))], hit=r["hit"], thru=r["thru"], front=r["front"], ratio=round(ratio, 2), n_hit_f=len(r["fh"]), n_thru_f=len(r["ft"]), n_vis_f=len(r["fv"]), t_hit=[r["fh"][0], r["fh"][-1]] if r["fh"] else None, t_thru=[r["ft"][0], r["ft"][-1]] if r["ft"] else None, c=[round(float(x), 2) for x in c]))
    json.dump(dict(key=a.key, n_frames=len(fr), rows=rows), open(a.out, "w"), indent=0, ensure_ascii=False)
    import collections
    print(a.key, "frames", len(fr), "objs", len(objs), "cands", len(cand), collections.Counter((r["src"] == "scene", r["verdict"]) for r in rows))
main()

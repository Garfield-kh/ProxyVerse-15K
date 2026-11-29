#!/usr/bin/env python3
"""Driving export: --regularize 1 turns the head D building footprint into oriented rectangles, --ground_dir gives the head C road cells;
--regularize 0 keeps the cell polygons. Only buildings come from head D; A wall / fence boxes are kept; polygons along cell edges.
prediction -> scene json with head D structures. Input: scene_tracks.json of the A / B export (post/stitch.py stitch) + the head D dump of infer/bev_eval.py (--dump 1).
Rule (A vs D): objects of A whose category is a structure class (building, wall, retaining_wall, fence, guardrail, railing, handrail, rail, hedge) are DROPPED and replaced by the entities of D
  (--keep_a 1 keeps A's boxes and adds D with ids bev*, for comparison).
Rule (merging D across clips; simplest workable, constants not tuned): one world grid per segment (cell = the domain's BEV cell). Every clip votes: a world cell is "covered" by a clip when it
  lies inside that clip's BEV grid, and gets a vote for class c when the clip's P(c) > 0.5 there (clip cells are mapped to the world with the clip's common->world transform, 2 x 2 sub-samples
  per cell). A cell is kept for the class with most votes when votes >= min(2, covering clips) and votes / covering clips >= 0.3. Base z and height = vote-weighted means (world z = common z
  moved by the clip's vertical offset). Connected components (8-neighbourhood, >= 4 cells) -> polygon (approxPolyDP 1 cell) -> extruded entity: poly [[x, y, z0], ..] + height (the convention
  of the reference scenes), kind static. No instance splitting beyond connectivity, no smoothing.
usage: python -B post/export_outdoor.py --dump <evald dir>/dump --tracks <stitch dir (…/val/sm3)> --keys k1,k2 --out <dir>      output <out>/<key>/scene_r41.json (+ <out>/<key>/bev_world.jpg top view)"""
import argparse, json, os, sys
sys.dont_write_bytecode = True
import numpy as np, cv2
import proxyverse_v2p.models.bev_head as BV, proxyverse_v2p.data.bev_label as BL
STRUCT = {"building"}          # only buildings are replaced by head D (was: every structure class of BL.CMAP)
D_EXPORT = ("building",)


def cell_poly(mk, eps=0.75):
    """outer boundary of a cell mask as a polygon along the cell edges, in cell-edge units (row, col); area > 0 always"""
    m = np.pad(mk.astype(bool), 1); nxt = {}
    for i, j in zip(*np.nonzero(m)):
        if not m[i - 1, j]: nxt.setdefault((i, j + 1), []).append((i, j))
        if not m[i, j - 1]: nxt.setdefault((i, j), []).append((i + 1, j))
        if not m[i + 1, j]: nxt.setdefault((i + 1, j), []).append((i + 1, j + 1))
        if not m[i, j + 1]: nxt.setdefault((i + 1, j + 1), []).append((i, j + 1))
    area = lambda p: 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))); best = None
    while nxt:
        s0 = next(iter(nxt)); loop = [s0]; cur = s0
        while True:
            lst = nxt[cur]; nx_ = lst.pop(); 
            if not lst: del nxt[cur]
            if nx_ == s0: break
            loop.append(nx_); cur = nx_
        p = np.array(loop, float) - 1.0
        if best is None or area(p) > area(best): best = p
    d1 = best - np.roll(best, 1, 0); d2 = np.roll(best, -1, 0) - best; turn = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) > 1e-9; ex = best[turn] if turn.sum() >= 3 else best
    ap = cv2.approxPolyDP(ex.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2).astype(float)
    if len(ap) < 3 or not (0.7 * area(ex) <= area(ap) <= 1.3 * area(ex)): ap = ex
    assert len(ap) >= 3 and area(ap) > 0, (len(ap), area(ap)); return ap


def cut_at_boundary(on, bd, min_cells):
    """8-connected components of `on`, each cut at the boundary cells bd -> (number of labels + 1, label image); every cell of `on` keeps a label"""
    n0, lab0 = cv2.connectedComponents(on.astype(np.uint8), connectivity=8); ns, seed = cv2.connectedComponents((on & ~bd).astype(np.uint8), connectivity=8)
    cnt = np.bincount(seed.ravel(), minlength=ns); cnt[0] = 0; seed = np.where(cnt[seed] >= min_cells, seed, 0)
    res = np.zeros(on.shape, np.int32); nxt = 1; ker = np.ones((3, 3), np.uint8)
    for k in range(1, n0):
        mk = lab0 == k; ids = np.unique(seed[mk]); ids = ids[ids > 0]
        if len(ids) <= 1:
            res[mk] = nxt; nxt += 1; continue
        cur = np.zeros(on.shape, np.float32)
        for j, i in enumerate(ids): cur[mk & (seed == i)] = nxt + j
        nxt += len(ids)
        while True:
            todo = mk & (cur == 0)
            if not todo.any(): break
            g = cv2.dilate(cur, ker); new = todo & (g > 0); assert new.any(), "component cell not reachable from a seed"
            cur[new] = g[new]
        res[mk] = cur[mk].astype(np.int32)
    return nxt, res


def merge(z, min_cells=4, frac=0.3, cut=True, reg=None):
    dom = str(z["dom"]); g = BV.GRIDS[dom]; res = g["res"]; H, W = BV.grid_hw(dom); n = len(z["prob"])
    sub = (np.array([0.25, 0.75])[:, None] + np.arange(H)[None]).T.reshape(-1)          # 2 sub-samples per cell and axis
    xs = g["x0"] + (np.repeat(np.arange(H), 2) + np.tile([0.25, 0.75], H)) * res; ys = g["y0"] + (np.repeat(np.arange(W), 2) + np.tile([0.25, 0.75], W)) * res
    X, Y = np.meshgrid(xs, ys, indexing="ij"); pc = np.stack([X.ravel(), Y.ravel()], 1); ii = np.repeat(np.arange(H), 2); jj = np.repeat(np.arange(W), 2); I, Jn = np.meshgrid(ii, jj, indexing="ij"); I = I.ravel(); Jn = Jn.ravel()
    PW = []
    for k in range(n):
        Tw = z["Tw2m"][k]; R = Tw[:2, :2]; t = Tw[:2, 3]; PW.append((pc - t) @ R)          # world = R^T (common - t)
    allp = np.concatenate(PW); x0, y0 = np.floor(allp.min(0) / res) * res; nx, ny = (np.ceil((allp.max(0) - [x0, y0]) / res) + 1).astype(int)
    votes = np.zeros((3, nx, ny), np.int32); bvote = np.zeros((nx, ny), np.int32); cover = np.zeros((nx, ny), np.int32); zs = np.zeros((nx, ny)); hs = np.zeros((nx, ny)); ws = np.zeros((nx, ny))
    for k in range(n):
        a = np.floor((PW[k][:, 0] - x0) / res).astype(int); b = np.floor((PW[k][:, 1] - y0) / res).astype(int); cov = np.zeros((nx, ny), bool); cov[a, b] = True; cover += cov
        pr = z["prob"][k].astype(np.float32) / 255; zb = z["zb"][k].astype(np.float32) - z["Tw2m"][k][2, 3]; hh = z["h"][k].astype(np.float32)
        if pr.shape[0] > 3:
            onb = pr[3][I, Jn] > 0.5; vb = np.zeros((nx, ny), bool); vb[a[onb], b[onb]] = True; bvote += vb
        for c in range(3):
            on = pr[c][I, Jn] > 0.5; v = np.zeros((nx, ny), bool); v[a[on], b[on]] = True; votes[c] += v
        on = pr[:3].max(0)[I, Jn] > 0.5; m = np.zeros((nx, ny), bool); m[a[on], b[on]] = True; zz = np.zeros((nx, ny)); h2 = np.zeros((nx, ny)); zz[a[on], b[on]] = zb[I, Jn][on]; h2[a[on], b[on]] = hh[I, Jn][on]
        zs += zz * m; hs += h2 * m; ws += m
    best = votes.argmax(0); vm = votes.max(0); keep = (vm >= np.minimum(2, np.maximum(cover, 1))) & (vm >= frac * np.maximum(cover, 1)) & (cover > 0); ents = []
    zmean = zs / np.maximum(ws, 1); hmean = hs / np.maximum(ws, 1)
    cm_ = np.maximum(cover, 1); bd = (bvote >= np.minimum(2, cm_)) & (bvote >= frac * cm_) & (cover > 0); ncut = [0, 0]
    for c in range(3):
        on = keep & (best == c); ncomp, lab = cv2.connectedComponents(on.astype(np.uint8), connectivity=8)
        if reg is not None and BV.SCLS[c] == "building":
            raise SystemExit("--regularize 1 is not part of this release (all reported results use --regularize 0)")
            e_, reg["stats"] = RG.regularize(on, bd, zmean, hmean, ws, vm, cover, float(x0), float(y0), res, reg)
            for e in e_: e.update(cls=c, category=BV.SCLS[c])
            ents += e_; print("r49 regularize:", json.dumps({k: v for k, v in reg["stats"].items() if k != "par"}), flush=True); continue
        if cut and BV.SCLS[c] == "building":
            ncut[0] = ncomp - 1; ncomp, lab = cut_at_boundary(on, bd, min_cells); ncut[1] = ncomp - 1; assert bool(((lab > 0) == on).all())
            print("r45 boundary cut: building components", ncut[0], "->", ncut[1], "| voted boundary cells on buildings", int((on & bd).sum()), "of", int(on.sum()), flush=True)
        for k in range(1, ncomp):
            mk = lab == k
            if mk.sum() < min_cells: continue
            ap = cell_poly(mk); xy = np.stack([x0 + ap[:, 0] * res, y0 + ap[:, 1] * res], 1); w = ws[mk] > 0; z0 = float(np.median(zmean[mk][w])) if w.any() else 0.0; h = float(np.median(hmean[mk][w])) if w.any() else 3.0
            ents.append(dict(cls=c, category=BV.SCLS[c], xy=xy, z0=z0, h=max(h, 0.2), cells=int(mk.sum()), votes=float(vm[mk].mean()), cover=float(cover[mk].mean())))
    return ents, dict(x0=float(x0), y0=float(y0), res=res, nx=int(nx), ny=int(ny), clips=n), (votes, cover, keep, best)


def top_view(ents, grid, aux, tracks, path):
    votes, cover, keep, best = aux; im = np.zeros((grid["nx"], grid["ny"], 3), np.uint8); im[cover > 0] = (70, 70, 70)
    for c, col in enumerate(((60, 200, 240), (240, 160, 60), (80, 220, 80))): im[keep & (best == c)] = col
    f = max(1, int(np.ceil(700 / max(im.shape[:2])))); im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST); toij = lambda xy: np.stack([(xy[:, 1] - grid["y0"]) / grid["res"] * f, (xy[:, 0] - grid["x0"]) / grid["res"] * f], 1).astype(np.int32)
    for e in ents: cv2.polylines(im, [toij(e["xy"])], True, (255, 255, 255), 1, cv2.LINE_AA)
    cam = np.array([fr["c2w"] for fr in tracks["frames"]])[:, :2, 3]; cv2.polylines(im, [toij(cam)], False, (0, 0, 255), 2, cv2.LINE_AA)
    q = 85
    while True:
        cv2.imwrite(path, im, [cv2.IMWRITE_JPEG_QUALITY, q])
        if os.path.getsize(path) < 150000 or q <= 35: break
        q -= 10


def reg_args(a, key, sc):
    """inputs of the regularisation: camera path of the segment (world xy) and the road triangles of head C"""
    tris = []; gp = os.path.join(a.ground_dir, key, "ground_r23.json") if a.ground_dir else ""
    if gp and os.path.isfile(gp): tris = [np.array(o["poly"], float)[:, :2] for o in json.load(open(gp))["objects"] if o.get("category") == "road" and o.get("poly")]
    print("r49 road triangles", len(tris), gp, flush=True); return dict(traj=np.array([fr["c2w"] for fr in sc["frames"]], float)[:, :2, 3], road_tris=tris, par=json.loads(a.reg_par) if a.reg_par else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dump", required=True); ap.add_argument("--tracks", required=True); ap.add_argument("--keys", required=True); ap.add_argument("--out", required=True); ap.add_argument("--keep_a", type=int, default=0); ap.add_argument("--bnd_cut", type=int, default=1, help="r45: 1 = cut building components at the predicted boundary, 0 = export_r41"); ap.add_argument("--regularize", type=int, default=0, help="r49: 1 = buildings as oriented rectangles (regular_r49.py)"); ap.add_argument("--ground_dir", default=""); ap.add_argument("--reg_par", default="", help="r49: json dict overriding regular_r49.PAR")
    a = ap.parse_args()
    for key in a.keys.split(","):
        z = np.load(os.path.join(a.dump, key + ".npz")); sc = json.load(open(os.path.join(a.tracks, key, "scene_tracks.json"))); reg = reg_args(a, key, sc) if a.regularize else None; ents, grid, aux = merge(z, cut=bool(a.bnd_cut), reg=reg); n_all = len(ents); ents = [e for e in ents if e["category"] in D_EXPORT]
        na = len(sc["objects"]); dropped = [o for o in sc["objects"] if o.get("category") in STRUCT]
        if not a.keep_a: sc["objects"] = [o for o in sc["objects"] if o.get("category") not in STRUCT]
        for k, e in enumerate(ents):
            sc["objects"].append(dict(id="bev%05d" % k, category=e["category"], merged_class=e["category"], kind="static", static_whole_segment=True, source="head_D_r41",
                                      poly=[[float(x), float(y), e["z0"]] for x, y in e["xy"]], height=e["h"], z0=e["z0"], z1=e["z0"] + e["h"], cells=e["cells"], mean_votes=e["votes"], mean_covering_clips=e["cover"]))
        sc["structures_r39"] = dict(rule="r41: A building boxes dropped and replaced by head D buildings; A wall / fence-like boxes kept; D wall / fence entities not exported (%d merged D entities of all classes)" % n_all if not a.keep_a else "A kept, head D entities added", grid=grid, a_objects=na, a_structure_objects_dropped=0 if a.keep_a else len(dropped),
                                    a_structure_objects=len(dropped), d_entities=len(ents), d_by_class={c: sum(1 for e in ents if e["category"] == c) for c in BV.SCLS}, dom=str(z["dom"]))
        if reg is not None: sc["regularize_r49"] = reg["stats"]
        od = os.path.join(a.out, key); os.makedirs(od, exist_ok=True); json.dump(sc, open(os.path.join(od, "scene_r41.json"), "w")); top_view(ents, grid, aux, sc, os.path.join(od, "bev_world.jpg"))
        print(key, json.dumps(sc["structures_r39"]), "objects now", len(sc["objects"]), flush=True)
    print("EXPORT_DONE")



import argparse, json, os, sys
import numpy as np
RE = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/registry_eval3')
RL = E2 = None
VEGC = {"tree", "palm tree", "palm", "vegetation", "shrub", "bush", "hedge", "plant"}
TARGET = 0.40; THR = 0.5; VMIN = 0.05; VERT = 0.985; DMAX = 4.0

def comp_lifts(ctx, Z, grid):

    P, comp = ctx.P, ctx.comp
    if not len(P):
        return []
    C = np.array([p["c"] for p in P]); H = np.array([np.abs(p["R"]) @ p["e"] for p in P])
    zmin = C[:, 2] - H[:, 2]; vol = np.array([8 * np.prod(p["e"]) for p in P]); objs = ctx.objs; out = []
    for r in np.unique(comp):
        ks = np.nonzero(comp == r)[0]
        if float(grid.d(C[ks, :2]).min()) > 100:
            continue
        cats = {str(objs[P[k]["oid"]].get("category", "")) for k in ks}
        if all(E2.WHITE_RE.search(c) for c in cats):
            continue
        k0 = ks[np.argmin(zmin[ks])]; cx, cy = C[k0, :2]; hx, hy = H[k0, :2]
        g = float(np.max(E2.gh_at(Z, grid, np.array([[cx, cy], [cx - hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy], [cx + hx, cy - hy]]))))
        out.append(dict(lift=float(zmin[k0] - g), vol=float(vol[ks].sum()), o0=int(P[k0]["oid"]), oids=sorted({int(P[k]["oid"]) for k in ks})))
    return out

def part_bottom(p):
    R = np.asarray(p.get("R", np.eye(3)), float); s = np.abs(np.asarray(p["size"], float))
    return float(p["center"][2] - 0.5 * np.abs(R[2, :]) @ s)

def stretch_or_none(o, d):

    if o.get("poly") is not None and o.get("height"):
        P = np.asarray(json.loads(o["poly"]) if isinstance(o["poly"], str) else o["poly"], float)
        if P.ndim == 2 and P.shape[1] >= 3:
            P[:, 2] -= d; o["poly"] = P.tolist(); o["height"] = float(o["height"]) + d
            return "prism"
    ps = [p for p in o.get("parts") or [] if "center" in p and "size" in p]
    if not ps:
        return None
    lo = min(ps, key=part_bottom)
    if str(lo.get("shape", "box")) not in ("box", "cyl", "cylinder"):
        return None
    if str(o.get("category", "")).lower() in VEGC and not (str(lo.get("shape", "")) in ("cyl", "cylinder") or lo.get("role") == "trunk"):
        return None
    R = np.asarray(lo.get("R", np.eye(3)), float); j = int(np.argmax(np.abs(R[2, :])))
    if abs(R[2, j]) < VERT:
        return None
    s = list(lo["size"]); s[j] = abs(float(s[j])) + d; lo["size"] = s
    lo["center"] = [lo["center"][0], lo["center"][1], lo["center"][2] - d / 2]
    return "stretch"

def shift(o, d):
    for p in o.get("parts") or []:
        if "center" in p:
            p["center"] = [p["center"][0], p["center"][1], p["center"][2] - d]
    if o.get("poly") is not None and o.get("height"):
        P = np.asarray(json.loads(o["poly"]) if isinstance(o["poly"], str) else o["poly"], float); P[:, 2] -= d; o["poly"] = P.tolist()
    for b in o.get("boxes") or []:
        if b.get("frame", -1) == -1:
            b["center"] = [b["center"][0], b["center"][1], b["center"][2] - d]

def ds_ground_map(key, grid, g2_gnd_hit, g2_gnd_h):

    from scipy import ndimage
    import cv2
    sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/modules"))
    import m_ground_z as MZ
    W_, H_ = grid.W, grid.H; Z = np.full((H_, W_), np.nan, np.float32); src = "ds_bev"
    G = getattr(MZ.LG(key), "X", None)
    if G is not None and len(G):
        G = np.asarray(G, float)[:, :3]; BEV = E2.BEV
        ij = np.floor((G[:, :2] - grid.lo) / 1.0).astype(int)
        Wc, Hc = int(np.ceil(W_ * BEV)), int(np.ceil(H_ * BEV)); ok = (ij[:, 0] >= 0) & (ij[:, 0] < Wc) & (ij[:, 1] >= 0) & (ij[:, 1] < Hc)
        ij, z = ij[ok], G[ok, 2]; lin = ij[:, 1] * Wc + ij[:, 0]; o = np.argsort(lin); lin, z = lin[o], z[o]
        u, st = np.unique(lin, return_index=True); med = np.array([np.median(z[a:b]) for a, b in zip(st, list(st[1:]) + [len(z)])]) if len(u) else np.zeros(0)
        Zc = np.full(Hc * Wc, np.nan, np.float32); Zc[u] = med; Zc = Zc.reshape(Hc, Wc)
        Z = cv2.resize(Zc, (W_, H_), interpolation=cv2.INTER_NEAREST); src = "ds_staging_lidar_ground+ds_bev"
    m = np.isnan(Z) & g2_gnd_hit; Z[m] = g2_gnd_h[m]
    if np.isnan(Z).all():
        Z[:] = grid.zg
    else:
        idx = ndimage.distance_transform_edt(np.isnan(Z), return_distances=False, return_indices=True)
        Z = Z[tuple(idx)]
    return Z, src

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--base', required=True)
    ap.add_argument('--key', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global RL, E2
    sys.path.insert(0, RE); import reglib as RL; E2 = RL.E2
    ref = RL.Ctx(a.base, key=a.key, lidar=False)
    grid = ref.grid; _b = ref.bev(); Z, zsrc = ds_ground_map(a.key, grid, _b["gnd"], _b["gz"]); ref._Z = Z
    print(json.dumps(dict(ds_ground_map=zsrc)))
    cb = RL.Ctx(a.base, frames=ref.frames, grid=grid, key=a.key, Z=Z, lidar=False)
    blift = {}
    for c in comp_lifts(cb, Z, grid):
        for i in c["oids"]:
            blift[str(cb.objs[i].get("id"))] = c["lift"]
    S = json.load(open(a.inp)); log = dict(fixed=[], skipped=[])
    for it in range(2):
        cc = RL.Ctx(a.inp if it == 0 else f"{a.out}/scene.json", frames=ref.frames, grid=grid, key=a.key, Z=Z, lidar=False)
        objs = cc.objs; n = 0
        for c in comp_lifts(cc, Z, grid):
            if c["lift"] <= THR or c["vol"] <= VMIN:
                continue
            ids = [str(objs[i].get("id")) for i in c["oids"]]
            bl = [blift[i] for i in ids if i in blift]
            b = min(bl) if bl else 0.0
            if b > THR and c["lift"] <= b + 0.02:
                continue
            tgt = TARGET if b <= THR else b
            d = c["lift"] - tgt
            if d > DMAX:
                log["skipped"].append(dict(ids=ids[:4], lift=round(c["lift"], 2), why="d > DMAX")); continue
            byid = {str(o.get("id")): o for o in S["objects"]}
            o0 = byid.get(str(objs[c["o0"]].get("id")))
            how = stretch_or_none(o0, d) if o0 is not None else None
            if how is None:
                for i in ids:
                    if i in byid:
                        shift(byid[i], d)
                how = "shift_comp"
            n += 1; log["fixed"].append(dict(ids=ids[:4], lift=round(c["lift"], 2), base_lift=round(b, 2), d=round(d, 2), how=how, o0=str(objs[c["o0"]].get("id"))))
        json.dump(S, open(f"{a.out}/scene.json", "w"))
        if n == 0:
            break
    json.dump(log, open(f"{a.out}/m_gr5_evalland_log.json", "w"), indent=1)
    print(json.dumps(dict(fixed=len(log["fixed"]), skipped=len(log["skipped"]))))

if __name__ == '__main__':
    import sys as _ds_boundary_sys
    _ds_boundary_sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
    main()

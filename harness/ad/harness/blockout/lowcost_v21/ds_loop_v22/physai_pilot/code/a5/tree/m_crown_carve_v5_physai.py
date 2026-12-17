

import argparse, copy, json, math, os, sys, time
import numpy as np, cv2

CC = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/g4/camcache")
VEG = {"tree", "palm tree", "palm", "shrub", "bush", "hedge", "vegetation"}
NS = int(os.environ.get("CARVE_NS", 400))
STEP = int(os.environ.get("CARVE_STEP", 2))
FREE_T = float(os.environ.get("CARVE_FREE_T", 0.6))
MIN_OBS = int(os.environ.get("CARVE_MIN_OBS", 3))
GONE_T = float(os.environ.get("CARVE_GONE_T", 0.12))
OBS_T = float(os.environ.get("CARVE_OBS_T", 0.5))
MIN_SHRINK = float(os.environ.get("CARVE_MIN_SHRINK", 0.08))
MIN_DIM = 0.8
FLAT_R = float(os.environ.get("CARVE_FLAT_R", 0.6))
TOLF = float(os.environ.get("CARVE_TOLF", 0.10))
PQ = float(os.environ.get("CARVE_PQ", 10))
VEG_KEEP = float(os.environ.get("CARVE_VEG_KEEP", 0.2))
NIGHT_B = float(os.environ.get("CARVE_NIGHT_B", 45))
BRIGHT = (__import__('os').environ['V2B_PROJ'] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/a5/tree/brightness_night_physai.json")
SKY, VEGC = 3, 1

def sample_solid(shape, n, rng):

    out = []
    while sum(len(o) for o in out) < n:
        p = rng.uniform(-0.5, 0.5, size=(4 * n, 3))
        if shape == "ell":
            m = (p ** 2).sum(1) <= 0.25
        else:
            r = np.hypot(p[:, 0], p[:, 1]); m = r <= 0.5 * (0.5 - p[:, 2])
        out.append(p[m])
    return np.concatenate(out)[:n]

def crown_parts(o):
    return [i for i, p in enumerate(o.get("parts") or []) if p.get("shape") in ("ell", "cone") and (p.get("role") in (None, "crown", "head"))]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(12345)
    sc = json.load(open(a.scene)); C = f"{CC}/{a.key}"
    vis = sorted(int(f[:5]) for f in os.listdir(f"{C}/seg") if f.endswith("_cls.png"))
    fr = {int(f["frame"]): f for f in sc["frames"]}
    use = [f for f in vis if f in fr][::STEP]

    crowns = []
    for oi, o in enumerate(sc["objects"]):
        if o.get("category") not in VEG or o.get("kind", "static") != "static":
            continue
        for pi in crown_parts(o):
            p = o["parts"][pi]; R = np.array(p["R"], float); s = np.array(p["size"], float); c = np.array(p["center"], float)
            u = sample_solid(p["shape"], NS, rng); w = (u * s) @ R.T + c
            crowns.append((oi, pi, u, w))
    if not crowns:
        os.makedirs(a.out, exist_ok=True); json.dump(sc, open(f"{a.out}/scene.json", "w"))
        json.dump(dict(key=a.key, n_crowns=0, secs=round(time.time() - t0, 1)), open(f"{a.out}/carve_report.json", "w"), indent=1); return
    W = np.concatenate([c[3] for c in crowns]); NW = len(W)
    free = np.zeros(NW, np.int32); occ = np.zeros(NW, np.int32); vegp = np.zeros(NW, np.int32); allv = np.zeros(NW, np.int32)
    for f in use:
        cls = cv2.imread(f"{C}/seg/{f:05d}_cls.png", cv2.IMREAD_UNCHANGED)
        dz = np.load(f"{C}/depth/{f:05d}.npz"); D = dz["depth"].astype(np.float32)
        h, w = D.shape; H0, W0 = cls.shape[:2]
        fm = fr[f]; K = np.array(fm["K"], float); c2w = np.array(fm["c2w"], float)
        Rc, tc = c2w[:3, :3], c2w[:3, 3]; Xc = (W - tc) @ Rc
        z = Xc[:, 2]; ok = (z > 0.8) & (z < 80)
        uu = np.full(NW, -1.0); vv = np.full(NW, -1.0)
        uu[ok] = K[0, 0] * Xc[ok, 0] / z[ok] + K[0, 2]; vv[ok] = K[1, 1] * Xc[ok, 1] / z[ok] + K[1, 2]
        ok &= (uu >= 0) & (uu < W0 - 0.5) & (vv >= 0) & (vv < H0 - 0.5)
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            continue
        ui = np.clip(np.round(uu[idx]).astype(int), 0, W0 - 1); vi = np.clip(np.round(vv[idx]).astype(int), 0, H0 - 1)
        c = cls[vi, ui]
        di = D[np.clip((vi * h) // H0, 0, h - 1), np.clip((ui * w) // W0, 0, w - 1)]
        zz = z[idx]; tol = np.maximum(1.0, 0.12 * zz)
        tolf = np.maximum(1.0, TOLF * zz)
        fin = np.isfinite(di) & (di > 0)

        nonveg = (c != VEGC) & (c != 15) & (c != 2)
        isfree = (c == SKY) | (nonveg & fin & (di >= zz - tolf)) | ((c == VEGC) & fin & (di > zz + tol))
        isocc = (~isfree) & (c == VEGC) & fin & (np.abs(di - zz) <= tol)
        free[idx[isfree]] += 1; occ[idx[isocc]] += 1
        vf = (c == VEGC) & fin & (di > zz + tol); vegp[idx[vf | isocc]] += 1; allv[idx[isfree | isocc]] += 1
    nob = free + occ; carved = (nob >= MIN_OBS) & (free >= FREE_T * np.maximum(nob, 1))
    out = copy.deepcopy(sc); rep = dict(key=a.key, frames_used=len(use), n_crowns=len(crowns), shrunk=0, removed=0, unchanged=0,
                                       trunk_extended=0, trunk_clipped=0, items=[])
    try:
        night = float(json.load(open(BRIGHT)).get(a.key, 999)) < NIGHT_B
    except Exception:
        night = False
    rep["night"] = night; rep["kept_by_guard"] = 0
    k0 = 0; remove = set()
    for oi, pi, u, w in crowns:
        n = len(u); cv_ = carved[k0:k0 + n]; nb = nob[k0:k0 + n]; vegshare = float(vegp[k0:k0 + n].sum() / max(allv[k0:k0 + n].sum(), 1)); k0 += n
        o = out["objects"][oi]; p = o["parts"][pi]; obs = nb >= MIN_OBS
        obs_share = float(obs.mean()); kept_obs = float((obs & ~cv_).sum() / max(obs.sum(), 1)); free_share = float(cv_.mean())
        row = dict(id=o["id"], cat=o.get("category"), shape=p["shape"], obs_share=round(obs_share, 3), kept_obs=round(kept_obs, 3),
                   carved_share=round(free_share, 3), old_size=[round(x, 2) for x in p["size"]])
        row["veg_share"] = round(vegshare, 3)
        if obs_share >= OBS_T and kept_obs < GONE_T and (night or vegshare >= VEG_KEEP):
            row["guard"] = "night" if night else "veg_votes"; rep["kept_by_guard"] += 1
        elif obs_share >= OBS_T and kept_obs < GONE_T:
            remove.add(oi); row["action"] = "removed_unsupported"; rep["removed"] += 1; rep["items"].append(row); continue
        keep = ~cv_
        if keep.sum() < 8 or cv_.sum() == 0:
            row["action"] = "unchanged"; rep["unchanged"] += 1; rep["items"].append(row); continue
        s = np.array(p["size"], float); R = np.array(p["R"], float); c = np.array(p["center"], float)
        lo_a, hi_a = np.percentile(u, PQ, 0), np.percentile(u, 100 - PQ, 0)
        lo_k, hi_k = np.percentile(u[keep], PQ, 0), np.percentile(u[keep], 100 - PQ, 0)

        fl = np.clip(lo_k / np.minimum(lo_a, -1e-6), 0, 1); fh = np.clip(hi_k / np.maximum(hi_a, 1e-6), 0, 1)
        lo_n, hi_n = -0.5 * fl, 0.5 * fh
        if p["shape"] == "cone":
            pass
        ns = (hi_n - lo_n) * s
        if np.all(ns >= s * (1 - MIN_SHRINK)):
            row["action"] = "unchanged_small"; rep["unchanged"] += 1; rep["items"].append(row); continue

        r = min(s[2] / max(s[0], s[1], 1e-6), FLAT_R); pl = max(ns[0], ns[1])
        if ns[2] < r * pl:
            ns[2] = min(s[2], r * pl)
            if ns[2] < r * pl:
                f_ = ns[2] / (r * pl); ns[0] *= f_; ns[1] *= f_; row["flat_guard"] = "plan"
            else:
                row["flat_guard"] = "height"
            mz = (hi_n[2] + lo_n[2]) / 2; hi_n[2] = min(0.5, mz + ns[2] / s[2] / 2); lo_n[2] = hi_n[2] - ns[2] / s[2]
            if lo_n[2] < -0.5: lo_n[2] = -0.5; hi_n[2] = lo_n[2] + ns[2] / s[2]
        ns = np.maximum(ns, np.minimum(s, MIN_DIM)); mid = (hi_n + lo_n) / 2

        half = ns / s / 2; mid = np.clip(mid, -0.5 + half, 0.5 - half)
        nc = c + R @ (mid * s)
        p["center"] = nc.tolist(); p["size"] = ns.tolist(); row["new_size"] = [round(x, 2) for x in ns]; row["action"] = "shrunk"
        rep["shrunk"] += 1

        top_z = nc[2] + 0.5 * ns[2]; base_z = nc[2] - 0.5 * ns[2]
        for q in o["parts"]:
            if q.get("role") == "trunk" and q.get("shape") == "cyl":
                qc = np.array(q["center"], float); qs = np.array(q["size"], float); tb = qc[2] - qs[2] / 2; tt = qc[2] + qs[2] / 2
                want_hi = base_z + 0.3 * ns[2]
                if tt > nc[2] + 1e-3 and tt > want_hi:
                    tt = max(nc[2], tb + 0.5); rep["trunk_clipped"] += 1
                elif tt < base_z + 0.05:
                    tt = want_hi; rep["trunk_extended"] += 1
                q["center"] = [qc[0], qc[1], (tb + tt) / 2]; q["size"] = [qs[0], qs[1], tt - tb]

        if o.get("boxes") and len(o["boxes"]) == 1 and o["boxes"][0].get("frame", -1) == -1:
            pts = []
            for q in o["parts"]:
                qR = np.array(q["R"], float); qs = np.array(q["size"], float) / 2; qc = np.array(q["center"], float)
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            pts.append(qc + qR @ (qs * np.array([sx, sy, sz])))
            pts = np.array(pts); bR = np.array(o["boxes"][0]["R"], float); loc = pts @ bR
            lo, hi = loc.min(0), loc.max(0); o["boxes"][0]["center"] = (bR @ ((lo + hi) / 2)).tolist(); o["boxes"][0]["size"] = (hi - lo).tolist()
        prov = o.get("provenance")
        if not isinstance(prov, dict):
            prov = {"orig": prov} if prov else {}
            o["provenance"] = prov
        prov["crown_carve"] = "m_crown_carve_v5: shrunk to camera free space (camcache sky + DA3 depth, shrink only)"
        rep["items"].append(row)
    if remove:
        rep["removed_ids"] = [out["objects"][i]["id"] for i in sorted(remove)]
        out["objects"] = [o for i, o in enumerate(out["objects"]) if i not in remove]
    rep["secs"] = round(time.time() - t0, 1)
    os.makedirs(a.out, exist_ok=True); json.dump(out, open(f"{a.out}/scene.json", "w")); json.dump(rep, open(f"{a.out}/carve_report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("items",)}))

if __name__ == "__main__":
    main()

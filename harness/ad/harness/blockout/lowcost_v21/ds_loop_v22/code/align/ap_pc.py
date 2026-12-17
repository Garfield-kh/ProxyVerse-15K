#!/usr/bin/env python
"""align_post copy of fix_all_v2_v21/proj_check (pc_render.py + pc_eval.py + pc_sum79.py): same frames (20 uniform), same class
maps, same photo seg / pseudo-depth, same IoU / boundary numbers; the two scenes and the output dir are arguments; rasteriser device
is an argument (default cpu: same torch rasteriser, Raster("cpu"), as gold_seqrun_v20/gpu_render_cpu.py).  Overlays are not drawn.
Output: OUT/maps/*, OUT/raw.json, OUT/conf.npz, OUT/pc_summary.json (the pc_sum79 row: dl_/v2_ road/sidewalk/terrain all/near/far, edge, st).
  python ap_pc.py --key KEY --dl SCENE --v2 SCENE --out DIR [--device cpu|cuda]"""
import argparse, json, os, sys, glob, time
import numpy as np, cv2
PCD = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/fix_all_v2_v21/proj_check/code')
sys.path.insert(0, PCD)
import pc_render as PR      # imports render_v2 (render_hd patches), render_fa, GR exactly as the original
import pc_eval as PE
import gf_common as C
def _seq_dir(ds, c, P=None):   # sequence label pack: labels/<ds>/<seq> (production layout) or $PV_SEQ_LABELS (default labels/_seqrun_v19)/<ds>/<seq>
    P = P or os.environ['V2B_PROJ']; a = f"{P}/labels/{ds}/{c}"
    return a if os.path.isdir(a) else (os.environ.get('PV_SEQ_LABELS') or f"{P}/labels/_seqrun_v19") + f"/{ds}/{c}"
import torch
GR = PR.GR; P = PR.P


def render(k, dl_p, v2_p, out, device, nfr=20):
    os.makedirs(out, exist_ok=True); t0 = time.time()
    dl = C.jl(dl_p); v2 = C.jl(v2_p); n = len(dl["frames"]); assert n == len(v2["frames"])
    ds, seq = k.split("_", 1)
    L = _seq_dir(ds, seq, P); meta = C.jl(f"{L}/meta.json")
    segs = sorted(glob.glob(f"{L}/seg/*.png")); assert len(segs) == n, (len(segs), n)
    s0 = cv2.imread(segs[0], -1); Hs, Ws = s0.shape
    scale = Ws / dl["width"]; assert abs(round(dl["height"] * scale) - Hs) <= 1, (dl["height"] * scale, Hs)
    frames = sorted(set(np.linspace(0, n - 1, nfr).round().astype(int).tolist()))
    raster = GR.Raster(device); info = dict(key=k, delivered=dl_p, v2=v2_p, labels=L, frames=frames, seg_hw=[Hs, Ws], scale=scale, device=device)
    for tag, sc, sd in (("dl", dl, os.path.dirname(dl_p)), ("v2", v2, os.path.dirname(v2_p))):
        lut = PR.cls_lut(sc)
        for c in range(0, len(frames), 10):
            ch = frames[c:c + 10]
            res = GR.passes(json.loads(json.dumps(sc)), ch, scale, raster=raster, scene_dir=sd)
            for f in ch:
                d, idx = res[f][:2]
                if d.shape != (Hs, Ws):
                    d = cv2.resize(d, (Ws, Hs), interpolation=cv2.INTER_NEAREST); idx = cv2.resize(idx.astype(np.int32), (Ws, Hs), interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(f"{out}/{f:05d}_{tag}.png", lut[idx])
                np.savez_compressed(f"{out}/{f:05d}_depth_{tag}.npz", d=np.where(idx > 0, d, 0).astype(np.float16))
            if device != "cpu":
                torch.cuda.empty_cache()
        info[f"K_{tag}"] = GR.camera_params(sc, sc["frames"][frames[0]], scale)[:4]
    ds_ = float(meta.get("depth_scale", 0.004))
    for f in frames:
        s = cv2.imread(segs[f], -1); m = np.zeros_like(s)
        for a_, b_ in PR.SEGMAP.items():
            m[s == a_] = b_
        cv2.imwrite(f"{out}/{f:05d}_seg.png", m)
        dp = f"{L}/depth/{f:05d}.png"
        if os.path.exists(dp):
            pd = cv2.resize(cv2.imread(dp, -1).astype(np.float32) * ds_, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
            np.savez_compressed(f"{out}/{f:05d}_pdepth.npz", d=pd.astype(np.float16))
    info["sec"] = round(time.time() - t0, 1); json.dump(info, open(f"{out}/info.json", "w"), indent=1, default=float)
    return info


def evaluate(k, D):
    """pc_eval.one() body without overlays; maps dir D"""
    info = json.load(open(f"{D}/info.json")); fx = float(info["K_v2"][0]); nb = len(PE.BANDS) - 1
    conf = {t: np.zeros((nb, 7, 7), np.int64) for t in ("dl", "v2")}; diff = np.zeros((nb, 2), np.int64)
    R = dict(key=k, fx=fx, frames=[])
    for f in info["frames"]:
        seg = cv2.imread(f"{D}/{f:05d}_seg.png", -1); pdp = f"{D}/{f:05d}_pdepth.npz"
        z = np.load(pdp)["d"].astype(np.float32) if os.path.exists(pdp) else np.load(f"{D}/{f:05d}_depth_v2.npz")["d"].astype(np.float32)
        b = PE.band_of(z); sm = PE.merged(seg); fr = dict(f=f); maps = {"seg": seg}
        for t in ("dl", "v2"):
            m = cv2.imread(f"{D}/{f:05d}_{t}.png", -1); maps[t] = m
            np.add.at(conf[t], (b.ravel(), m.ravel().astype(np.int64), seg.ravel().astype(np.int64)), 1)
            mm = PE.merged(m); fi = {}
            for c, ids in PE.CL.items():
                a, s = mm == ids[0] if c != "sidewalk" else mm == 2, sm == (2 if c == "sidewalk" else ids[0])
                for rng, sel in (("all", np.ones_like(a)), ("near", (z > 0) & (z <= PE.NEAR)), ("far", ~((z > 0) & (z <= PE.NEAR)))):
                    fi[f"{c}_{rng}"] = [int((a & s & sel).sum()), int(((a | s) & sel).sum())]
            fr[t] = fi
            fr[t + "_edge"] = PE.bdist(PE.bnd(m, (1,), (2, 3)), PE.bnd(seg, (1,), (2,)), z, fx)
            fr[t + "_st"] = PE.bdist(PE.bnd(m, (2, 3), (4,)), PE.bnd(seg, (2,), (4,)), z, fx)
        dd = (PE.merged(maps["dl"]) != PE.merged(maps["v2"]))
        np.add.at(diff, (b.ravel(), dd.ravel().astype(np.int64)), 1)
        fr["shift_v2"] = PE.shift_probe(PE.merged(maps["v2"]), sm); fr["shift_dl"] = PE.shift_probe(PE.merged(maps["dl"]), sm)
        R["frames"].append(fr)
    return R, conf, diff


# pc_sum79.py agg() / edge() verbatim
def agg(R, t, key):
    i = sum(fr[t][key][0] for fr in R["frames"]); u = sum(fr[t][key][1] for fr in R["frames"]); return i / u if u else float("nan")


def edge(R, t, kind, rng):
    s = np.zeros(5)
    for fr in R["frames"]:
        for d in ("r2s", "s2r"):
            v = fr[f"{t}_{kind}"].get(f"{d}_{rng}")
            if v:
                s += v
    return dict(px=s[0] / s[1] if s[1] else np.nan, match=s[2] / s[1] if s[1] else np.nan, m=s[3] / s[2] if s[2] else np.nan, n=int(s[1]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--dl", required=True); ap.add_argument("--v2", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cpu"); a = ap.parse_args(); k = a.key; t0 = time.time()
    torch.set_num_threads(int(os.environ.get("V2B_TORCH_THREADS", "4")))
    info = render(k, a.dl, a.v2, f"{a.out}/maps", a.device); t1 = time.time()
    R, conf, diff = evaluate(k, f"{a.out}/maps")
    np.savez_compressed(f"{a.out}/conf.npz", dl=conf["dl"], v2=conf["v2"], diff=diff, bands=np.array(PE.BANDS)); json.dump(R, open(f"{a.out}/raw.json", "w"), indent=0)
    r = dict(key=k)
    for t in ("dl", "v2"):
        for c in ("road", "sidewalk", "terrain"):
            for rng in ("all", "near", "far"):
                r[f"{t}_{c}_{rng}"] = agg(R, t, f"{c}_{rng}")
        for kind in ("edge", "st"):
            for rng in ("near", "far"):
                r[f"{t}_{kind}_{rng}"] = edge(R, t, kind, rng)
    r["secs"] = dict(render=round(t1 - t0, 1), eval=round(time.time() - t1, 1)); r["device"] = a.device
    json.dump(r, open(f"{a.out}/pc_summary.json", "w"), indent=1, default=float)
    print(k, "road dl/v2 %.3f/%.3f side %.3f/%.3f edge_near %.1f/%.1f" % (r["dl_road_all"], r["v2_road_all"], r["dl_sidewalk_all"], r["v2_sidewalk_all"],
          r["dl_edge_near"]["px"], r["v2_edge_near"]["px"]), r["secs"], flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Label-free inference of the trajectory head (full-scale version of proxyverse_v2p/post/stitch_core.py infer; stitch is unchanged
and still run with proxyverse_v2p/post/stitch_core.py / post/stitch.py).
  infer: cache (ANY cache, also a label-free one of infer/traj_cache.py --items) + checkpoint -> <out>/raw/<key>.pkl, same content as r21.
         Reads only features, depth, peaks, calibration, poses, frame indices (traj_clips.load_clips with_gt=False: the 'gt' member of
         meta.npz is never opened). Batches are read from disk; batch composition = traj_head (per feature-map shape, segments sorted,
         clips in order, B per batch) so the output can be compared bit for bit.
         A cache whose segments are test_holdout is refused unless --allow_test 1 AND the cache is label-free.
  cmp  : compare two raw dirs array by array (exact).
"""
import argparse, json, math, os, pickle, sys, time
sys.dont_write_bytecode = True
import numpy as np


def install_times(times, T8):
    """true frame times (as in training): the clip loader's trel = (frame index - middle index) / fps is replaced by tt[fidx] - tt[fidx[mid]],
    tt = the time stamps of the segment (key -> seconds of every label frame) from the --times npz. A segment without an entry or with a
    wrong length is an error (no fallback). --times index keeps the index / fps rule."""
    if times == "index":
        print("traj_infer: --times index -> old rule trel = index / fps", flush=True); return
    Z = np.load(times); TT = {k: np.asarray(Z[k], np.float64) for k in Z.files}
    _init = T8.SegMeta.__init__; _clip = T8.SegMeta.clip
    def init(self, seg, cfg, with_gt):
        _init(self, seg, cfg, with_gt); k = seg["key"]
        assert k in TT, ("segment without time stamps in --times", k); self.tt = TT[k]
        assert int(self.fidx.max()) < len(self.tt) and (np.diff(self.tt) > 0).all(), ("time stamps do not fit the cache", k, int(self.fidx.max()), len(self.tt))
    def clip(self, ci):
        o = _clip(self, ci); f = self.fidx[ci]; old = o["trel"]; o["trel"] = self.tt[f] - self.tt[f[self.mid]]
        assert o["trel"].shape == np.shape(old)
        return o
    T8.SegMeta.__init__ = init; T8.SegMeta.clip = clip
    print("traj_infer: true frame times from", times, "segments", len(TT), flush=True)


def cmd_infer(a):
    import torch, proxyverse_v2p.models.traj_head as TR, proxyverse_v2p.data.traj_clips as T8
    install_times(a.times, T8)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); ta = ck["args"]
    segs, cfg = T8.build_index(a.cache, None, keys=set(a.keys.split(",")) if a.keys else None); N = cfg["N"]; C = T8.check_cfg(cfg, ta["quota"])
    sp = set(s["split"] for s in segs); assert sp <= {"train", "val_holdout", "test_holdout"}, sp
    if "test_holdout" in sp: assert a.allow_test, "test segments: only from a label-free cache and with --allow_test 1"
    assert ck["cache_cfg"]["cls"] == cfg["cls"] and ck["cache_cfg"]["mean_lwh"] == cfg["mean_lwh"], "checkpoint trained with another class table"
    model = TR.TrajHead(ncls=C, mean_lwh=cfg["mean_lwh"], layers=ta["layers"], N=N, ev=ta.get("ev", 0), nsa=ta.get("nsa", 0)).cuda(); model.load_state_dict(ck["model"]); model.eval()
    per = {}; t0 = time.time(); by_hw = {}
    for si, s in enumerate(segs):
        for ci in range(s["n"]): by_hw.setdefault(tuple(s["hw"]), []).append((si, ci))
    batches = [p[i0:i0 + a.B] for hw, p in sorted(by_hw.items()) for i0 in range(0, len(p), a.B)]

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(batches)
        def __getitem__(self, i): return T8.load_clips(segs, cfg, batches[i], False)
    dl = torch.utils.data.DataLoader(DS(), batch_size=None, shuffle=False, num_workers=a.workers, pin_memory=True)
    with torch.no_grad():
        for cb in dl:
            assert "gt" not in cb
            bk = T8.to_bucket(cb, cfg); idx = list(range(bk.n))
            T = bk.T; qd = TR.build_cand(bk, idx, ta["anchors"], ta["quota"]); n_cand = qd["cls"].shape[1]; qd["pk"] = bk.pk
            o = model(qd, bk.mem, bk.z, bk.K, T, bk.trel, bk.hw_in, n_cand)[-1]
            sc = torch.sigmoid(o["logit"]).cpu().numpy(); P = o["P"].double().cpu().numpy(); vis = torch.sigmoid(o["vis"]).cpu().numpy()
            psi = (0.5 * torch.atan2(o["yaw2"][..., 0], o["yaw2"][..., 1])).cpu().numpy(); lwh = torch.exp(o["loglwh"]).cpu().numpy()
            cls = qd["cls"].cpu().numpy(); anc = qd["anc"].cpu().numpy(); P0 = qd["pos"].double().cpu().numpy()
            for b in idx:
                Tm2w = np.linalg.inv(bk.Tw2m[b]); yaw_m = math.atan2(Tm2w[1, 0], Tm2w[0, 0]); k = sc[b] >= a.min_score
                cam = (Tm2w[:3, :3] @ T[b, :, :3, 3].double().cpu().numpy().T).T + Tm2w[:3, 3]
                per.setdefault(bk.key[b], []).append(dict(ci=bk.ci[b], fr=bk.fidx[b].astype(int), cam=cam,
                    pos=P[b][k] @ Tm2w[:3, :3].T + Tm2w[:3, 3], pos0=P0[b][k] @ Tm2w[:3, :3].T + Tm2w[:3, 3], yaw=psi[b][k] + yaw_m, lwh=lwh[b][k],
                    score=sc[b][k], vis=vis[b][k], cls=cls[b][k], anc=anc[b][k]))
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    for key, cl in per.items():
        cl.sort(key=lambda c: c["fr"][0]); tmp = os.path.join(a.out, "raw", key + ".pkl.tmp"); pickle.dump(cl, open(tmp, "wb")); os.replace(tmp, os.path.join(a.out, "raw", key + ".pkl"))
    json.dump(dict(ckpt=os.path.abspath(a.ckpt), cache=os.path.abspath(a.cache), step=ck["step"], train_args=ta, cls=cfg["cls"], word=cfg["word"], entry="traj_infer_r28 (label-free loader)",
                   labelfree_cache=bool(cfg.get("labelfree", False))), open(os.path.join(a.out, "raw", "_meta.json"), "w"))
    print("INFER_DONE segs", len(per), "clips", sum(len(v) for v in per.values()), f"{time.time() - t0:.0f}s", flush=True)


def cmd_cmp(a):
    ks = sorted(f for f in os.listdir(os.path.join(a.a, "raw")) if f.endswith(".pkl")); kb = sorted(f for f in os.listdir(os.path.join(a.b, "raw")) if f.endswith(".pkl"))
    if a.common: ks = [k for k in ks if k in kb]
    else: assert ks == kb, ("different segment sets", len(ks), len(kb))
    nd = 0; na = 0; mx = 0.0
    for k in ks:
        A = pickle.load(open(os.path.join(a.a, "raw", k), "rb")); B = pickle.load(open(os.path.join(a.b, "raw", k), "rb")); assert len(A) == len(B), k
        for x, y in zip(A, B):
            for f in x:
                na += 1; u = np.asarray(x[f]); v = np.asarray(y[f])
                if u.shape != v.shape or not np.array_equal(u, v):
                    nd += 1
                    if u.shape == v.shape and u.size: mx = max(mx, float(np.abs(u.astype(float) - v.astype(float)).max()))
    print("CMP", a.a, a.b, "segments", len(ks), "arrays", na, "different", nd, "max abs diff (same-shape arrays)", mx, "->", "IDENTICAL" if nd == 0 else "DIFFERENT", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer"); i.add_argument("--cache", required=True); i.add_argument("--ckpt", required=True); i.add_argument("--out", required=True)
    i.add_argument("--B", type=int, default=8); i.add_argument("--min_score", type=float, default=0.03); i.add_argument("--workers", type=int, default=4)
    i.add_argument("--keys", default=""); i.add_argument("--allow_test", type=int, default=0)
    i.add_argument("--times", required=True, help="npz of per-segment frame time stamps (key -> seconds), or 'index'")
    c = sub.add_parser("cmp"); c.add_argument("--a", required=True); c.add_argument("--b", required=True); c.add_argument("--common", type=int, default=0)
    a = ap.parse_args(); dict(infer=cmd_infer, cmp=cmd_cmp)[a.cmd](a)

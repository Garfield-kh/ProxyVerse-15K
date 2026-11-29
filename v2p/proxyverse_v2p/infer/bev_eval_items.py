#!/usr/bin/env python3
"""Test-set variant of infer/bev_eval.py (head D from a joint checkpoint). Differences: (1) images + calibration come from an items table
(poses = c2w of the BEV record = label npz, as the validation Seg used; frames and K are asserted equal to the items path)
(--items, percep ImgSeg with allow_test; never a label file); (2) references = BEV structure records of the driving test GOLD scenes
(--bev_root <root>/test/<key>.pkl; bevlabel accepts only test_holdout here); (3) asserts test_holdout instead of
val_holdout; (4) extra output <out>/segacc.json = the same counters per segment (for subset tables). Metric code unchanged.
One forward per clip batch: frozen Pi3X -> ground head C -> predicted camera height -> clip scale -> head D (Joint.infer_d). Also scored with the label camera height ("label") and without scale ("raw").
usage: CUDA_VISIBLE_DEVICES=g python -B infer/bev_eval.py --ckpt <joint_step.pt> --labels <val label root[,root2]> [--keys_file txt/json] --out <dir> [--stride 12] [--peek 4] [--dump 1]
output: <out>/evald.json (per domain: IoU on valid cells / precision, recall with 1 cell tolerance per class, base / top height error, camera height error), <out>/peek_*.jpg,
        --dump 1: <out>/dump/<key>.npz (per clip: fidx, T, Tw2m, camh_pred, scale, prob uint8 [4,H,W] (3 classes + boundary), zb, h float16) for post/export_outdoor.py"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, torch, torch.nn.functional as F
import proxyverse_v2p.models.joint as J
VM = None


def load_joint(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); assert ck.get("fmt") == "joint_r39", ck.get("fmt"); a = argparse.Namespace(**ck["args"]); assert a.bev_on, "checkpoint without head D"
    for k, v in (("bev_camh_lo", 0.8), ("bev_camh_hi", 3.0), ("bev_camh_pg", 0.5), ("bev_camh_cells", 30), ("bev_pred_from", 2000), ("bev_pred_p", 0.5), ("sup_stat", 0)): setattr(a, k, getattr(a, k, v))
    J.use_percep(a.percep); J.C.set_classes(ck["cfg"]); J.use_bev(); joint = J.Joint(a, len(J.C.CLS), J.C.MEAN_LWH).cuda(); joint.load_state_dict(ck["joint"]); joint.eval()
    global VM
    if getattr(a, "bev_vggt", 0): VM = J.use_r45()[1].load_vggt("cuda"); print("r45: checkpoint with VGGT-Omega tokens for head D", flush=True)
    return joint, a, ck


def clip_inputs(s, fidx, Hin, Win):
    ims = torch.from_numpy(np.stack([np.ascontiguousarray(s.img(int(i), Hin, Win)) for i in fidx])).permute(0, 3, 1, 2).cuda().float().div(255)
    K = torch.from_numpy(np.stack([s.Kin(int(i), Hin, Win) for i in fidx])).float().cuda()
    T, Tw2m = J.TR.common_T(np.asarray(s.c2w, np.float64)[fidx], len(fidx) // 2)
    return ims, K, torch.from_numpy(T).float().cuda(), Tw2m


def peek_img(prob, lab, dom, title):
    import cv2
    occ = lab["occ"].any(0); pr = prob[:3].max(0) > 127; v = lab["valid"]; im = np.zeros(occ.shape + (3,), np.uint8); im[:] = (40, 40, 40); im[v] = (110, 110, 110)
    im[occ & ~pr] = (60, 200, 60); im[pr & ~occ] = (60, 60, 230); im[pr & occ] = (40, 220, 240)          # BGR: green = label only, red = prediction only, yellow = both
    im = np.ascontiguousarray(im[::-1, ::-1]); f = max(1, 512 // im.shape[0]); im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)      # forward up, left on the left
    cv2.putText(im, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA); return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--items", required=True); ap.add_argument("--bev_root", required=True); ap.add_argument("--keys_file", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=12); ap.add_argument("--peek", type=int, default=4); ap.add_argument("--dump", type=int, default=0); ap.add_argument("--B", type=int, default=4)
    o = ap.parse_args(); joint, a, ck = load_joint(o.ckpt); C = J.C; BV, BL = J.BV, J.BL; N, gap = a.N, a.gap; import proxyverse_v2p.models.backbone as PF, cv2
    BL.SPLIT_OF = {"test": "test_holdout"}
    def _check_test(s_):
        if s_ != "test_holdout": raise RuntimeError("r62: test copy accepts only test_holdout, got %r" % (s_,))
    BL.check_split = _check_test
    import csv; _rows = list(csv.DictReader(open(o.items), delimiter="\t")); segs = [C.ImgSeg(r_, True) for r_ in _rows]
    for s_ in segs:
        assert not s_.missing, ("r62: missing frames", s_.key); _rec = BL.load_seg(s_.key, o.bev_root, "test")
        assert np.array_equal(np.asarray(_rec["frames"]).astype(int), np.asarray(s_.frames).astype(int)) and np.allclose(np.asarray(_rec["K"], float), s_.K, atol=1e-4), ("r62: frames / K differ", s_.key)
        s_.c2w = np.asarray(_rec["c2w"], np.float64)          # poses of the label npz (gold scene), as the validation run (percep Seg) used
    assert all(s.split == "test_holdout" for s in segs), "r62: test split only"
    QK = ("tp", "fp", "fn", "ptol", "npred", "rtol", "ngt"); segacc = {}
    if o.keys_file:
        ks = json.load(open(o.keys_file)) if o.keys_file.endswith(".json") else [l.strip() for l in open(o.keys_file) if l.strip()]
        ks = set(ks if isinstance(ks, list) else [x for v in ks.values() for x in v]); segs = [s for s in segs if s.key in ks]; assert len(segs) == len(ks), (len(segs), len(ks))
    os.makedirs(o.out, exist_ok=True); cid = "%s | save_id %s | step %s" % (os.path.abspath(o.ckpt), ck.get("save_id"), ck["step"]); pid_ = os.path.join(o.out, "CKPT_ID")      # one output dir = one checkpoint, never reused for another
    if os.path.isfile(pid_): assert open(pid_).read().strip() == cid, ("output dir already holds results of another checkpoint: refused", o.out, open(pid_).read().strip(), cid)
    open(pid_, "w").write(cid + "\n"); exp_clips = sum(len(J.starts_of(s.nf, N, gap, o.stride)) for s in segs); nseg_done = 0
    bb = PF.load_pi3x(); SRC = ("pred", "label", "raw"); acc = {}; cam = {}; t0 = time.time(); ncl = 0; peeks = {}
    if o.dump: os.makedirs(o.out + "/dump", exist_ok=True)
    dil = lambda m: F.max_pool2d(m.float()[None, None], 3, 1, 1)[0, 0] > 0
    with torch.no_grad():
        for s in segs:
            Hin, Win = C.in_hw(s.Wm, s.Hm); st = J.starts_of(s.nf, N, gap, o.stride); dmp = []
            _snap = {k_: {q: A_[q].copy() for q in QK} for k_, A_ in acc.items()}; _snc = {k_: A_["clips"] for k_, A_ in acc.items()}
            for b0 in range(0, len(st), o.B):
                ch = st[b0:b0 + o.B]; B = len(ch); fi = [t + np.arange(N) * gap for t in ch]; ins = [clip_inputs(s, f, Hin, Win) for f in fi]
                ims = torch.stack([x[0] for x in ins]); K = torch.stack([x[1] for x in ins]); T = torch.stack([x[2] for x in ins])
                hid, z = PF.feats(bb, ims, K); hid = hid.reshape(B * N, *hid.shape[2:]); z = z.reshape(B * N, *z.shape[2:]); Kf = K.reshape(B * N, 3, 3)
                vg = None
                if VM is not None: vg = J.use_r45()[1].vg_feats(VM, ims, tuple(hid.shape[1:3])); vg = vg.reshape(B * N, *vg.shape[2:])
                labs = [BL.bev_label(s.key, f, False, root=o.bev_root, split="test") for f in fi]; dom = labs[0]["dom"]; lab = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in BL.collate(labs).items()}
                assert max(float(np.abs(l["T"] - x[2].cpu().numpy()).max()) for l, x in zip(labs, ins)) < 2e-3, ("label frame != clip frame", s.key)
                outp, camh, lg, ph = joint.infer_d(hid, z, Kf, T, dom, vg); outs = dict(pred=outp, label=joint.bev_fwd(hid, z, Kf, T, dom, lab["camh"], None, vg), raw=joint.bev_fwd(hid, z, Kf, T, dom, None, None, vg)); ncl += B
                if dom != "indoor": cam.setdefault(dom, []).extend(zip(camh.tolist(), lab["camh"].tolist()))
                for src in SRC:
                    A = acc.setdefault((dom, src), dict(tp=np.zeros(3), fp=np.zeros(3), fn=np.zeros(3), ptol=np.zeros(3), npred=np.zeros(3), rtol=np.zeros(3), ngt=np.zeros(3), ezb=[], ezt=[], clips=0)); ou = outs[src]; A["clips"] += B
                    for b in range(B):
                        v = lab["valid"][b]
                        for c in range(3):
                            pr = ou["occ_logit"][b, c].sigmoid() > 0.5; tg = lab["occ"][b, c]
                            for k, x in (("tp", pr & tg & v), ("fp", pr & ~tg & v), ("fn", ~pr & tg & v), ("ptol", pr & v & dil(tg)), ("npred", pr & v), ("rtol", tg & v & dil(pr)), ("ngt", tg & v)): A[k][c] += int(x.sum())
                        m = lab["occ"][b].any(0) & v & (ou["occ_logit"][b].sigmoid().amax(0) > 0.5)
                        if m.any():
                            A["ezb"].append((ou["zb"][b][m] - lab["zb"][b][m]).abs().cpu().numpy()); m2 = m & lab["zt_ok"][b]
                            if m2.any(): A["ezt"].append(((ou["zb"][b] + ou["h"][b])[m2] - lab["zt"][b][m2]).abs().cpu().numpy())
                prob = (torch.cat([outp["occ_logit"].sigmoid(), outp["bnd_logit"].sigmoid()[:, None]], 1) * 255).round().byte().cpu().numpy()
                for b in range(B):
                    npos = int((labs[b]["occ"].any(0) & labs[b]["valid"]).sum()); cur = peeks.get(s.key)
                    if cur is None or npos > cur[0]: peeks[s.key] = (npos, dom, peek_img(prob[b], labs[b], dom, "%s t0 %d camh pred %.2f label %.2f scale %.2f" % (s.key[:28], ch[b], float(camh[b]), float(labs[b]["camh"]), float(outp["scale"][b]))))
                    if o.dump: dmp.append(dict(fidx=fi[b], T=ins[b][2].cpu().numpy(), Tw2m=ins[b][3], camh=float(camh[b]), scale=float(outp["scale"][b]), prob=prob[b], zb=outp["zb"][b].cpu().numpy().astype(np.float16), h=outp["h"][b].cpu().numpy().astype(np.float16),
                                                valid=labs[b]["valid"]))
            if o.dump: np.savez_compressed(os.path.join(o.out, "dump", s.key + ".npz"), dom=dom, frames=np.asarray(s.frames), **{k: np.stack([d[k] for d in dmp]) for k in dmp[0]})
            segacc[s.key] = {"%s:%s" % k_: dict(clips=A_["clips"] - _snc.get(k_, 0), **{q: (A_[q] - (_snap[k_][q] if k_ in _snap else 0)).tolist() for q in QK}) for k_, A_ in acc.items()}
            nseg_done += 1; print(s.key, dom, "clips", len(st), f"{time.time() - t0:.0f}s", flush=True)
    cov = dict(segments_expected=len(segs), segments_done=nseg_done, clips_expected=exp_clips, clips_done=ncl); assert nseg_done == len(segs) and ncl == exp_clips, ("incomplete evaluation", cov)
    res = dict(ckpt=os.path.abspath(o.ckpt), ckpt_id=cid, step=ck["step"], segments=len(segs), clips=ncl, coverage=cov, rows_meaning="pred = full prediction chain (head C -> camera height -> scale -> head D), the deployable number; label = dataset camera height (oracle reference); raw = no scale", note="r62 TEST split, reference = driving test GOLD scenes; IoU on valid (seen, unoccluded) cells; tol = 1 cell", rows={}, camh={})
    for (dom, src), A in sorted(acc.items()):
        r = dict(clips=A["clips"])
        for c, nm in enumerate(BV.SCLS):
            r[nm] = dict(iou=A["tp"][c] / max(A["tp"][c] + A["fp"][c] + A["fn"][c], 1), p_tol=A["ptol"][c] / max(A["npred"][c], 1), r_tol=A["rtol"][c] / max(A["ngt"][c], 1), gt_cells=int(A["ngt"][c]), pred_cells=int(A["npred"][c]))
        r["zb_err_med_m"] = float(np.median(np.concatenate(A["ezb"]))) if A["ezb"] else None; r["zt_err_med_m"] = float(np.median(np.concatenate(A["ezt"]))) if A["ezt"] else None
        res["rows"][f"{dom}:{src}"] = r
        print(f"{dom}:{src}", "clips", r["clips"], " ".join("%s IoU %.3f P %.2f R %.2f" % (nm, r[nm]["iou"], r[nm]["p_tol"], r[nm]["r_tol"]) for nm in BV.SCLS), "| zb / zt err med", r["zb_err_med_m"], r["zt_err_med_m"], flush=True)
    for dom, v in cam.items():
        x = np.array(v); okm = np.isfinite(x).all(1); ad = np.abs(x[okm, 0] - x[okm, 1]); lr = np.abs(np.log(x[okm, 0] / x[okm, 1])); q = lambda z, p: float(np.percentile(z, p)) if len(z) else None
        res["camh"][dom] = dict(n=int(len(x)), fallback=int((~np.isfinite(x[:, 0])).sum()), fallback_rate=float((~np.isfinite(x[:, 0])).mean()), abs_diff_med_m=q(ad, 50), abs_diff_p90_m=q(ad, 90),
                                scale_abs_log_err_med=q(lr, 50), scale_abs_log_err_p90=q(lr, 90), note="fallback = no usable predicted camera height (too few near ground cells / outside range) -> scale 1")
        print("camh", dom, json.dumps(res["camh"][dom]), flush=True)
    by = {}
    for k, (npos, dom, im) in sorted(peeks.items(), key=lambda kv: -kv[1][0]): by.setdefault(dom, []).append((k, im))
    for dom, L in by.items():
        for k, im in L[:o.peek]:
            q = 82; p = os.path.join(o.out, f"peek_{dom}_{k}.jpg")
            while True:
                cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, q])
                if os.path.getsize(p) < 150000 or q <= 40: break
                q -= 10
    json.dump(segacc, open(os.path.join(o.out, "segacc.json"), "w")); json.dump(res, open(os.path.join(o.out, "evald.json"), "w"), indent=1); print("EVALD_DONE", len(segs), "clips", ncl, flush=True)

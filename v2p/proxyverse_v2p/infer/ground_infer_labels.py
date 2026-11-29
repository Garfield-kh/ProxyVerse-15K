#!/usr/bin/env python3
"""ground head C inference on LABELLED validation segments that have no items.tsv (outdoor / indoor). = cmd_infer of proxyverse_v2p/models/ground.py with one diff:
segments come from ground.load_pairs(labels, ground, "val_holdout") (asserts the split) instead of an items table. Output format identical (ground_pred.npz) -> score with
`proxyverse_v2p/models/ground.py eval --labels <same> --ground <same> --pred <out>`. Checkpoints without adapter only (asserts key "head"). Validation only.
usage (cwd = v2p/): CUDA_VISIBLE_DEVICES=g python -B infer/ground_infer_labels.py --labels <val label root> --ground <val ground root> --ckpt <ghead_step.pt> --out <dir>"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, torch
import proxyverse_v2p.models.ground as G
ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--ground", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=4)
ap.add_argument("--split", default="val_holdout"); ap.add_argument("--keys", default=""); ap.add_argument("--shard", default="0/1")
a = ap.parse_args()
import proxyverse_v2p.models.backbone as PF, proxyverse_v2p.models.dense_base as R
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); assert "head" in ck, "adapter checkpoint: not supported here"; N, gap = ck["args"]["N"], ck["args"]["gap"]; G.set_nc(len(ck["names"]))
segs = G.load_pairs(a.labels, a.ground, a.split); segs = [x for x in segs if not a.keys or x.key in a.keys.split(",")]; _sh = a.shard.split("/"); segs = segs[int(_sh[0])::int(_sh[1])]; print("infer segments", len(segs), flush=True)
bb = PF.load_pi3x(); head = G.build()().cuda(); head.load_state_dict(ck["head"]); head.eval()
os.makedirs(a.out, exist_ok=True); t0 = time.time(); nfr = 0
with torch.no_grad():
    for s in segs:
        od = os.path.join(a.out, s.key); Hin, Win = R.in_hw(s.Wm, s.Hm); res = {}
        cl = R.clips_of(len(s.frames), N, gap)
        for b0 in range(0, len(cl), a.B):
            chunk = cl[b0:b0 + a.B]; idx = [i for ch in chunk for i in ch]; B = len(chunk)
            ims = torch.from_numpy(np.stack([np.ascontiguousarray(s.img(i, Hin, Win)) for i in idx])).permute(0, 3, 1, 2).cuda().float().div(255)
            Ks = np.stack([s.Kin(i, Hin, Win) for i in idx]); K = torch.from_numpy(Ks).float().cuda()
            hid, z = PF.feats(bb, ims.reshape(B, N, *ims.shape[1:]), K.reshape(B, N, 3, 3))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, ph = head(hid.reshape(B * N, *hid.shape[2:]), z.reshape(B * N, *z.shape[2:]), K)
            pr = (torch.softmax(lg.float(), 1) * 255).round().byte().cpu().numpy(); ph = ph.float().cpu().numpy().astype(np.float16)
            for n, i in enumerate(idx):
                if i not in res: res[i] = (pr[n], ph[n], Ks[n])
        ks = sorted(res); os.makedirs(od, exist_ok=True); tmp = os.path.join(od, f"ground_pred.tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, frames=np.asarray(s.frames, np.int64)[ks], prob=np.stack([res[k][0] for k in ks]), h=np.stack([res[k][1] for k in ks]),
                            K_in=np.stack([res[k][2] for k in ks]), in_hw=np.array([Hin, Win]), stride=G.STRIDE)
        os.replace(tmp, os.path.join(od, "ground_pred.npz")); nfr += len(ks); s.drop()
        print(s.key, "frames", len(ks), f"{time.time() - t0:.0f}s", flush=True)
json.dump(dict(ckpt=os.path.abspath(a.ckpt), step=ck["step"], n_segments=len(segs), names=G.NAMES), open(os.path.join(a.out, "infer_meta.json"), "w"))
print("INFER_DONE", len(segs), "frames", nfr, "sec/frame", (time.time() - t0) / max(nfr, 1), flush=True)

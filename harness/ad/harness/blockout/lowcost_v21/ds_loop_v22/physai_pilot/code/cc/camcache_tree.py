#!/usr/bin/env python
# [physai pilot copy: ST/OUT -> physai_pilot]
"""camcache_tree.py (PRECOMP): SAM3 text-prompt tree / shrub instance hints per frame.
Writes <dir>/seg/<f>_treeinst.png (uint16: 0 none, 1..999 'tree' instances, 1001.. 'bush' instances, overlap -> higher score wins)
and <dir>/seg/<f>_veg.png (uint8: 0 non-veg, 1 tree, 2 shrub, 3 vegetation not covered by a SAM instance) where 'veg' = M2F vegetation|terrain-with-SAM.
Per-key <key>/treeinst.jsonl : per frame list of instances (id, prompt, score, area_px, frac_in_m2f_veg, bbox)."""
import argparse, json, os, sys, time
_T = os.environ.get("CC_THREADS", "4"); os.environ["OMP_NUM_THREADS"] = _T
import numpy as np, cv2, torch
from PIL import Image
torch.set_num_threads(int(_T))
ST = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/_staging')
OUT = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/camcache')
PROMPTS = [("tree", 1), ("bush", 1001)]

def load_sam():
    sys.path.insert(0, (os.environ["PV_EXT"] + '/ext_models/third_party/sam3'))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model(checkpoint_path=(os.environ["PV_CKPT"] + '/sam3/sam3.pt'), load_from_HF=False)
    return model, Sam3Processor(model)

def do_key(key, proc, thr):
    od = f"{OUT}/{key}"; meta = json.load(open(f"{od}/meta.json")); n = meta["n_frames"]; held = set(meta["heldout"])
    t0 = time.time(); fh = open(f"{od}/treeinst.jsonl.tmp", "w")
    for f in range(n):
        dd = f"{od}/_heldout_eval_only" if f in held else od
        rgb = cv2.imread(f"{ST}/{key}/materials/frames_all/{f:05d}.jpg")[:, :, ::-1]
        cls = cv2.imread(f"{dd}/seg/{f:05d}_cls.png", -1); veg = (cls == 1)
        H, W = cls.shape; inst = np.zeros((H, W), np.uint16); best = np.zeros((H, W), np.float32); recs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = proc.set_image(Image.fromarray(np.ascontiguousarray(rgb)))
            for pname, base in PROMPTS:
                st = proc.set_text_prompt(prompt=pname, state=st)
                ms = st["masks"]; sc = st["scores"]
                if ms is None or len(ms) == 0: continue
                ms = ms[:, 0].cpu().numpy() if ms.ndim == 4 else ms.cpu().numpy(); sc = sc.float().cpu().numpy()
                k = 0
                for m, s in sorted(zip(ms, sc), key=lambda x: -x[1]):
                    if s < thr: continue
                    m = m.astype(bool)
                    if m.shape != (H, W): m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                    a = int(m.sum())
                    if a < 30: continue
                    k += 1; iid = base + k - 1; take = m & (s > best); inst[take] = iid; best[take] = s
                    ys, xs = np.nonzero(m)
                    recs.append(dict(id=int(iid), prompt=pname, score=round(float(s), 3), area_px=a,
                                     frac_in_m2f_veg=round(float((m & veg).sum()) / a, 3),
                                     bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
        v = np.zeros((H, W), np.uint8); v[veg] = 3
        v[(inst > 0) & (inst < 1000) & (veg | (cls == 2))] = 1; v[(inst >= 1000) & (veg | (cls == 2))] = 2
        cv2.imwrite(f"{dd}/seg/{f:05d}_treeinst.png", inst); cv2.imwrite(f"{dd}/seg/{f:05d}_veg.png", v)
        fh.write(json.dumps(dict(frame=f, heldout=f in held, inst=recs)) + "\n")
    fh.close(); os.replace(f"{od}/treeinst.jsonl.tmp", f"{od}/treeinst.jsonl")
    return round(time.time() - t0, 1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", required=True); ap.add_argument("--thr", type=float, default=0.4)
    ap.add_argument("--keys", default=None); ap.add_argument("--queue", default=f"{OUT}/_queue.txt"); ap.add_argument("--mem_gb", type=float, default=0)
    a = ap.parse_args()
    if a.mem_gb > 0:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 1024**3 / torch.cuda.get_device_properties(0).total_memory), 0)
    model, proc = load_sam(); model = model.cuda().eval() if hasattr(model, "cuda") else model
    if hasattr(proc, "set_confidence_threshold"): proc.set_confidence_threshold(a.thr)
    keys = a.keys.split(",") if a.keys else [l.split()[0] for l in open(a.queue) if l.strip()]
    os.makedirs(f"{OUT}/_claim_tree", exist_ok=True)
    pending = list(keys)
    while pending:
        progressed = False
        for k in list(pending):
            if os.path.exists(f"{OUT}/{k}/treeinst.jsonl"): pending.remove(k); continue
            if not os.path.exists(f"{OUT}/{k}/meta.json"): continue
            try: os.mkdir(f"{OUT}/_claim_tree/{k}")
            except FileExistsError: pending.remove(k); continue
            pending.remove(k); progressed = True
            try:
                s = do_key(k, proc, a.thr); print(f"TREE_DONE {k} sec={s} peakGB={torch.cuda.max_memory_reserved()/1024**3:.1f}", flush=True)
                with open(f"{OUT}/_tree_done.log", "a") as fh: fh.write(f"{k}\t{a.worker}\t{s}\n")
            except Exception as e:
                import traceback; traceback.print_exc(); print(f"TREE_FAIL {k} {e}", flush=True)
                with open(f"{OUT}/_fail.log", "a") as fh: fh.write(f"TREE\t{k}\t{a.worker}\t{e}\n")
        if not progressed and pending: time.sleep(20)

if __name__ == "__main__": main()

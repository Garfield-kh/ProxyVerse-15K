

import argparse, json, os, sys, shutil
import numpy as np, cv2

P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/data/_scout/humans_temporal_v30/code")
from ht_track2d import meta_of, frames_iter

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("outdir"); ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args()
    meta = meta_of(a.tag); W, H = meta["W"], meta["H"]; key = [int(x) for x in meta["src_frame_idx"]]
    step = max(1, int(round(float(meta.get("src_fps", 30)) / a.fps)))
    dense = sorted(set(range(key[0], key[-1] + 1, step)) | set(key))
    root = f"/tmp/ht_h3r/{a.tag}"; fd = f"{root}/labels/x/{a.tag}/frames"; os.makedirs(fd, exist_ok=True)
    for n, (i, im) in enumerate(frames_iter(meta, dense, W, H)):
        cv2.imwrite(f"{fd}/{n:05d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, f"{P}/code/labelpack/pose_v2")
    import h3r_infer as h
    h.P = root; h.OUT = a.outdir
    from src.dust3r.model import ARCroco3DStereo
    from src.dust3r.utils import SMPL_Layer
    model = ARCroco3DStereo.from_pretrained(h.CK).to("cuda").eval()
    layer = SMPL_Layer(type="smplx", gender="neutral", num_betas=10, kid=False, person_center="head")
    B, n, t = h.run(model, "x", a.tag, layer)
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(dict(tag=a.tag, dense=dense, keys=key, step=step), open(f"{a.outdir}/{a.tag}_dense.json", "w"))
    shutil.move(f"{a.outdir}/x/{a.tag}.npz", f"{a.outdir}/{a.tag}.npz")
    shutil.rmtree(root, ignore_errors=True)
    print(a.tag, "frames", B, "person-frames", n, f"{t:.0f}s", flush=True)

if __name__ == "__main__":
    main()

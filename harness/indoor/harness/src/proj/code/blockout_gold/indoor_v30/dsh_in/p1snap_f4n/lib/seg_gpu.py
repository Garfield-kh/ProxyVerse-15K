"""③a (GPU, rgbd env): Mask2Former COCO panoptic (same PanSeg setup as labelpack/weak/gpu_models.py) + rendered scan mesh depth (same rasterizer).
writes <seg>/obj_work/{pan.npz, pan_segments.json, mesh_depth.npz}. usage: CUDA_VISIBLE_DEVICES=g python seg_gpu.py <sid>"""
import sys, os, time, numpy as np, torch
from PIL import Image
from tcommon import *
sys.path.insert(0, f"{P}/code_sim/sim2blockout")
import rendering as RD
COCO = f"{P}/ckpt/m2f_coco_panoptic"; dev = "cuda"


class PanSeg:     # taken verbatim from code/labelpack/weak/gpu_models.py
    def __init__(self):
        from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor
        self.proc = AutoImageProcessor.from_pretrained(COCO)
        self.proc.size = {'shortest_edge': 640, 'longest_edge': 1333}
        self.m = Mask2FormerForUniversalSegmentation.from_pretrained(COCO).to(dev).eval().half()
        self.stuff = set(range(80, 133))

    @torch.no_grad()
    def __call__(self, ims, hw):
        maps, segs = [], []
        for im in ims:
            inp = self.proc(images=im, return_tensors='pt').to(dev)
            o = self.m(pixel_values=inp['pixel_values'].half())
            r = self.proc.post_process_panoptic_segmentation(o, threshold=0.5, overlap_mask_area_threshold=0.8,
                                                             label_ids_to_fuse=self.stuff, target_sizes=[hw])[0]
            maps.append(r['segmentation'].cpu().numpy().astype(np.uint16))
            segs.append([dict(id=int(s['id']), label=int(s['label_id']), score=round(float(s['score']), 3)) for s in r['segments_info']])
        return np.stack(maps), segs


sid = sys.argv[1]; t0 = time.time(); cm = cams(sid); N = len(cm["frames"]); W, H = cm["width"], cm["height"]
wd = f"{sd(sid)}/obj_work"; os.makedirs(wd, exist_ok=True)
ims = [Image.open(f"{sd(sid)}/frames/{i:05d}.jpg").convert("RGB") for i in range(N)]
pm, segs = PanSeg()(ims, (H, W))
np.savez_compressed(f"{wd}/pan.npz", pan=pm); jdump(segs, f"{wd}/pan_segments.json")
t1 = time.time()
V, F = load_mesh(sid, aug=False); GT = RD.GTRenderer([(V, F)])
D = np.stack([GT.frame(cm, f, 1.0, shade=False)[0] for f in range(N)]).astype(np.float16)
np.savez_compressed(f"{wd}/mesh_depth.npz", d=D)
jdump(dict(pan_s=round(t1 - t0, 1), depth_s=round(time.time() - t1, 1)), f"{wd}/seg_gpu_time.json")
print(sid, "pan", round(t1 - t0, 1), "s depth", round(time.time() - t1, 1), "s", flush=True)

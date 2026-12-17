"""pilot: SegFormer-b5 Cityscapes (flip TTA, fp16) on raw pinhole frames -> $PP/raw/<KEY>/seg/%05d.png (trainId, 255 none, full res).
Same model / TTA as the Waymo converter seg/.  usage: CUDA_VISIBLE_DEVICES=g physai_seg.py KEY [KEY...]"""
import os, sys, json, glob
import numpy as np, torch, cv2
from transformers import SegformerForSemanticSegmentation
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
m = SegformerForSemanticSegmentation.from_pretrained((os.environ["PV_CKPT"] + '/segformer-b5-cityscapes')).cuda().eval().half()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda().half(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda().half()
for key in sys.argv[1:]:
    R = f"{PP}/raw/{key}"; os.makedirs(f"{R}/seg", exist_ok=True)
    for p in sorted(glob.glob(f"{R}/frames/*.jpg")):
        o = f"{R}/seg/{os.path.basename(p)[:-4]}.png"
        if os.path.exists(o): continue
        im = cv2.imread(p)[:, :, ::-1].copy(); H, W = im.shape[:2]
        x = torch.from_numpy(im).cuda().half().permute(2, 0, 1)[None] / 255; x = (x - mean) / std
        with torch.no_grad():
            lg = m(pixel_values=x).logits; lg = lg + m(pixel_values=x.flip(-1)).logits.flip(-1)
            lg = torch.nn.functional.interpolate(lg.float(), (H, W), mode="bilinear", align_corners=False)
        cv2.imwrite(o, lg.argmax(1)[0].byte().cpu().numpy())
    print("SEG_DONE", key, flush=True)

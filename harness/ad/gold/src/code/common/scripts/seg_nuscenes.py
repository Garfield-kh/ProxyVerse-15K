

import argparse, json, os, time
import numpy as np
import cv2

MODEL = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
LOCAL = (__import__('os').environ['PV_CKPT'] + "/segformer-b5-cityscapes")
CLASSES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
           "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--bs", type=int, default=4)
    a = ap.parse_args()
    D = os.path.abspath(a.scene_dir)
    sj = f"{D}/scene.json"
    sc = json.load(open(sj))
    os.makedirs(f"{D}/seg", exist_ok=True)
    if a.finalize:
        n = len(sc["frames"])
        have = sum(os.path.exists(f"{D}/seg/{i:04d}.png") for i in range(n))
        assert have == n, f"{have}/{n} seg maps"
        sc["seg_source"] = dict(model=MODEL, classes=CLASSES, dir="seg", flip_tta=True)
        json.dump(sc, open(sj, "w"))

        if os.path.exists(f"{D}/scene_L0.json"):
            s0 = json.load(open(f"{D}/scene_L0.json")); s0["seg_source"] = sc["seg_source"]
            json.dump(s0, open(f"{D}/scene_L0.json", "w"))
        print("finalized", n)
        return
    import torch
    from transformers import SegformerForSemanticSegmentation
    dev = "cuda"
    m = SegformerForSemanticSegmentation.from_pretrained(LOCAL).to(dev).eval().half()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    ids = list(range(a.shard, len(sc["frames"]), a.nshard))
    t0 = time.time()
    for b0 in range(0, len(ids), a.bs):
        bi = ids[b0:b0 + a.bs]
        ims = [cv2.imread(os.path.normpath(f"{D}/{sc['frames'][i]['image']}"))[:, :, ::-1] for i in bi]
        H, W = ims[0].shape[:2]
        x = torch.from_numpy(np.stack(ims)).to(dev).permute(0, 3, 1, 2).float() / 255
        x = ((x - mean) / std)

        s = 2048 / W
        h2, w2 = int(round(H * s / 32) * 32), 2048
        x = torch.nn.functional.interpolate(x, (h2, w2), mode="bilinear", align_corners=False).half()
        with torch.no_grad():
            lg = m(pixel_values=x).logits.float().softmax(1)
            lg = lg + m(pixel_values=x.flip(3)).logits.float().softmax(1).flip(3)
            lg = torch.nn.functional.interpolate(lg, (H, W), mode="bilinear", align_corners=False)
        lab = lg.argmax(1).byte().cpu().numpy()
        for i, l in zip(bi, lab):
            cv2.imwrite(f"{D}/seg/{i:04d}.png", l)
    print(f"shard {a.shard}: {len(ids)} frames in {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()

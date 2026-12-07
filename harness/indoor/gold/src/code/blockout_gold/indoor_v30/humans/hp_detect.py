

import os, sys, time, json, logging
import numpy as np, cv2, torch
sys.path.insert(0, os.getcwd())
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
logging.getLogger().setLevel(logging.WARNING)
P = (__import__('os').environ['V2B_PROJ']); O = f"{P}/data/indoor_v30/gold"
cfg = get_cfg(); cfg.merge_from_file("pipeline/detectron2/keypoint_rcnn_X_101_32x8d_FPN_3x.yaml")
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3; cfg.MODEL.WEIGHTS = "data/pretrain/sam2_ckpts/keypoint_rcnn_5ad38f.pkl"
det = DefaultPredictor(cfg)
for key in sys.argv[1:]:
    t0 = time.time(); WD = f"{O}/_work_hum_v30/{key}"; os.makedirs(WD, exist_ok=True)
    n = len(json.load(open(f"{O}/_pkgs/{key}/materials/cameras.json"))["frames"])
    F, B, S, K = [], [], [], []
    for i in range(n):
        im = cv2.imread(f"{O}/_pkgs/{key}/materials/frames_all/{i:05d}.jpg")
        with torch.no_grad(): o = det(im)["instances"].to("cpu")
        for b, s, k in zip(o.pred_boxes.tensor.numpy(), o.scores.numpy(), o.pred_keypoints.numpy()):
            F.append(i); B.append(b); S.append(s); K.append(k)
    np.savez_compressed(f"{WD}/det2d.npz", f=np.array(F, np.int32), box=np.array(B, np.float32).reshape(-1, 4), score=np.array(S, np.float32),
                        kps=np.array(K, np.float32).reshape(-1, 17, 3))
    print(key, "detections", len(F), ">=0.8:", int((np.array(S) >= 0.8).sum()) if S else 0, round(time.time() - t0, 1), "s", flush=True)

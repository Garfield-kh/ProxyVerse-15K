

import json, os
import numpy as np, cv2

P = (__import__('os').environ['V2B_PROJ'])

def std_sets(n, stride=8):
    return dict(diag=list(range(0, n, stride)), referee=list(range(stride // 2, n, stride)),
                audit=list(range(stride // 4, n, stride)), final_test=list(range(3 * stride // 4, n, stride)))

class NoDepth:
    ds = None
    outdoor = True
    ref_scale = 0.25
    no_depth = True

    def __init__(self, seq, scene_name="scene.json"):
        self.seq = seq
        self.D = f"{P}/data/_unused/gt_blockout/{self.ds}/{seq}"
        self.sc = json.load(open(f"{self.D}/{scene_name}"))

    def frame_sets(self):
        return std_sets(len(self.sc["frames"]))

    def gt_depth(self, f, w, h):
        return np.zeros((h, w), np.float32)

    def rgb(self, f):
        return cv2.imread(os.path.normpath(os.path.join(self.D, self.sc["frames"][f]["image"])))

    def points(self):
        return np.zeros((0, 3), np.float32)

class Kitti360NoDepth(NoDepth):
    ds = "kitti360"

class RichNoDepth(NoDepth):

    ds = "rich"
    outdoor = False

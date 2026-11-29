"""PandaSet adapter (front_camera, 10 Hz, 80 frames of 1920x1080, pinhole, no distortion).
Data root: --pandaset_root or env PANDASET_ROOT = the directory that holds the sequence folders 001, 002, ...
Frames: full 16:9 image resized to 1024x576 (INTER_AREA, JPEG q95); K scaled by 1024/1920.
c2w: camera poses.json (position + heading quaternion w,x,y,z) are already camera-to-world in a z-up metric world, OpenCV axes.
GT boxes: annotations/cuboids/NN.pkl.gz, lidar 1 (sensor id 1) duplicates dropped; size = (length, width, height) = (dim_y, dim_x, dim_z)."""
import os, json, glob
import numpy as np, cv2
from .common import OW, OH, qmat, se3

SRC_WH = (1920, 1080)


def root(r=None):
    r = r or os.environ.get("PANDASET_ROOT")
    assert r, "set --pandaset_root or PANDASET_ROOT (directory with the PandaSet sequence folders 001, 002, ...)"
    return r


def list_segments(r=None):
    return sorted(os.listdir(root(r)))


def cams(seq, r=None):
    """-> list of image paths, c2w [n,4,4] (source world), K (source 1920x1080), times [n], src size"""
    C = f"{root(r)}/{seq}/camera/front_camera"
    P = json.load(open(f"{C}/poses.json")); I = json.load(open(f"{C}/intrinsics.json")); T = json.load(open(f"{C}/timestamps.json"))
    imgs = sorted(glob.glob(f"{C}/*.jpg"))
    c2w = np.stack([se3(qmat(p["heading"]["w"], p["heading"]["x"], p["heading"]["y"], p["heading"]["z"]),
                        [p["position"]["x"], p["position"]["y"], p["position"]["z"]]) for p in P])
    K = np.array([[I["fx"], 0, I["cx"]], [0, I["fy"], I["cy"]], [0, 0, 1.0]])
    return imgs, c2w, K, np.array(T, float), SRC_WH


def boxes(seq, i, r=None):
    """world boxes at frame i: list of dict(label, uuid, center, size(l,w,h), yaw, sensor)"""
    import pandas as pd
    df = pd.read_pickle(f"{root(r)}/{seq}/annotations/cuboids/{i:02d}.pkl.gz"); df.columns = [c.replace(".", "_") for c in df.columns]
    out = []
    for row in df.itertuples(index=False):
        d = row._asdict()
        out.append(dict(label=d["label"], uuid=d["uuid"], center=[d["position_x"], d["position_y"], d["position_z"]],
                        size=[d["dimensions_y"], d["dimensions_x"], d["dimensions_z"]], yaw=d["yaw"], sensor=d.get("cuboids_sensor_id", -1)))
    return out


def prepare(seq, frames_dir, r=None):
    """Write <frames_dir>/00000.jpg.. (1024x576) and return the segment in the adapter convention:
    dict(n, c2w [n,4,4] source world, K [3,3] for 1024x576, t [n] seconds from the first frame, src_size, scale, gt [list of boxes])"""
    imgs, c2w, K0, T, (SW, SH) = cams(seq, r); s = OW / SW; t = T - T[0]
    K = K0.copy(); K[:2] *= s
    os.makedirs(frames_dir, exist_ok=True)
    for i, p in enumerate(imgs):
        o = f"{frames_dir}/{i:05d}.jpg"
        if not os.path.isfile(o): cv2.imwrite(o, cv2.resize(cv2.imread(p), (OW, OH), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
    gt = []
    for i in range(len(imgs)):
        for b in boxes(seq, i, r):
            if b["sensor"] == 1: continue
            gt.append(dict(frame=i, label=b["label"], id=b["uuid"], center=b["center"], size=b["size"], yaw=b["yaw"]))
    return dict(n=len(imgs), c2w=c2w, K=K, t=t, src_size=(SW, SH), scale=s, gt=gt)


def thumbs_src(seq, r=None):
    """source image paths (for contact sheets)"""
    return sorted(glob.glob(f"{root(r)}/{seq}/camera/front_camera/*.jpg"))

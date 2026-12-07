"""HT-1 dense 2D person tracking for the walk human layer.
The blockout keyframes are ~1.5 fps (0.7 s apart), too sparse to keep identities across crossings / occlusion. This step reads the
ORIGINAL source video (30 / 60 fps) at ~10 fps, runs YOLOv8x (person) + BoT-SORT with camera-motion compensation, and stores every
dense frame's boxes + track ids + a small appearance descriptor (HSV histogram of upper / lower body halves). Keyframes are always
included exactly (src_frame_idx from the seqrun meta), so the dense ids can be attached to the keyframe 3D people later (ht_link.py).
Pixel coordinates are in the scene's W x H (same as scene.json frames).
usage: CUDA_VISIBLE_DEVICES=g python ht_track2d.py TAG OUT.npz [--fps 10]
env: miniconda3/envs/v2b_gvhmr (ultralytics 8.2.42)"""
import argparse, json, os, sys, time, tempfile
import numpy as np, cv2

P = (__import__("os").environ['V2B_PROJ'])
S = f"{P}/data/_scout"
ROOTS = [f"{S}/sekai_v2b_trial", f"{S}/gold_v2b_trial/video_new", f"{S}/walk_scaleup/up"]
YOLO_W = f"{P}/ckpt/gvhmr/yolo/yolov8x.pt"
TRK = """tracker_type: botsort
track_high_thresh: 0.35
track_low_thresh: 0.1
new_track_thresh: 0.45
track_buffer: 80
match_thresh: 0.8
fuse_score: True
gmc_method: sparseOptFlow
proximity_thresh: 0.5
appearance_thresh: 0.25
with_reid: False
"""


def meta_of(tag):
    for r in ROOTS:
        m = f"{r}/seqrun/spatialvid/skt-{tag}/meta.json"
        if os.path.exists(m):
            return json.load(open(m))
    raise SystemExit(f"no meta for {tag}")


def app_desc(img, b):
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    H, W = img.shape[:2]; x1, x2 = max(0, x1), min(W, x2); y1, y2 = max(0, y1), min(H, y2)
    if x2 - x1 < 4 or y2 - y1 < 8:
        return np.zeros(64, np.float16)
    c = img[y1:y2, x1 + (x2 - x1) // 6: x2 - (x2 - x1) // 6]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV); h = hsv.shape[0]
    out = []
    for part in (hsv[int(0.15 * h):int(0.5 * h)], hsv[int(0.5 * h):int(0.9 * h)]):
        hist = cv2.calcHist([part], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel()
        out.append(hist / (hist.sum() + 1e-6))
    return np.concatenate(out).astype(np.float16)


def frames_iter(meta, dense, W, H):
    src = meta["src"]; path = f"{S}/{src}"
    if not os.path.exists(path):
        path = f"{P}/data/{src}"
    if os.path.isdir(path):
        for i in dense:
            im = cv2.imread(f"{path}/image_{i:05d}.jpg")
            yield i, cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        return
    cap = cv2.VideoCapture(path); want = set(dense); i = 0; last = max(dense)
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(dense)); i = min(dense)
    while i <= last:
        ok, im = cap.read()
        if not ok:
            break
        if i in want:
            yield i, cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        i += 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("out"); ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    from ultralytics import YOLO
    meta = meta_of(a.tag); W, H = meta["W"], meta["H"]; key = [int(x) for x in meta["src_frame_idx"]]
    step = max(1, int(round(float(meta.get("src_fps", 30)) / a.fps)))
    dense = sorted(set(range(key[0], key[-1] + 1, step)) | set(key)); kpos = {s: k for k, s in enumerate(key)}
    tf = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, dir="/tmp"); tf.write(TRK); tf.close()
    model = YOLO(YOLO_W); t0 = time.time()
    rec = dict(src=[], key=[], box=[], conf=[], tid=[], app=[], fidx=[])
    for n, (i, im) in enumerate(frames_iter(meta, dense, W, H)):
        r = model.track(im, persist=True, classes=[0], conf=0.1, iou=0.6, imgsz=a.imgsz, tracker=tf.name, verbose=False)[0]
        bx = r.boxes
        if bx is not None and len(bx):
            xyxy = bx.xyxy.cpu().numpy(); cf = bx.conf.cpu().numpy()
            ids = bx.id.cpu().numpy().astype(int) if bx.id is not None else -np.ones(len(cf), int)
            for b, c, t in zip(xyxy, cf, ids):
                rec["fidx"].append(n); rec["src"].append(i); rec["key"].append(kpos.get(i, -1)); rec["box"].append(b)
                rec["conf"].append(c); rec["tid"].append(t); rec["app"].append(app_desc(im, b))
    os.unlink(tf.name)
    np.savez_compressed(a.out, **{k: np.array(v) for k, v in rec.items()}, dense=np.array(dense), keys=np.array(key), W=W, H=H,
                        step=step, src_fps=float(meta.get("src_fps", 30)))
    print(a.tag, "dense", len(dense), "boxes", len(rec["tid"]), "tracks", len(set(rec["tid"]) - {-1}), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

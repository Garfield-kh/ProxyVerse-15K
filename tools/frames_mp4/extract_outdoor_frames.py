#!/usr/bin/env python3
"""Extract outdoor frames from the source clips, following the frame index; gives the same jpg files as the original frame packages.

Usage:
    python3 extract_outdoor_frames.py --index outdoor_frames_index.json.gz --clips-root <outdoor_raw_clips dir> \
        --out <output dir> --seg outdoor_wbx01 [--seg ...]
    python3 extract_outdoor_frames.py --index ... --clips-root ... --out ... --all [--split train]

Output: <output dir>/<clip>/<source frame number>.jpg (5 digits, as in the original directories). Clips that already have all frames are skipped.

Same procedure as the frame extraction used to build the data:
  OpenCV decodes the source clip sequentially, keeps the source frame numbers listed in the index, cv2.resize to the width / height of the
  index (INTER_AREA), cv2.imwrite(..., [cv2.IMWRITE_JPEG_QUALITY, 95]).
Index outdoor_frames_index.json.gz: {clip: {"clip": path relative to --clips-root, "split":, "width":, "height":, "frames": [source frame numbers ...]}}

Requirements: opencv-python-headless (verified with the 4.11.0 pip wheel, which bundles libjpeg-turbo 3.0.3 and FFmpeg), numpy.
     With another OpenCV version or a self-built OpenCV, decoding and jpg encoding may no longer be byte-identical to the original frames.
"""
import argparse, gzip, json, os, sys


def extract(clip_path, frames, width, height):
    """Yields (frame number, jpg bytes) in increasing frame order. frames = list of source frame numbers."""
    import cv2
    want = sorted(set(int(x) for x in frames)); wi = 0; k = 0
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        raise RuntimeError("cannot open " + clip_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        while wi < len(want) and want[wi] < n:
            if not cap.grab():
                break
            if k == want[wi]:
                ok, im = cap.retrieve()
                if ok:
                    im = cv2.resize(im, (width, height), interpolation=cv2.INTER_AREA)
                    ok2, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not ok2:
                        raise RuntimeError("jpg encode failed at frame %d" % k)
                    yield k, buf.tobytes()
                wi += 1
            k += 1
    finally:
        cap.release()


def load_index(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--clips-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seg", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--split", default=None, help="with --all: only this split (train / val / test / other)")
    a = ap.parse_args()
    idx = load_index(a.index)
    segs = list(idx) if a.all else a.seg
    if not segs:
        sys.exit("give --seg or --all")
    bad = 0; missing = 0
    for seg in segs:
        e = idx.get(seg)
        if e is None:
            print("NOT IN INDEX", seg); bad += 1; continue
        if a.split and e.get("split") != a.split:
            continue
        clip_path = os.path.join(a.clips_root, e["clip"])
        if not os.path.exists(clip_path):
            # source clips of some sources (MiraData / Pexels) are not distributed, see README; an error with --seg, skipped with --all
            print("MISSING CLIP %s: %s (not in this release)" % (seg, e["clip"])); missing += 1
            if not a.all:
                bad += 1
            continue
        od = os.path.join(a.out, seg)
        if os.path.isdir(od) and len([n for n in os.listdir(od) if n.endswith(".jpg")]) == len(e["frames"]):
            print("skip (done)", seg); continue
        os.makedirs(od, exist_ok=True)
        n = 0
        for k, b in extract(clip_path, e["frames"], e["width"], e["height"]):
            with open(os.path.join(od, "%05d.jpg" % k), "wb") as f:
                f.write(b)
            n += 1
        if n != len(e["frames"]):
            print("FAIL %s: got %d frames, index lists %d" % (seg, n, len(e["frames"]))); bad += 1
        else:
            print("OK %s: %d frames %dx%d" % (seg, n, e["width"], e["height"]))
    if missing:
        print("missing clips (not in this release): %d" % missing)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

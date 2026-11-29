#!/usr/bin/env python3
"""Unpack a frame video + manifest (written by the frame packer) back into a jpg frame directory with the original file names, and self-check.

Usage:
    python3 unpack_mp4_to_frames.py <video.mp4> <manifest.frames.json> <output frame dir>

Self-checks (any failure exits non-zero and leaves no partial output directory):
    1. number of decoded frames == manifest n_frames
    2. resolution of every jpg == manifest width x height
    3. set of file names in the output directory == manifest frames
    4. one frame in 50: the 16x16 grey thumbnail of the decoded frame differs from the manifest thumbnail of the original by <= 4 grey levels
       on average (detects wrong / shifted frames; not a quality metric)
    5. only for mkv files packed with --mode copy: md5 of the sampled frames equals the original bytes

Note: H.264 is lossy, so the decoded jpg files are not byte-identical to the original jpg files (only mode=copy mkv files are).
      With the same ffmpeg version, repeated runs of this script on the same mp4 give byte-identical jpg files.

Fixed jpg settings: mjpeg encoder, -q:v 2, full-range 4:2:0 (yuvj420p), single-threaded encoding. Do not change them, otherwise the
decoded frames differ between users.

Requirements: ffmpeg >= 5.1 (uses -fps_mode; for older versions replace it with -vsync 0). Verified with ffmpeg 9.0.2.
      Python 3.8+ standard library only.
"""
import argparse, hashlib, json, os, shutil, struct, subprocess, sys, tempfile, time

JPG_QSCALE = "2"          # fixed
JPG_PIX_FMT = "yuvj420p"  # fixed
THUMB = 16
THUMB_TOL = 4.0


def jpeg_size(path):
    with open(path, "rb") as f:
        if f.read(2) != b"\xff\xd8":
            raise ValueError("not a jpeg: " + path)
        while True:
            b = f.read(1)
            if not b:
                raise ValueError("no SOF in " + path)
            if b != b"\xff":
                continue
            m = f.read(1)
            while m == b"\xff":
                m = f.read(1)
            mk = m[0]
            if mk in (0xD8, 0x01) or 0xD0 <= mk <= 0xD7:
                continue
            seglen = struct.unpack(">H", f.read(2))[0]
            if 0xC0 <= mk <= 0xCF and mk not in (0xC4, 0xC8, 0xCC):
                _, h, w = struct.unpack(">BHH", f.read(5))
                return w, h
            f.seek(seglen - 2, 1)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def thumb(ffmpeg, path):
    out = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", path, "-frames:v", "1",
         "-vf", "scale=%d:%d:flags=area,format=gray" % (THUMB, THUMB), "-f", "rawvideo", "-"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True).stdout
    if len(out) != THUMB * THUMB:
        raise RuntimeError("thumbnail failed for " + path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("manifest")
    ap.add_argument("out_dir")
    ap.add_argument("--threads", type=int, default=4, help="decoder threads (does not change the output bytes)")
    ap.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    a = ap.parse_args()

    with open(a.manifest) as f:
        man = json.load(f)
    names, n, w, h = man["frames"], man["n_frames"], man["width"], man["height"]
    if len(names) != n or len(set(names)) != n:
        sys.exit("bad manifest: frames list does not match n_frames")
    if os.path.isdir(a.out_dir) and os.listdir(a.out_dir):
        sys.exit("output dir not empty: " + a.out_dir)
    parent = os.path.dirname(os.path.abspath(a.out_dir))
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="unpack_", dir=parent)
    ok = False
    t0 = time.time()
    try:
        cmd = [a.ffmpeg, "-nostdin", "-v", "error", "-threads", str(a.threads), "-i", a.video, "-map", "0:v:0"]
        if man["mode"] == "copy":
            cmd += ["-c:v", "copy"]
        else:
            vf = []
            if (man["encoded_width"], man["encoded_height"]) != (w, h):
                vf.append("crop=%d:%d:0:0:exact=1" % (w, h))
            if man["codec"].get("pix_fmt") == "yuv420p":
                vf.append("scale=in_range=tv:out_range=pc")
            vf.append("format=" + JPG_PIX_FMT)
            cmd += ["-vf", ",".join(vf), "-c:v", "mjpeg", "-q:v", JPG_QSCALE, "-pix_fmt", JPG_PIX_FMT,
                    "-color_range", "pc", "-threads", "1"]
        cmd += ["-fps_mode", "passthrough", "-start_number", "0", "-f", "image2", os.path.join(tmp, "%06d.jpg")]
        subprocess.run(cmd, stdin=subprocess.DEVNULL, check=True)

        got = sorted(os.listdir(tmp))
        if len(got) != n:                                                    # check 1
            sys.exit("FAIL frame count: decoded %d, manifest %d" % (len(got), n))
        for i, name in enumerate(names):
            os.rename(os.path.join(tmp, "%06d.jpg" % i), os.path.join(tmp, "n_" + name))
        for name in names:
            os.rename(os.path.join(tmp, "n_" + name), os.path.join(tmp, name))
        for name in names:                                                   # check 2
            if jpeg_size(os.path.join(tmp, name)) != (w, h):
                sys.exit("FAIL resolution: %s is %s, manifest %dx%d" % (name, jpeg_size(os.path.join(tmp, name)), w, h))
        if sorted(os.listdir(tmp)) != sorted(names):                         # check 3
            sys.exit("FAIL names: output file names differ from manifest")
        worst = 0.0
        for name, s in man["samples"].items():                               # check 4 / 5
            p = os.path.join(tmp, name)
            ref = bytes.fromhex(s["thumb16_gray"])
            cur = thumb(a.ffmpeg, p)
            d = sum(abs(x - y) for x, y in zip(ref, cur)) / float(len(ref))
            worst = max(worst, d)
            if d > THUMB_TOL:
                sys.exit("FAIL content: %s thumbnail differs from original by %.2f gray levels (>%.1f)" % (name, d, THUMB_TOL))
            if man["mode"] == "copy" and md5_file(p) != s["md5"]:
                sys.exit("FAIL md5: %s differs from original (copy mode must be byte-exact)" % name)
        if os.path.isdir(a.out_dir):
            os.rmdir(a.out_dir)
        os.rename(tmp, a.out_dir)
        os.chmod(a.out_dir, 0o755)
        ok = True
    finally:
        if not ok:
            shutil.rmtree(tmp, ignore_errors=True)
    print("OK %s: %d frames %dx%d -> %s (names/count/resolution match manifest; "
          "sample thumbnail max diff %.2f gray levels%s), %.1fs" % (
              man["segment"], n, w, h, a.out_dir, worst,
              "; sample md5 byte-exact" if man["mode"] == "copy" else "", time.time() - t0))


if __name__ == "__main__":
    main()

"""Side-by-side videos for viewing (labels are drawn only here; the renders and p2v outputs stay clean). usage: python compose/compose.py <W> <key>
  <W>/page/<key>__<edit>.mp4 : real | v2p proxy (orig) | edited proxy | p2v from edited proxy   (edit = del / move / add / cutin / turn / brake / aggr)
  <W>/page/<key>__orig.mp4   : real | v2p proxy (orig) | p2v from orig proxy"""
import sys, os, json, subprocess
import numpy as np, cv2
W, key = sys.argv[1:3]; FF = os.environ.get("FFMPEG", "ffmpeg"); FP = os.environ.get("FFPROBE") or (FF[:-6] + "ffprobe" if FF.endswith("ffmpeg") else "ffprobe")
CW, CH, BAR = 640, 370, 26
def read(p):
    cap = cv2.VideoCapture(p); fr = []
    while True:
        ok, im = cap.read()
        if not ok: break
        fr.append(cv2.resize(im, (CW, CH), interpolation=cv2.INTER_AREA))
    return fr
def label(txt):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (CW, BAR), (20, 20, 20)); d = ImageDraw.Draw(im)
    f = None
    for fp in ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.isfile(fp): f = ImageFont.truetype(fp, 16); break
    d.text((8, 4), txt, fill=(235, 235, 235), font=f or ImageFont.load_default())
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
def write(out, cols, labels):
    n = min(len(c) for c in cols); top = np.concatenate([label(t) for t in labels], 1)
    H, Wd = CH + BAR, CW * len(cols)
    p = subprocess.Popen([FF, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{Wd}x{H}", "-r", "10", "-i", "-",
                          "-c:v", "libx264", "-crf", "23", "-g", "1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for i in range(n): p.stdin.write(np.concatenate([top, np.concatenate([c[i] for c in cols], 1)], 0).tobytes())
    p.stdin.close(); assert p.wait() == 0
    r = subprocess.run([FP, "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", out], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert int(r.stdout.strip()) == n, (out, r.stdout, n); return n
I = f"{W}/p2v/inputs"; G = f"{W}/p2v/gen"; O = f"{W}/page"; os.makedirs(O, exist_ok=True)
real = read(f"{I}/{key}__orig/ref.mp4"); po = read(f"{I}/{key}__orig/ctrl.mp4")
res = {}
if os.path.isfile(f"{G}/{key}__orig.mp4"):
    res["orig"] = write(f"{O}/{key}__orig.mp4", [real, po, read(f"{G}/{key}__orig.mp4")], ["real video", "v2p proxy (original)", "p2v from original proxy"])
EDITS = (("del", "delete a pedestrian"), ("move", "pedestrian re-routed across road"), ("add", "add a crossing pedestrian"),
         ("cutin", "car cuts in"), ("turn", "car turns ahead"), ("brake", "lead car brakes hard"), ("aggr", "car cuts in close (aggressive)"))
for e, nm in EDITS:
    if os.path.isfile(f"{G}/{key}__{e}.mp4"):
        res[e] = write(f"{O}/{key}__{e}.mp4", [real, po, read(f"{I}/{key}__{e}/ctrl.mp4"), read(f"{G}/{key}__{e}.mp4")],
                       ["real video", "v2p proxy (original)", f"edited proxy: {nm}", "p2v from edited proxy"])
print("COMPOSE_OK", key, res)

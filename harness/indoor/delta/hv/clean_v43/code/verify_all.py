"""verify_all.py (clean_v43): ffprobe check of every new clean clip -> C/verify.tsv (incremental, appends).
Per window: ffprobe -count_frames (full decode) -> width, height, decoded frames; any stderr text = decode error.
verdict OK if 640x480, decoded frames == n_input (manifest col 3), and no decoder error.
cols: window n_input width height nb_frames_decoded decode_errors size verdict
Usage: python verify_all.py [NPROC]"""
import os, sys, subprocess
from multiprocessing import Pool
C = (os.environ["V2B_HV"] + '/clean_v43'); FP = os.environ.get("FFPROBE", "ffprobe")
def one(a):
    w, ni = a; p = f"{C}/wm/{w}/final.mp4"
    r = subprocess.run(["nice", "-n", "19", FP, "-v", "error", "-threads", "1", "-count_frames", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height,nb_read_frames", "-of", "csv=p=0", p], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    x = (r.stdout.strip().split(",") + ["", "", ""])[:3]; err = r.stderr.strip().replace("\t", " ").replace("\n", " | ")[:200]
    ok = x[0] == "640" and x[1] == "480" and x[2] == str(ni) and not err and r.returncode == 0
    return "\t".join([w, str(ni), x[0], x[1], x[2], err or "-", str(os.path.getsize(p)), "OK" if ok else "BAD"])
if __name__ == "__main__":
    M = []
    for i, l in enumerate(open(C + "/manifest.tsv")):
        if i: c = l.split("\t"); M.append((c[0], int(c[2])))
    out = C + "/verify.tsv"; done = set()
    if os.path.isfile(out): done = {l.split("\t")[0] for l in open(out)}
    todo = [m for m in M if m[0] not in done and os.path.isfile(f"{C}/wm/{m[0]}/final.mp4")]
    f = open(out, "a")
    if not done: f.write("window\tn_input\twidth\theight\tnb_frames_decoded\tdecode_errors\tsize\tverdict\n")
    n = bad = 0
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as P:
        for row in P.imap_unordered(one, todo, chunksize=4):
            f.write(row + "\n"); f.flush(); n += 1; bad += row.endswith("BAD")
    print("verified", n, "BAD", bad, "total rows", len(done) + n - (0 if done else 0))

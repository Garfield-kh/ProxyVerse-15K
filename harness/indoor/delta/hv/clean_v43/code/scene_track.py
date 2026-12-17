"""scene_track.py (clean_v43): incremental record of the scene file used for each finished clean clip.
For every window with wm/WIN/final.mp4 not yet in C/scene_track.tsv: sha1 + mtime of the scene file (manifest col 5),
mtime of the source white-model mp4 (manifest col 4), size + mtime of the clean mp4.
cols: window source scene scene_sha1 scene_mtime src_mtime clean_mp4_size clean_mp4_mtime track_time flag
flag: ok | scene_newer_than_src (scene modified after the original white-model clip) | scene_newer_than_clean (scene modified after our re-render)
Usage: python scene_track.py [--final]   (--final: re-hash every tracked scene and report any sha1 change -> C/scene_changed.tsv)"""
import os, sys, hashlib, time
C = (os.environ["V2B_HV"] + '/clean_v43')
M = {}
for i, l in enumerate(open(C + "/manifest.tsv")):
    if i: c = l.rstrip("\n").split("\t"); M[c[0]] = c
out = C + "/scene_track.tsv"; T = {}
if os.path.isfile(out):
    for l in open(out):
        c = l.rstrip("\n").split("\t")
        if c[0] != "window": T[c[0]] = c
def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
ts = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
new = not os.path.isfile(out); f = open(out, "a"); n = 0
if new: f.write("window\tsource\tscene\tscene_sha1\tscene_mtime\tsrc_mtime\tclean_mp4_size\tclean_mp4_mtime\ttrack_time\tflag\n")
for w, m in M.items():
    if w in T: continue
    mp = f"{C}/wm/{w}/final.mp4"
    if not os.path.isfile(mp): continue
    sc, src = m[4], m[3]; st = os.stat(sc); ss = os.stat(src); cs = os.stat(mp)
    flag = "ok"
    if st.st_mtime > ss.st_mtime: flag = "scene_newer_than_src"
    if st.st_mtime > cs.st_mtime: flag = "scene_newer_than_clean"
    row = [w, m[5], sc, sha1(sc), ts(st.st_mtime), ts(ss.st_mtime), str(cs.st_size), ts(cs.st_mtime), ts(time.time()), flag]
    f.write("\t".join(row) + "\n"); f.flush(); T[w] = row; n += 1
f.close(); print("tracked", n, "total", len(T))
if "--final" in sys.argv:
    g = open(C + "/scene_changed.tsv", "w"); g.write("window\tscene\tsha1_at_render\tsha1_now\tscene_mtime_now\n"); k = 0
    for w, r in T.items():
        s = sha1(r[2])
        if s != r[3]: g.write("\t".join([w, r[2], r[3], s, ts(os.stat(r[2]).st_mtime)]) + "\n"); k += 1
    g.close(); print("scene changed since render:", k)

"""mk_clean_table2.py [OUT] (clean_v43 R3, fixed column schema):
refine_v41/p2v_pairs_v43_clean.tsv, one row per p2v_pairs_v42.tsv window (rev42 is only read), same order.
status ok = clean clip C/wm/WIN/final.mp4 exists and verify.tsv says OK (640x480, decoded frames == n_input, no decode error);
pending = tier 3 not rendered/verified yet; fail = tier 1/2 without a verified clip. clip_path is empty unless status ok.
n_frames/resolution from verify.tsv for ok rows, else n_input / empty. scene_sha1 from scene_track.tsv, else sha1 of the manifest scene."""
import os, sys, hashlib
C = (os.environ["V2B_HV"] + '/clean_v43'); R = (os.environ["V2B_HV"] + '/help9/R8/fix_v38/refine_v41')
OUT = sys.argv[1] if len(sys.argv) > 1 else R + "/p2v_pairs_v43_clean.tsv"
COLS = ["window_id", "recording", "home", "start_s", "end_s", "input_frames_dir", "clip_path", "n_frames", "resolution", "scene_sha1", "source", "tier", "status"]
def tsv(p):
    L = [l.rstrip("\n").split("\t") for l in open(p) if not l.startswith("#")]; return L[0], L[1:]
def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
H, P = tsv(R + "/p2v_pairs_v42.tsv"); ix = {c: i for i, c in enumerate(H)}
_, M = tsv(C + "/manifest.tsv"); scene = {x[0]: x[4] for x in M}
_, T = tsv(C + "/tier_v2.tsv"); tier = {x[0]: x[1] for x in T}
_, V = tsv(C + "/verify.tsv"); ver = {x[0]: x for x in V}
_, S = tsv(C + "/scene_track.tsv"); ssha = {x[0]: x[3] for x in S if len(x) > 3 and x[3]}
rows = []; cnt = {}
for x in P:
    w = x[ix["window"]]; t = tier[w]; clip = f"{C}/wm/{w}/final.mp4"; v = ver.get(w)
    ok = os.path.isfile(clip) and os.path.getsize(clip) > 0 and v is not None and v[-1] == "OK"
    st = "ok" if ok else ("pending" if t == "3" else "fail")
    sh = ssha.get(w) or (sha1(scene[w]) if os.path.isfile(scene[w]) else "")
    rows.append([w, x[ix["recording"]], w.split("_")[1], x[ix["start_s"]], x[ix["end_s"]], x[ix["input_frames_dir"]], clip if ok else "",
                 v[4] if ok else x[ix["n_input"]], f"{v[2]}x{v[3]}" if ok else "", sh, x[ix["source"]], t, st])
    cnt[(t, st)] = cnt.get((t, st), 0) + 1
with open(OUT + ".tmp", "w") as f:
    f.write("# p2v training pairs, no-label white-model clips (clean_v43 re-render of p2v_pairs_v42.tsv); status ok = clip verified "
            "(640x480, frames == input, full decode), pending = tier 3 not rendered yet (clip_path empty); tier 1 val/held-out, 2 train, 3 last/excluded candidates\n")
    f.write("\t".join(COLS) + "\n")
    for r in rows: f.write("\t".join(r) + "\n")
os.replace(OUT + ".tmp", OUT)
print("rows", len(rows), "by (tier,status)", sorted(cnt.items()), "missing_sha1", sum(1 for r in rows if not r[9]))

"""Write / update the p2v index for one segment: entries <key>__<edit> for every rendered <W>/render/<key>__<edit>.mp4
(ctl = torch render of that scene; window start = plan["start"] of <W>/edit/<key>/plan.json; first frame = real frame at that start).
usage: python pipeline/p2v_index.py <W> <key> [index.json, default <W>/p2v/index_<key>.json] [--edits orig,del,move,add,cutin,turn,brake,aggr]"""
import sys, json, os, argparse
ap = argparse.ArgumentParser(); ap.add_argument("W"); ap.add_argument("key"); ap.add_argument("index", nargs="?", default=None)
ap.add_argument("--edits", default="orig,del,move,add,cutin,turn,brake,aggr")
a = ap.parse_args(); W, key = a.W, a.key; I = a.index or f"{W}/p2v/index_{key}.json"
idx = json.load(open(I)) if os.path.isfile(I) else []
plan = json.load(open(f"{W}/edit/{key}/plan.json")); cams = json.load(open(f"{W}/v2p_in/cams/{key}.json")); n = len(cams["frames"])
t = [f["t"] for f in cams["frames"]]; fps = (n - 1) / (t[-1] - t[0])
for e in a.edits.split(","):
    c = f"{W}/render/{key}__{e}.mp4"
    if not os.path.isfile(c): continue
    k = f"{key}__{e}"; idx = [x for x in idx if x["key"] != k]
    idx.append(dict(key=k, domain="ad", src=key.split("_")[0], frames_dir=f"{W}/data/{key}/frames", ctl=c, n=n, fps=round(fps, 4), W=1024, H=576,
                    split="test_holdout", test_start=plan["start"], stride=1))
os.makedirs(os.path.dirname(os.path.abspath(I)), exist_ok=True); json.dump(idx, open(I, "w"), indent=1); print("INDEX", len(idx))

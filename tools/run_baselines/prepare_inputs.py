#!/usr/bin/env python3
"""Build the run directories for the two baselines on the 9 sample clips, from the files in samples/ only.

  python tools/run_baselines/prepare_inputs.py <WORK>        (samples: $PV_SAMPLES, else $PV_ROOT/data/samples)

Nothing inside samples/ is changed; everything goes to <WORK> (absolute paths, so the v2p / p2v scripts can be run from their own directories):

  <WORK>/v2p/ad/items.tsv                 driving items table (key subset split frames_dir start n W H fps cams_json cams_kind), frames_dir -> samples frames/
  <WORK>/v2p/ad/labels_ad_test/           <key>.npz (link to the sample copy) + <key>.json (copy with frames_dir / cams_json pointing into samples/)
  <WORK>/v2p/ad/bevlab_test/test/<key>.pkl, <WORK>/v2p/ad/cams/<key>.json, <WORK>/v2p/ad/times.npz, <WORK>/v2p/ad/keys.txt
  <WORK>/v2p/oi/labels_{outdoor,indoor}_test/, ground_{outdoor,indoor}_test/, bev_test/test/, times_test.npz   (test-data layout of scripts/test_oi_gpu.sh)
  <WORK>/v2p/oi/cams/<key>.json            per-frame K / c2w from the label npz (input of fixground.py for outdoor; same as the paper run)
  <WORK>/p2v/index_gold.json               p2v test index, control video = render_gold.mp4 (what the paper test used), 9 clips
  <WORK>/p2v/index_auto.json               same, control video = render.mp4 (automated scene), the 6 clips that have one
  <WORK>/p2v/index_paper.json              exactly the paper test inputs: as index_gold, except 2 indoor windows use p2v_input/ctl_paper_eval.mp4
"""
import os, sys, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.abspath(os.environ.get("PV_SAMPLES") or os.path.join(os.environ.get("PV_ROOT") or os.path.join(HERE, "..", ".."), "data", "samples"))   # <data root>/data/samples/
W = os.path.abspath(sys.argv[1]); assert not W.startswith(S + os.sep), "write outside samples/"
DOMS = {"driving": "ad", "outdoor": "outdoor", "indoor": "indoor"}
clips = {c: d for d in DOMS for c in sorted(os.listdir(f"{S}/{d}"))}
meta = json.load(open(f"{HERE}/p2v_meta.json"))


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(src, dst)


def fix_label_json(src, dst, frames_dir, cams=None):
    j = json.load(open(src)); j["frames_dir"] = frames_dir
    if cams and "cams_json" in j: j["cams_json"] = cams
    os.makedirs(os.path.dirname(dst), exist_ok=True); json.dump(j, open(dst, "w"), indent=1)


# ---------------- v2p ----------------
hdr = "key subset split frames_dir start n W H fps cams_json cams_kind".split()
rows = []; adk = []
for c, d in clips.items():
    C = f"{S}/{d}/{c}"; V = f"{C}/v2p_input"; fd = f"{C}/frames"
    if d == "driving":
        O = f"{W}/v2p/ad"; adk.append(c); m = meta[c]
        cj = f"{V}/cams/{c}.json"; link(cj, f"{O}/cams/{c}.json")
        rows.append([c, c.split("_")[0], "test_holdout", fd, "0", "100000", str(m["W"]), str(m["H"]), str(m["fps"]), cj, "r17"])
        link(f"{V}/labels/{c}.npz", f"{O}/labels_ad_test/{c}.npz")
        fix_label_json(f"{V}/labels/{c}.json", f"{O}/labels_ad_test/{c}.json", fd, cj)
        link(f"{V}/bev/{c}.pkl", f"{O}/bevlab_test/test/{c}.pkl")
    else:
        O = f"{W}/v2p/oi"; dom = DOMS[d]
        link(f"{V}/labels/{c}.npz", f"{O}/labels_{dom}_test/{c}.npz")
        fix_label_json(f"{V}/labels/{c}.json", f"{O}/labels_{dom}_test/{c}.json", fd)
        link(f"{V}/ground/{c}.npz", f"{O}/ground_{dom}_test/{c}.npz"); link(f"{V}/ground/{c}.json", f"{O}/ground_{dom}_test/{c}.json")
        link(f"{V}/bev/{c}.pkl", f"{O}/bev_test/test/{c}.pkl")
        z = np.load(f"{V}/labels/{c}.npz")
        missing = [int(f) for f in z["frames"] if not os.path.isfile(f"{fd}/{int(f):05d}.jpg")]
        assert not missing, (c, missing[:5])
        os.makedirs(f"{O}/cams", exist_ok=True)
        json.dump(dict(frames=[dict(frame=int(f), c2w=z["c2w"][i].tolist(), K=z["K"][i].tolist()) for i, f in enumerate(z["frames"])]), open(f"{O}/cams/{c}.json", "w"))
os.makedirs(f"{W}/v2p/ad", exist_ok=True)
with open(f"{W}/v2p/ad/items.tsv", "w") as f:
    f.write("\t".join(hdr) + "\n"); f.writelines("\t".join(r) + "\n" for r in rows)
open(f"{W}/v2p/ad/keys.txt", "w").write("\n".join(adk) + "\n")
link(f"{HERE}/times_test_ad_r62.npz", f"{W}/v2p/ad/times.npz")
link(f"{HERE}/times_test_r62c.npz", f"{W}/v2p/oi/times_test.npz")

# ---------------- p2v ----------------
gold, auto, paper = [], [], []
for c, d in clips.items():
    C = f"{S}/{d}/{c}"; e = dict(key=c, **meta[c])
    if d == "outdoor":                     # test60: frames of the per-frame gold scene, by file name (original-video frame numbers)
        sc = json.load(open(f"{C}/scene_gold.json"))
        e["frames"] = [f"{C}/frames/{os.path.basename(x['image'])}" for x in sc["frames"]]
    else:
        e["frames_dir"] = f"{C}/frames"
    assert len(e.get("frames") or os.listdir(e["frames_dir"])) == e["n"], c
    gold.append(dict(e, ctl=f"{C}/render_gold.mp4"))
    pe = f"{C}/p2v_input/ctl_paper_eval.mp4"        # 2 indoor windows: the paper p2v test used a people-fixed gold render (see README)
    paper.append(dict(e, ctl=pe if os.path.isfile(pe) else f"{C}/render_gold.mp4"))
    if os.path.isfile(f"{C}/render.mp4"): auto.append(dict(e, ctl=f"{C}/render.mp4"))
os.makedirs(f"{W}/p2v", exist_ok=True)
json.dump(gold, open(f"{W}/p2v/index_gold.json", "w"), indent=1)
json.dump(auto, open(f"{W}/p2v/index_auto.json", "w"), indent=1)
json.dump(paper, open(f"{W}/p2v/index_paper.json", "w"), indent=1)
print("PREPARE_DONE v2p driving", len(rows), "outdoor/indoor", len(clips) - len(rows), "p2v gold", len(gold), "auto", len(auto), "paper", len(paper), "->", W)

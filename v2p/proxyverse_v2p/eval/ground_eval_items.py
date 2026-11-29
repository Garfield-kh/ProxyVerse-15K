#!/usr/bin/env python3
"""head C (ground) TEST scoring = proxyverse_v2p/models/ground.py cmd_eval UNCHANGED (imported, file not modified), only the segment loader is replaced:
ground.load_pairs is hard-wired to val_holdout and dense.Seg refuses test, so here each segment is a dense.ImgSeg built from the
test items table (images + calibration + poses of cameras.json, allow_test) and is checked against the test label npz of the same key
(frames identical, K equal within 1e-4); K / c2w are then taken from the label npz exactly as dense.Seg does in the validation
run (they equal cameras.json except nuscenes_scene-0103, whose gold scene poses differ by up to 0.02). Ground reference = ground_ad_test (rasterised from the driving test GOLD scenes).
usage (cwd = v2p/): python -B scripts/eval_ground_items.py --items <test items tsv> --labels labels_ad_test --ground ground_ad_test
       --pred <ground infer dir> --out <json> [--every 2] [--keys_file txt]"""
import argparse, csv, json, os, sys
sys.dont_write_bytecode = True
import numpy as np
import proxyverse_v2p.models.ground as G
import proxyverse_v2p.models.dense as PR

ap = argparse.ArgumentParser()
ap.add_argument("--items", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--ground", required=True); ap.add_argument("--pred", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--every", type=int, default=1); ap.add_argument("--base_dir", default=""); ap.add_argument("--keys_file", default="")
ap.add_argument("--split", default="val_holdout"); ap.add_argument("--keys", default=""); ap.add_argument("--shard", default="0/1"); ap.add_argument("--raw", type=int, default=0)
a = ap.parse_args()
KEEP = set(l.strip() for l in open(a.keys_file) if l.strip()) if a.keys_file else None
ROWS = {r["key"]: r for r in csv.DictReader(open(a.items), delimiter="\t")}


def load_pairs_test(labels, ground, split):
    assert split == "val_holdout" and labels == a.labels and ground == a.ground       # the only call: cmd_eval
    segs = []
    for key in sorted(ROWS):
        if KEEP is not None and key not in KEEP: continue
        g = os.path.join(ground, key + ".npz")
        if not os.path.isfile(g) or not os.path.isfile(g[:-4] + ".json"): print("no ground label", key, flush=True); continue
        s = PR.ImgSeg(ROWS[key], True); assert s.split == "test_holdout" and not s.missing, (key, s.split, s.missing)
        m = json.load(open(os.path.join(labels, key + ".json"))); L = np.load(os.path.join(labels, key + ".npz"))
        assert m["split"] == "test_holdout" and m["key"] == key and (int(s.Wm), int(s.Hm)) == tuple(map(int, m["model_wh"])), (key, s.Wm, s.Hm, m["model_wh"])
        assert np.array_equal(np.asarray(L["frames"]).astype(int), np.asarray(s.frames).astype(int)), ("frames differ", key)
        assert np.allclose(np.asarray(L["K"], float), s.K, atol=1e-4), ("K differs", key)
        dc = float(np.abs(np.asarray(L["c2w"], float) - np.asarray(s.c2w, float)).max())
        if dc > 1e-4: print("note: c2w of cameras.json vs label npz (gold scene poses) differ by %.4f for %s; the label poses are used (as the validation Seg does)" % (dc, key), flush=True)
        s.K = np.asarray(L["K"], float); s.c2w = np.asarray(L["c2w"], float)          # = dense.Seg of the validation run: frames / K / c2w of the label npz
        gm = json.load(open(g[:-4] + ".json")); assert gm["split"] == "test_holdout" and gm["key"] == key
        s.gnpz = g; segs.append(s)
    print("r62 geval: segments", len(segs), flush=True)
    return segs


G.load_pairs = load_pairs_test
G.cmd_eval(a)

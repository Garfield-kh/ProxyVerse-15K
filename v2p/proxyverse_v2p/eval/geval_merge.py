#!/usr/bin/env python3
"""merges shard outputs of proxyverse_v2p/models/ground.py eval (run in shards by scripts/test_oi_cpu.sh) into one json with the SAME
summary formulas as ground.cmd_eval (summed confusion -> IoU / mIoU over classes 1.. / accuracy / gt cells; medians and p90 over the
concatenated per-cell height errors) + all per-segment rows. usage: python -B eval/geval_merge.py <out.json> <shard1.json> [<shard2.json> ...]"""
import json, pickle, sys
import numpy as np
out, parts = sys.argv[1], sys.argv[2:]
conf = {}; hd = {}; rows = []; names = None; args = None
for p in parts:
    j = json.load(open(p)); rows += j["segments"]; args = args or j["args"]
    try: r = pickle.load(open(p + ".raw.pkl", "rb"))
    except FileNotFoundError:
        assert not j["segments"], ("shard with segments but no raw file", p); continue
    names = names or r["names"]; assert names == r["names"]
    for g, cm in r["conf"].items(): conf[g] = conf.get(g, 0) + cm
    for g, d in r["sub_h"].items():
        for k, v in d.items(): hd.setdefault(g, {}).setdefault(k, []).append(v)
NC = len(names); summ = {}
for grp, cm in conf.items():
    iou = {names[k]: round(float(cm[k, k] / max(cm[k].sum() + cm[:, k].sum() - cm[k, k], 1)), 3) for k in range(NC)}
    h = {k: np.concatenate(v) if v else np.zeros(0) for k, v in hd[grp].items()}
    summ[grp] = dict(iou=iou, miou_ground4=round(float(np.mean([iou[n] for n in names[1:]])), 3), acc=round(float(np.trace(cm) / max(cm.sum(), 1)), 3),
                     gt_cells={names[k]: int(cm[k].sum()) for k in range(NC)},
                     **{f"h_abs_med_{k}": (round(float(np.median(v)), 3) if len(v) else None) for k, v in h.items()},
                     **{f"h_abs_p90_{k}": (round(float(np.percentile(v, 90)), 3) if len(v) else None) for k, v in h.items()},
                     confusion_rows_gt_cols_pred=cm.tolist())
    print("SUMMARY", grp, json.dumps({k: v for k, v in summ[grp].items() if k != "confusion_rows_gt_cols_pred"}), flush=True)
segmed = lambda k: round(float(np.nanmedian([r[k] for r in rows])), 3)
summ["per_segment_median"] = {k: segmed(k) for k in ("h_med", "h_med_bothground", "base_med", "base_noscale_med")}
rows.sort(key=lambda r: r["key"])
json.dump(dict(summary=summ, segments=rows, args=args, merged_from=parts), open(out, "w"), indent=1)
print("MERGE_DONE", len(rows), "segments from", len(parts), "shards")

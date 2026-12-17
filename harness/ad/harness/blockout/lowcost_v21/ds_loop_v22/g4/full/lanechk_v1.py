# READINESS-2 lanechk_v1.py RUN_DIR : replaces the quote-stripped inline heredoc of k2g_one_v3.sh (SyntaxError on every key).
# Lane rc not in (0, None) / status lane_missing / LANE/LOUD file present -> print them, exit 1. Otherwise exit 0.
import json, sys, os
d = json.load(open(os.path.join(sys.argv[1], "HARNESS.json"))); bad = []
for l in d.get("lanes", []):
    rc = l.get("rc"); lo = os.path.join(sys.argv[1], l["lane"]); lf = os.path.join(lo, "LOUD")
    if l.get("status") == "lane_missing" or (rc not in (0, None)) or os.path.exists(lf):
        bad.append("%s:rc=%s:%s%s" % (l["lane"], rc, l.get("status"), (":" + open(lf).read().strip()[:80]) if os.path.exists(lf) else ""))
print(" ".join(bad)); sys.exit(1 if bad else 0)

"""chk_summary.py CHK_IN.json : compact text of a chk_in.py result (counts before/after, gates, adopted fixes, metric, English fb items)."""
import sys, json
r = json.load(open(sys.argv[1]))
print("counts before:", r.get("counts_before")); print("counts after :", r.get("counts_after"))
g = r.get("gates") or {}
print("gates (gold max):", {k: (v["value"], v["gate"], "ok" if v["pass_"] else ("FAIL" if v["pass_"] is False else "report")) for k, v in g.items()})
print("metric before/after:", r.get("metric_before"), "->", r.get("metric_after"))
print("adopted fixes:", [s.get("det") for s in r.get("stages", []) if s.get("adopted")] or r.get("adopted"))
for it in (r.get("fb_items") or [])[:20]: print(" -", it[:400])
if r.get("summary_zh"): print(r["summary_zh"])

"""bigfix2.py DECIDE.jsonl OUTDIR: write OUTDIR/<win>/final.json = base scene (decide.scene, never overwritten) minus decide.drop tob ids; post.bigobj2 records it."""
import sys, os, json
for l in open(sys.argv[1]):
    d = json.loads(l); w = d["win"]; s = json.load(open(d["scene"])); drop = d["drop"]
    n0 = len(s["objects"]); s["objects"] = [o for o in s["objects"] if o["id"] not in drop]
    s.setdefault("post", {})["bigobj2"] = dict(code="R8/fix_v38/refine_v41/bigobj/mkA.py+bigfix2.py", base=d["scene"], dropped=drop, removed=n0 - len(s["objects"]))
    os.makedirs(os.path.join(sys.argv[2], w), exist_ok=True); p = os.path.join(sys.argv[2], w, "final.json")
    json.dump(s, open(p + ".tmp", "w")); os.rename(p + ".tmp", p)

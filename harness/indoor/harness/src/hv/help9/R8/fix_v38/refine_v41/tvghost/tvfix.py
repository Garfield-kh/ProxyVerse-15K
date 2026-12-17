"""tvfix.py (tvghost v2): apply decide.jsonl -> fix/WIN/final.json (new files only; the site scenes are read, never written).
ghost/ghostX: the person object is removed from the window.  seg: its poses/boxes inside each segment are removed (track kept elsewhere).
post.tvghost records what was removed.  usage: tvfix.py decide.jsonl OUTDIR"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from tvlib import jl
dec, od = sys.argv[1], sys.argv[2]; n = 0
for l in open(dec):
    r = json.loads(l); s = jl(r["scene"]); log = []
    A = {a["id"]: a for a in r["acts"]}; objs = []
    for o in s["objects"]:
        a = A.get(o.get("id")) if o.get("kind") == "human" else None
        if a is None: objs.append(o); continue
        if a["how"] in ("ghost", "ghostX"): log.append(dict(id=o["id"], how=a["how"], frames=len(o.get("poses") or {}))); continue
        inn = lambda f: any(x <= f <= y for x, y in a["segs"])
        P = {k: v for k, v in o["poses"].items() if not inn(int(k))}; dropped = len(o["poses"]) - len(P)
        o = dict(o); o["poses"] = P; o["boxes"] = [b for b in (o.get("boxes") or []) if not inn(int(b.get("frame", -1)))]
        if o.get("hide_frames"): o["hide_frames"] = [x for x in o["hide_frames"] if not inn(int(x))]
        log.append(dict(id=o["id"], how="seg", segs=a["segs"], frames=dropped))
        if P: objs.append(o)
    s["objects"] = objs; s.setdefault("post", {})["tvghost"] = dict(v="tvghost v2", removed=log, base=r["scene"])
    os.makedirs(os.path.join(od, r["win"]), exist_ok=True); t = os.path.join(od, r["win"], "final.json.tmp")
    json.dump(s, open(t, "w")); os.rename(t, t[:-4]); n += 1
print("written", n)

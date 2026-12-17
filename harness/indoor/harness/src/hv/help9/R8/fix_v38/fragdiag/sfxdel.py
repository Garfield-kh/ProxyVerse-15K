"""sfxdel.py IN.json OUT.json LOG.json  remove wall chunks from the semidense shell
(src contains 'sfx', category wall, horizontal length < 1.0 m) whose footprint centre lies >= .20 m inside a FREE-STANDING furniture
footprint (table / island / bed / sofa / couch / chair / seat / stool / ottoman; not bedside / console / vanity / cabinet / shelf /
counter / headboard, which stand against walls). Found: 16 chunks in 6 homes (Loc26 dining table 'tall beige board', Loc27 desk,
Loc35 sofa / chair, Loc44 couch, Loc49 bed, Loc34 bed / tv stand), 126 recordings. Nothing else changes."""
import sys, json, numpy as np
FUR = ("table", "island", "bed", "sofa", "couch", "chair", "seat", "stool", "ottoman")
NOT = ("bedside", "night", "side_table", "console", "vanity", "cabinet", "shelf", "counter", "headboard")
IN, OUT, LOG = sys.argv[1:4]; s = json.load(open(IN)); fb = []
for o in s["objects"]:
    c = (str(o.get("category", "")) + " " + o["id"]).lower()
    if o.get("kind") != "static" or not any(x in c for x in FUR) or any(x in c for x in NOT): continue
    for b in o.get("boxes", []):
        if b.get("frame", -1) == -1: fb.append((o["id"], np.array(b["center"], float), np.array(b["size"], float), np.array(b.get("R", np.eye(3)), float)))
rm = []
for o in s["objects"]:
    if "sfx" not in str(o.get("src", "")) or o.get("category") != "wall" or not o.get("boxes"): continue
    b = o["boxes"][0]; S = np.array(b["size"], float)
    if max(S[0], S[1]) >= 1.0: continue
    C = np.array(b["center"], float); hit = [f[0] for f in fb if np.min(f[2][:2] / 2 - np.abs(((C - f[1]) @ f[3])[:2])) >= .20]
    if hit: rm.append(dict(id=o["id"], size=np.round(S, 2).tolist(), inside=hit[0]))
ids = set(r["id"] for r in rm); s["objects"] = [o for o in s["objects"] if o["id"] not in ids]
s.setdefault("post", {})["sfxdel"] = dict(code="R8/fix_v38/fragdiag/sfxdel.py", removed=sorted(ids))
json.dump(s, open(OUT, "w")); json.dump(rm, open(LOG, "w"), indent=1); print(IN.split("/")[-2], json.dumps(rm))

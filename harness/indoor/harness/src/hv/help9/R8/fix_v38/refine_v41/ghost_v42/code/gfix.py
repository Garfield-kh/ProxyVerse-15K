"""ghost_v42 gfix.py DECIDE.jsonl OUTDIR : write OUTDIR/<win>/final.json with ghost people removed. Never overwrites existing scenes.
Base scene = hand-layer result (handfix4/chain6 or trialA/chain_all|chain) when it exists, else the current site scene (glib.site_scene).
When the hand layer was built on a different base than the site scene (bigobj / tvghost windows), objects whose id is missing from the site
scene are also removed (carry), so the site fixes are not lost.
DECIDE row: {"win": W, "acts": [{"id": ID, "how": "track"} | {"id": ID, "how": "frames", "frames": [..]}], "cls": "..."}"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from glib import *
dec, O = sys.argv[1], sys.argv[2]; n = 0
for l in open(dec):
    r = json.loads(l); w = r["win"]; hb, hst = hand_scene(w); sb, src = site_scene(w)
    if hst in ("fx_pending", "hand_missing"): print("WAIT", hst, w); continue
    base = hb or sb
    if not base: print("NOBASE", w); continue
    s = json.load(open(base)); carry = []
    if hb:
        bt = os.path.join(os.path.dirname(hb), "base.txt"); hbase = open(bt).read().strip() if os.path.exists(bt) else None
        if hbase and sb and os.path.realpath(hbase) != os.path.realpath(sb):
            sid = {o.get("id") for o in json.load(open(sb))["objects"]}; hid = {o.get("id") for o in json.load(open(hbase))["objects"]}
            carry = sorted(i for i in hid - sid if i is not None)
    drop = {a["id"] for a in r["acts"] if a["how"] == "track"} | set(carry)
    fr = {a["id"]: set(a["frames"]) for a in r["acts"] if a["how"] == "frames"}
    objs = []; done = []
    for o in s["objects"]:
        i = o.get("id")
        if i in drop: done.append(dict(id=i, how="track" if i not in carry else "carry")); continue
        if i in fr and isinstance(o.get("poses"), dict):
            F = fr[i]; o["poses"] = {k: v for k, v in o["poses"].items() if int(k) not in F}
            if isinstance(o.get("boxes"), list): o["boxes"] = [b for b in o["boxes"] if b.get("frame") not in F]
            if o.get("hide_frames"): o["hide_frames"] = [x for x in o["hide_frames"] if int(x) not in F]
            done.append(dict(id=i, how="frames", n=len(F)))
            if not o["poses"]: done[-1]["how"] = "frames_all"; continue
        objs.append(o)
    s["objects"] = objs; s.setdefault("post", {})
    if not isinstance(s["post"], dict): s["post"] = {"prev": s["post"]}
    s["post"]["ghost_v42"] = dict(base=base, base_md5=__import__("hashlib").md5(open(base, "rb").read()).hexdigest(), site=sb, hand=bool(hb), hand_status=hst, carry=carry, acts=done, cls=r.get("cls"))
    od = os.path.join(O, w); os.makedirs(od, exist_ok=True); p = os.path.join(od, "final.json")
    if os.path.exists(p): print("EXISTS skip", w); continue
    json.dump(s, open(p + ".tmp", "w")); os.rename(p + ".tmp", p); n += 1
print("written", n)

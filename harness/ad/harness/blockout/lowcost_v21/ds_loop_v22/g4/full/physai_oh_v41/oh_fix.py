#!/usr/bin/env python3
"""oh_fix.py SCENE_IN SCENE_OUT KEY TAGDIR [--log LOG.json] (physai_oh_v41): remove extra floating parts above the road surface.
Condition: oh_ask.keep() (photo segmentation: sky + vegetation >=0.5, building wall + pole/sign <=0.35, visible pixels >=2000) and Qwen agrees on two frames (or 2 of 3) answering
  Gantry group (G, without signal heads): D empty (only wires/sky) -> delete crossbeam and sign, keep posts (as poles);
  Floating part (P): D empty or E tree crown (and sky + vegetation >=0.6) -> delete this part (delete whole object for poly objects).
Floating parts also get LiDAR protection: oh_lidar.bridge_like (returns in volume and mostly empty under bridge) -> do not delete. Everything else unchanged. Write .new then mv; reject output = input."""
import json, os, sys, copy
C = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, C)
import oh_ask, oh_lidar
def decide(c, a, S=None, key=None):
    if not a or not oh_ask.keep(c): return None
    s = c["seg"]
    if c["kind"] == "P" and S is not None:
        c["lidar"] = oh_lidar.stats(S, key, c)
        if c["lidar"]["bridge_like"]: return None          # LiDAR shows a real bridge deck (returns in volume, empty under bridge) -> do not delete
    if c["kind"] == "G": return "del_gantry" if a.get("cls") == "empty" else None
    if a.get("cls") == "empty": return "del_part"
    if a.get("cls") == "tree" and s["sky"] + s["veg"] >= 0.6: return "del_part"
    return None
def main(sin, sout, key, td, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit("refuse: out aliases in")
    S = json.load(open(sin)); R = json.load(open(f"{td}/{key}/cand.json"))
    A = json.load(open(f"{td}/{key}/ask.json")) if os.path.exists(f"{td}/{key}/ask.json") else {}
    acts = []; delobj = set(); delpart = {}; stripG = set()
    byid = {o["id"]: i for i, o in enumerate(S["objects"])}
    for ci, c in enumerate(R["cands"]):
        d = decide(c, A.get(str(ci)), S, key)
        acts.append(dict(ci=ci, kind=c["kind"], id=c.get("gid") or c["id"], part=c.get("part"), seg=c.get("seg"), lidar=c.get("lidar"), ans=(A.get(str(ci)) or {}).get("ans"), act=d or "keep"))
        if d == "del_gantry":
            for m in c["members"]:
                o = S["objects"][m["oi"]]
                if o.get("parts") and any(str(p.get("role", "")).startswith("post") for p in o["parts"]): stripG.add(m["oi"])
                else: delobj.add(m["oi"])
        elif d == "del_part":
            if c.get("part") is None: delobj.add(c["oi"])
            else: delpart.setdefault(c["oi"], set()).add(c["part"])
    new = []
    for i, o in enumerate(S["objects"]):
        if i in delobj: continue
        if i in stripG:
            o = copy.deepcopy(o); o["parts"] = [p for p in o["parts"] if str(p.get("role", "")).startswith("post")]; o["category"] = "pole"
            o["oh_v41"] = "r22 gantry beam/signs removed (photo: only wires/sky)"
        elif i in delpart:
            o = copy.deepcopy(o); o["parts"] = [p for j, p in enumerate(o["parts"]) if j not in delpart[i]]
            o["oh_v41"] = f"removed overhead parts {sorted(delpart[i])} (photo: no structure over road)"
            if not o["parts"]: continue
        new.append(o)
    S["objects"] = new
    S["oh_v41"] = dict(n_del_obj=len(delobj), n_strip_gantry=len(stripG), n_del_part=sum(len(v) for v in delpart.values()))
    json.dump(S, open(sout + ".new", "w")); os.replace(sout + ".new", sout)
    L = dict(key=key, acts=acts, stat=S["oh_v41"])
    if logp: json.dump(L, open(logp + ".new", "w"), ensure_ascii=False, indent=1); os.replace(logp + ".new", logp)
    print(key, S["oh_v41"], [(a["id"], a["part"], a["act"]) for a in acts if a["act"] != "keep"])
if __name__ == "__main__":
    a = sys.argv[1:]; lg = None
    if "--log" in a: i = a.index("--log"); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    main(*a[:4], logp=lg)

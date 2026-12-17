

import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w2lib as W
BLD = ("building", "house", "facade", "wall")

def detect(S, ctx):
    out = []
    for i, o in enumerate(S["objects"]):
        if str(o.get("kind", "static")).lower() != "static":
            continue
        if not any(t in str(o.get("category", "")).lower() for t in BLD):
            continue
        if "parts" in o and isinstance(o["parts"], list) and len(o["parts"]) == 0:
            out.append(dict(code="EMPTY_PARTS", id=o["id"], i=i, category=o.get("category")))
    return out

def fix(S, ctx):
    S = json.loads(json.dumps(S)); hs = detect(S, ctx); log = dict(removed=0, logged_frozen=0, items=[])
    if ctx.get("frozen"):
        log["logged_frozen"] = len(hs); log["items"] = [dict(h, action="logged_frozen") for h in hs]; return S, log
    rm = {h["i"] for h in hs}
    S["objects"] = [o for i, o in enumerate(S["objects"]) if i not in rm]
    log["removed"] = len(rm); log["items"] = [dict(h, action="removed") for h in hs]
    return S, log

if __name__ == "__main__":
    W.cli("m_empty_parts", detect, fix)

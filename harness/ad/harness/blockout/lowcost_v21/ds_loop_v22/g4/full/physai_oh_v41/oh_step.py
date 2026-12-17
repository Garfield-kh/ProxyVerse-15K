#!/usr/bin/env python3
"""oh_step.py SCENE_IN SCENE_OUT KEY --log LOG.json (physai_oh_v41: extra floating structures above the road -> remove; runs after cls_step.py)
= oh_probe (rule-based candidates + photo segmentation + crops) -> oh_ask (Qwen qwen3.8, two frames must agree; only candidates that passed the photo-segmentation gate are asked) -> oh_fix (remove).
Intermediate files go to _oh/ next to SCENE_OUT. Gold segments and night/rain-tier segments (night_tier.json, or median brightness of the photo upper half < 70): Qwen is not asked, output unchanged."""
import json, os, sys, shutil
C = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, C)
import oh_probe, oh_ask, oh_fix
NIGHT = set((json.load(open(os.path.join(C, "..", "chain_physai_v40", "night_tier.json")))["keys"] if os.path.exists(os.path.join(C, "..", "chain_physai_v40", "night_tier.json")) else []))
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit("refuse: out aliases in")
    od = os.path.dirname(os.path.abspath(sout)); wd = os.path.join(od, "_oh"); os.makedirs(wd + "/" + key, exist_ok=True)
    def passthru(why):
        shutil.copyfile(sin, sout + ".new"); os.replace(sout + ".new", sout)
        if logp: json.dump(dict(key=key, skip=why), open(logp + ".new", "w")); os.replace(logp + ".new", logp)
        print(key, "skip", why)
    if key in oh_ask.GOLD: return passthru("gold")
    if key in NIGHT: return passthru("night_tier")
    oh_probe.main(sin, key, f"{wd}/{key}")
    R = json.load(open(f"{wd}/{key}/cand.json"))
    if not R["day"] or not R["cands"]: return passthru("night" if not R["day"] else "nocand")
    if any(oh_ask.keep(c) for c in R["cands"]): oh_ask.main(wd, [key])
    oh_fix.main(sin, sout, key, wd, logp)
if __name__ == "__main__":
    a = sys.argv[1:]; lg = None
    if "--log" in a: i = a.index("--log"); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    main(*a[:3], logp=lg)

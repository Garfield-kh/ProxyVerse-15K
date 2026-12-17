#!/usr/bin/env python3
"""cls_step.py SCENE_IN SCENE_OUT KEY --log LOG.json (physai_cls_v41 per-class changes, single-step version, runs after R3/r3_sky_v3.py)
= cls_probe (rules pick suspicious buildings/walls/fences + crops) -> cls_ask (Qwen qwen3.8, two frames agree) -> cls_fix_v2 (billboard -> thin board + pole, wire mesh / railing -> see-through fence, hedge -> hedge <= 3 m, vehicles recorded only).
Intermediate files go to _cls/ next to SCENE_OUT. Gold segments, night/rain tier segments (night_tier.json), night segments (median brightness of the upper photo half < 70): Qwen is not asked, output unchanged (logged as skip)."""
import json, os, sys, shutil
C = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, C)
import cls_probe, cls_ask, cls_fix_v2
NIGHT = set((json.load(open(os.path.join(C, '..', 'chain_physai_v40', 'night_tier.json')))['keys'] if os.path.exists(os.path.join(C, '..', 'chain_physai_v40', 'night_tier.json')) else []))   # supplement: night/rain tier list (cls_probe also has its own photo brightness check)
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    od = os.path.dirname(os.path.abspath(sout)); wd = os.path.join(od, '_cls'); os.makedirs(wd + '/' + key, exist_ok=True)
    def passthru(why):
        shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout)
        if logp: json.dump(dict(key=key, skip=why), open(logp + '.new', 'w')); os.replace(logp + '.new', logp)
        print(key, 'skip', why)
    if key in cls_ask.GOLD: return passthru('gold')
    if key in NIGHT: return passthru('night_tier')
    cls_probe.main(sin, key, f'{wd}/{key}')
    R = json.load(open(f'{wd}/{key}/cand.json'))
    if not R['day'] or not R['cands']: return passthru('night' if not R['day'] else 'nocand')
    if any(c.get('selected') and cls_ask.keep(c) for c in R['cands']): cls_ask.main(wd, [key])
    cls_fix_v2.main(sin, sout, key, wd, logp)
if __name__ == '__main__':
    a = sys.argv[1:]; lg = None
    if '--log' in a: i = a.index('--log'); lg = a[i + 1]; a = a[:i] + a[i + 2:]
    main(*a[:3], logp=lg)

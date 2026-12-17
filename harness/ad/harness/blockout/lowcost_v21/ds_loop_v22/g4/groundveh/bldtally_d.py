#!/usr/bin/env python
"""GROUNDVEH bldtally_d.py CAND_BLD_LOUD_JSON KEY (gveh_d): blocking BLD_LOST / BLD_COVDROP, never stricter than gold.
  gold keys (groundveh/gold_bldloud/KEY/bld_loud.json exists): gold-tally = bldtally.py rule (fires AND worse than gold's own value on the key).
  other keys: worst-gold thresholds (groundveh/gold_bld_worst.json, frozen): BLOCK when houses lost (count) > max gold lost count, or
              covdrop > max gold covdrop  -> by construction 0 of the 31 gold keys would be blocked.
Prints BLOCK <why> | OK | NOVERDICT."""
import json, sys, os
GV = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/groundveh')
try:
    c = json.load(open(sys.argv[1]))
except Exception:
    print('NOVERDICT'); sys.exit()
k = sys.argv[2]; gp = f'{GV}/gold_bldloud/{k}/bld_loud.json'
lost = max([v.get('lost', 0) for v in (c.get('bldlost') or {}).values()] or [0]); cd = c.get('covdrop'); why = []
if os.path.exists(gp):
    g = json.load(open(gp)); lf, cap = c.get('lost_frac'), c.get('lost_frac_cap', 0.67)
    glf = g.get('lost_frac') if g.get('lost_frac') is not None else -1.0; gcd = g.get('covdrop') if g.get('covdrop') is not None else -1.0
    if lf is not None and lf > cap and lf > glf + 1e-9: why.append(f'gold-tally LOST {lf:.2f}>cap {cap:.2f},gold {glf:.2f}')
    if cd is not None and cd > 0.25 and cd > gcd + 1e-9: why.append(f'gold-tally COVDROP {cd:.2f}>0.25,gold {gcd:.2f}')
else:
    W = json.load(open(f'{GV}/gold_bld_worst.json'))
    if lost > W['max_lost']: why.append(f"LOST {lost}>worst gold {W['max_lost']}")
    if cd is not None and cd > W['max_covdrop']: why.append(f"COVDROP {cd:.2f}>worst gold {W['max_covdrop']:.2f}")
print('BLOCK ' + ';'.join(why) if why else 'OK')

"""sd_step.py WIN IN.json OUT.json LOG.json : production step sd (after phys_fix). Removes oversized / phantom solid boxes that the
camera demonstrably sees through (sdray.py signal; rule as sdfix.py: solid closed categories, frac > 0.6, contra >= 50). Exam 10 windows / 6 houses:
better 3, same 7, worse 0 (Loc38 hood filling the view, Loc36 wine-rack block over the door, Loc36 floating dartboard)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, json, re
sys.path.insert(0, (V2B_HV + "/help9/R8")); import sdray
SOLID = re.compile(r"^(cabinet|appliance|hood|wine_rack|microwave|oven|dresser|wardrobe|nightstand|toilet|counter|countertop|dishwasher|washer|dryer|column|fireplace|dartboard|vanity|bathroom_vanity|water heater|furnace|radiator|bin)$")
w, inp, out, lg = sys.argv[1:5]
try: rows = sdray.run(w, path=inp)
except Exception as e: rows = []; print("SD_SKIP", w, str(e)[:80])
L = [(r[4], r[5], round(r[0], 2), r[1]) for r in rows if SOLID.match(r[5]) and r[0] > 0.6 and r[1] >= 50]
sc = json.load(open(inp)); ids = {x[0] for x in L}
if ids:
    sc["objects"] = [o for o in sc["objects"] if o.get("id") not in ids]
    if isinstance(sc.get("post"), dict): sc["post"]["sd_v38"] = L
json.dump(sc, open(out, "w")); json.dump(dict(win=w, removed=L), open(lg, "w"), ensure_ascii=False); print("SD", w, len(L))

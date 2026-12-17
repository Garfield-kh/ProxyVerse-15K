#!/usr/bin/env python3
"""guard3.py START.json IN.json OUT.json: compare a session result with its start. Eye-height rule (Loc32: session raised the lower floor .68 m because points were missing under +.3; camera height over floor was 1.53 m on both storeys with the old floor, so the score was wrong):
floors are not the session's to move. Any floor piece whose height changed by more than TOL is restored from the start, any start floor that vanished is put back. Prints a change summary: deleted / added / moved static pieces, and any scene-wide vertical shift."""
import json, sys
import numpy as np
TOL = .1
st = json.load(open(sys.argv[1])); s = json.load(open(sys.argv[2])); by0 = {str(o["id"]): o for o in st["objects"]}; by1 = {str(o["id"]): o for o in s["objects"]}
isf = lambda o: "floor" in str(o.get("category")).lower() and o.get("poly")
fz = lambda o: float(np.mean([p[2] for p in o["poly"]]))
rest = []
for i, o in by0.items():
    if not isf(o): continue
    n = by1.get(i)
    if n is None: s["objects"].append(o); rest.append((i, "gone")); continue
    if not n.get("poly") or abs(fz(n) - fz(o)) > TOL:
        n.clear(); n.update(o); rest.append((i, "moved"))
pos = lambda o: np.mean([p["center"] for p in (o.get("parts") or o.get("boxes") or []) if "center" in p] or [[np.nan] * 3], 0)
mv = []; dz = []
for i, o in by0.items():
    n = by1.get(i)
    if n is None or o.get("kind") == "human" or isf(o): continue
    d = pos(n) - pos(o)
    if np.isfinite(d).all() and np.linalg.norm(d) > .02: mv.append((i, str(o.get("category")), d.round(2).tolist())); dz.append(d[2])
hum = lambda x: {i for i, o in x.items() if o.get("kind") == "human"}
dele = [(i, str(o.get("category"))) for i, o in by0.items() if i not in by1 and o.get("kind") != "human" and not isf(o)]
add = [(i, str(o.get("category"))) for i, o in by1.items() if i not in by0]
print(f"floors restored {len(rest)} {rest[:6]}"); print(f"deleted {len(dele)} {dele[:14]}"); print(f"added {len(add)} {add[:14]}"); print(f"moved {len(mv)} big_dz {sum(abs(x) > .1 for x in dz)}"); [print(" ", m) for m in sorted(mv, key=lambda m: -np.linalg.norm(m[2]))[:12]]
print("humans start/result", len(hum(by0)), len(hum(by1)))
json.dump(s, open(sys.argv[3], "w"), ensure_ascii=False)

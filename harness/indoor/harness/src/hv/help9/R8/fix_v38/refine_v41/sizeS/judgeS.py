"""judgeS.py VER FIXDIR LIST OUT.jsonl : numbers per window, base = scene of VER (sizescan.scene_path), new = FIXDIR/WIN/final.json (absent = unchanged).
 photo runs: plib.person_runs + guard.worse/better (same judge as refine_v41 judge_num.py); edge: first / last frame of every person identical (seams);
 max person move; collision frames (pelvis/knees/ankles in a solid or wall) before / after; byte-identical check when unchanged."""
import sys, os, json, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import sizescan as SZ, plib, guard, wobfix as WB
VER, FD, LIST, OUTP = sys.argv[1:5]
def coll(s):
    S, Wl, Se, Oc = WB.boxes_of(s); S = S + Wl; n = 0
    if not S: return 0
    for o in s["objects"]:
        if SZ.person_ok(o):
            for v in o["poses"].values():
                if v: n += int(WB.inside(np.array(v, float)[[0, 4, 5, 7, 8]], S).any())
    return n
def one(w):
    r = dict(w=w); a_p = SZ.scene_path(VER, w); b_p = f"{FD}/{w}/final.json"
    try:
        if not os.path.exists(b_p): r["changed"] = False; return r
        r["changed"] = True; a = plib.jl(a_p); b = plib.jl(b_p); SB = plib.sam_boxes(a); rr = plib.person_runs(a, b, SB)
        r["runs"] = [(q["id"], q["run"], q.get("iou_b"), q.get("iou_a"), "worse" if guard.worse(q) else ("better" if guard.better(q) else "")) for q in rr]
        r["nworse"] = sum(q[4] == "worse" for q in r["runs"]); r["nbetter"] = sum(q[4] == "better" for q in r["runs"])
        A = {o["id"]: o for o in a["objects"]}; B = {o["id"]: o for o in b["objects"]}; mv = 0.; edge = 0; nonhum = 0
        for k, o in A.items():
            if o.get("kind") != "human" or not o.get("poses"):
                if json.dumps(o, sort_keys=True) != json.dumps(B[k], sort_keys=True): nonhum += 1
                continue
            fr = sorted((int(f) for f, v in o["poses"].items() if v));
            for f in fr:
                d = float(np.abs(np.array(o["poses"][str(f)]) - np.array(B[k]["poses"][str(f)])).max()); mv = max(mv, d)
                if f in (0, 359) and d > 1e-9: edge += 1
        r.update(maxmove=round(mv, 3), edge_changed=edge, nonhuman_changed=nonhum, coll=[coll(a), coll(b)])
    except Exception as e: r["err"] = repr(e)[:200]
    return r
if __name__ == "__main__":
    ws = [l.split()[-1] for l in open(LIST) if l.strip()]
    with Pool(12) as p: L = p.map(one, ws)
    with open(OUTP, "w") as f:
        for r in L: f.write(json.dumps(r) + "\n")
    ch = [r for r in L if r.get("changed")]
    print("windows", len(L), "changed", len(ch), "err", sum("err" in r for r in L), "| windows with a worse photo run", sum(r.get("nworse", 0) > 0 for r in ch),
          "with better", sum(r.get("nbetter", 0) > 0 for r in ch), "| edge frames changed", sum(r.get("edge_changed", 0) for r in ch),
          "| non-human objects changed", sum(r.get("nonhuman_changed", 0) for r in ch), "| collision frames more", sum(1 for r in ch if r.get("coll") and r["coll"][1] > r["coll"][0]))
    for r in ch:
        if r.get("nworse") or r.get("err"): print("  WORSE/ERR", r["w"], r.get("err"), [q for q in r.get("runs", []) if q[4] == "worse"])

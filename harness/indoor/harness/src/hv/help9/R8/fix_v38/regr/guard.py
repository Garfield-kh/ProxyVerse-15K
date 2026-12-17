"""guard.py WIN OUTDIR [RUNROOT]   reads a finished chain run, never writes into it
Post-chain guard, generic (no window / recording / object names).  Base = the scene the chain hands to seamfix (last accepted step output).
 P  people, every step, per person per run of changed frames: the step's result is kept only if its agreement with the SAM person boxes of the
    same frames is not worse than the state accepted so far (median IoU drop >= .10 and >= 40 % of matched frames worse = rolled back to the
    accepted state on that run).  Deliberate removals (>= 50 % of the run hidden / deleted) and runs without >= 5 matched frames are not judged.
 B  openB3 said 'drawer_only' (the photo is open, the new version has no drawer model) and dropped an existing open state -> that object keeps
    the open state it had before the step.
 A  absent3d hid a piece that absent3e (steps/absent3e_i.py) keeps as 'keep_displaced' (present, off its spot) -> unhidden (object + shell pieces).
 T  tabobj4 items: an item that comes within 1 m of the lens and covers > 3 % of the image for >= 15 frames in any window of the recording is not
    added (placement error is magnified there); flat kinds are pressed to a 3 cm sheet lying on the table.
Writes OUTDIR/WIN/log.json always, OUTDIR/WIN/final.json only when something changed.  Order in a roll-out: guard -> wobfix -> seamfix -> render."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
import sys, os, json, copy, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plib
HERE = os.path.dirname(os.path.abspath(__file__))
FLAT = ("board", "game", "puzzle", "paper", "book", "magazine", "mat", "tablet", "laptop", "plate", "tray", "card", "notebook", "folder")
THIN = 0.03
def worse(r): return r.get("matched", 0) >= 5 and r["gone"] < 0.5 * r["n"] and r["iou_a"] - r["iou_b"] <= -0.10 and r["worse"] >= 0.4 * r["matched"]
def better(r): return r.get("matched", 0) >= 5 and r["iou_a"] - r["iou_b"] >= 0.10 and r["better"] >= 0.4 * r["matched"]
def restore(dst, src, frames):
    """person object dst takes src's pose / box / hidden state on frames"""
    fs = set(frames); sp = src.get("poses") or {}
    for f in fs:
        k = str(f)
        if k in sp: dst["poses"][k] = sp[k]
        else: dst["poses"].pop(k, None)
    sb = {b.get("frame"): b for b in src.get("boxes") or []}
    dst["boxes"] = [b for b in dst.get("boxes") or [] if b.get("frame") not in fs] + [sb[f] for f in sorted(fs) if f in sb]
    dst["boxes"].sort(key=lambda b: b.get("frame", -1))
    sh = set(int(x) for x in (src.get("hide_frames") or [])); dh = set(int(x) for x in (dst.get("hide_frames") or []))
    nh = sorted((dh - fs) | (sh & fs))
    if nh or "hide_frames" in dst: dst["hide_frames"] = nh
def tob_table(tab=HERE + "/scan/tob_drop.json"):
    return json.load(open(tab)) if os.path.exists(tab) else {}
def a3e_table(p=HERE + "/scan/a3e.out"):
    T = {}
    if os.path.exists(p):
        for l in open(p):
            try: x = json.loads(l); T[(x["w"].rsplit("_", 2)[0], x["obj"])] = x.get("act")
            except Exception: pass
    return T
def main(w, OUT, RUN, only="PBAT"):
    D = RUN + "/" + w; recs = [json.loads(l) for l in open(D + "/chain.jsonl")]; rec = w.rsplit("_", 2)[0]
    ch = [r for r in recs if r["step"] != "seamfix" and r.get("status") == "changed" and r.get("out") and os.path.exists(r["out"])]
    base_p = ch[-1]["out"] if ch else recs[0]["inp"]
    base = plib.jl(base_p); log = dict(w=w, base=base_p, P=[], Pkeep=[], B=[], A=[], T=[], Tflat=[])
    # ---- P
    if "P" in only and ch:
        SB = plib.sam_boxes(base); s0 = plib.jl(recs[0]["inp"])
        acc = {o["id"]: copy.deepcopy(o) for o in s0["objects"] if o.get("kind") == "human"}; rej = {}; cache = {recs[0]["inp"]: s0}
        for r in ch:
            d = r.get("diff") or {}
            if d and not any(str(i).startswith("pq") or "person" in str(i) for i in d.get("modified", []) + d.get("added", []) + d.get("removed", [])): continue
            sb = plib.jl(r["out"])
            fake = dict(frames=sb["frames"], width=sb["width"], height=sb["height"], objects=list(acc.values()))
            rr = plib.person_runs(fake, sb, SB); new = {o["id"]: copy.deepcopy(o) for o in sb["objects"] if o.get("kind") == "human"}
            for x in rr:
                fr = range(x["run"][0], x["run"][1] + 1); e = dict(step=r["step"], id=x["id"], run=x["run"], iou_b=x.get("iou_b"), iou_a=x.get("iou_a"), n=x["n"])
                if worse(x):
                    restore(new[x["id"]], acc[x["id"]], fr)
                    e["repeat"] = bool(rej.get(x["id"], set()) & set(fr)); rej.setdefault(x["id"], set()).update(fr); log["P"].append(e)
                else:
                    e["better"] = better(x); log["Pkeep"].append(e)
                    if x["id"] in rej: rej[x["id"]] -= set(fr)
            acc = new
        if any(rej.values()):
            for i, o in enumerate(base["objects"]):
                if o.get("kind") == "human" and o["id"] in acc and rej.get(o["id"]): base["objects"][i] = acc[o["id"]]
    ids = {o["id"]: o for o in base["objects"]}
    # ---- B
    for r in recs:
        if "B" in only and r["step"] == "openB3" and r.get("status") == "changed" and os.path.exists(r.get("out", "")):
            a = plib.jl(r["inp"]); b = plib.jl(r["out"]); acts = {}
            try:
                for x in plib.jl(D + "/06_openB3.log.json").get("changes", []): acts.setdefault(x.get("obj"), []).append(x.get("act"))
            except Exception: pass
            hasb = set(o["id"].split("__openB")[0] for o in b["objects"] if "__openB" in o["id"])
            for o in a["objects"]:
                bid = o["id"].split("__openB")[0]
                if "__openB" in o["id"] and bid not in hasb and "drawer_only" in acts.get(bid, []) and o["id"] not in ids and bid in ids:
                    base["objects"].append(o); ids[o["id"]] = o
                    ao = [q for q in a["objects"] if q["id"] == bid][0]; ids[bid]["hide_frames"] = ao.get("hide_frames") or []
                    if bid not in log["B"]: log["B"].append(bid)
        # ---- A
        if "A" in only and r["step"] == "absent3d" and r.get("status") == "changed" and os.path.exists(r.get("out", "")):
            T = a3e_table(); keep = [i for i, a_ in (r.get("extra") or {}).get("acts", []) if a_ == "hide" and T.get((rec, i)) == "keep_displaced"]
            if keep:
                a = {o["id"]: o for o in plib.jl(r["inp"])["objects"]}
                for o in base["objects"]:
                    if (o["id"] in keep or o.get("shell_of") in keep) and o["id"] in a and (o.get("hide_frames") or []) != (a[o["id"]].get("hide_frames") or []):
                        o["hide_frames"] = a[o["id"]].get("hide_frames") or []
                        if not o["hide_frames"]: o.pop("hide_frames")
                log["A"] = keep
    # ---- T
    if "T" in only:
        drop = set(tob_table().get(rec, [])); keepo = []
        for o in base["objects"]:
            if o.get("tob"):
                if o["id"] in drop: log["T"].append(o["id"]); continue
                nm = (str(o.get("name", "")) + " " + str(o.get("category", ""))).lower()
                if any(k in nm for k in FLAT):
                    ch_ = False
                    for p in (o.get("boxes") or []) + (o.get("parts") or []):
                        if "size" in p and p["size"][2] > THIN + 1e-6:
                            p["center"] = list(p["center"][:2]) + [p["center"][2] - p["size"][2] / 2 + THIN / 2]; p["size"] = list(p["size"][:2]) + [THIN]; ch_ = True
                    if ch_: log["Tflat"].append(o["id"])
            keepo.append(o)
        base["objects"] = keepo
    changed = bool(log["P"] or log["B"] or log["A"] or log["T"] or log["Tflat"]); log["changed"] = changed
    os.makedirs(f"{OUT}/{w}", exist_ok=True)
    if changed:
        base.setdefault("post", {})["regr_guard"] = dict(code="R8/fix_v38/regr/guard.py", P=len(log["P"]), B=log["B"], A=log["A"], T=log["T"], Tflat=log["Tflat"])
        json.dump(base, open(f"{OUT}/{w}/final.tmp.json", "w")); os.replace(f"{OUT}/{w}/final.tmp.json", f"{OUT}/{w}/final.json")
    json.dump(log, open(f"{OUT}/{w}/log.json", "w"), ensure_ascii=False)
    return log
if __name__ == "__main__":
    lg = main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else (V2B_HV + "/help9/R8/fix_v38/full_v40/run"), os.environ.get("GUARD_ONLY", "PBAT"))
    print(json.dumps({k: (v if k != "Pkeep" else len(v)) for k, v in lg.items()}, ensure_ascii=False))

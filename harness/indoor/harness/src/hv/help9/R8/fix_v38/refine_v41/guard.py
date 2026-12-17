"""guard.py WIN OUTDIR [RUNROOT]   (1) steps in OFF (sit4) are rolled back whole,
 (2) a rejected change is carried through later steps that did not touch the person on those frames, (3) camin is run again after a person
 roll-back, (4) T gate = refine_v41/tob_drop.json (conservative), flat items pressed only when >= FLAT_MIN thick.  Reads a finished chain run, never writes into it.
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
THIN = 0.03; FLAT_MIN = 0.12; NOTFLAT = ("laptop", "computer"); OFF = tuple(x for x in os.environ.get("GUARD_OFF", "sit4").split(",") if x)
CAMIN = (V2B_HV + "/help9/R8/fix_v38/fix2_people/ppl_camin_v3c.py")
NOGATE = tuple(x for x in os.environ.get("GUARD_NOGATE", "camin").split(",") if x); NEAR_M = float(os.environ.get("GUARD_NEAR", 0.45)); IOU_MIN = float(os.environ.get("GUARD_IOUMIN", 0.3))
def neardist(o, frames, fr):
    """min distance (m) root joint -> camera of person o on the frames fr where it is shown; None when it is not shown there"""
    hf = set(int(x) for x in (o.get("hide_frames") or [])); ps = o.get("poses") or {}; d = []
    for f in fr:
        if f in hf or str(f) not in ps or f >= len(frames): continue
        p = ps[str(f)][0]; c = frames[f]["c2w"]; d.append(sum((p[k] - c[k][3]) ** 2 for k in range(3)) ** .5)
    return round(min(d), 3) if d else None
def pstate(o, f, _c={}):
    k = id(o)
    if k not in _c: _c[k] = ({b.get("frame"): b for b in o.get("boxes") or []}, set(int(x) for x in (o.get("hide_frames") or [])), o)
    bx, hd, _ = _c[k]; return json.dumps([(o.get("poses") or {}).get(str(f)), bx.get(f), f in hd], sort_keys=True)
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
def tob_table(tab=HERE + "/tob_drop.json"):
    return json.load(open(tab)) if os.path.exists(tab) else {}
def a3e_table(p=HERE + "/../regr/scan/a3e.out"):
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
        acc = {o["id"]: copy.deepcopy(o) for o in s0["objects"] if o.get("kind") == "human"}; rej = {}; off = {}; log["carry"] = 0
        for r in ch:
            d = r.get("diff") or {}
            if d and not any(str(i).startswith("pq") or "person" in str(i) for i in d.get("modified", []) + d.get("added", []) + d.get("removed", [])): continue
            sb = plib.jl(r["out"])
            if any(rej.values()) or any(off.values()):      # carry: rejected frames this step did not touch (or frames of an OFF step) stay at the accepted state
                si = {o["id"]: o for o in plib.jl(r["inp"])["objects"] if o.get("kind") == "human"}
                for o in sb["objects"]:
                    i = o.get("id")
                    if o.get("kind") != "human" or i not in acc or not (rej.get(i) or off.get(i)): continue
                    fs = set(off.get(i, ())) | set(f for f in rej.get(i, ()) if i in si and pstate(o, f) == pstate(si[i], f))
                    if fs: restore(o, acc[i], fs); log["carry"] += len(fs)
            fake = dict(frames=sb["frames"], width=sb["width"], height=sb["height"], objects=list(acc.values()))
            rr = plib.person_runs(fake, sb, SB); new = {o["id"]: copy.deepcopy(o) for o in sb["objects"] if o.get("kind") == "human"}
            for x in rr:
                fr = range(x["run"][0], x["run"][1] + 1); e = dict(step=r["step"], id=x["id"], run=x["run"], iou_b=x.get("iou_b"), iou_a=x.get("iou_a"), n=x["n"])
                back = (worse(x) or (r["step"] in OFF and not better(x))) and r["step"] not in NOGATE
                if back:
                    e["dmin"] = neardist(acc[x["id"]], sb["frames"], fr)
                    if e["dmin"] is not None and e["dmin"] < NEAR_M: back = False; e["noback"] = "near"
                    elif x.get("iou_b") is not None and x["iou_b"] < IOU_MIN: back = False; e["noback"] = "lowiou"
                if back:
                    e["off"] = r["step"] in OFF and not worse(x)
                    if r["step"] in OFF: off.setdefault(x["id"], set()).update(fr)
                    restore(new[x["id"]], acc[x["id"]], fr)
                    e["repeat"] = bool(rej.get(x["id"], set()) & set(fr)); rej.setdefault(x["id"], set()).update(fr); log["P"].append(e)
                else:
                    e["better"] = better(x); log["Pkeep"].append(e)
                    if x["id"] in rej: rej[x["id"]] -= set(fr)
            acc = new
        if any(rej.values()) or any(off.values()):
            for i, o in enumerate(base["objects"]):
                if o.get("kind") == "human" and o["id"] in acc and (rej.get(o["id"]) or off.get(o["id"])): base["objects"][i] = acc[o["id"]]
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
                if any(k in nm for k in FLAT) and not any(k in nm for k in NOTFLAT):
                    ch_ = False
                    for p in (o.get("boxes") or []) + (o.get("parts") or []):
                        if "size" in p and p["size"][2] >= FLAT_MIN:
                            p["center"] = list(p["center"][:2]) + [p["center"][2] - p["size"][2] / 2 + THIN / 2]; p["size"] = list(p["size"][:2]) + [THIN]; ch_ = True
                    if ch_: log["Tflat"].append(o["id"])
            keepo.append(o)
        base["objects"] = keepo
    changed = bool(log["P"] or log["B"] or log["A"] or log["T"] or log["Tflat"]); log["changed"] = changed
    os.makedirs(f"{OUT}/{w}", exist_ok=True)
    # ---- camin again after a person roll-back (the camin of the chain saw the rolled-back position); its result goes through the same P gate
    if log["P"] and os.environ.get("GUARD_CAMIN", "1") == "1":
        import subprocess
        ti = f"{OUT}/{w}/camin_in.json"; to = f"{OUT}/{w}/camin_out.json"; tl = f"{OUT}/{w}/camin.log.json"; json.dump(base, open(ti, "w"))
        for p in (to, tl):
            if os.path.exists(p): os.remove(p)
        try: rc = subprocess.run([sys.executable, CAMIN, w, ti, to, tl], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=1800).returncode
        except Exception as ex: rc = -1
        cm = dict(rc=rc, runs=0, back=0)
        if rc == 0 and os.path.exists(to):
            sb = plib.jl(to)
            if len(sb["frames"]) == len(base["frames"]) and set(o["id"] for o in sb["objects"]) == set(o["id"] for o in base["objects"]):
                SB = plib.sam_boxes(base); rr = plib.person_runs(base, sb, SB); new = {o["id"]: o for o in sb["objects"] if o.get("kind") == "human"}; old = {o["id"]: o for o in base["objects"] if o.get("kind") == "human"}
                for x in rr:
                    cm["runs"] += 1
                    if worse(x) and "camin" not in NOGATE: restore(new[x["id"]], old[x["id"]], range(x["run"][0], x["run"][1] + 1)); cm["back"] += 1
                if cm["runs"] > cm["back"]: base = sb
        log["camin2"] = cm
        for p in (ti, to):
            if os.path.exists(p): os.remove(p)
    if not changed and os.path.exists(f"{OUT}/{w}/final.json"): os.remove(f"{OUT}/{w}/final.json")      # stale output of an earlier run of this guard
    if changed:
        base.setdefault("post", {})["regr_guard"] = dict(code="R8/fix_v38/refine_v41/guard.py gate2", off=list(OFF), nogate=list(NOGATE), near_m=NEAR_M, iou_min=IOU_MIN, P=len(log["P"]), B=log["B"], A=log["A"], T=log["T"], Tflat=log["Tflat"])
        json.dump(base, open(f"{OUT}/{w}/final.tmp.json", "w")); os.replace(f"{OUT}/{w}/final.tmp.json", f"{OUT}/{w}/final.json")
    json.dump(log, open(f"{OUT}/{w}/log.json", "w"), ensure_ascii=False)
    return log
if __name__ == "__main__":
    lg = main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else (V2B_HV + "/help9/R8/fix_v38/full_v40/run"), os.environ.get("GUARD_ONLY", "PBAT"))
    print(json.dumps({k: (v if k != "Pkeep" else len(v)) for k, v in lg.items()}, ensure_ascii=False))

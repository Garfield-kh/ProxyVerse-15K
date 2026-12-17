import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
s = open("guard_R.py").read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:50], s.count(a)); s = s.replace(a, b)
rep("\"\"\"guard.py WIN OUTDIR [RUNROOT]   (regr agent R;", "\"\"\"guard.py WIN OUTDIR [RUNROOT]   (refine_v41 agent P = regr/guard.py of agent R + (1) steps in OFF (sit4) are rolled back whole,\n (2) a rejected change is carried through later steps that did not touch the person on those frames, (3) camin is run again after a person\n roll-back, (4) T gate = refine_v41/tob_drop.json (conservative), flat items pressed only when >= FLAT_MIN thick.  Original header:  (regr agent R;")
rep("THIN = 0.03\n", ("THIN = 0.03; FLAT_MIN = 0.12; NOTFLAT = (\"laptop\", \"computer\"); OFF = tuple(x for x in os.environ.get(\"GUARD_OFF\", \"sit4\").split(\",\") if x)\nCAMIN = \"" + V2B_HV + "/help9/R8/fix_v38/fix2_people/ppl_camin_v3c.py\"\ndef pstate(o, f, _c={}):\n    k = id(o)\n    if k not in _c: _c[k] = ({b.get(\"frame\"): b for b in o.get(\"boxes\") or []}, set(int(x) for x in (o.get(\"hide_frames\") or [])), o)\n    bx, hd, _ = _c[k]; return json.dumps([(o.get(\"poses\") or {}).get(str(f)), bx.get(f), f in hd], sort_keys=True)\n"))
rep("def tob_table(tab=HERE + \"/scan/tob_drop.json\"):", "def tob_table(tab=HERE + \"/tob_drop.json\"):")
rep("def a3e_table(p=HERE + \"/scan/a3e.out\"):", "def a3e_table(p=HERE + \"/../regr/scan/a3e.out\"):")
rep("acc = {o[\"id\"]: copy.deepcopy(o) for o in s0[\"objects\"] if o.get(\"kind\") == \"human\"}; rej = {}; cache = {recs[0][\"inp\"]: s0}",
    "acc = {o[\"id\"]: copy.deepcopy(o) for o in s0[\"objects\"] if o.get(\"kind\") == \"human\"}; rej = {}; off = {}; log[\"carry\"] = 0")
rep("            sb = plib.jl(r[\"out\"])\n", """            sb = plib.jl(r["out"])
            if any(rej.values()) or any(off.values()):      # carry: rejected frames this step did not touch (or frames of an OFF step) stay at the accepted state
                si = {o["id"]: o for o in plib.jl(r["inp"])["objects"] if o.get("kind") == "human"}
                for o in sb["objects"]:
                    i = o.get("id")
                    if o.get("kind") != "human" or i not in acc or not (rej.get(i) or off.get(i)): continue
                    fs = set(off.get(i, ())) | set(f for f in rej.get(i, ()) if i in si and pstate(o, f) == pstate(si[i], f))
                    if fs: restore(o, acc[i], fs); log["carry"] += len(fs)
""")
rep("                if worse(x):\n", "                if worse(x) or r[\"step\"] in OFF:\n                    e[\"off\"] = r[\"step\"] in OFF and not worse(x)\n                    if r[\"step\"] in OFF: off.setdefault(x[\"id\"], set()).update(fr)\n")
rep("        if any(rej.values()):\n", "        if any(rej.values()) or any(off.values()):\n")
rep("if o.get(\"kind\") == \"human\" and o[\"id\"] in acc and rej.get(o[\"id\"]): base[\"objects\"][i] = acc[o[\"id\"]]", "if o.get(\"kind\") == \"human\" and o[\"id\"] in acc and (rej.get(o[\"id\"]) or off.get(o[\"id\"])): base[\"objects\"][i] = acc[o[\"id\"]]")
rep("                if any(k in nm for k in FLAT):", "                if any(k in nm for k in FLAT) and not any(k in nm for k in NOTFLAT):")
rep("    os.makedirs(f\"{OUT}/{w}\", exist_ok=True)\n    if changed:", "    os.makedirs(f\"{OUT}/{w}\", exist_ok=True)\n    if not changed and os.path.exists(f\"{OUT}/{w}/final.json\"): os.remove(f\"{OUT}/{w}/final.json\")      # stale output of an earlier run of this guard\n    if changed:")
rep("if \"size\" in p and p[\"size\"][2] > THIN + 1e-6:", "if \"size\" in p and p[\"size\"][2] >= FLAT_MIN:")
rep("    changed = bool(log[\"P\"] or log[\"B\"] or log[\"A\"] or log[\"T\"] or log[\"Tflat\"]); log[\"changed\"] = changed\n    os.makedirs(f\"{OUT}/{w}\", exist_ok=True)\n",
"""    changed = bool(log["P"] or log["B"] or log["A"] or log["T"] or log["Tflat"]); log["changed"] = changed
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
                    if worse(x): restore(new[x["id"]], old[x["id"]], range(x["run"][0], x["run"][1] + 1)); cm["back"] += 1
                if cm["runs"] > cm["back"]: base = sb
        log["camin2"] = cm
        for p in (ti, to):
            if os.path.exists(p): os.remove(p)
""")
rep("code=\"R8/fix_v38/regr/guard.py\"", "code=\"R8/fix_v38/refine_v41/guard.py\", off=list(OFF)")
import os
# ---- (B) steps in NOGATE (camin) never go through the person gate; (A) no roll-back that would leave the person
#      nearer than NEAR_M to the camera or whose rolled-back state itself matches the photo below IOU_MIN (a roll-back must not put a person in the lens);
#      (C) steps in OFF (sit4) are no longer rolled back whole: only their runs that are not "better" are rolled back.
rep(("CAMIN = \"" + V2B_HV + "/help9/R8/fix_v38/fix2_people/ppl_camin_v3c.py\"\n"), """CAMIN = "<V2B_HV>/help9/R8/fix_v38/fix2_people/ppl_camin_v3c.py"
NOGATE = tuple(x for x in os.environ.get("GUARD_NOGATE", "camin").split(",") if x); NEAR_M = float(os.environ.get("GUARD_NEAR", 0.45)); IOU_MIN = float(os.environ.get("GUARD_IOUMIN", 0.3))
def neardist(o, frames, fr):
    \"\"\"min distance (m) root joint -> camera of person o on the frames fr where it is shown; None when it is not shown there\"\"\"
    hf = set(int(x) for x in (o.get("hide_frames") or [])); ps = o.get("poses") or {}; d = []
    for f in fr:
        if f in hf or str(f) not in ps or f >= len(frames): continue
        p = ps[str(f)][0]; c = frames[f]["c2w"]; d.append(sum((p[k] - c[k][3]) ** 2 for k in range(3)) ** .5)
    return round(min(d), 3) if d else None
""")
rep("""                if worse(x) or r["step"] in OFF:
                    e["off"] = r["step"] in OFF and not worse(x)
""", """                back = (worse(x) or (r["step"] in OFF and not better(x))) and r["step"] not in NOGATE
                if back:
                    e["dmin"] = neardist(acc[x["id"]], sb["frames"], fr)
                    if e["dmin"] is not None and e["dmin"] < NEAR_M: back = False; e["noback"] = "near"
                    elif x.get("iou_b") is not None and x["iou_b"] < IOU_MIN: back = False; e["noback"] = "lowiou"
                if back:
                    e["off"] = r["step"] in OFF and not worse(x)
""")
rep("                    if worse(x): restore(new[x[\"id\"]], old[x[\"id\"]], range(x[\"run\"][0], x[\"run\"][1] + 1)); cm[\"back\"] += 1", "                    if worse(x) and \"camin\" not in NOGATE: restore(new[x[\"id\"]], old[x[\"id\"]], range(x[\"run\"][0], x[\"run\"][1] + 1)); cm[\"back\"] += 1")
rep("code=\"R8/fix_v38/refine_v41/guard.py\", off=list(OFF)", "code=\"R8/fix_v38/refine_v41/guard.py gate2\", off=list(OFF), nogate=list(NOGATE), near_m=NEAR_M, iou_min=IOU_MIN")
open(os.environ.get("MKG_OUT", "guard.py"), "w").write(s)

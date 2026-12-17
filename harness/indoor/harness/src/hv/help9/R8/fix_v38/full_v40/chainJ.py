#!/usr/bin/env python
"""chainJ.py (full_v40 copy of v8b chain8.py) WIN [--gpu N] [--redo STEP]   (v8 = v7 + four conflict fixes, small test only; chain.py / run/ untouched)
v8: run dir integ/v8/run8 (v7 windows copied in, paths rewritten); (a) camin0 = ppl_camin_v3c --scan right after h2_people
  (v8b: scan only; seat3f skips the runs camin will reseat/hide; Loc13_mdtff4h); (b) seat3f step runs v8/steps/seat3g_i.py (stand_shift gates: skip_moved_furn via INTEG_MOVED/INTEG_BASE,
  stand_at_limit, stand_photo_worse, stand_occluded); (c) furnfit5 step runs v8/steps/furnfit6_i.py (reject_outside); (d) tabclear7 step
  runs v8/steps/tabclear8_i.py (area_grow gate).  Step NAMES kept (seat3f/furnfit5/tabclear7) so the v7 records before them stay valid;
  chain.jsonl extra 'ver' says which script ran.
--- v7 docstring follows ---
chain.py WIN [--gpu N] [--redo STEP]   (indoor rev30 integration; small test only, production untouched)
One window = one chain.  Input = n6f/<WIN>/scene.json (read only).  Every step reads the previous step's output.
Order (why: integ/ORDER.md):
  furniture / walls : sfxdel -> chairq (home vote) -> reloc2 -> furnfit5 -> absent2 -> absent3d -> openB3 -> bigobj -> lentH
v3: furnfit5 (borrowed furniture a little off / too big) after reloc2, only objects reloc2 did not move;
  absent3d (extra furniture, two qwen signals) after absent2, only objects absent2 did not hide (fragdiag/furn).
  people            : h2_people (detect, qwen evidence, DeepSeek decide, apply+recheck) -> seat3f -> tabclear7
v7: nearfix3 (person pulled up to the lens by place.py -> monocular body; fb_v40/nearfix3.py IN OUT,
  called as is) after tabclear7, before camin.  seamfix (per recording) is NOT a chain step: integ/seampass.py runs it after every
  window's chain is complete (it needs the neighbouring windows) and appends a 'seamfix' record + new final.json.
v6: sit4 ("photo sits, model stands next to a seat", fragdiag/sit4/sit4.py, called as is with IN as
  3rd argument) after seat3f, before tabclear7.
v5: tabobj4 (small items on table tops; fragdiag/tob) at the end of the furniture stage. Decided once per
  recording on the base scenes (fragdiag/tob/tabobj4.py REC integ/tob, no windows) -> integ/tob/REC.items.json; applied here per window
  with the same rule (table id exists, its top at the item's z) plus, for the chain: items are skipped when their table is hidden on every
  frame or its geometry differs from the base scene (moved / scaled by reloc2 / furnfit5 / chairq: the item would float).
v4: tabclear7 (legs / knees through a table top; fragdiag/knee) after seat3f, before camin.
  wearer / held     : camin v3c -> phone v3 -> hand v3c
v2 (checker suggestion adopted): lentH moved into the furniture stage; full-scene invariants (frames, K, size, unique ids);
  output parse/check inside the step's try; reloc2 candidate failure reverts the step; lentH lock owner-only; --redo at/before h2
  drops h2 det/evid/plan; final.json removed when a run starts; step log removed before the step; hide/pose frame counts in diff;
  --retry_failed reruns steps that failed to execute (not ones rejected by a check).
Per step the chain checks generically (same code for every step and window):
  output parses, same frame list (t, c2w) as the input, every number finite, at most MAXDROP of the static objects removed.
  Fail -> the step is reverted (next step reads the step's input) and the reason is logged.
Every step writes run/<WIN>/NN_<step>.json (only when changed) + .log.json + .out; run/<WIN>/chain.jsonl one line per step:
  {step, status: changed|nochange|reverted|need_gpu|skipped, sec, diff: {added, removed, modified}, reason}.
Steps already in chain.jsonl (status not need_gpu) are not rerun (resume); --redo STEP drops that step and everything after it.
Final scene: run/<WIN>/final.json (= last accepted output).  Exit 3 = stopped at h2 apply waiting for a GPU (rerun with --gpu on a machine with a free GPU)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_QWEN_HP = _v2b_os.environ["V2B_QWEN_HP"]
import sys, os, re, json, glob, math, time, shutil, subprocess, hashlib
import numpy as np

O = (V2B_HV + "/help9/R8/fix_v38/full_v40"); HV = (V2B_HV); N6 = HV + "/e42w/n6f"; F = HV + "/help9/R8/fix_v38"; I = F + "/integ"; ST = I + "/steps"
V8 = I + "/v8"; RUN = O + "/run"; ST8 = O + "/steps8b"
PY = sys.executable
STEPS = ["sfxdel", "chairq", "reloc2", "furnfit5", "absent2", "absent3d", "openB3", "bigobj", "lentH", "tabobj4", "h2_people", "camin0", "seat3f", "sit4", "tabclear7", "nearfix3", "camin", "phone", "hand"]
MAXDROP = .25
TMO = 3600

def jl(p): return json.load(open(p))
def run(cmd, out, env=None, timeout=TMO):
    e = dict(os.environ); e.update(env or {})
    with open(out, "a") as fo:
        fo.write("$ " + " ".join(cmd) + "\n"); fo.flush()
        try: r = subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=e, timeout=timeout)
        except subprocess.TimeoutExpired: fo.write("TIMEOUT\n"); return 124
    return r.returncode

def clean(od, w):
    """stale outputs of an earlier run of this step (only this window's files in this window's own step dir)"""
    for p in glob.glob(f"{od}/{w}*.json"): os.remove(p)

# ---------------- generic checks ----------------
def frames_sig(s): return hashlib.md5(json.dumps([s.get("width"), s.get("height")] + [(f.get("frame"), f.get("t"), f.get("c2w"), f.get("K"), f.get("image")) for f in s["frames"]]).encode()).hexdigest()
def nhide(o): return len(o.get("hide_frames") or [])
def nposes(o): return len(o.get("poses") or {}) + sum(1 for b in o.get("boxes") or [] if b.get("frame", -1) != -1)
def finite(x):
    if isinstance(x, float): return math.isfinite(x)
    if isinstance(x, dict): return all(finite(v) for v in x.values())
    if isinstance(x, list): return all(finite(v) for v in x)
    return True
def diff(a, b):
    A = {str(o.get("id")): o for o in a["objects"]}; B = {str(o.get("id")): o for o in b["objects"]}
    mod = [k for k in A if k in B and json.dumps(A[k], sort_keys=True) != json.dumps(B[k], sort_keys=True)]
    hid = sum(nhide(B[k]) - nhide(A[k]) for k in mod); pf = sum(nposes(B[k]) - nposes(A[k]) for k in mod)
    return dict(added=sorted(set(B) - set(A)), removed=sorted(set(A) - set(B)), modified=sorted(mod), hide_frames_delta=hid, perframe_delta=pf)
def check(inp, out):
    a = jl(inp); b = jl(out)
    if not isinstance(b.get("objects"), list) or not isinstance(b.get("frames"), list): return None, "bad output structure"
    ids = [str(o.get("id")) for o in b["objects"]]
    if len(ids) != len(set(ids)) and len([str(o.get("id")) for o in a["objects"]]) == len(set(str(o.get("id")) for o in a["objects"])): return None, "duplicate object ids"
    if frames_sig(a) != frames_sig(b): return None, "frames / camera / image size changed"
    d = diff(a, b); B = {str(o.get("id")): o for o in b["objects"]}
    bad = [k for k in d["added"] + d["modified"] if not finite(B[k])]
    if bad: return d, "non-finite numbers in " + ",".join(bad[:5])
    ns = sum(1 for o in a["objects"] if o.get("kind") == "static")
    rs = sum(1 for o in a["objects"] if o.get("kind") == "static" and str(o.get("id")) in d["removed"])
    if ns and rs > MAXDROP * ns: return d, f"removed {rs}/{ns} static objects"
    return d, None

# ---------------- steps: each returns (out_path or None, extra) ----------------
def s_sfxdel(w, inp, o, L):
    rc = run([PY, F + "/fragdiag/sfxdel.py", inp, o, L], L[:-9] + ".out"); return (o if rc == 0 and os.path.exists(o) else None), dict(rc=rc)

CQ_A = ["有靠背的椅子", "没有靠背的凳子、脚凳或软凳", "沙发或扶手椅", "桌子或柜子", "看不清或被挡住"]
def cq_pool(home):
    """chairq votes of every window of this home that has a chairq2 log: this chain's runs + the chairq / chairq2 test logs."""
    V = {}
    seen = set()
    for d in (O + "/votes/chairq", F + "/fragdiag/cqh", F + "/fragdiag/cq"):
        for p in glob.glob(f"{d}/{home}_*.log.json"):
            wn = os.path.basename(p)[:-9]
            if wn in seen: continue
            seen.add(wn)
            try: recs = jl(p)
            except Exception: continue
            for r in recs:
                if isinstance(r, dict) and "votes" in r: V.setdefault(r["id"], []).extend(r["votes"])
    return V
def s_chairq(w, inp, o, L):
    vd = O + "/votes/chairq"; rc = 0      # votes are made in a separate pass first (vote.sh) so the home pool is frozen before any decision
    if not os.path.exists(f"{vd}/{w}.log.json"): rc = run([PY, ST + "/chairq2_i.py", w, vd], L[:-9] + ".out", env=dict(INTEG_IN=inp), timeout=5400)
    if rc != 0 or not os.path.exists(f"{vd}/{w}.log.json"): return None, dict(rc=rc)
    home = w.split("_")[0] + "_" + w.split("_")[1]; pool = cq_pool(home); mine = {r["id"]: r for r in jl(f"{vd}/{w}.log.json")}
    s = jl(inp); log = []; changed = False
    for oid, r in mine.items():
        ob = next((x for x in s["objects"] if str(x.get("id")) == oid), None)
        if ob is None: continue
        b = [x for x in ob.get("boxes", []) if x.get("frame", -1) == -1]
        C = np.array(b[0]["center"], float); S = np.array(b[0]["size"], float); R = np.array(b[0].get("R", np.eye(3)), float)
        hv = [v for v in pool.get(oid, []) if v in CQ_A[:4]]; wv = [v for v in r["votes"] if v in CQ_A[:4]]
        rec = dict(id=oid, home_votes={a: hv.count(a) for a in CQ_A[:4]}, win_votes=wv)
        if S[2] < .85 or "stool" in oid.lower(): rec["act"] = "keep_already_backless"          # chairq2 v2 gate
        elif len(hv) >= 6:                                                                        # whole-home vote (rule)
            st, ch = hv.count(CQ_A[1]) / len(hv), hv.count(CQ_A[0]) / len(hv)
            top = all(hv.count(CQ_A[1]) > hv.count(x) for x in (CQ_A[0], CQ_A[2], CQ_A[3]))      # strictly most (a tie is not "most")
            rec["act"] = "to_ottoman" if (st >= .5 and top and ch <= .10) else "keep_home_vote"
        else:                                                                                     # too few home votes: chairq2 window rule
            rec["act"] = "to_ottoman" if (len(wv) == 3 and all(v == CQ_A[1] for v in wv)) else "keep"
        if rec["act"] == "to_ottoman":      # identical transform to chairq2.py
            bot = C - R @ np.array([0, 0, S[2] / 2]); nc = bot + R @ np.array([0, 0, .225])
            ob["parts"] = [dict(shape="box", center=nc.round(4).tolist(), size=[float(S[0]), float(S[1]), .45], R=R.tolist())]
            ob["boxes"] = [dict(b[0], center=nc.round(4).tolist(), size=[float(S[0]), float(S[1]), .45])] + [x for x in ob["boxes"] if x.get("frame", -1) != -1]
            ob["category"] = "ottoman"; ob["chairq"] = "integ chairq home vote / window 3/3"; changed = True
        log.append(rec)
    json.dump(log, open(L, "w"), ensure_ascii=False, indent=1)
    if not changed: return None, dict(acts=[(x["id"], x["act"]) for x in log])
    s.setdefault("post", {})["chairq"] = dict(code="R8/fix_v38/integ/chain.py chairq (chairq2 votes + home vote)", changed=[x["id"] for x in log if x["act"] == "to_ottoman"])
    json.dump(s, open(o, "w")); return o, dict(acts=[(x["id"], x["act"]) for x in log])

def walk_cands(s):
    """walkthru3 rule (fragdiag/walkthru3.py): borrowed movable large object the standing wearer is inside on >= 15 frames."""
    cams = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in s["frames"]]); out = []
    for o in s["objects"]:
        if o.get("kind") != "static" or "movable" not in str(o.get("evidence", "")): continue
        b = [x for x in o.get("boxes", []) if x.get("frame", -1) == -1]
        if not b: continue
        C = np.array(b[0]["center"], float); S = np.array(b[0]["size"], float)
        if S[0] * S[1] < .25 or S[2] > 1.3 or S[2] < .3 or "foundation" in str(o.get("category")): continue
        top = C[2] + S[2] / 2; inside = np.zeros(len(cams), bool)
        for pp in (o.get("parts") or b[:1]):
            pC = np.array(pp["center"], float); pS = np.array(pp["size"], float); pR = np.array(pp.get("R", np.eye(3)), float)
            if pS[2] < .25: continue
            q = (cams - pC) @ pR; inside |= np.all(np.abs(q[:, :2]) <= np.maximum(pS[:2] / 2 - .10, .03), axis=1)
        inside &= (cams[:, 2] - (C[2] - S[2] / 2) >= 1.35) & (cams[:, 2] - top < 1.6)
        if int(inside.sum()) >= 15: out.append(o["id"])
    return out
def s_reloc2(w, inp, o, L):
    cur = inp; acts = []; cands = walk_cands(jl(inp))
    for k, oid in enumerate(cands):
        od = f"{os.path.dirname(o)}/reloc2_{k}"; os.makedirs(od, exist_ok=True); clean(od, w)
        rc = run([PY, ST + "/reloc2_i.py", w, oid, od], L[:-9] + ".out", env=dict(INTEG_IN=cur), timeout=5400)
        lg = f"{od}/{w}_{oid}.log.json"; act = jl(lg).get("act") if (rc == 0 and os.path.exists(lg)) else None
        acts.append((oid, act if act else f"rc{rc}"))
        if act is None: json.dump(dict(cands=cands, acts=acts), open(L, "w")); return None, dict(fail=f"reloc2 {oid} rc={rc}", acts=acts)
        if act == "move" and os.path.exists(f"{od}/{w}.json"): cur = f"{od}/{w}.json"
    json.dump(dict(cands=cands, acts=acts), open(L, "w"))
    if cur == inp: return None, dict(acts=acts)
    shutil.copy(cur, o); return o, dict(acts=acts)
def furn_cands(s):
    """candidate gate of absent2 / furnfit5 / absent3d: borrowed movable floor furniture"""
    out = []
    for o in s["objects"]:
        if o.get("kind") != "static" or "movable" not in str(o.get("evidence", "")): continue
        b = [x for x in o.get("boxes", []) if x.get("frame", -1) == -1]
        if not b: continue
        S = np.array(b[0]["size"], float); cc = (str(o.get("category", "")) + " " + o["id"]).lower()
        if S[0] * S[1] < .2 or not (.25 <= S[2] <= 1.5) or "rug" in cc: continue
        if not any(x in cc for x in ("sofa", "couch", "seat", "chair", "stool", "table", "ottoman", "bed", "desk", "bench")): continue
        if any(x in cc for x in ("lamp", "pendant", "chandelier", "light", "tv", "television", "display", "fan", "screen", "cup")): continue
        out.append(o["id"])
    return out
def prev_touched(w, step, key):
    """objects an earlier step of this window acted on (reloc2 moved / absent2 hid), from its log"""
    G = sorted(glob.glob(f"{RUN}/{w}/[0-9][0-9]_{step}.log.json"))
    if not G: return set()
    j = jl(G[-1])
    if step == "reloc2": return set(oid for oid, a in j.get("acts", []) if a == "move")
    return set(r["id"] for r in j if isinstance(r, dict) and str(r.get("act", "")).startswith(key))
def s_objloop(w, inp, o, L, script, skip, okact, name):
    cur = inp; acts = []; od = f"{os.path.dirname(o)}/{name}"; os.makedirs(od, exist_ok=True)
    cache = f"{O}/cache/{name}"; os.makedirs(cache, exist_ok=True)
    for oid in furn_cands(jl(inp)):
        if oid in skip: acts.append((oid, "skip_prev_step")); continue
        clean(od, w)
        args = [PY, (script if script.startswith("/") and os.path.exists(script) else ST + script), w, oid, od] + ([cache] if "absent3d" in script else [])
        rc = run(args, L[:-9] + ".out", env=dict(INTEG_IN=cur), timeout=5400)
        lg = f"{od}/{w}_{oid}.log.json"; act = jl(lg).get("act") if (rc == 0 and os.path.exists(lg)) else None
        if rc == 0 and act is None: act = "not_candidate"
        acts.append((oid, act if act else f"rc{rc}"))
        if act is None: json.dump(dict(acts=acts), open(L, "w")); return None, dict(fail=f"{script} {oid} rc={rc}", acts=acts)
        if act == okact and os.path.exists(f"{od}/{w}.json"):
            nx = f"{os.path.dirname(o)}/{name}_cur{len(acts)}.json"; shutil.copy(f"{od}/{w}.json", nx); cur = nx      # outside od: clean() empties od
    json.dump(dict(acts=acts), open(L, "w"))
    if cur == inp: return None, dict(acts=acts)
    shutil.copy(cur, o); return o, dict(acts=acts)
def s_furnfit5(w, inp, o, L):
    r, ex = s_objloop(w, inp, o, L, ST8 + "/furnfit6_i.py", prev_touched(w, "reloc2", "move"), "fit", "furnfit5"); ex["ver"] = "furnfit6"; return r, ex
def s_absent3d(w, inp, o, L): return s_objloop(w, inp, o, L, ST8 + "/absent3d_i.py", prev_touched(w, "absent2", "hide"), "hide", "absent3d")
def s_absent2(w, inp, o, L):
    od = os.path.dirname(o) + "/absent2"; os.makedirs(od, exist_ok=True); clean(od, w)
    rc = run([PY, ST + "/absent2_i.py", w, od], L[:-9] + ".out", env=dict(INTEG_IN=inp), timeout=5400)
    lg = f"{od}/{w}.log.json"
    if os.path.exists(lg): shutil.copy(lg, L)
    if rc == 0 and os.path.exists(f"{od}/{w}.json"): shutil.copy(f"{od}/{w}.json", o); return o, dict(rc=rc)
    return None, dict(rc=rc)
def s_openB3(w, inp, o, L):
    pre = f"{N6}/{w}/scene.pre_doorB.json"; cmd = [PY, F + "/fix2_obj/openB3.py", inp, o, L] + (["--strip_v1", pre] if os.path.exists(pre) else [])
    rc = run(cmd, L[:-9] + ".out", timeout=5400); return (o if rc == 0 and os.path.exists(o) else None), dict(rc=rc)
def s_bigobj(w, inp, o, L):
    rc = run([PY, F + "/bigobj/bigobj.py", inp, o, L], L[:-9] + ".out"); return (o if rc == 0 and os.path.exists(o) else None), dict(rc=rc)

def s_h2(w, inp, o, L, gpu):
    d = os.path.dirname(o) + "/h2"; os.makedirs(d + "/ev", exist_ok=True); H2 = F + "/h2_people"; out = L[:-9] + ".out"
    det, ev, plan = f"{d}/det.json", f"{d}/ev/{w}.evid.json", f"{d}/plan.json"
    if not os.path.exists(det):
        if run([PY, H2 + "/h2_detect.py", w, inp, det], out, timeout=1800) or not os.path.exists(det): return None, dict(fail="detect")
    if not os.path.exists(ev):
        if run([PY, H2 + "/h2_evid.py", w, det, inp, d + "/ev"], out, timeout=3600) or not os.path.exists(ev): return None, dict(fail="evid")
    if not os.path.exists(plan):
        if run([PY, H2 + "/h2_decide_v2.py", w, det, ev, plan], out, timeout=1800) or not os.path.exists(plan): return None, dict(fail="decide")
    P = jl(plan); acts = [a["tool"] for a in P["actions"]]
    if not any(t in ("recover_track_local", "bridge_person_gap") for t in acts): return None, dict(acts=acts)
    if "recover_track_local" in acts and gpu is None: return "NEED_GPU", dict(acts=acts)
    rc = run([PY, H2 + "/h2_apply.py", w, inp, det, plan, o, L] + ([str(gpu)] if gpu is not None else []), out,
             env=(dict(CUDA_VISIBLE_DEVICES=str(gpu), HG_TORCH_GPUS=str(gpu)) if gpu is not None else None), timeout=3600)
    return (o if rc == 0 and os.path.exists(o) else None), dict(acts=acts, rc=rc)
def s_seat3f(w, inp, o, L):
    od = os.path.dirname(o) + "/seat3f"; os.makedirs(od, exist_ok=True); clean(od, w)
    mv = set()      # v8 (b): objects this chain moved / rescaled before (chairq, reloc2, furnfit5), from this window's current records
    for l in open(f"{RUN}/{w}/chain.jsonl"):
        r = json.loads(l)
        if r["step"] in ("chairq", "reloc2", "furnfit5") and r["status"] == "changed": mv |= set(r["diff"]["modified"])
    cm = []      # v8b: runs camin (scan before seat3f) will reseat / hide
    G = sorted(glob.glob(f"{RUN}/{w}/[0-9][0-9]_camin0.log.json"))
    if G:
        try:
            for hid, rs in jl(G[-1]).get("humans", {}).items(): cm += [f"{hid}:{x['f0']}-{x['f1']}" for x in rs if x.get("act") in ("reseat", "hide")]
        except Exception: pass
    rc = run([PY, ST8 + "/seat3g_i.py", w, od], L[:-9] + ".out", env=dict(INTEG_IN=inp, CUDA_VISIBLE_DEVICES="", INTEG_MOVED=",".join(sorted(mv)), INTEG_BASE=f"{N6}/{w}/scene.json", INTEG_CAMIN=";".join(cm)), timeout=5400)
    if os.path.exists(f"{od}/{w}.log.json"): shutil.copy(f"{od}/{w}.log.json", L)
    if rc == 0 and os.path.exists(f"{od}/{w}.json"): shutil.copy(f"{od}/{w}.json", o); return o, dict(rc=rc, ver="seat3g", moved=sorted(mv))
    return None, dict(rc=rc, ver="seat3g", moved=sorted(mv))
def s_sit4(w, inp, o, L):
    od = os.path.dirname(o) + "/sit4"; os.makedirs(od, exist_ok=True); clean(od, w)
    rc = run([PY, F + "/fragdiag/sit4/sit4.py", w, od, inp], L[:-9] + ".out", env=dict(CUDA_VISIBLE_DEVICES=""), timeout=5400)
    if os.path.exists(f"{od}/{w}.log.json"): shutil.copy(f"{od}/{w}.log.json", L)
    if rc == 0 and os.path.exists(f"{od}/{w}.json"): shutil.copy(f"{od}/{w}.json", o); return o, dict(rc=rc)
    return None, dict(rc=rc)
def s_tabclear7(w, inp, o, L):
    od = os.path.dirname(o) + "/tabclear7"; os.makedirs(od, exist_ok=True); clean(od, w)
    rc = run([PY, ST8 + "/tabclear8_i.py", w, od], L[:-9] + ".out", env=dict(INTEG_IN=inp, CUDA_VISIBLE_DEVICES=""), timeout=5400)
    if os.path.exists(f"{od}/{w}.log.json"): shutil.copy(f"{od}/{w}.log.json", L)
    if rc == 0 and os.path.exists(f"{od}/{w}.json"): shutil.copy(f"{od}/{w}.json", o); return o, dict(rc=rc, ver="tabclear8")
    return None, dict(rc=rc, ver="tabclear8")
def sparts(o): return [p for p in (o.get("parts") or [b for b in o.get("boxes", []) if b.get("frame", -1) == -1]) if "center" in p and "size" in p]
def s_tabobj4(w, inp, o, L):
    rec = w.rsplit("_", 2)[0]; TD = O + "/tob"; it = f"{TD}/{rec}.items.json"; out = L[:-9] + ".out"
    if not os.path.exists(it):
        os.makedirs(TD + "/cache", exist_ok=True); lk = f"{TD}/{rec}.lock"; t0 = time.time(); own = False
        while True:
            try: os.mkdir(lk); own = True; break
            except FileExistsError:
                if os.path.exists(it): break
                if time.time() - t0 > 7200: return None, dict(fail="tabobj4 lock wait timeout")
                time.sleep(20)
        if own:
            try:
                if not os.path.exists(it): run([PY, F + "/fragdiag/tob/tabobj4.py", rec, TD], out, timeout=7200)
            finally: os.rmdir(lk)
    if not os.path.exists(it): return None, dict(fail="no items file")
    IT = jl(it)["items"]; s = jl(inp); base = {x["id"]: x for x in jl(f"{N6}/{w}/scene.json")["objects"]}; byid = {x["id"]: x for x in s["objects"]}
    nfr = len(s["frames"]); log = []; n = 0
    for k, e in enumerate(IT):
        t = byid.get(e["t"]); why = None
        if t is None: why = "no_table"
        elif not any(abs(float(p["center"][2]) + float(p["size"][2]) / 2 - e["tz"]) < .02 for p in sparts(t)): why = "top_z"
        elif len(set(t.get("hide_frames") or [])) >= nfr: why = "table_hidden"
        elif e["t"] not in base or json.dumps(sparts(t), sort_keys=True) != json.dumps(sparts(base[e["t"]]), sort_keys=True): why = "table_changed"
        if why: log.append(dict(k=k, table=e["t"], skip=why)); continue
        ctr = [e["xy"][0], e["xy"][1], e["tz"] + e["size"][2] / 2]      # same object as tabobj4.py apply
        part = dict(shape="cyl" if e["rnd"] else "box", center=ctr, size=e["size"], R=e["R"])
        if e["rnd"]: part["axis"] = 2
        s["objects"].append(dict(id=f"tob_{k}_{re.sub('[^a-z]', '', e['lab'].lower())[:12]}", category=e["cat"], kind="static", name=e["lab"], tob=True,
                                 boxes=[dict(frame=-1, center=ctr, size=e["size"], R=e["R"])], parts=[part],
                                 evidence=f"tabobj4 qwen crops {e['nf']} frames (support {e['sup']}) on {e['t']}"))
        log.append(dict(k=k, table=e["t"], added=True)); n += 1
    json.dump(log, open(L, "w"))
    if not n: return None, dict(added=0, skipped=len(log))
    s.setdefault("post", {})["tabobj"] = dict(code="R8/fix_v38/fragdiag/tob/tabobj4.py via integ chain", n=n, items=it)
    json.dump(s, open(o, "w")); return o, dict(added=n, skipped=len(log) - n)
def s_nearfix3(w, inp, o, L):
    rc = run([PY, F + "/fb_v40/nearfix3.py", inp, o], L[:-9] + ".out"); return (o if rc == 0 and os.path.exists(o) else None), dict(rc=rc)
def s_camin(w, inp, o, L):
    rc = run([PY, F + "/fix2_people/ppl_camin_v3c.py", w, inp, o, L], L[:-9] + ".out"); return (o if rc == 0 and os.path.exists(o) else None), dict(rc=rc)
def s_camin0(w, inp, o, L):
    """v8b: camin v3c in --scan mode before seat3f (no scene change). seat3f leaves the runs camin will reseat/hide (Loc13_mdtff4h).
    v8 applied camin here; that let tabclear + the final camin leave a ramp next to the lens (Loc04_mpxfo7n_264_288)."""
    rc = run([PY, F + "/fix2_people/ppl_camin_v3c.py", w, inp, o, L, "--scan"], L[:-9] + ".out")
    if os.path.exists(o): os.remove(o)
    return None, dict(rc=rc, ver="camin_scan")
def s_phone(w, inp, o, L):
    rc = run([PY, F + "/fix2_hand/phone_fill_v3.py", w, inp, o, L], L[:-9] + ".out"); return (o if rc == 0 and os.path.exists(o) else None), dict(rc=rc)
def s_hand(w, inp, o, L):
    rc = run([PY, F + "/fix2_hand/hand_layer_v3c.py", w, inp, o, L, "--mode", "on"], L[:-9] + ".out"); return (o if rc == 0 and os.path.exists(o) else None), dict(rc=rc)
def s_lentH(w, inp, o, L):
    key = w.rsplit("_", 2)[0]; D5 = O + "/lent"; dec = f"{D5}/dec/{key}.json"; out = L[:-9] + ".out"; env = dict(LENT_D5=D5)
    if not os.path.exists(dec):      # one decision per recording; lock so parallel windows of one recording do not both decide
        os.makedirs(D5, exist_ok=True); lk = f"{D5}/{key}.lock"; t0 = time.time(); own = False
        while True:
            try: os.mkdir(lk); own = True; break
            except FileExistsError:
                if os.path.exists(dec): break
                if time.time() - t0 > 12000: return None, dict(fail="lentH lock wait timeout")
                time.sleep(20)
        if own:
            try:
                if not os.path.exists(dec):
                    if not os.path.exists(f"{D5}/ev/{key}.json"): run([PY, ST + "/lentH_i.py", "ev", key], out, env=env, timeout=7200)
                    run([PY, ST + "/lentH_i.py", "decide", key], out, env=env, timeout=3600)
            finally: os.rmdir(lk)
    if not os.path.exists(dec): return None, dict(fail="no decision")
    rc = run([PY, ST + "/lentH_i.py", "apply", inp, o, L, "--key", key, "--win", w], out, env=env)
    return (o if rc == 0 and os.path.exists(o) else None), dict(rc=rc)

FUN = dict(sfxdel=s_sfxdel, chairq=s_chairq, reloc2=s_reloc2, furnfit5=s_furnfit5, absent2=s_absent2, absent3d=s_absent3d, openB3=s_openB3, bigobj=s_bigobj,
           seat3f=s_seat3f, sit4=s_sit4, tabclear7=s_tabclear7, nearfix3=s_nearfix3, camin=s_camin, camin0=s_camin0, phone=s_phone, hand=s_hand, lentH=s_lentH, tabobj4=s_tabobj4)

def qwslot():
    """full_v40: the shared qwen3.8 endpoint (V2B_QWEN_HP) gets at most N concurrent windows (N in full_v40/qwcap, e.g. 16; lower it
    when the endpoint slows down; no qwcap file = no slot).  A window holding a slot sends all its qwen calls there (env QW_HP, inherited by the tools); slot freed at exit,
    slots older than 2 h are stale."""
    import atexit
    try: cap = int(open(O + "/qwcap").read().split()[0])
    except Exception: return
    for i in range(cap):
        d = f"{O}/qwslot/{i}"
        try:
            if os.path.isdir(d) and time.time() - os.path.getmtime(d) > 7200: os.rmdir(d)
        except OSError: pass
        try: os.mkdir(d)
        except OSError: continue
        os.environ["QW_HP"] = V2B_QWEN_HP
        def rel(d=d):
            try: os.rmdir(d)
            except OSError: pass
        atexit.register(rel); return
def main():
    os.environ["H2_BUDGET"] = "340"      # h2_decide skips silently at the cumulative budget; 250 for every chain process
    qwslot()
    a = sys.argv[1:]; w = a[0]; gpu = int(a[a.index("--gpu") + 1]) if "--gpu" in a else None; redo = a[a.index("--redo") + 1] if "--redo" in a else None
    if "--retry_failed" in a:
        CJ0 = f"{RUN}/{w}/chain.jsonl"
        fr = [json.loads(l)["step"] for l in open(CJ0) if json.loads(l)["status"] == "reverted" and json.loads(l).get("reason", "").startswith("step failed")] if os.path.exists(CJ0) else []
        if fr: redo = min(fr, key=STEPS.index)
    D = f"{RUN}/{w}"; os.makedirs(D, exist_ok=True); CJ = D + "/chain.jsonl"
    done = [json.loads(l) for l in open(CJ)] if os.path.exists(CJ) else []
    done = [r for r in done if r["step"] in STEPS]      # a seamfix record (seampass.py, after the chain) is dropped on any rerun
    if redo:
        k = STEPS.index(redo); done = [r for r in done if STEPS.index(r["step"]) < k]
        if k <= STEPS.index("h2_people") and os.path.isdir(D + "/h2"): shutil.rmtree(D + "/h2")      # plan was made on the old input
    done = [r for r in done if r["status"] != "need_gpu"]
    have = set(r["step"] for r in done)      # v3: a step missing before steps already done (a newly inserted step) -> redo from there
    miss = [k for k, st in enumerate(STEPS) if st not in have and any(STEPS.index(x) > k for x in have)]
    if miss:
        done = [r for r in done if STEPS.index(r["step"]) < miss[0]]
        if miss[0] <= STEPS.index("h2_people") and os.path.isdir(D + "/h2"): shutil.rmtree(D + "/h2")
    with open(CJ, "w") as f:
        for r in done: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if os.path.exists(D + "/final.json"): os.replace(D + "/final.json", D + "/final.prev.json")      # renderers skip while final.json is missing
    cur = f"{N6}/{w}/scene.json"
    for r in done:
        if r["status"] == "changed": cur = r["out"]
    for i, st in enumerate(STEPS):
        if any(r["step"] == st for r in done): continue
        o = f"{D}/{i:02d}_{st}.json"; L = f"{D}/{i:02d}_{st}.log.json"; t0 = time.time()
        for p in (o, L, L[:-9] + ".out"):
            if os.path.exists(p): os.remove(p)
        d = why = None
        try:
            res, ex = (s_h2(w, cur, o, L, gpu) if st == "h2_people" else FUN[st](w, cur, o, L))
            if res not in (None, "NEED_GPU"): d, why = check(cur, res)
        except Exception as e: res, ex = None, dict(error=repr(e)[:300])
        rec = dict(step=st, inp=cur, sec=round(time.time() - t0, 1), extra=ex, time=(time.strftime("%m-%d %H:%M:%S") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None))
        if res == "NEED_GPU":
            rec["status"] = "need_gpu"; open(CJ, "a").write(json.dumps(rec, ensure_ascii=False, default=str) + "\n"); print(w, st, "NEED_GPU"); sys.exit(3)
        if res is None:
            rec["status"] = "nochange" if not any(k in ex for k in ("error", "fail")) and ex.get("rc", 0) in (0, None) else "reverted"
            if rec["status"] == "reverted": rec["reason"] = "step failed: " + json.dumps(ex, default=str)[:300]
        else:
            rec["diff"] = d
            if why: rec["status"] = "reverted"; rec["reason"] = why
            elif not (d["added"] or d["removed"] or d["modified"]): rec["status"] = "nochange"
            else: rec["status"] = "changed"; rec["out"] = res; cur = res
        open(CJ, "a").write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        print(w, st, rec["status"], rec.get("reason", ""), {k: (len(v) if isinstance(v, list) else v) for k, v in (rec.get("diff") or {}).items()}, flush=True)
    pv = D + "/final.prev.json"
    if os.path.exists(pv) and open(pv, "rb").read() == open(cur, "rb").read(): os.replace(pv, D + "/final.json")      # same content: keep old mtime (no re-render)
    else:
        tmp = D + "/final.json.tmp"; shutil.copy(cur, tmp); os.replace(tmp, D + "/final.json")
        if os.path.exists(pv): os.remove(pv)
    print(w, "FINAL", cur)

if __name__ == "__main__": main()

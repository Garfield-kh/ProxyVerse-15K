#!/usr/bin/env python3
"""a6_sample_check.py KEY ARM RC (add605): acceptance after scene build; any failure = scene build failed for this segment (exit code 1, print reason).
  1 run exit code RC must be 0; 2 dialogue event log (std/events_std*.jsonl) must not contain fatal (ending with API error); 3 must have end event; 4 model reply rounds >= 5;
  5 final/scene.json exists and differs from the initial scene (different bytes and different object count/content).
  Insufficient balance: fatal contains HTTP 402 -> also write $A/ALERT.txt and touch $A/STOP, $A/STOP_DS (global stop). Only reads logs; does not read or write any keys."""
import glob, json, os, sys, time
K, ARM, RC = sys.argv[1], sys.argv[2], sys.argv[3]
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); T = PP + "/code/r_v34/ds_trial"; A = PP + "/r_v37/add605_v41"
bad = []
if RC != "0": bad.append(f"rc={RC}")
ev = []
for d in (f"{T}/ds/runs/b30/{ARM}/{K}", f"{(os.environ.get('PV_LOCAL_DIR') or '/tmp')}/dsloop_physai/b30/{ARM}/{K}"):
    ev = sorted(glob.glob(d + "/std/events_std*.jsonl"))
    if ev: break
n_resp = 0; fatal = []; end = None
for f in ev:
    for l in open(f, errors="replace"):
        try: d = json.loads(l)
        except Exception: continue
        t = d.get("type")
        if t == "response": n_resp += 1
        elif t == "fatal": fatal.append(str(d.get("err"))[:300])
        elif t == "end": end = d
if not ev: bad.append("no_events_log")
if fatal: bad.append("fatal:" + fatal[0][:120])
if ev and end is None: bad.append("no_end_event")
if n_resp < 5: bad.append(f"responses={n_resp}<5")
fin = f"{T}/ds/out/{ARM}/{K}/final/scene.json"; init = f"{PP}/{K}/init_scene.json"
try:
    a = open(fin, "rb").read()
    if not a.strip(): bad.append("final_empty")
    elif os.path.exists(init):
        b = open(init, "rb").read()
        if a == b or json.loads(a) == json.loads(b): bad.append("final_same_as_init")
    else: bad.append("no_init_scene_to_compare")
except Exception as e: bad.append(f"final_unreadable:{e!r}"[:100])
if any("402" in x for x in fatal):
    ts = time.strftime("%m-%d %H:%M", time.localtime())
    open(A + "/ALERT.txt", "a").write(f"{ts} DeepSeek out of credit (HTTP 402): {K} building scenes; global STOP\n")
    for s in ("STOP", "STOP_DS"): open(f"{A}/{s}", "a").write(f"{ts} 402 {K}\n")
print("sample_check", "OK" if not bad else "BAD " + "; ".join(bad), f"responses={n_resp}")
sys.exit(1 if bad else 0)

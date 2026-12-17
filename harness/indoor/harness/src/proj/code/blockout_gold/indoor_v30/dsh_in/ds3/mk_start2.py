#!/usr/bin/env python3
"""mk_start2.py KEY: home-first start = all static pieces of the whole-home gold + this recording's people from gold help (frames, header from gold help). Writes T/ds3/starts/KEY/start_home.json. No home -> exit 2."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import json, sys, os
T = (V2B_PROJ + "/data/indoor_v30/dsh_in"); key = sys.argv[1]; St = f"{T}/ds3/starts/{key}"
pool = open(f"{St}/pool.txt").read().split("\n"); fr = open(f"{St}/FROM").read()
if "home=None" in fr: print("NOHOME"); sys.exit(2)
home = json.load(open(pool[0])); gh = json.load(open(f"{St}/start_gh.json") if os.path.exists(f"{St}/start_gh.json") else open(f"{St}/start.json"))
out = dict(gh); out["objects"] = [o for o in home["objects"] if o.get("kind") != "human"] + [o for o in gh["objects"] if o.get("kind") == "human"]
out["ds3_start"] = "home_first"; json.dump(out, open(f"{St}/start_home.json", "w"), ensure_ascii=False); print(key, "home_first objects", len(out["objects"]))

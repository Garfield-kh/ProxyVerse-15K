#!/usr/bin/env python3
"""Automatic items for teacher round 2 (feedback round) of one indoor (Nymeria) segment, from the round-1 result.

  GPU=N python fb_gold_in.py KEY R1_OUT [--dir DIR]

R1_OUT = the --out of round 1 (final/scene.json, final/decisions.jsonl, phase.json). Steps (same as production, without the
frame review by people): indoor checks W200-W207 with their automatic fixes (harness/chk_in.py --fix: open walls, isolated
pieces, floor gaps, floating / buried objects, coverage of wall / ceiling / floor pixels) -> items:
  - gate misses of round 1 (failing `blk ad` items, hole / err_c targets);
  - the check items (fb_items of chk_in.py; items for ground-truth person layers are reports only and are left out);
  - if nothing is found: one careful pass of the visual checklist with the priority order.
The start of round 2 is the checked scene with the adopted automatic fixes (scene_fix.json), otherwise the round-1 scene.
Writes DIR/{chk/, scene_prev.json, items.json} (default DIR = data/indoor_v30/gold/fb/KEY).
teacher_run.py --domain indoor --round 2 --start DIR/scene_prev.json --items DIR/items.json --prev R1_OUT --note-json ..."""
import argparse, json, os, shutil, subprocess

ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("r1"); ap.add_argument("--dir")
a = ap.parse_args()
P = os.environ["V2B_PROJ"]; O = f"{P}/data/indoor_v30/gold"; k = a.key; gpu = os.environ.get("GPU", "0")
d = a.dir or f"{O}/fb/{k}"; os.makedirs(f"{d}/chk", exist_ok=True)
PYO = os.environ.get("PV_PY_MAIN") or "python"
scene, dec = f"{a.r1}/final/scene.json", f"{a.r1}/final/decisions.jsonl"
cmd = [PYO, "chk_in.py", "--scene", scene, "--start", f"{O}/starts/{k}/init_scene.json", "--pkg", f"{O}/_pkgs/{k}", "--out", f"{d}/chk",
       "--key", f"{k}_std", "--fix"]
if os.path.exists(dec):
    cmd[cmd.index("--out"):cmd.index("--out")] = ["--decisions", dec]
if not os.path.isdir(f"{O}/_pkgs/{k}/materials/sensor_depth"):
    cmd += ["--w200_unobserved", "skip"]
with open(f"{d}/chk/run.log", "w") as lg:
    subprocess.run(cmd, cwd=f"{P}/code/blockout_gold/indoor_v30/harness", stdout=lg, stderr=subprocess.STDOUT, check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, HG_TORCH_GPUS=gpu, OMP_NUM_THREADS="4"))
j = json.load(open(f"{d}/chk/chk_in.json"))
adopted = [s.get("det") or s.get("name") for s in j.get("stages", []) if s.get("adopted")]
fix = f"{d}/chk/scene_fix.json"
shutil.copy(fix if adopted and os.path.exists(fix) else scene, f"{d}/scene_prev.json")
items = []
g = (json.load(open(f"{a.r1}/phase.json")) if os.path.exists(f"{a.r1}/phase.json") else {}).get("gate") or {}
for x, ok in (g.get("ad_end") or {}).items():
    if not ok:
        items.append(f"(blk ad {x}) still FAIL at the end of round 1: run `./blk ad scene.json` for the value, threshold and the violating objects, and fix them")
if g and not g.get("pass_hole", True):
    items.append(f"hole {g['end']['hole']:.4f} > target {g['target_hole']:.4f}: close the holes `./blk view` shows with real, named geometry "
                 "(walls / ceiling / floor of the room first); what cannot be closed goes under 未达标原因")
if g and not g.get("pass_err_c", True):
    items.append(f"err_c {g['end']['err_c']:.4f} above the round-1 target {g['target_err_c']:.4f}: improve geometry where blk view shows real depth errors "
                 "(in this round err_c only has to be not worse than the start)")
items += [str(x) for x in (j.get("fb_items") or []) if "report only" not in str(x)]
if not items:
    items = ["No automatic check found a hard defect. Do one careful pass of the VISUAL CHECKLIST (section 7 of the previous task) on 8 frames "
             "spread over the clip, with the PRIORITY ORDER (room closure first), fix what you find, and keep everything that is right."]
json.dump(dict(items=items, adopted_fixes=adopted), open(f"{d}/items.json", "w"), indent=1, ensure_ascii=False)
print(k, "round-2 items", len(items), "adopted fixes", adopted, "->", f"{d}/items.json", flush=True)

#!/usr/bin/env python3
"""Items of the driving feedback round (fbfix) from the round-1 result, as the production driver chose them.

  python fb_gold_ad.py KEY R1_OUT [--dir DIR]

R1_OUT = the --out of round 1 (phase.json with gate.ad_end / gate.ad_text, final/scene.json). Items:
  - every `blk ad` item that fails at the end of round 1;
  - "gate" when err_c or hole missed the round-1 target;
  - "reg" when the regression check of earlier user findings (code/blockout_gold/regression_v22/regression_check.py on the round-1
    scene, written to DIR/regression.json) fails an item other than R04 (true slopes), R13 (camera poses), R14 (envelope boxes of
    multi-part objects) and R17 (weak), with each failing check, its value, threshold and violating objects.
Each item gets its line from the final `blk ad` report / the round-1 numbers / the regression report; the task of round 2 lists exactly
these and says what may change for each (ad_prompt.FIX_SCOPE). Writes DIR/items.json (default
$V2B_PROJ/blockout/gold_seqrun_v20/v2far/fb/KEY). Nothing failing -> no feedback round (prints NO_FBFIX; the round-1 scene is the gold).
Round 2: teacher_run.py --domain driving --round 2 --start R1_OUT/final/scene.json --items DIR/items.json --prev R1_OUT ..."""
import argparse, json, os, subprocess

ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("r1"); ap.add_argument("--dir")
a = ap.parse_args()
P = os.environ["V2B_PROJ"]; d = a.dir or f"{P}/blockout/gold_seqrun_v20/v2far/fb/{a.key}"; os.makedirs(d, exist_ok=True)
g = json.load(open(f"{a.r1}/phase.json"))["gate"]
failing = [k for k, ok in (g.get("ad_end") or {}).items() if not ok]
if not (g.get("pass_err_c", True) and g.get("pass_hole", True)):
    failing.append("gate")
lines = {l.split(")")[0].split("(")[-1]: l.strip() for l in (g.get("ad_text") or "").splitlines() if l.startswith("AD (")}
e = g["end"]
lines["gate"] = (f"GATE (rule 4 of the first pass): err_c {e['err_c']:.4f} must reach <= {g['target_err_c']:.4f} "
                 f"{'(PASS)' if g.get('pass_err_c') else '(FAIL)'}, hole {e['hole']:.4f} must reach <= {g['target_hole']:.4f} "
                 f"{'(PASS)' if g.get('pass_hole') else '(FAIL)'}")
with open(f"{d}/regression.log", "w") as lg:
    subprocess.run([os.environ.get("PV_PY_MAIN") or "python", "regression_check.py", "--scene", f"{a.r1}/final/scene.json",
                    "--pack", f"{P}/blockout/gold_seqrun_v20/v2far/_staging/{a.key}", "--dataset", a.key.split("_")[0], "--out", f"{d}/regression.json"],
                   cwd=f"{P}/code/blockout_gold/regression_v22", stdout=lg, stderr=subprocess.STDOUT, check=True,
                   env=dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=""))
RJ = json.load(open(f"{d}/regression.json"))["checks"]
reg_bad = {rid: c for rid, c in RJ.items() if c.get("status") == "fail" and rid not in ("R04", "R13", "R14", "R17")}
if reg_bad:
    failing.append("reg")

    def viol(c):
        ids = [str(v.get("id") or v.get("ids") or v)[:60] for v in (c.get("violators") or [])[:8]]
        return (", objects: " + "; ".join(ids) + (f" (+{c.get('n_viol', 0) - len(ids)} more)" if c.get("n_viol", 0) > len(ids) else "")) if ids else ""
    lines["reg"] = "REGRESSION CHECK (defects users found in earlier blockouts; measured on your previous version):\n" + "\n".join(
        f"       {rid} {c.get('name', '')}: value {json.dumps(c.get('value'), ensure_ascii=False)[:200]}; must be: {c.get('threshold')}{viol(c)}"
        for rid, c in reg_bad.items())
if not failing:
    print(a.key, "NO_FBFIX: every AD item, the gate and the regression check pass after round 1", flush=True); raise SystemExit(0)
json.dump(dict(items=failing, ad_lines={k: v for k, v in lines.items() if k in failing}, regression_fail=sorted(reg_bad)),
          open(f"{d}/items.json", "w"), indent=1, ensure_ascii=False)
print(a.key, "fbfix items", failing, "regression fails", sorted(reg_bad), "->", f"{d}/items.json", flush=True)

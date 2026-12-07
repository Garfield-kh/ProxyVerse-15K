#!/usr/bin/env python3
"""Start of the gold branch for one walking segment, after the shared initialization (base chain r11).

  GPU=N python prep_gold.py TAG [--root W5_OUT] [--out DIR]

Steps (same order as production): deterministic track stitch W118 (w80_stitch.py) on the r11 scene -> static /
dynamic checks (sd_check.sh) on r11 and on the stitched scene -> teacher brief (w80_brief.py: SUMMARY.md,
DEFECTS.md with A1-A4 / D1-D3 items, key frames, people gaps, the `q` query tool) -> link of the segment's staging
pack under walk80_gold/teacher/_staging (where the tool server looks for it).
Writes DIR/{stitch.json, stitch_log.json, sd_r11/, sd_stitch/, brief/} (default DIR = walk80_gold/gold/TAG).
Needs V2B_PROJ and the PV_PY_* interpreters; SD_T_ROOTS defaults to the walk5min upstream root."""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--root"); ap.add_argument("--out")
a = ap.parse_args()
P = os.environ["V2B_PROJ"]; S = f"{P}/data/_scout"; W = f"{S}/walk80_gold"; t = a.tag; key = f"spatialvid_skt-{t}"
UP = f"{S}/walk5min/up"; root = a.root or f"{S}/walk5min/out"; d = a.out or f"{W}/gold/{t}"
PYR = os.environ.get("PV_PY_RGBD") or "python"; gpu = os.environ.get("GPU", "0")
os.environ.setdefault("SD_T_ROOTS", UP)
src = f"{root}/{t}/r11/scene.json"
if not os.path.exists(src):
    sys.exit(f"{src} missing: finish the base chain (shared initialization) first")
os.makedirs(d, exist_ok=True)
subprocess.run([PYR, f"{W}/code/w80_stitch.py", src, f"{d}/stitch.json", "--log", f"{d}/stitch_log.json"], check=True)
for nm, sc in (("sd_r11", src), ("sd_stitch", f"{d}/stitch.json")):
    if not os.path.exists(f"{d}/{nm}/W115_117_dyn.json"):
        with open(f"{d}/{nm}.log", "w") as lg:
            r = subprocess.run(["bash", f"{S}/static_dynamic_v30/code/sd_check.sh", sc, t, f"{d}/{nm}"], env=dict(os.environ, GPU=gpu), stdout=lg, stderr=subprocess.STDOUT)
        if r.returncode or not os.path.exists(f"{d}/{nm}/W111_114_static.json"):
            sys.exit(f"sd_check {nm} failed (rc {r.returncode}), see {d}/{nm}.log")
quad = f"{root}/{t}/r11/render/quad.mp4"
cmd = [PYR, f"{W}/code/w80_brief.py", "--key", key, "--scene", f"{d}/stitch.json", "--sd", f"{d}/sd_stitch", "--stitch", f"{d}/stitch_log.json", "--out", f"{d}/brief"]
if os.path.exists(quad):
    cmd[cmd.index("--stitch"):cmd.index("--stitch")] = ["--quad", quad]
subprocess.run(cmd, check=True)
assert os.path.exists(f"{d}/brief/q") and os.path.exists(f"{d}/brief/DEFECTS.md"), "brief incomplete"
stage = f"{UP}/blockout/io/_staging/{key}"; lnk = f"{W}/teacher/_staging/{key}"
assert os.path.isdir(stage), f"staging pack {stage} missing (shared initialization)"
os.makedirs(os.path.dirname(lnk), exist_ok=True)
if not os.path.lexists(lnk):
    os.symlink(os.path.realpath(stage), lnk)
print(t, "prepared", d, flush=True)

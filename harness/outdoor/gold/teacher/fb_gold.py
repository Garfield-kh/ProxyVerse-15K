#!/usr/bin/env python3
"""Automatic items for teacher round 2 (feedback round) of one walking segment, from the round-1 result; with
--for-round 3 the same checks on the round-2 result give the per-segment items of the targeted round 3.

  GPU=N python fb_gold.py TAG PREV_OUT [--dir DIR] [--abs-gate ERR_C HOLE] [--for-round 2|3]

R1_OUT = the --out of round 1 (final/scene.json, phase.json). Steps (same as production): people pose-unit fix W119
(w80_punits.py) -> static / dynamic checks (sd_check.sh) -> brief on the round-1 scene (w80_brief.py) -> about 6
oblique views from outside the camera path (orbit_seg60.py; a render failure only drops the views) -> items:
  - reach GOLD v4 (section 8), the shape rule (never delete a visible structure; fix one shape item err_c cannot see),
    the orbit views item;
  - gate misses of round 1 (err_c / hole target, absolute limits, failing `blk ad` items);
  - the first 14 lines of DEFECTS.md (A1-A4 static completeness, D1-D3 dynamics; ground-hole wording for terrain).
Writes DIR/{scene_prev.json, sd_prev/, brief/ (with orbit/), items.json} (default DIR = walk80_gold/gold/TAG/fb2 or fb3).
teacher_run.py --round 2 --start DIR/scene_prev.json --brief DIR/brief --items DIR/items.json --prev R1_OUT"""
import argparse, json, os, shutil, subprocess, sys

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("r1"); ap.add_argument("--dir")
ap.add_argument("--abs-gate", nargs=2, type=float, default=(0.1606, 0.0668))
ap.add_argument("--for-round", type=int, choices=(2, 3), default=2, help="3: items for the targeted round from the round-2 result")
a = ap.parse_args()
P = os.environ["V2B_PROJ"]; S = f"{P}/data/_scout"; W = f"{S}/walk80_gold"; t = a.tag; key = f"spatialvid_skt-{t}"
d = a.dir or f"{W}/gold/{t}/fb{a.for_round}"; os.makedirs(d, exist_ok=True)
PYR = os.environ.get("PV_PY_RGBD") or "python"; PYO = os.environ.get("PV_PY_MAIN") or "python"; gpu = os.environ.get("GPU", "0")
os.environ.setdefault("SD_T_ROOTS", f"{S}/walk5min/up")
s1 = f"{d}/scene_prev.json"
shutil.copy(f"{a.r1}/final/scene.json", s1)
subprocess.run([PYR, f"{W}/code/w80_punits.py", s1, "--fix", s1, "--json", f"{d}/w119.json"], check=False)
with open(f"{d}/sd_prev.log", "w") as lg:
    subprocess.run(["bash", f"{S}/static_dynamic_v30/code/sd_check.sh", s1, t, f"{d}/sd_prev"], env=dict(os.environ, GPU=gpu), stdout=lg, stderr=subprocess.STDOUT)
br = f"{d}/brief"
shutil.rmtree(br, ignore_errors=True)
subprocess.run([PYR, f"{W}/code/w80_brief.py", "--key", key, "--scene", s1, "--sd", f"{d}/sd_prev", "--out", br], check=True)
orb = False
try:
    with open(f"{d}/orbit.log", "w") as lg:
        subprocess.run([PYO, f"{W}/code/orbit_seg60.py", s1, f"{br}/orbit"], cwd=f"{S}/gold_outdoor_v2/code/g3b", check=True, timeout=900,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, WALK_RENDERER="v2", FV_RENDERER="v2", PYTHONDONTWRITEBYTECODE="1"), stdout=lg, stderr=subprocess.STDOUT)
    orb = True
except Exception as e:
    print("orbit views failed:", e, flush=True); shutil.rmtree(f"{br}/orbit", ignore_errors=True)
D = [l.split(". ", 1)[1] for l in open(f"{br}/DEFECTS.md").read().splitlines() if l[:1].isdigit()] if os.path.exists(f"{br}/DEFECTS.md") else []
try:
    if any(o.get("category") == "terrain" for o in json.load(open(s1))["objects"]):
        D = [("A4 ground holes: " + x.split("/ cliffs")[0].split("holes", 1)[1].strip() + " (cliff count not applicable: natural terrain slopes are expected; keep paved ground continuous)") if x.startswith("A4 ground holes") else x for x in D]
        D = [x for x in D if not x.startswith("A4 ground holes: 0 ")]
except Exception:
    pass
g = {}
try:
    g = json.load(open(f"{a.r1}/phase.json"))["gate"]
except Exception:
    pass
ae, ah = a.abs_gate; gi = []
if g:
    e1, h1 = g["end"]["err_c"], g["end"]["hole"]
    if not g.get("pass_err_c", True):
        gi.append(f"err_c {e1:.4f} missed the round-1 target {g['target_err_c']:.4f}: improve the real depth errors blk view shows; in this round err_c only has to be not worse")
    if not g.get("pass_hole", True):
        gi.append(f"hole {h1:.4f} > target {g['target_hole']:.4f}: close the holes with real named geometry")
    if g.get("pass_err_c", True) and e1 > ae:
        gi.append(f"err_c {e1:.4f} is above the absolute limit {ae:.4f} (level of earlier gold segments): improve the real depth errors blk view shows")
    if g.get("pass_hole", True) and h1 > ah:
        gi.append(f"hole {h1:.4f} is above the absolute limit {ah:.4f} (level of earlier gold segments): close the holes with real named geometry")
    fail = [k for k, v in (g.get("ad_end") or {}).items() if not v]
    if fail:
        gi.append("blk ad items failing at the end of round 1: " + ", ".join(fail))
SHAPE = ["What the photos show stays: never delete a visible structure (building, wall, bridge, tower, stairs, kiosk) or shrink it to a token unless >= 2 frames show it is not there (log the frames). Fix at least one shape item err_c cannot see (pole tops and arms, tree tops and palm crowns, skyline by image column) against the photo, log it."]
ORB = ["Look at brief/orbit/*.jpg (the caption on each image says what it shows; on a long path 00 is the whole scene and the others are close views along the camera path): oblique views from outside the camera path; fix buildings cut in half, thin slabs, streets blocked by slabs, floating pieces."] if orb else []
if a.for_round == 2:
    items = ["Round 2: reach GOLD v4 (section 8 A-D); remaining automatic v4 checks on your round-1 version (details in brief/DEFECTS.md):"] + SHAPE + ORB + gi + D[:14]
else:
    items = ["Automatic checks on your previous version (details in brief/DEFECTS.md; frames = scene frames, about 0.67 s apart): go through these places in order, fix them by the rules above, and list each one in NOTES.md."] + ORB + gi + D[:14]
json.dump(dict(items=items), open(f"{d}/items.json", "w"), indent=1, ensure_ascii=False)
print(t, f"round-{a.for_round} items", len(items), "->", f"{d}/items.json", flush=True)

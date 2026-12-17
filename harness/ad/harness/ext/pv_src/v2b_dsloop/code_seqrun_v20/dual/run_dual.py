#!/usr/bin/env python
"""run_dual: library part of the teacher-workflow driver for driving scenes (single machine).
Pieces reused by the DeepSeek driver physai_pilot/code/r_v37/add605_v41/dsf_a6.py:
  PLAN                       arm registry; drivers register their arms (dsf_a6.py: RD.PLAN[ARM] = 0);
  agent_runner               runner slot; the driver installs its agent runner here (dsf_a6.py: RD.agent_runner = ds_runner);
  manifest / sort_manifest   sha256 input manifests of a work dir;
  gate_eval                  acceptance gate against the start scene (referee frames, AD items);
  std_prompt, REVIEW, FIX    prompt builders / templates;
  view_frames                review frames (photo | blockout | depth error) of a delivery.
The tool server (v2far/blk_srv_far.py) is driven through run_init.Daemon; ssh() runs shell I/O on run_init.CPU_HOST
(PV_CPU_HOST, default the local alias selfloop, served by physai_pilot/code/r_v34/ds_trial/ds/bin/ssh).
Running this file directly is not supported (main() exits with a message)."""
import argparse, base64, hashlib, json, os, re, shutil, signal, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; V2DIR = HERE.parent / "v2far"; S2DIR = HERE.parent / "step2"
sys.path.insert(0, str(V2DIR)); sys.path.insert(1, str(S2DIR))
import run_ad_std3 as R3                     # prompt pieces (GATE / CONF / DEC / AD card / build_prompt) unchanged
import run_init as RI
from run_init import Daemon, now_local, CPU_HOST
from srvconn import SafeSrv, P
import cv2, numpy as np

G = f"{P}/blockout/gold_seqrun_v20"; DUAL = f"{G}/dual_v20"; V2 = R3.S2
RUNS = HERE / "runs"; KIT = V2DIR / "free_kit_far"
PLAN = {}   # agent arms are registered by the drivers (dsf_a6.py: RD.PLAN[ARM] = 0)


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, stdin=subprocess.DEVNULL, capture_output=True, text=True, **kw)


def ssh(cmd, host=CPU_HOST):
    return subprocess.run(["ssh", host, cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True)


# ---------------------------------------------------------------- quota
def quota(acct):
    """usage reading of an agent account; not tracked in this release"""
    return None


# ---------------------------------------------------------------- agent runners


def agent_runner(work, prompt, run, tag, resume=None, **kw):
    """runner slot: a driver installs the agent runner here (dsf_a6.py: RD.agent_runner = ds_agent_r12c.ds_runner)"""
    raise RuntimeError("no agent runner installed (set run_dual.agent_runner)")




# ---------------------------------------------------------------- blk over the bridge (host)


# ---------------------------------------------------------------- helpers
def manifest(root, skip=(".blk", "blk_out")):
    rows = []
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and not any(part in skip for part in p.relative_to(root).parts):
            rows.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.stat().st_size}  {p.relative_to(root)}")
    return "\n".join(rows) + "\n"




def sort_manifest(txt):
    return "\n".join(sorted([l for l in txt.splitlines() if l.strip()], key=lambda x: x.split("  ")[2])) + "\n"


def gate_eval(srv, scene, e0, h0, et, ht, work, ad0):
    m = srv.call("eval_scene", dict(scene=scene, what="metrics"))["text"]
    mm = re.search(r"err_c ([0-9.]+) absrel ([0-9.]+) hole ([0-9.]+)", m)
    e1, a1, h1 = (float(x) for x in mm.groups())
    rounds = set(); nlines = 0
    if (work / "decisions.jsonl").exists():
        for l in (work / "decisions.jsonl").read_text().splitlines():
            try:
                j = json.loads(l); nlines += 1
                if j.get("round") is not None:
                    rounds.add(str(j["round"]))
            except Exception:
                pass
    notes = (work / "NOTES.md").read_text() if (work / "NOTES.md").exists() else ""
    adf = json.loads(srv.call("ad_eval", dict(scene=scene))["text"])
    gate = dict(referee_start=dict(err_c=e0, hole=h0), referee_end=dict(err_c=e1, absrel=a1, hole=h1), target_err_c=round(et, 5), target_hole=round(ht, 5),
                err_c_drop=round(1 - e1 / e0, 4) if e0 else None, pass_err_c=e1 <= et + 1e-9, pass_hole=h1 <= ht + 1e-9,
                rounds_logged=len(rounds), decisions_lines=nlines, pass_rounds=len(rounds) >= 3, has_unmet_section="未达标原因" in notes,
                ad_start={k: ad0[k] for k in ad0 if k not in ("text", "missing_clusters")}, ad_end={k: adf[k] for k in adf if k != "text"},
                ad_pass=adf["all_pass"], ad_text=adf["text"], init_poles_lost=len(adf.get("init_poles_lost") or []))
    gate["pass"] = gate["pass_err_c"] and gate["pass_hole"] and gate["pass_rounds"] and gate["ad_pass"]
    return gate, adf


def std_prompt(key, info, ad0, work, budget):
    """identical text to run_ad_std3.main"""
    ds = key.split("_")[0]
    prompt, gt = R3.build_prompt(key, info, len(list((work / "frames").glob("*.jpg"))), budget)
    prompt = prompt.replace("(identity for most scenes; for nuScenes a rigid fit with stated residuals)", "(identity here)")
    i_ = prompt.index("NEW LABEL LAYERS.")
    prompt = prompt[:i_] + R3.ad_card(ad0, ds) + "\n\n" + prompt[i_:]
    prompt = prompt.replace("the final blk metrics against the gate targets,", "the final blk metrics against the gate targets, the final `./blk ad` output,")
    prompt = prompt.replace("inst/seg, points,\nphoto_only (photo_only", "inst/seg, points, ad_ref,\nphoto_only (photo_only")
    assert "f. Ground is ONE continuous surface" in prompt and "g. Distant buildings" in prompt
    _l0 = "- points: newlabels/points.npz (and points_pseudo.npz if present);"
    _far = [x for x, f in (("newlabels/points_static_sem.npz (static points with semantic class)", work / "newlabels" / "points_static_sem.npz"),
                          ("newlabels/labels/objects_farbld_v2.json (far building boxes + facades)", work / "newlabels" / "labels" / "objects_farbld_v2.json")) if f.exists()]
    if _far:
        assert prompt.count(_l0) == 1
        prompt = prompt.replace(_l0, _l0 + "\n- far-building layers: " + "; ".join(_far) + " (fields in FORMAT.md);")
    assert "more than 60 m from the camera path built as a facade or footprint" in prompt
    return prompt, gt


REVIEW = """You are a strict visual inspector of a 3D blockout of a real driving scene ({key}). Attached are 4 images, one per frame
spread over the clip (frames {frames}). Each image has three cells side by side: LEFT = the camera photo, MIDDLE = the blockout
rendered from the same camera (shaded; sky / empty = nothing built), RIGHT = depth error against the sensor (blue = good -> red =
>= 20 % error; magenta = the sensor sees a surface but the blockout has none; grey = blockout where the sensor has no return).
The blockout must be a clean gold standard: every visible building (also distant ones down the street / behind the near blocks,
more than 60 m away) built as a simple footprint extrusion or facade; ground (road / sidewalk / curb / terrain) one continuous
surface without cracks, slivers, steps, holes or torn far patches; no floating or see-through volumes; trees = trunk + crown on
the ground; poles / lamps / signs / traffic lights present; lane lines and crosswalks where the photo shows paint; no fragment
clouds of small boxes; nothing built where the photo shows open space.
Go cell by cell, frame by frame, and list EVERY defect you can see: where (frame, cell, left / centre / right, near / far),
what is wrong in the blockout compared with the photo, and how bad (major / minor). Do not praise, do not list things that are
fine. Do not run any commands; judge only from the attached images. End with a section "TOP FIXES" = the 5 to 8 most important
fixes, most important first. Answer in English, at most 60 lines."""

FIX = """VISUAL REVIEW ROUND (the next step of the same task, in this same directory). A strict inspector looked at your delivered
scene.json in 4 frames ({frames}; each image = photo | your blockout | depth error) and listed the defects below. Fix them in the
way you think best and write the improved scene.json (keep updating decisions.jsonl and NOTES.md).
ACCEPTANCE GATE for this round (referee frames, `./blk metrics scene.json`; the start = your delivered version):
   a. Not worse than your delivered version: err_c <= {e0:.4f} and hole <= {h0:.4f}. Fixing the REVIEW items visibly comes first;
      if a correct fix costs a little err_c elsewhere, win it back, do not skip the fix.
   b. Every `./blk ad` item that PASSES now must still PASS; items that fail may only improve. Current: {adline}
   c. Work in ROUNDS: `./blk view` on several frames spread over the video (include the frames named in the review) -> fix
      -> `./blk metrics` + `./blk ad`. At least 3 rounds in this review round, logged in decisions.jsonl (field "round",
      continuing your numbering).
   d. Add a section "REVIEW ROUND" to NOTES.md that answers each review item: what was wrong, what you changed, which frames
      show it fixed; or why it cannot be fixed (under "未达标原因").
   e. Every building instance more than 60 m from the camera path is built as a facade or footprint (otherwise named in
      NOTES.md with the reason). The rule card (6 a-g) and all earlier rules still hold.
   Budget for this round: at most {budget} blk calls.
REVIEW (highest priority):
{review}"""


def view_frames(work):
    """4 key frames spread over the clip (frame NUMBERS, as blk view takes them = frames/frame_XXXX.jpg)"""
    fr = sorted(int(p.stem.split("_")[1]) for p in (work / "frames").glob("frame_*.jpg"))
    return sorted({fr[int(round(f * (len(fr) - 1)))] for f in (0.08, 0.36, 0.64, 0.92)})


# ---------------------------------------------------------------- main
def main():
    raise SystemExit("run_dual.py: the direct pipeline of this module is not part of the release; "
                     "this module is used as a library by the DeepSeek driver (physai_pilot/code/r_v37/add605_v41/dsf_a6.py)")


if __name__ == "__main__":
    main()

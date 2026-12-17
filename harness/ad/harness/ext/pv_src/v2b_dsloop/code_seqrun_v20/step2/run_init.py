#!/usr/bin/env python
"""teacher INIT-START experiment (arms initA / initB), copied from run_v17.py; differences only:
  initA: start = the exact automatic init file (INIT below, byte copy -> <out>/init_scene.json); opening sentence = the
         text (automatic start); no old_gold/ material; gate strict vs the START (= init); new labels as in main.
  initB: start = initA's delivered scene.json (byte copy -> <out>/start_scene.json); prompt = main arm with the start
         described as the previous (initA) pass, its NOTES.md + code in prev_pass/; gate strict vs that start.
  outputs: $P/blockout/gold/expert_v17_initA|initB/<ds>/scenes/<key>/; runs/initA|initB/<key>/; same quota log.

teacher: improve the OLD gold blockout (expert_free) with the NEW label layers, under the OLD standard.

Same launcher as the free mode (run_free.py: one `codex exec` per key in a bubblewrap box, blk served by
blk_srv_free.py = original hg_core / gpu_render path), with these differences only:
  - start point = the old gold scene.json AS-IS (old format), copied to <out>/old_gold_scene.json (never edited);
  - the old TASK text with three changes: rule 4 strict vs the start (= old gold); a paragraph about the new label layers;
    decisions.jsonl with label_layers_used + before/after metrics;
  - new label layers copied into work/newlabels/ (the teacher labelpack, pack_teacher.py) + work/bridge/
    (FRAME_MAP.json, LABELS_TO_SCENE.json from prep_v17.py);
  - outputs go to $P/blockout/gold/expert_v17/<ds>/scenes/<key>/ (expert_free / expert_teacher are read-only);
  - quota log ($P/blockout/gold/expert_v17/_quota_log.csv) + usage.json per scene.

  python run_v17.py --key K [--host HOST --gpu 0] [--budget 200]
"""
import argparse, json, os, shutil, subprocess, sys, threading, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np, cv2
from srvconn import SafeSrv, P

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
R19 = f"{P}/blockout/gold/expert_v17"
OLD = f"{P}/blockout/gold/expert_free"
STAGE = f"{R19}/_staging"
LOCAL_TZ = None   # local time zone
CPU_HOST = os.environ.get("PV_CPU_HOST", "selfloop")   # remote GPU hosts not allowed; CPU host = shared-disk I/O only
# init files (verified: sha256 / parsed JSON equal to expert_free/<key>/materials/scene_auto.json = what exported)
INIT = {"waymo_3577352947946244999_3980_000_4000_000": "archive/results_v12/gt_outdoor_v35b/scenes/waymo_3577352947946244999_3980_000_4000_000/v35b.json",
        "ca1m_45261179": "archive/results_v12/gt_quality_v3b/ca1m_45261179/scene.json",
        "nuscenes_scene-0916": "data/_unused/gt_blockout/nuscenes/scene-0916/scene.json"}


def now_local(t=None):
    return datetime.fromtimestamp(t or time.time(), LOCAL_TZ).strftime("%m-%d %H:%M")


TASK = """Build the GOLD-STANDARD blockout of one real scene ({key}, {kind}).

A blockout is a simplified 3-D model made of a few geometric primitives (see FORMAT.md). scene_auto.json is the
start point: it is an EARLIER GOLD-STANDARD blockout of this scene (made by you, Astra, earlier, in free mode; its
NOTES.md and code are in old_gold/), not an automatic one. Produce a better gold-standard version, in the way you
think best, and write it to scene.json in this directory.

Materials in this directory:
- points.npz: sensor points in world coordinates (P, metres, z up){inst}
- cameras.json: intrinsics / camera-to-world poses of every frame of the video
- frames/: {nkf} key frames of the video (frame_XXXX.jpg = frame number XXXX)
- scene_auto.json: the start point (the gold standard); scene.json is a copy of it for you to replace
- old_gold/: NOTES.md and astra_code/ of the run that produced scene_auto.json
- FORMAT.md: the scene format, the primitive shapes and how they are rendered, the metrics
- ./blk: renders / evaluates any scene.json of this scene (run ./blk without arguments for help; images can be
  looked at with your image viewer). It is the only renderer; it compares with held-out sensor depth.
Python 3 with numpy / scipy / opencv is available. No network.

Gold standard (acceptance criteria):
1. Structure complete: {struct}
2. Every object is a FEW MEANINGFUL primitives that say what it is: cabinets / counters / dressers one solid box;
   sinks / washbasins / bathtubs / drawers hollow (tray, or cup when round); tables a top slab plus legs; round
   things (bins, pots, round tables, columns, toilet bowls) cylinders / cups; shelves side boards plus shelf boards.
   No clouds of tiny boxes; meaningless fragments and duplicates removed.
3. Outdoors: signs / street lights / traffic lights are pole plus board, poles cylinders, trees stand on the ground,
   buildings are footprint extrusions, road surface without holes.
4. The depth error must not exceed the START value (= the gold standard, scene_auto.json):
   `./blk metrics scene.json` err_c at most the start value and hole rate at most the start value (strict; lower is
   better; the start values are printed by blk metrics). Final scoring uses other held-out frames than blk metrics,
   so do not overfit the referee numbers.
5. Leave moving objects (kind dynamic / human, per-frame boxes) and the frames unchanged. scene.json must be valid
   per FORMAT.md.
{extra}
NEW LABEL LAYERS. You now also have new label layers for this scene, in newlabels/ (read newlabels/SOURCES.md
first: it says for every layer how it was made and how far it can be trusted; pseudo labels are not ground truth):
- GT boxes with box-check tiers A/B/C/U: newlabels/labels/objects_merged.json (box_src gt / fit, cls_src, tier,
  boxcheck recommended box);
- pose v2 people: newlabels/labels/<clip>/humans_pose_v2.json (tiers A/B/C/S_*);
- structure layer: newlabels/labels/structure.json (walls / floors / ceilings / doors / windows, or roads / sidewalks /
  curbs / facades / ground, with per-field provenance);
- depth + depth_conf: newlabels/labels/depth, depth_conf (conf 4 = sensor);
- instance / semantic: newlabels/labels/inst, seg (+ inst_conf);
- points: newlabels/points.npz (and points_pseudo.npz if present);
- all frames: newlabels/frames_all/ (32 key frames in newlabels/frames/), package cameras newlabels/cameras.json.
The package uses its OWN frame numbers and, for some datasets, its own world frame: bridge/FRAME_MAP.json maps a
scene frame (blk, cameras.json, frames/) to the package frame; bridge/LABELS_TO_SCENE.json gives the 4x4 transform
package world -> scene world (identity for most scenes; for nuScenes a rigid fit with stated residuals).
Use them wherever they make the blockout better.

Record every change in decisions.jsonl (one JSON object per line; one line per change, or per batch of changes you
measured together):
  {{"objects": [ids], "change": "what you changed", "why": "...", "label_layers_used": [...],
   "metrics_before": {{"err_c": x, "hole": x}}, "metrics_after": {{"err_c": x, "hole": x}}, "kept": true|false}}
label_layers_used is a list from: gt_boxes, boxcheck_tiers, pose_v2, structure, depth/depth_conf, inst/seg, points,
photo_only (photo_only = decided from the photos / renders alone, no new label layer). metrics_before / after are
`./blk metrics` referee numbers around that change. Also record changes you tried and reverted (kept false).
Budget: at most {budget} blk calls.

When you are done, write NOTES.md (in Chinese) explaining clearly how you did it: your strategy, the code /
fitting methods you used, what you changed and why, which new label layers helped and which did not, what you
could not fix, and the final blk metrics."""

STRUCT_IN = ("floor, every wall and the ceiling are continuous panels without gaps (doors / windows may stay open).")
STRUCT_OUT = ("the road / sidewalk / ground surface has no holes where the sensor sees ground.")
STRUCT_AIR = ("the terrain surface has no holes; roads cover the visible roads (road IoU against the semantic map is "
              "also reported by blk metrics), no more.")


class Daemon(threading.Thread):
    def __init__(self, srv, work, log, budget):
        super().__init__(daemon=True); self.srv, self.work, self.log, self.budget = srv, Path(work), open(log, "a"), budget
        self.n = 0; self.stop = False
        (self.work / ".blk/req").mkdir(parents=True, exist_ok=True); (self.work / ".blk/resp").mkdir(parents=True, exist_ok=True)
        (self.work / "blk_out").mkdir(exist_ok=True)
        # gold_seqrun_v20: per-round scene snapshots work/.blk/rounds/r<N>_scene.json (delivered to <out>/rounds/) (r0 = start), skip if same sha as the last one
        self.rounds = self.work / ".blk" / "rounds"; self.rounds.mkdir(parents=True, exist_ok=True); self._last_sha = None; self._nsnap = 0   # hidden dir: a visible rounds/ was adopted by teacher as its scratch dir (scene 1)
        for p in sorted(self.rounds.glob("r*_scene.json")):
            try:
                self._nsnap = max(self._nsnap, int(p.name[1:].split("_")[0])); self._last_sha = __import__("hashlib").sha256(p.read_bytes()).hexdigest()
            except Exception:
                pass
        if not (self.rounds / "r0_scene.json").exists() and (self.work / "scene_auto.json").exists():
            self.snap((self.work / "scene_auto.json").read_bytes(), first=True)

    def snap(self, data, first=False):
        import hashlib
        h = hashlib.sha256(data).hexdigest()
        if h == self._last_sha:
            return
        if first:
            p = self.rounds / "r0_scene.json"
        else:
            self._nsnap += 1; p = self.rounds / f"r{self._nsnap}_scene.json"
        p.write_bytes(data); self._last_sha = h

    def handle(self, q):
        self.n += 1
        if self.n > self.budget:
            return dict(ok=False, text=f"blk budget of {self.budget} calls used up: write scene.json, decisions.jsonl and NOTES.md now.", images=[])
        sp = Path(q["scene"])
        try:
            sp.resolve().relative_to(self.work.resolve())
            raw_ = sp.read_bytes(); scene = json.loads(raw_)
        except Exception as e:
            return dict(ok=False, text=f"cannot read scene {sp}: {e}", images=[])
        if q["cmd"] in ("metrics", "ad", "eval"):
            try:
                self.snap(raw_)
            except Exception:
                pass
        args = dict(scene=scene, what=q["cmd"], frame=q.get("frame", 0), mode=q.get("mode", "all"), region=q.get("region"))
        r = self.srv.call("eval_scene", args)
        imgs = []
        for k, data in enumerate(r["images"]):
            out = q.get("out") or str(self.work / "blk_out" / f"{q['cmd']}_{q.get('frame', 'x')}_{q['id']}{'_' + str(k) if k else ''}.png")
            try:
                Path(out).resolve().relative_to(self.work.resolve())
            except ValueError:
                out = str(self.work / "blk_out" / Path(out).name)
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR); cv2.imwrite(out, im); imgs.append(out)
        return dict(ok=r["ok"], text=r["text"], images=imgs)

    def run(self):
        req = self.work / ".blk/req"
        while not self.stop:
            for f in sorted(req.glob("*.json")):
                t = time.time()
                try:
                    q = json.load(open(f)); f.unlink()
                except Exception:
                    continue
                try:
                    r = self.handle(q)
                except Exception as e:
                    r = dict(ok=False, text=f"blk internal error: {e}", images=[])
                tmp = self.work / f".blk/resp/{q['id']}.tmp"; json.dump(r, open(tmp, "w")); tmp.rename(self.work / f".blk/resp/{q['id']}.json")
                self.log.write(json.dumps(dict(n=self.n, t=round(time.time(), 1), secs=round(time.time() - t, 1), cmd=q["cmd"],
                                               scene=Path(q["scene"]).name, frame=q.get("frame"), ok=r["ok"], text=r["text"][:300])) + "\n")
                self.log.flush()
            time.sleep(0.2)


def direct_runner(work, prompt, run, k, resume=None, timeout=5 * 3600):
    """closed-model runner of the direct pipeline; not part of the release"""
    raise RuntimeError("not part of the release: use the DeepSeek driver (dsf_a6.py)")


def ssh(cmd, host=CPU_HOST):
    return subprocess.run(["ssh", host, cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True)


def qlog(row):
    """append one row to the cluster _quota_log.csv"""
    hdr = "time_local,event,scene,quota_before,quota_after,tokens_in,tokens_cached,tokens_out,tokens_reasoning,wall_s,blk_calls,thread,note"
    line = ",".join(str(row.get(k, "")) for k in hdr.split(","))
    ssh(f"f={P}/blockout/gold_seqrun_v20/step2/_quota_log.csv; [ -f $f ] || echo '{hdr}' > $f; echo '{line}' >> $f")


def main():
    raise SystemExit("run_init.py: the direct pipeline of this module is not part of the release; "
                     "this module is used as a library by the DeepSeek driver (physai_pilot/code/r_v37/add605_v41/dsf_a6.py)")


if __name__ == "__main__":
    main()

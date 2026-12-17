# ds_trial pack-only copy of the original pack driver (--dry only). Builds the DeepSeek input pack only.
#!/usr/bin/env python
"""pack_dry: input-pack builder for the DeepSeek driver on driving scenes (--dry only): prepares the work dir, the task
prompt and input files of one scene exactly as the reference-workflow driver does, then stops (no agent is run).
Derived from run_b30.py (modes std / fbwaymo / fbroad / fbfix and the prompt are described there); differences:
  - own output dirs ($G/batch50_v22, dual/runs_b50, work_g40/runs_b50);
  - fbfix also covers AD items (g) (t) and a gate miss on err_c / hole only (pseudo item "gate");
  - the tool server is started through srvconn_host (an older server with the same --out is stopped first) with an input
    audit hook (every file the server process opens -> <out>/<phase>/opened_files.tsv; no behaviour change);
  - all shell I/O runs on CPU_HOST = selfloop (the local machine).
Prompt, gate, tools and tool server are identical to run_b30.py."""
import argparse, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path((os.environ["PV_WORK"] + '/ext/pv_src/v2b_dsloop/code_seqrun_v20/dual')); V2DIR = HERE.parent / "v2far"; S2DIR = HERE.parent / "step2"
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(V2DIR)); sys.path.insert(2, str(S2DIR))
import run_dual as RD                         # runners, bridge daemon, manifests, gate_eval (unchanged)
import run_ad_std4 as R4                      # prompt pieces (std3 card + road rewrite + checklist 7a-h)
from run_init import Daemon, now_local, CPU_HOST
from srvconn_host import SafeSrv, P              # b50: host copy (kill same --out first)

G = f"{P}/blockout/gold_seqrun_v20"; B30 = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/ds_trial/ds/packs/expert'); V2 = R4.S2      # b40: variable name kept, dir = batch40_v21
AUD = os.environ.get("V2B_SRV_AUDIT_DIR", os.path.abspath("./logs/srv_audit"))   # optional server input-audit hook dir; skipped if missing
RUNS = Path((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/r_v34/ds_trial/ds/packs/runs')); KIT = V2DIR / "free_kit_far"
PLAN = {"src-a": 25, "src-b": 20}   # run labels (folders under packs/runs and packs/expert) -> plan weight, logged as plan_x
sh = RD.sh
CPU_HOST = "selfloop"                          # local machine (bin/ssh shim)
RSYNC = "rsync"   # rsync binary used for "rsync ..." commands run through ssh()
def ssh(cmd, host=None):
    """shell command on the CPU host (CPU_HOST); a leading "rsync " uses RSYNC"""
    if host is None and cmd.lstrip().startswith("rsync "):      # b50: use the configured rsync binary
        cmd = cmd.replace("rsync ", RSYNC + " ", 1)
    h = host or CPU_HOST
    for i in range(6):            # b40: sshd may refuse bursts of new connections (kex closed / rc 255) -> retry
        r = RD.ssh(cmd, h)
        if r.returncode != 255 and "kex_exchange_identification" not in (r.stderr or ""):
            return r
        time.sleep(10 + 10 * i)
    return r
def _run_retry(*a, _retry=False, **k):
    """b40: subprocess.run; with _retry, ssh tar pipes are retried (sshd may refuse connection bursts)"""
    if not _retry:
        return _sp_run(*a, **k)
    k.pop("check", None)
    for i in range(6):
        r = _sp_run(*a, **k)
        if r.returncode == 0:
            return r
        time.sleep(10 + 10 * i)
    raise subprocess.CalledProcessError(r.returncode, a[0])


_sp_run = subprocess.run
subprocess.run = _run_retry
K_FBW = "waymo_2105808889850693535_2295_720_2315_720"

FB_GATE = """4. ACCEPTANCE GATE (referee frames, `./blk metrics scene.json`; the start = scene_auto.json = your previous version):
   a. Not worse than the start: err_c <= {e0:.4f} and hole <= {h0:.4f}. Fixing the USER FEEDBACK items visibly comes first;
      if a correct fix costs a little err_c elsewhere, win it back, do not skip the fix.
   b. Every `./blk ad` item that PASSES at the start must still PASS; items that fail may only improve. Start: {adline}
   c. Work in ROUNDS: `./blk view` on several frames spread over the video (include the frames named in the feedback) -> fix
      -> `./blk metrics` + `./blk ad`. At least 3 rounds, logged in decisions.jsonl (field "round").
   d. In NOTES.md, answer each USER FEEDBACK item: what was wrong, what you changed, which frames show it fixed; or why it
      cannot be fixed, under "未达标原因".
   Final scoring uses other held-out frames than blk metrics, so build real geometry, do not overfit the referee numbers."""

FB_WAYMO = """7. USER FEEDBACK (HIGHEST PRIORITY; the human inspector watched the row video photo | old init | new init | your previous version):
   - Observed defect: the ground is rough, the road surface goes up and down,
     and the lane lines twist with it (the human inspector's screenshot: frame 80, the near road). Cause: your road / sidewalk tiles
     follow the LiDAR ground in small triangles, so the sensor noise became bumps. Rebuild the carriageway and the sidewalk
     as rule 6c says: large planar patches or gently varying surfaces, patches of at least a few tens of metres sharing
     edges at the same height, split only where the slope really changes (photo / LiDAR show a grade change, a road crown
     or a shoulder); within any 5 m the road stays within 3 cm of its local plane and its normal turns by at most 2 deg.
     `./blk ad` item (f) must PASS (start: {flat}). Keep the curb steps between road and sidewalk, keep road / sidewalk /
     curb as separate entities following the reference polygons (6b), natural terrain keeps coarse triangles, then re-seat
     lane lines, crosswalks and other paint flat on the new road (they must run straight and flat, never wavy).
   - ONLY THE GROUND CHANGES in this round (road, sidewalk, curb, terrain and the paint on them). Leave every other object
     (buildings, facades, vegetation, poles / lamps / signs / lights, vehicles, people) exactly as it is; only move an
     object vertically if it would otherwise float above or sink into the new ground, and log that."""

# road repair under the NEW rule 6c (an earlier Waymo pass flattened the sidewalk / terrain too and lost AD (c))
FB_ROAD = """7. USER FEEDBACK (HIGHEST PRIORITY; the human inspector watched the row videos of this batch, photo | old init | new init | your previous version):
   - Observed defect: the ground is rough, the road surface goes up
     and down, and the lane lines twist with it. Cause: the road tiles follow the LiDAR ground in small triangles, so the sensor
     noise became bumps. `./blk ad` measures it here as item (f): start {flat}.
   - Rebuild the CARRIAGEWAY ONLY as the current rule 6c says: large planar patches or gently varying surfaces, patches of at
     least a few tens of metres sharing edges; each patch's height and every shared edge height come from a robust fit of the
     MEASURED LiDAR ground there, so the road stays on the LiDAR ground (blk ad item c) while being flat at the 5 m scale; split
     only where the slope really changes (photo / LiDAR show a grade change, a road crown or a shoulder). Within any 5 m the
     road stays within 3 cm of its local plane and its normal turns by at most 2 deg. Item (f) must PASS.
   - Do NOT flatten sidewalks, curbs or natural terrain into big planes: they keep following the overall LiDAR ground height
     (smooth coarse pieces fitted to the LiDAR ground, the curb step as LiDAR shows it). Item (c) must stay PASS if it passes
     at the start (start: {cline}); an earlier attempt that flattened everything lost (c), do not repeat that.
   - Keep road / sidewalk / curb as separate entities following the reference polygons (6b), one continuous ground (6f), then
     re-seat lane lines, crosswalks and other paint flat on the new road (straight and flat, never wavy).
   - ONLY THE GROUND CHANGES in this round (road, sidewalk, curb, terrain and the paint on them). Leave every other object
     (buildings, facades, vegetation, poles / lamps / signs / lights, vehicles, people) exactly as it is; only move an
     object vertically if it would otherwise float above or sink into the new ground, and log that."""

FIX_SCOPE = {"a": "the road / sidewalk / curb slab outlines (follow the reference polygons in ad_ref/adref.json)",
             "b": "the paint only (category marking / crosswalk: lane lines along the map polylines, crosswalk stripes inside the map polygons, "
                  "dashed where the photo shows dashes), seated flat on the existing road",
             "c": "the ground heights (road / sidewalk / curb / terrain) where they are off the measured LiDAR ground; the carriageway keeps "
                  "large flat patches at LiDAR-measured heights (rule 6c), sidewalks / curbs / terrain follow the LiDAR ground; paint re-seated on top",
             "d": "add the missing pole / street lamp / sign / traffic light entities (blk ad lists the unsupported clusters), standing on the ground",
             "e": "the listed new / enlarged volumes that float or that the laser sees through (fix their bottom / extent, or remove them)",
             "f": "the carriageway surface (large flat patches at LiDAR-measured heights, rule 6c), paint re-seated on top",
             "g": "the far road / sidewalk / curb surfaces and outlines (rule 6c: far road continuing the near-road plane where LiDAR is missing, "
                  "flat sidewalk planes at the LiDAR height, straight or smoothly curved sidewalk / curb edges parallel to the lane lines), paint re-seated on top",
             "t": "the trees only (rule 6h: each tree one trunk + one ellipsoid / cone crown, standing on the ground, crown on the trunk top)",
             "reg": "the objects named under each failing regression check (fix the defect each check names; nothing else)",
             "gate": "geometry where the referee depth error is largest (use ./blk view error maps on several frames: missing or misplaced buildings, "
                     "facades, vegetation, vehicles, ground heights), to bring err_c / hole down to the strict target below"}
FB_FIX = """7. USER FEEDBACK (HIGHEST PRIORITY; the human inspector checked your previous version and its `./blk ad` report):
   Your previous version FAILS these checks (`./blk ad` items / the gate; numbers = the final check of your previous run):
{items}
   Make exactly these PASS. What may change in this round: {scope}.
   Everything else stays as it is (buildings, facades, vegetation, poles, vehicles, people, and every ground / paint part these
   items do not need); only move an object vertically if it would otherwise float above or sink into a changed ground, and log
   that. All other AD items (start: {adline}) must stay PASS, and the gate in rule 4 holds."""


def old_src(key):
    """fbroad: the delivered version of the 9 old scenes (dir with scene.json, NOTES.md, decisions.jsonl [, poses.json])"""
    DUAL = {"waymo_13862220583747475906_1260_000_1280_000": "src-a", "nuscenes_scene-0713": "src-a",
            "waymo_4655005625668154134_560_000_580_000": "src-b", "nuscenes_scene-0886": "src-b"}
    STEP2 = ("waymo_17152649515605309595_3440_000_3460_000", K_FBW, "nuscenes_scene-0469", "nuscenes_scene-0419")
    if key in DUAL:
        return f"{G}/dual_v20/{DUAL[key]}/{key}/fix"
    if key in STEP2:
        return f"{G}/step2/{key}/fix"
    if key == "nuscenes_scene-0103":      # the strict_ad3 delivery (step1/<key> = seqrun refine fails AD a-d at the start; strict_ad3 is the AD-card version)
        return f"{P}/blockout/gold/expert_v17_strictAD3/nuscenes/scenes/{key}"
    raise SystemExit(f"fbroad: no old delivery for {key}")


def b30_src(key):
    """fbfix: (account, std dir) of the scene's first-round delivery"""
    for acct in PLAN:
        u = RUNS / acct / key / "usage_b30.json"
        if u.exists():
            return acct, f"{B30}/{acct}/{key}/std", json.loads(u.read_text())
    raise SystemExit(f"fbfix: no batch30 std result for {key}")


def std4_prompt(key, info, ad0, work, budget):
    """identical assembly to run_ad_std4.main (std3 build_prompt + AD card + checklist + far layers)"""
    prompt, gt = R4.build_prompt(key, info, len(list((work / "frames").glob("*.jpg"))), budget)
    prompt = prompt.replace("(identity for most scenes; for nuScenes a rigid fit with stated residuals)", "(identity here)")
    i_ = prompt.index("NEW LABEL LAYERS.")
    prompt = prompt[:i_] + R4.ad_card(ad0, key.split("_")[0]) + "\n\n" + prompt[i_:]
    prompt = prompt.replace("the final blk metrics against the gate targets,", "the final blk metrics against the gate targets, the final `./blk ad` output,")
    prompt = prompt.replace("inst/seg, points,\nphoto_only (photo_only", "inst/seg, points, ad_ref,\nphoto_only (photo_only")
    i_ = prompt.index("NEW LABEL LAYERS.")
    prompt = prompt[:i_] + R4.CHECKLIST + "\n\n" + prompt[i_:]
    assert "f. Ground is ONE continuous surface" in prompt and "g. Distant buildings" in prompt and "(f) carriageway flatness" in prompt
    _l0 = "- points: newlabels/points.npz (and points_pseudo.npz if present);"
    _far = [x for x, f in (("newlabels/points_static_sem.npz (static points with semantic class)", work / "newlabels" / "points_static_sem.npz"),
                          ("newlabels/labels/objects_farbld_v2.json (far building boxes + facades)", work / "newlabels" / "labels" / "objects_farbld_v2.json")) if f.exists()]
    if _far:
        assert prompt.count(_l0) == 1
        prompt = prompt.replace(_l0, _l0 + "\n- far-building layers: " + "; ".join(_far) + " (fields in FORMAT.md);")
    assert "more than 60 m from the camera path built as a facade or footprint" in prompt
    # the narrow shoulder outside the white edge line is carriageway, category road
    _a = "is noisy at the cm level, so never let individual vertices follow it."
    assert prompt.count(_a) == 1
    prompt = prompt.replace(_a, _a + "\n      The narrow shoulder outside the white edge line belongs to the carriageway: category road, part of the road\n"
                            "      patches (not sidewalk, not terrain).")
    return prompt, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acct", required=True, choices=list(PLAN)); ap.add_argument("--key", required=True)
    ap.add_argument("--host", required=True); ap.add_argument("--gpu", required=True)
    ap.add_argument("--mode", default="std", choices=["std", "fbwaymo", "fbroad", "fbfix"]); ap.add_argument("--budget", type=int)
    ap.add_argument("--fb-items", default="", help="fbfix: failing AD items to fix, e.g. c or b,c (default: all failing items of the std result)")
    ap.add_argument("--dry", action="store_true", help="build the work dir + TASK.md, then stop (no agent run)")
    ap.add_argument("--init", default="v2far", help="std start: v2far (default, = wave 1) | init4 (init4/<key>/init_scene.json, "
                    "R4.start_of) | an absolute path to an init_scene.json on the cluster")
    a = ap.parse_args(); acct, key = a.acct, a.key; ds = key.split("_")[0]; remote = False; fb = a.mode != "std"
    budget = a.budget or (150 if fb else 200); phase = "fb" if fb else "std"
    if a.mode == "fbwaymo":
        assert key == K_FBW
    tag = key + {"std": "", "fbwaymo": "_fb", "fbroad": "_fbroad", "fbfix": "_fbfix"}[a.mode]
    src_dir = {"fbwaymo": f"{G}/step2/{key}/fix", "fbroad": None, "fbfix": None, "std": None}[a.mode]
    if a.mode == "fbroad":
        src_dir = old_src(key)
    if a.mode == "fbfix":
        src_acct, src_dir, src_u = b30_src(key); sg = src_u["result"]["gate"]
        failing = [k for k, v in sg["ad_end"]["pass"].items() if not v]
        if not (sg.get("pass_err_c", True) and sg.get("pass_hole", True)):      # b50: gate miss on err_c / hole -> pseudo item "gate"
            failing.append("gate")
        # b50: historical-issue regression check of the std delivery (regression_v22, checklist docs/REGRESSION_CHECKLIST.md);
        # FAIL items except R04 (warning only: true slopes), R13 (camera poses), R14 (envelope boxes of multi-part objects are axis-aligned
        # by construction -> false alarms), R17 (weak) -> pseudo item "reg"
        _rj = ssh(f"cat {B30}/{src_acct}/{key}/logs/regression.json").stdout
        try:
            _RJ = json.loads(_rj)["checks"]
        except Exception:
            _RJ = {}
        reg_bad = {rid: c for rid, c in _RJ.items() if c.get("status") == "fail" and rid not in ("R04", "R13", "R14", "R17")}
        if reg_bad:
            failing.append("reg")
        items = [x for x in (a.fb_items.split(",") if a.fb_items else failing) if x]
        assert items and all(x in failing for x in items), ("fbfix items must be failing in the std result", items, failing)
        ad_lines = {l.split(")")[0].split("(")[-1]: l.strip() for l in sg["ad_text"].splitlines() if l.startswith("AD (")}
        _re = sg["referee_end"]
        ad_lines["gate"] = (f"GATE (rule 4 of the first pass): err_c {_re['err_c']:.4f} must reach <= {sg['target_err_c']:.4f} "
                            f"{'(PASS)' if sg.get('pass_err_c') else '(FAIL)'}, hole {_re['hole']:.4f} must reach <= {sg['target_hole']:.4f} "
                            f"{'(PASS)' if sg.get('pass_hole') else '(FAIL)'}")
        if reg_bad:
            def _viol(c):
                ids = [str(v.get("id") or v.get("ids") or v)[:60] for v in (c.get("violators") or [])[:8]]
                return (", objects: " + "; ".join(ids) + (f" (+{c.get('n_viol', 0) - len(ids)} more)" if c.get("n_viol", 0) > len(ids) else "")) if ids else ""
            ad_lines["reg"] = "REGRESSION CHECK (defects users found in earlier blockouts; measured on your previous version):\n" + "\n".join(
                f"       {rid} {c.get('name', '')}: value {json.dumps(c.get('value'), ensure_ascii=False)[:200]}; must be: {c.get('threshold')}{_viol(c)}"
                for rid, c in reg_bad.items())
    base_run = RUNS / acct / tag; work = base_run / "work"; work.mkdir(parents=True, exist_ok=True)
    stp = base_run / "state.json"; state = json.loads(stp.read_text()) if stp.exists() else {}
    OUT = f"{B30}/{acct}/{tag}"
    if fb:
        src = f"{src_dir}/scene.json"; base = f"{OUT}/start_scene.json"
        r_ = ssh(f"mkdir -p {OUT}/{phase}/materials {OUT}/logs {OUT}/prev && ([ -f {base} ] || cp -p {src} {base}) && cmp {src} {base} && "
                 f"cp -p {src_dir}/NOTES.md {src_dir}/decisions.jsonl {OUT}/prev/ && ([ ! -f {src_dir}/poses.json ] || cp -p {src_dir}/poses.json {OUT}/poses.json) && "
                 f"echo '{a.mode} {src}' > {OUT}/START_INIT && echo OK")
    else:
        base = R4.start_of(key, "init4")[0] if a.init == "init4" else a.init if a.init.startswith("/") else R4.start_of(key)[0]
        assert a.init in ("v2far", "init4") or a.init.startswith("/"), a.init
        assert state.get("init", a.init) == a.init, ("state was started from another init", state.get("init"), a.init)
        state["init"] = a.init; state["start_scene"] = base
        r_ = ssh(f"test -s {base} && mkdir -p {OUT}/{phase}/materials {OUT}/logs && echo '{a.init} {base}' > {OUT}/START_INIT && echo OK")
    assert "OK" in r_.stdout, ("start missing", base, r_.stdout, r_.stderr)
    runner = (RD.agent_runner)
    sessions = state.get("sessions", []); start_time = state.get("start_time", now_local() if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None); q_start = None

    def save(status, **kw):
        state.update(dict(status=status, sessions=sessions, start_time=start_time, q_start=q_start, **kw))
        stp.write_text(json.dumps(state, ensure_ascii=False, indent=1))

    save("running", host=f"{a.host}:{a.gpu}", mode=a.mode)
    if os.path.isdir(AUD): os.environ["SRV_EXTRA_ENV"] = f"PYTHONPATH={AUD} B40_AUDIT_LOG={OUT}/{phase}/opened_files.tsv"     # b40 input audit (srvconn appends it)
    else: os.environ.pop("SRV_EXTRA_ENV", None)     # no audit dir: server started without the audit hook
    srv = SafeSrv(key, base, f"{OUT}/{phase}", gpu=a.gpu, script=(__import__("os").environ.get("V2B_CODE_PP") or __import__("os").environ["V2B_PROJ"] + "/blockout/lowcost_v21/ds_loop_v22/physai_pilot") + "/code/ds_tools/blk_srv_far_physai.py", stateful=False, host=a.host)
    info = json.loads(srv.call("info")["text"])
    ad0 = json.loads(srv.call("ad_eval", {})["text"]); assert ad0
    # ---------------- inputs (same assembly as run_dual / run_ad_std4)
    if not (work / "points.npz").exists():
        print(srv.call("export", {"out": f"{OUT}/{phase}/materials"})["text"][:300], flush=True)
        stage = f"{V2}/_staging/{key}"
        subprocess.run(f"ssh -n {CPU_HOST} \"cd {OUT}/{phase}/materials && tar cf - .\" | tar xf - -C {work}", shell=True, check=True, _retry=True)
        shutil.copy(work / "scene_auto.json", work / "scene.json")
        shutil.copy(KIT / "FORMAT.md", work / "FORMAT.md"); shutil.copy(S2DIR / "free_kit_ad2" / "blk", work / "blk")
        (work / "ad_ref").mkdir(exist_ok=True)
        subprocess.run(f"ssh -n {CPU_HOST} \"cd {V2}/_adref/{key} && tar cf - adref.json ground.npz\" | tar xf - -C {work}/ad_ref", shell=True, check=True, _retry=True)
        for d_ in ("newlabels", "bridge") + (("prev",) if fb else ()):
            (work / d_).mkdir(exist_ok=True)
        subprocess.run(f"ssh -n {CPU_HOST} \"cd {stage}/materials && tar cf - .\" | tar xf - -C {work}/newlabels", shell=True, check=True, _retry=True)
        subprocess.run(f"ssh -n {CPU_HOST} \"cd {stage}/bridge && tar cf - .\" | tar xf - -C {work}/bridge", shell=True, check=True, _retry=True)
        if fb:
            subprocess.run(f"ssh -n {CPU_HOST} \"cd {OUT}/prev && tar cf - NOTES.md decisions.jsonl\" | tar xf - -C {work}/prev", shell=True, check=True, _retry=True)
        for bad in ("scene_init.json", "scene.json"):
            assert not (work / "newlabels" / bad).exists()
        assert not (work / "newlabels" / "referee").exists()
    prompt, (e0, h0, et, ht) = std4_prompt(key, info, ad0, work, budget)
    if fb:   # strict_ad3 feedback-round transformation (run_strictad3.py), checklist 7 replaced by the feedback
        o = ("An automatic pipeline\nproduced scene_auto.json; it has the usual automatic defects. Produce a gold-standard version, in the way you\n"
             "think best, and write it to scene.json in this directory.")
        assert o in prompt
        prompt = prompt.replace(o, "scene_auto.json is\nYOUR OWN PREVIOUS VERSION of this scene (made by you, Astra, under the same rule card; its NOTES.md and\n"
                                "decisions.jsonl are in prev/). It already passed most checks; the human inspector then checked the rendered video and found\n"
                                "the problem listed under USER FEEDBACK below. Improve it, in the way you think best, and write it to scene.json.")
        prompt = prompt.replace("- scene_auto.json: the automatic blockout (start point)", "- scene_auto.json: your previous version (start point)")
        i4 = prompt.index("4. STRICT ACCEPTANCE GATE"); i5 = prompt.index("5. Leave moving objects")
        adline = " ".join(f"{k}:{'PASS' if v else 'FAIL'}" for k, v in ad0["pass"].items())
        prompt = prompt[:i4] + FB_GATE.format(e0=e0, h0=h0, adline=adline) + "\n" + prompt[i5:]
        e0_, h0_ = e0, h0; et, ht = e0, h0
        i7 = prompt.index("7. VISUAL CHECKLIST"); i8 = prompt.index("NEW LABEL LAYERS.")
        flat = f"{ad0['flat_bump_frac'] * 100:.1f} % of the near road off its 5 m plane by > 3 cm" if ad0.get("flat_bump_frac") is not None else "n/a"
        if a.mode == "fbwaymo":
            fbt = FB_WAYMO.format(flat=flat)
        elif a.mode == "fbroad":
            fbt = FB_ROAD.format(flat=flat, cline=f"p50 {ad0['gnd_p50']:.3f} m, p90 {ad0['gnd_p90']:.3f} m, sidewalk median {ad0['gnd_side']:.3f} m -> "
                                 f"{'PASS' if ad0['pass'].get('c') else 'FAIL'}")
        else:
            fbt = FB_FIX.format(items="\n".join(f"     {ad_lines.get(x, 'AD (' + x + ')')}" for x in items),
                                scope="; ".join(f"for ({x}) {FIX_SCOPE[x]}" for x in items),
                                adline=" ".join(f"{k}:{'PASS' if v else 'FAIL'}" for k, v in ad0["pass"].items() if k not in items) or "none")
            state["fb_items"] = items; state["src"] = src_dir
        prompt = prompt[:i7] + fbt + "\n\n" + prompt[i8:]
        assert "USER FEEDBACK" in prompt and "STRICT ACCEPTANCE GATE" not in prompt and "VISUAL CHECKLIST" not in prompt
    else:
        assert "7. VISUAL CHECKLIST" in prompt and "h. Smooth road" in prompt
    (work / "TASK.md").write_text(prompt)
    if a.dry:
        (base_run / "inputs_manifest.txt").write_text(RD.manifest(work)); (base_run / "std").mkdir(exist_ok=True); (base_run / "std" / "prompt_std1.txt").write_text(prompt)
        print("DRY", work / "TASK.md", len(prompt), "chars; AD start", json.dumps(ad0.get("pass")), flush=True); srv.close(); return
    if not (base_run / "inputs_manifest.txt").exists():
        (base_run / "inputs_manifest.txt").write_text(RD.manifest(work))

    def pull_back():
        pass

    # ================= the one pass
    if state.get("done_phase") is None:
        run = base_run / phase; run.mkdir(exist_ok=True)
        d = (Daemon(srv, work, run / "blk_log.jsonl", budget))
        d.start(); t0 = time.time()
        r, raw = runner(work, prompt, run, f"{phase}1", resume=state.get("thread"))
        sessions.append(dict(phase=phase, **{k: v for k, v in r.items() if k != "last_message"})); state["thread"] = r["thread"]; save("running")
        for i in range(2):
            missing = [f"{f} is missing" for f in ("NOTES.md", "decisions.jsonl", "scene.json") if not (work / f).exists()]
            _e = (r.get("stderr") or "").lower()
            lim = any(x in _e for x in ("usage limit", "usage_limit", "rate limit", "rate_limit", "too many requests", " 429"))
            if lim:
                save("rate_limited", note=r["stderr"][-300:]); print("RATE_LIMIT", key, r["stderr"][-300:], flush=True)
                d.stop = True; srv.close(); sys.exit(75)
            if not missing or not r["thread"]:
                break
            r, raw = runner(work, "Not finished yet: " + "; ".join(missing) + ". Please complete the task.", run, f"{phase}{i + 2}", resume=r["thread"])
            sessions.append(dict(phase=phase, **{k: v for k, v in r.items() if k != "last_message"})); save("running")
        (run / "last_message.txt").write_text(r["last_message"])
        d.stop = True; d.join(timeout=15); pull_back()
        try:
            d.snap((work / "scene.json").read_bytes())
        except Exception:
            pass
        scene = json.load(open(work / "scene.json"))
        gate, adf = RD.gate_eval(srv, scene, e0, h0, et, ht, work, ad0)
        gate["ad_f_pass"] = bool(adf["pass"].get("f")); gate["flat_end"] = {k: adf.get(k) for k in adf if str(k).startswith("flat_")}
        gate["flat_start"] = {k: ad0.get(k) for k in ad0 if str(k).startswith("flat_")}
        out = f"{OUT}/{phase}"
        up = [f for f in ("NOTES.md", "decisions.jsonl", "TASK.md") if (work / f).exists()]
        subprocess.run(f"cd {work} && tar cf - {' '.join(up)} | ssh {CPU_HOST} 'cd {out} && tar xf -'", shell=True)
        fin = srv.call("final_free", dict(scene=scene, out=out))
        srv.call("compare5", dict(scenes=[["start", base], [phase, f"{out}/scene.json"]], out=f"{out}/compare.png"))
        code = [p for p in work.iterdir() if p.is_file() and p.suffix in (".py", ".sh", ".md", ".txt") and p.stat().st_size < 500_000
                and p.name not in ("FORMAT.md", "TASK.md", "NOTES.md")]
        if code:
            ssh(f"mkdir -p {out}/expert_code")
            subprocess.run(["scp", "-q", *map(str, code), f"{CPU_HOST}:{out}/expert_code/"], stdin=subprocess.DEVNULL)
        res = dict(gate=gate, final=(json.loads(fin["text"]) if fin["ok"] else fin["text"]), blk_calls=d.n, wall_s=round(time.time() - t0),
                   thread=state["thread"], bridge_restarts=getattr(d, "restarts", 0))
        (run / "phase.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
        state["done_phase"] = res; save("running")
        print("PASS1", key, json.dumps({k: gate[k] for k in ("referee_end", "pass", "ad_pass", "ad_f_pass", "rounds_logged")}), flush=True)
    res = state["done_phase"]
    srv.close()
    # ================= logs + accounting
    q_end = state.get("q_end") or RD.quota(acct); state["q_end"] = q_end
    logs = base_run / "rollouts"; logs.mkdir(exist_ok=True)
    # the checker tool keeps its own conversation files in the user's home; they are not copied into the run folder
    U = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0, reasoning_output_tokens=0)
    for s in sessions:
        for k in U:
            U[k] += s["usage"].get(k, 0)
    try:
        dq = float(q_end) - float(q_start)
    except Exception:
        dq = None
    hit = U["cached_input_tokens"] / max(1, U["input_tokens"])
    acc = dict(acct=acct, plan_x=PLAN[acct], quota_used=[q_start, q_end], remaining=[None if q_start is None else 100 - q_start, None if q_end is None else 100 - q_end],
               delta_pct_account=dq, tokens=U, cache_hit=round(hit, 4), agent_calls=len(sessions), expert_rounds=res["gate"]["rounds_logged"], blk_calls=res["blk_calls"],
               wall_s=res["wall_s"], start_time=start_time, end_time=(now_local() if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None),
               note="quota % = account-wide reading; several scenes of the same account run at the same time, so a per-scene delta includes the others' use; tokens are this scene's own codex --json sums")
    summ = dict(key=key, acct=acct, mode=a.mode, fb_items=state.get("fb_items"), src=state.get("src") or (src_dir if fb else None), init=state.get("init", "v2far"), start_scene=state.get("start_scene", base), server=f"{a.host}:{a.gpu}", accounting=acc, result=res, sessions=sessions)
    (base_run / "usage_b30.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=float))
    files = [base_run / "usage_b30.json", stp, base_run / "inputs_manifest.txt"] + (([]))
    subprocess.run(["scp", "-q", *map(str, [f for f in files if f.exists()]), f"{CPU_HOST}:{OUT}/"], stdin=subprocess.DEVNULL)
    subprocess.Popen(f"cd {base_run} && tar czf - {phase}/*.jsonl {phase}/*.txt {phase}/*.json rollouts 2>>{base_run}/upload.log | ssh {CPU_HOST} 'cd {OUT}/logs && tar xzf - && touch LOGS_UPLOAD_DONE' >> {base_run}/upload.log 2>&1",
                     shell=True, start_new_session=True, stdin=subprocess.DEVNULL)
    subprocess.Popen(f"cd {work} && tar cf - .blk/rounds NOTES.md decisions.jsonl scene.json | xz -6 -T4 | ssh {CPU_HOST} 'cd {OUT} && mkdir -p final && cd final && xz -dc | tar xf - && touch ROUNDS_UPLOAD_DONE' >> {base_run}/upload.log 2>&1",
                     shell=True, start_new_session=True, stdin=subprocess.DEVNULL)
    inp = {l.split("  ")[2] for l in (base_run / "inputs_manifest.txt").read_text().splitlines() if l.count("  ") >= 2}
    made = [str(p.relative_to(work)) for p in sorted(work.rglob("*")) if p.is_file() and p.relative_to(work).parts[0] not in (".blk", "blk_out")
            and str(p.relative_to(work)) not in inp and p.stat().st_size < 20_000_000]
    (base_run / "expert_files.txt").write_text("\n".join(made) + "\n")
    if made:
        subprocess.Popen(["bash", "-c", f"cd {work} && tar cf - -T {base_run}/expert_files.txt | xz -6 -T4 | ssh {CPU_HOST} 'mkdir -p {OUT}/final/expert_files && cd {OUT}/final/expert_files && xz -dc | tar xf - && touch UPLOAD_DONE' >> {base_run}/upload.log 2>&1"],
                         stdin=subprocess.DEVNULL, start_new_session=True)
    g = res["gate"]; ge = g["referee_end"]
    rem = lambda q: "n/a" if q is None else f"{100 - float(q):.1f}%"
    row = (f"| {start_time or '-'}–{(now_local() if os.environ.get('PV_STAMP_OUTPUTS') == '1' else None) or '-'} | {acct} | ×{PLAN[acct]} | {key}{dict(fbwaymo=' (Waymo road surface feedback round)', fbroad=' (road surface repair round, 6c)', fbfix=' (infill round ' + ','.join(state.get('fb_items', [])) + ')').get(a.mode, '')} | {'feedback round' if fb else 'one round (std4)'} | "
           f"model rounds {g['rounds_logged']} / model calls {len(sessions)} / blk {res['blk_calls']} | {round(res['wall_s'] / 60)} min | {U['input_tokens']:,} | {U['cached_input_tokens']:,} | "
           f"{hit * 100:.1f}% | {U['output_tokens']:,} | {U['reasoning_output_tokens']:,} | remaining quota: start {rem(q_start)} -> end {rem(q_end)} | "
           f"err_c {ge['err_c']:.4f} hole {ge['hole']:.4f} AD {'PASS' if g['ad_pass'] else 'FAIL'} (f {'PASS' if g['ad_f_pass'] else 'FAIL'}) |")
    hdr = ("\n## PHYSAI_GOLD: PhysicalAI-AV 10-segment reference run, one round (run_gold_physai = copy of run_g40; src-b only)\n"
           "tokens from the runner's --json event stream; remaining quota = 100 − used, an account-level reading (other scenes running on the same account at the same time are included); per-scene use: see the per-wave estimate in PROGRESS.md.\n\n"
           "| time | account | plan factor | scene | step | rounds | wall clock | input tokens | cached tokens | cache hit rate | output tokens | reasoning tokens | remaining quota | result |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    ql = os.environ.get("V2B_QUOTA_LOG", os.path.abspath("./logs/QUOTA_LOG_expert.md"))   # optional log; skipped if its dir is missing
    if not os.path.isdir(os.path.dirname(ql)): save("done", end_time=(now_local() if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None)); print("DONE", json.dumps(acc, ensure_ascii=False), flush=True); return
    r = ssh(f"grep -q 'PHYSAI_GOLD: ' {ql} && echo HAVE")
    if "HAVE" not in r.stdout:
        subprocess.run(["ssh", CPU_HOST, f"cat >> {ql}"], input=hdr + "\n", text=True)
    subprocess.run(["ssh", CPU_HOST, f"cat >> {ql}"], input=row + "\n", text=True)
    save("done", end_time=(now_local() if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None))
    print("DONE", json.dumps(acc, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

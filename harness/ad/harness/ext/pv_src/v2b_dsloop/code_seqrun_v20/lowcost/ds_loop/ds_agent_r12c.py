#!/usr/bin/env python
"""ds_agent_r12c.py = ds_agent_r12b.py + the harness pre-runs end with `tmpl ruleadopt cand` / `tmpl ruleadopt post` (rule choice adopted by default; v12/make_r12c.py). ds_agent_r12b.py docstring follows.
ds_agent_r12b.py = ds_agent_r12.py + LC_R12_AUTO harness pre-runs of the tmpl candidate pass (entering shape) / post pass (entering final) + check tokens r12pick / r12postad (v12/make_r12b.py). ds_agent_r12.py docstring follows.
ds_agent_r12.py (G3 round 12) = ds_agent_r8b.py + LC_TMPL_CLI (path of the tmpl tool CLI relative to this dir; R12: v12/r12_tools.py = FINAL121 harness tools) + LC_TMPL_TIMEOUT; unset = ds_agent_r8b behaviour. ds_agent_r8b.py docstring follows.
ds_agent_r8b.py (round 8 plan B) = ds_agent_r8.py + switch LC_TMPL=1: the `tmpl` tool (template tools of the new gold, harness-side
v8b/r8b_tools.py, docs v8b/TOOLS_DS.md in the system prompt). Everything else unchanged. ds_agent_r8.py docstring follows.
ds_agent_r8 (ds_loop round 8, R8V) = copy of ds_agent_r6.py + two switches (all r6 switches unchanged):
  l LC_BLDVOL=1          every building ONE closed volume: v8/bld_vol_check.py (`python bld_vol_check.py scene.json`, last line THIN_NEAR N =
                         thin (< 1 m) building facades within 60 m of the camera path not closed into a volume) - finish rejected while
                         N > LC_BLDVOL_THR (default 0, v8/bldvol_calib.md; at most LC_BLDVOL_MAX=2 times, then accepted), check token
                         `bldvol` (and `final` includes it), a harness rule + the v8 astra_lib building API in the system prompt.
  m LC_WINEV=1           windows from photo evidence only: v8/win_evidence.py (SAM3 photo window masks projected on YOUR building faces ->
                         observed rows x cols per face; NO_WINDOW_EVIDENCE without a cache); `python win_evidence.py --verify scene.json`
                         last line WIN_UNBACKED N = panels not on an observed cell -> finish rejected while N > 0 (LC_WINEV_MAX=2), check
                         token `winev` (and `final` includes it), harness rule (only observed windows, 5 cm panels, wall not cut).
ds_agent_r6 docstring follows.
ds_agent_r6 = copy of ds_agent_r5.py + the r6 switches below.
Every r6 behaviour is behind an LC_* switch; with all of them off the behaviour is that of ds_agent_r5 (exception: LC_ISOLATE defaults to 1
when LC_SANDBOX=setpriv - set LC_ISOLATE=0 for the r5 shared uid 65534).
  a LC_ISOLATE=1         per-run sandbox uid 70000 + crc32(run dir) % 20000 (persisted in <run>/.sandbox_uid, probed on collision);
                         work 0700 (that uid), run dir 0711, its other entries 0700/0600 (root) -> other runs' sandboxes cannot read it
  b LC_EVIDENCE_CHECKS=1 stage checks: sil / eave / objalarm become EVIDENCE (shown, never ok=False); new check token evtable[:cats]
                         (evidence_decisions.json + `python evidence_table.py check scene.json` last line UNDECIDED 0; tool missing -> skipped)
  c LC_QUALIFIED=1       <run>/qualified.json {stages: {name: ok|fail|skipped|n/a}, final: ok|fail|no_finish, unqualified: bool}
  d LC_ROUND_FOCUS=1     `blk round` picks <= 3 key frames covering the objects changed since the last round / metrics (one with --ids)
                         and lists the changed ids visible per frame
  e LC_BLK_RESERVE=1     non-final stages <= LC_NONFINAL_BLK (160) blk; a round counts 5 blk; the final stage always gets >= 40 blk / 30 calls
  f LC_SWEEP_HYPO=1      LC_SWEEP default 4,7,10 and a "stop the current hypothesis" warning
  g LC_CHECK_DEDUP=1     stage checks reuse the last metrics / ad output when scene.json is unchanged since then
  h LC_PARALLEL=a|b      the consecutive stages a, b run as two concurrent branches (work/_br/<stage>, later moved to <run>/work_b<k>),
                         merged by category class (trees -> vegetation, buildings -> building / wall / facade); needs LC_STAGED=1
  i LC_SLAB_GATE=1       (slab fix) far-building blades: v6/slab_check.py (`python slab_check.py scene.json`, last line SLABS N) -
                         finish rejected while SLABS > 0 (at most LC_SLAB_MAX=2 times, then accepted), check token `slab` (and `final`
                         includes it), a harness rule in the system prompt (far buildings = blocks with a depth, no thin plates; no height rules)
  j LC_DYN_GUARD=1       (dyn guard) vehicles / people come from the start: v6/dyn_check.py (`python dyn_check.py scene.json --start
                         scene_auto.json`, last line DYN_DIFF N = missing + new dynamic objects) - finish rejected while DYN_DIFF > 0 (at most
                         LC_DYN_MAX=2 times; then accepted and qualified.json gets dyn: fail / unqualified, even without LC_QUALIFIED), check
                         token `dyn` (and `final` includes it), a harness rule in the system prompt (no adding / deleting vehicles or people)
  k LC_GCOVER=1          (R7G) ground cover around the camera path: check token `gcover` (v6/ground_cover.py, `python ground_cover.py
                         scene.json`: the `GCOVER_MIN60 a MIN100 b PASS|FAIL` line decides; last line GROUND_COVER60 x COVER100 y) is
                         usable in any stage spec; with LC_GCOVER=1 `final` includes it too.  No finish gate, no prompt text (the stage file
                         STAGES_R7G.md carries the ground instructions).  The token works without the switch (tool missing -> skipped).
ds_agent_r5 (ds_loop round 5) = copy of ds_agent_loop.py (round 4, unchanged in use) + STAGED mode (LC_STAGED=1, see the block
before ds_runner). Without LC_STAGED the behaviour is identical to ds_agent_loop.ds_runner. Original docstring follows.
ds_v3_v22 (copy of ds_agent_v2.py; changes marked V3):
  V3-1 endpoint switchable: LC_API_URL (default = a self-hosted vLLM endpoint), LC_MODEL, LC_EXTRA_BODY (json merged
       into every request), LC_KEY_FILE optional (self-host needs no key; the official API is NOT used in ds_v3).
  V3-2 cost = API-price EQUIVALENT (self-host is free): cache hits taken from usage.prompt_tokens_details.cached_tokens or, when vLLM does
       not report them, approximated as the previous prompt length (prefix caching is on; 0 right after a compaction).
  V3-3 anti-sweep stop rule: a `blk metrics` result is "progress" when more AD items pass than ever before or err_c < 0.99 x best;
       SWEEP_WARN consecutive non-progress metrics -> STATUS warning, SWEEP_WRAP -> WRAP UP, SWEEP_STOP -> limit (final checks only).
  V3-4 COMPACT_AT 140k -> 200k; wall 3 h -> 4 h (self-host decodes ~2x slower than the API).
  V3-5 system prompt = HARNESS + METHOD_v3.md + SNIPPETS_v3.md.
ORIGINAL ds_v2_v22 docstring: harness v2 for DeepSeek flash (deepseek-flash = V4.1-Flash), a copy of lowcost/ds_agent.py with these changes
(each one motivated in METHOD_v2.md, section "harness changes"):
  H1 system prompt = HARNESS_V2 + METHOD_v2.md + SNIPPETS_v2.md (METHOD v1 + its snippets were the input).
  H2 status message (a user turn) every STATUS_EVERY model calls: calls, blk used / 200, money spent / cap, summed prompt, the latest
     `blk metrics` / `blk ad` result lines, the best version so far (snapshot path); runs did not know the real limit and were cut.
  H3 snapshots: after every `blk metrics` the harness copies scene.json to .ds_snap/m<NNN>.json and logs err_c / hole -> best-so-far in H2.
  H4 view_images tool: several images (or a glob, e.g. frames/*.jpg) as ONE labelled contact sheet (16-frame photo / render walk in 1 call).
  H5 context compaction when a prompt passes COMPACT_AT tokens: at a status turn, older turns lose reasoning_content (allowed by the API
     before the latest user turn; tested), write_file contents (file stays on disk), long bash commands / tool outputs (head+tail),
     and images except the last 2 image turns. Done rarely (each compaction = one cache miss of the shortened prefix).
  H6 limits: per-scene money cap LC_MAX_CNY (replaces the 25 M summed-prompt cap as the binding limit; prompt cap kept at 60 M as a
     safety), MAX_CALLS 300, wall 3 h, balance guard; at WRAP_FRAC of the money cap a "start the final checks now" status.
Unchanged: tools bash / read_file / write_file / blk / view_image / finish, bubblewrap sandbox, image handling, reasoning_effort=high,
cost accounting (peak x2), events log format (+ type=status / compact), driver interface ds_runner(work, prompt, run, tag, resume=None).
The API key is read from the file named by $LC_KEY_FILE at call time and never written anywhere."""
import sys
import base64, datetime, glob as _glob, json, os, re, shutil, subprocess, threading, time, urllib.error, urllib.request, zlib
from pathlib import Path

API = os.environ.get("LC_API_URL", (__import__("os").environ.get('V2B_DS_API', '<unset:V2B_DS_API>') + "/v1/chat/completions"))   # V3-1
MODEL = os.environ.get("LC_MODEL", "deepseek-flash")
EFFORT = os.environ.get("LC_EFFORT", "high")
MAX_CALLS, MAX_PROMPT_TOK, MAX_OUT_TOK, MAX_WALL = 300, 60_000_000, 1_500_000, int(float(os.environ.get("LC_WALL_H", "4")) * 3600)   # V3-4
MIN_BALANCE = float(os.environ.get("LC_MIN_BALANCE", "5.0"))
MAX_CNY = float(os.environ.get("LC_MAX_CNY", "4") or 0)
WRAP_FRAC = float(os.environ.get("LC_WRAP_FRAC", "0.75"))
STATUS_EVERY = int(os.environ.get("LC_STATUS_EVERY", "12"))
COMPACT_AT = int(os.environ.get("LC_COMPACT_AT", "200000"))   # V3-4
R6_SWEEP = os.environ.get("LC_SWEEP_HYPO") == "1"       # r6 f: stop the same hypothesis earlier
SWEEP_WARN, SWEEP_WRAP, SWEEP_STOP = (int(x) for x in os.environ.get("LC_SWEEP", "4,7,10" if R6_SWEEP else "6,10,14").split(","))   # V3-3
EXTRA_BODY = json.loads(os.environ.get("LC_EXTRA_BODY", "{}") or "{}")   # V3-1
HERE = Path(__file__).resolve().parent
METHOD = HERE / os.environ.get("LC_METHOD", "METHOD_loop.md")   # ds_loop: per-round copies METHOD_R<n>.md via LC_METHOD
SNIPS = HERE / os.environ.get("LC_SNIPPETS", "SNIPPETS_loop.md")
STOPF = Path(os.environ.get("LC_RUNS", str(HERE / "runs"))) / "STOP"
PRICE = tuple(float(x) for x in os.environ.get("LC_PRICE", "0.02,1.0,4.0").split(","))


def _key():
    if "deepseek.com" in API:
        raise RuntimeError("ds_v3 must not use the official DeepSeek API (self-hosted arm)")   # V3-1
    kf = os.environ.get("LC_KEY_FILE")
    return open(os.path.expanduser(kf)).read().strip() if kf else ("EMPTY" if os.environ.get("LC_NO_KEY") == "1" else __import__("sys").exit("LC_KEY_FILE is not set (set LC_NO_KEY=1 only for a self-hosted endpoint that needs no key)"))


def balance():
    if "deepseek.com" not in API:
        return None
    try:
        req = urllib.request.Request("https://api.deepseek.com/user/balance", headers={"Authorization": f"Bearer {_key()}"})
        d = json.load(urllib.request.urlopen(req, timeout=30))
        return sum(float(b["total_balance"]) for b in d["balance_infos"] if b["currency"] == "CNY")
    except Exception:
        return None


def peak(t=None):
    """peak-price hour for the cost estimate: PV_PEAK_HOURS = START-END[,START-END...] (weekdays, END exclusive, hours in
    PV_OFFPEAK_TZ or local time), the same setting as the shell schedulers; unset = never peak"""
    spec = os.environ.get("PV_PEAK_HOURS", "").strip()
    if not spec:
        return False
    tz = os.environ.get("PV_OFFPEAK_TZ")
    if tz:
        from zoneinfo import ZoneInfo
        u = datetime.datetime.fromtimestamp(t or time.time(), ZoneInfo(tz))
    else:
        u = datetime.datetime.fromtimestamp(t or time.time())
    if u.weekday() >= 5:
        return False
    for w in spec.split(","):
        a, _, b = w.strip().partition("-")
        if a.isdigit() and b.isdigit() and int(a) <= u.hour < int(b):
            return True
    return False


def cost_cny(u, t=None, force_offpeak=False):
    m = 1.0 if force_offpeak else (2.0 if peak(t) else 1.0)
    hit = u.get("prompt_cache_hit_tokens", 0); miss = u.get("prompt_cache_miss_tokens", 0); out = u.get("completion_tokens", 0)
    if "prompt_cache_hit_tokens" not in u:   # V3-2 self-host: vLLM reports cached_tokens or nothing (then _approx_hit filled it)
        hit = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or u.get("_approx_hit", 0); miss = u.get("prompt_tokens", 0) - hit
    return m * (hit * PRICE[0] + miss * PRICE[1] + out * PRICE[2]) / 1e6


TOOLS = [
    {"type": "function", "function": {"name": "bash", "description":
        "Run a shell command (bash -c) in the scene work directory (your cwd). `python` = numpy / scipy / opencv (no shapely); "
        "<conda_root>/envs/hunyuan3d/bin/python has numpy / scipy / opencv / shapely (use it for polygon work). "
        "Only this directory is writable (scratch files go to ./tmp/, never /tmp); no network. Chain several steps in ONE call (e.g. `python round3.py && ./blk metrics scene.json && ./blk ad scene.json`). "
        "Output is truncated to ~12k chars (head + tail).",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout_s": {"type": "integer", "description": "default 600, max 1800"}},
                       "required": ["command"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file inside the work directory (relative path). Returns numbered lines.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer", "description": "first line (1-based)"},
                                                         "limit": {"type": "integer", "description": "max lines, default 400"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write (overwrite) a text file inside the work directory (relative path), e.g. a python script, NOTES.md.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "blk", "description":
        "Run the scene tool ./blk with these arguments, e.g. 'view scene.json 40', 'metrics scene.json', 'ad scene.json', 'top scene.json', 'list scene.json 40'. "
        "Each call counts against the blk budget. Images it produces are shown to you right after.",
        "parameters": {"type": "object", "properties": {"args": {"type": "string"}}, "required": ["args"]}}},
    {"type": "function", "function": {"name": "view_image", "description": "Look at one image file (png / jpg) inside the work directory, e.g. frames/frame_0040.jpg or a png you rendered.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "view_images", "description":
        "Look at SEVERAL images at once as one labelled contact sheet (one image in your context): a list of paths and/or glob patterns, "
        "e.g. [\"frames/*.jpg\"] for all 16 key-frame photos, or the blk view pngs of several frames. Up to 16 images; cols default 4.",
        "parameters": {"type": "object", "properties": {"paths": {"type": "array", "items": {"type": "string"}}, "cols": {"type": "integer"}},
                       "required": ["paths"]}}},
    {"type": "function", "function": {"name": "finish", "description": "Call once when scene.json, decisions.jsonl and NOTES.md are written and you are done.",
        "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
]

# ---- r8b (plan B): template tools as a harness-side function tool. OFF unless LC_TMPL=1
R8B_TMPL = os.environ.get("LC_TMPL") == "1"
TMPL_PY = os.environ.get("LC_TMPL_PY", sys.executable)
TMPL_CLI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v8b", "r8b_tools.py")
if os.environ.get("LC_TMPL_CLI"):   # r12: tool CLI of the profile (R12*: v12/r12_tools.py, which passes the r8b commands through)
    TMPL_CLI = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ["LC_TMPL_CLI"])
TMPL_DOC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v8b", "TOOLS_DS.md")
if os.environ.get("LC_TMPL_DOC"):   # r11: per-profile tool doc (R11: v11/TOOLS_DS_R11.md); unset = v8b/TOOLS_DS.md (unchanged)
    TMPL_DOC = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ["LC_TMPL_DOC"])
TMPL_CMDS = tuple(x for x in os.environ.get("LC_TMPL_CMDS", "begin,veh,obj,gnd,merge").split(",") if x)   # no building tools in this round
TMPL_TOOL = {"type": "function", "function": {"name": "tmpl", "description":
    "Template tools of the reference (see TEMPLATE TOOLS in the system prompt): one command line, e.g. 'begin', 'veh', 'veh --set ID=suv', "
    "'obj --set tree_12=conifer,sign_3=octagon:red', 'obj --keep pole_3', 'gnd', 'merge'. Runs outside the sandbox on your "
    "work dir; writes only tmpl/ and the merge output. Does not count as a blk call.",
    "parameters": {"type": "object", "properties": {"args": {"type": "string"}}, "required": ["args"]}}}
if os.environ.get("LC_TMPL_CLI"):   # r12: tool description of the FINAL121 harness tools
    TMPL_TOOL["function"]["description"] = ("Harness tools of the reference pipeline (see HARNESS TOOLS in the system prompt): one command line, e.g. "
        "'begin', 'cand fp3', 'cand fp4', 'cand own', 'cands', 'top own,fp3,fp4', 'adopt fp3', 'post', 'postab', 'adopt post/ab_R', 'check', 'registry'. "
        "Runs outside the sandbox on your work dir; writes only tmpl/ (and scene.json on adopt). Does not count as a blk call.")
if R8B_TMPL:
    TOOLS.insert(len(TOOLS) - 1, TMPL_TOOL)   # before finish (TOOLS[:-1] + stage_done relies on finish being last)


import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "v8b"))
import r8b_gate as RG   # r8b: template-stage enforcement (finish gate + second-pass trigger)
TMPL_GATE_MAX = int(os.environ.get("LC_TMPL_GATE_MAX", "2"))
R9_VEG = os.environ.get("LC_VEG_CHECK") == "1"    # r9 A: vegetation vs laser-envelope feedback after ./blk metrics
R9_POLE = os.environ.get("LC_POLE_GATE") == "1"   # r9 B: finish gate on undetermined bare poles >= 5 m
_TMPLST = RG.ST
# ---- r11 (R11 prep): all OFF unless set (R11A / R11B profiles in sched_r8b.py)
#   LC_TMPL_GATE=0      skip the r8b generic template gate + second pass (R11 enforces templates per stage instead); default 1 = unchanged
#   LC_VEG_TMPL_GATE=1  vegetation must go through the template tool: finish gate + stage-check token `vegtmpl` (v11/veg_tmpl_gate.py)
#   LC_GND_SELFCHECK=1  ground self-check on every TMPL_MERGE OK output (G1 crossing layers / G2 holes along the camera path, v11/gnd_selfcheck.py):
#                       FAIL -> the output is withdrawn (renamed *.gsc_rejected.json) and the merge counts as failed; tokens `gndtmpl` / `gndchk`
R11_TMPL_GATE = os.environ.get("LC_TMPL_GATE", "1") != "0"
R11_VEGT = os.environ.get("LC_VEG_TMPL_GATE") == "1"
R11_GSC = os.environ.get("LC_GND_SELFCHECK") == "1"
if R11_VEGT or R11_GSC:
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "v11"))
    import veg_tmpl_gate as R11V, gnd_selfcheck as R11G
R11ST = {"gnd_ok": 0, "merge_ok": 0, "gf_ids": None, "gsc_rejects": 0}


def _r11_state(work, upd=None):
    p = Path(work) / "tmpl" / "_harness" / "r11_state.json"
    try:
        if upd is None:
            R11ST.update(json.load(open(p)))
        else:
            p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(R11ST))
    except Exception:
        pass


def _r11_after_tmpl(W, cmd, rc, out):
    """r11 hooks after a harness-run tmpl command -> (rc, out) (a ground self-check FAIL withdraws a merge output)."""
    if not (R11_VEGT or R11_GSC):
        return rc, out
    _r11_state(W)
    if cmd == "gnd" and rc == 0 and "TMPL_GND OK" in out:
        R11ST["gnd_ok"] += 1
        # (gfill_ id de-collision of a second gnd pass: moved into v8b/r8b_tools.py do_gnd, all arms)
    if cmd == "obj" and rc == 0 and R11_VEGT:
        try:
            R11V.record_obj(W)
        except Exception as e:
            out += f"\n[harness veg record error: {e}]"
    if cmd == "merge" and rc != 0 and "must be finite" in out:   # a NaN / inf in the base crashes merge_gold3: name the objects
        try:
            import math as _m
            def _bad(x):
                return (isinstance(x, float) and not _m.isfinite(x)) or (isinstance(x, list) and any(_bad(v) for v in x)) or (isinstance(x, dict) and any(_bad(v) for v in x.values()))
            nb = [str(o.get("id")) for o in json.load(open(Path(W) / "tmpl" / "base.json")).get("objects", []) if _bad(o)]
            if nb:
                out += ("\n[HARNESS] merge crashed on non-finite numbers (NaN / inf) in these base objects: " + ", ".join(nb[:20]) +
                        " - fix or delete them in scene.json, `tmpl begin`, re-run the tools, merge again.")
        except Exception:
            pass
    if cmd == "merge" and rc == 0 and "TMPL_MERGE OK" in out:
        m = RG._MERGE_RE.findall(out); mp = Path(W) / (m[-1] if m else "scene_tmpl.json")
        if R11_GSC and mp.exists():
            try:
                fl, gi = R11G.check(str(mp), str(Path(W) / "ad_ref" / "adref.json")); fl = [f for f in fl if not f.startswith("G0")]
            except Exception as e:
                fl, gi = [], {"err": str(e)[:200]}
            if fl:
                rj = mp.with_name(mp.stem + ".gsc_rejected.json"); os.replace(mp, rj); R11ST["gsc_rejects"] += 1; _r11_state(W, 1)
                hint = (" A gfill_ piece in a G1 pair came from `tmpl gnd`: re-run gnd with other knobs (--adj / --use_lidar / --buf) or cut your own "
                        "piece back, then begin + the tools again." if any("gfill" in f for f in fl) else "")
                return 3, (out + "\n[HARNESS GROUND SELF-CHECK on the merge output - REJECTED, the output was withdrawn to " + rj.name + "]\n"
                           + "\n".join("FAIL " + f for f in fl) + "\n" + hint + "\nFix the ground, `tmpl begin`, re-run the tools, merge again."
                           f"\nTMPL_MERGE FAIL ground self-check ({len(fl)} items)")
            out += "\n[HARNESS GROUND SELF-CHECK on the merge output: OK " + json.dumps(gi) + "]"
        try:
            S = json.load(open(mp)); B = json.load(open(Path(W) / "tmpl" / "base.json")); bid = {str(o.get("id")) for o in B.get("objects", [])}
            R11ST["gf_ids"] = [str(o.get("id")) for o in S.get("objects", []) if str(o.get("id", "")).startswith("gfill") and str(o.get("id")) not in bid]
        except Exception:
            pass
        R11ST["merge_ok"] += 1
        if R11_VEGT:
            try:
                R11V.record_merge(W, mp)
            except Exception as e:
                out += f"\n[harness veg record error: {e}]"
    _r11_state(W, 1)
    return rc, out


def _tmpl_call(work, line, timeout=int(os.environ.get("LC_TMPL_TIMEOUT", "1500"))):
    """r8b: run v8b/r8b_tools.py with an argv list (no shell). --work / --key are set by the harness."""
    import shlex
    try:
        toks = shlex.split(line or "")
    except ValueError as e:
        return f"bad command line: {e}"
    if not toks or toks[0] not in TMPL_CMDS:
        return "tmpl: first word must be one of " + " | ".join(TMPL_CMDS)
    if any(t.split("=")[0] in ("--work", "--key") for t in toks):
        return "tmpl: --work / --key are set by the harness"
    W = str(Path(work).resolve())
    env = {"PATH": "/usr/bin:/bin", "HOME": W, "LANG": "C.UTF-8", "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
    # the tool code reads V2B_PROJ / PV_PY_* (README settings) from the environment
    env.update({k: v for k, v in os.environ.items() if k.startswith(("V2B_", "PV_")) and not any(s in k for s in ("TOKEN", "KEY", "SECRET"))})
    t0 = time.time()
    try:
        p = subprocess.run(["nice", "-n", "10", TMPL_PY, TMPL_CLI] + toks + ["--work", W], capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL, cwd=W, env=env, errors="replace")
        out = (p.stdout or "") + (("\n[stderr tail]\n" + p.stderr[-2500:]) if p.returncode != 0 and p.stderr.strip() else ""); rc = p.returncode
    except subprocess.TimeoutExpired:
        out, rc = f"[tmpl timeout after {timeout}s]", 124
    rc, out = _r11_after_tmpl(W, toks[0], rc, out)   # r11 (no-op unless LC_VEG_TMPL_GATE / LC_GND_SELFCHECK)
    RG.note(toks[0], rc, out, W)
    if toks[0] == "obj" and R9_POLE:   # r9 B: --set / --keep ids for the tall-pole gate
        RG.note_obj_args(line, out)
    return f"[tmpl exit {rc}, {round(time.time() - t0, 1)}s]\n" + _trunc(out)


if os.environ.get("LC_ROUND") == "1":   # r5 D1: advertise the round sub-command in the blk tool
    TOOLS[3]["function"]["description"] += (" r5: 'round scene.json [f1 f2 f3]' = metrics + ad + view of up to 3 key frames in ONE call "
                                            "(harness-side; frames default to the 3 key frames rendered least recently).")

HARNESS = """You are an expert 3D scene-reconstruction engineer working autonomously in a sandboxed scene directory. You act only through
the tools (bash / read_file / write_file / blk / view_image / view_images / finish). The user message is the task (TASK.md, also in
your cwd). The playbook below (METHOD.md) describes how an expert (Astra) solved this exact task on these kinds of scenes, step by
step, and its appendix (SNIPPETS.md) holds code the expert really wrote. Follow the playbook; TASK.md wins where they disagree.

How this harness works (read once):
- Every few calls you get a [STATUS] message: calls used, blk calls used / 200, money spent / cap for this scene, the latest
  `./blk metrics` and `./blk ad` lines, and the lowest-err_c snapshot (AD items are not stored per snapshot). The money cap is the real limit of this session; when the
  STATUS says WRAP UP, stop optimising and do the final checks + NOTES (METHOD 0.3).
- Anti-sweep rule: a `./blk metrics` run counts as progress only if more AD items pass than ever before or err_c drops below
  0.99 x the best so far. After several metrics runs in a row without progress the STATUS tells you to stop tuning and wrap up.
  Shape work (lamp arms, palm heights, crown sizes, skyline) does not move err_c - do it BEFORE that point, not as a sweep.
- After every `./blk metrics scene.json` the harness saves a snapshot of scene.json in .ds_snap/ (path shown in STATUS), so you can
  roll back with `cp .ds_snap/mNNN.json scene.json`.
- Older turns are compacted now and then (old reasoning, file contents you wrote, long outputs, old images are dropped from the
  history). Everything important must therefore live in FILES: your scripts, decisions.jsonl, and a short running log PLAN.md
  (current round, what passed / failed, what you will do next). Re-read PLAN.md after a compaction notice.
- You may issue several tool calls in one reply when they are independent (e.g. view_images + read_file).

========== METHOD.md ==========
"""




# ---- r6 a: per-run sandbox uid (LC_ISOLATE; default on in setpriv mode)
R6_ISO = os.environ.get("LC_ISOLATE", "1" if os.environ.get("LC_SANDBOX") == "setpriv" else "0") == "1" and os.environ.get("LC_SANDBOX") == "setpriv"
# LC_SETPRIV_USERNS=1 (setpriv mode): drop to the sandbox uid first, then an unprivileged user + network + pid namespace (`unshare -Urnp`)
# for containers where root has no CAP_SYS_ADMIN for `unshare --net`; files are reached with the sandbox uid's rights only
SETPRIV_USERNS = os.environ.get("LC_SETPRIV_USERNS") == "1"
_UIDS = {}   # resolved work dir -> (uid, isolate_parent)
_UID_LOCK = threading.Lock()


def _run_uid(base_run):
    """uid of one run = 70000 + crc32(str(run dir)) % 20000, persisted in <run>/.sandbox_uid; linear probe past uids other r6 runs hold."""
    base_run = Path(base_run).resolve(); f = base_run / ".sandbox_uid"
    with _UID_LOCK:
        try:
            return int(f.read_text().strip())
        except Exception:
            pass
        uid = 70000 + zlib.crc32(str(base_run).encode()) % 20000
        used = set()
        for q in base_run.parent.parent.glob("*/*/.sandbox_uid"):
            if q.resolve() != f:
                try:
                    used.add(int(q.read_text().strip()))
                except Exception:
                    pass
        while uid in used:
            uid = 70000 + (uid - 70000 + 1) % 20000
        f.write_text(str(uid))
        return uid


def register_sandbox(work, uid=None, branch=False):
    """work dir -> (uid, isolate_parent). The main work dir isolates its run dir too; a branch dir (inside the main work dir) only itself."""
    W = str(Path(work).resolve())
    if uid is None:
        uid = _run_uid(Path(W).parent)
    _UIDS[W] = (int(uid), not branch)
    return _UIDS[W]


def _isolate(W, uid, parent):
    subprocess.run(["chown", "-R", f"{uid}:{uid}", W], capture_output=True)
    os.chmod(W, 0o700)
    if parent:
        P_ = Path(W).parent
        try:
            os.chmod(P_, 0o711)
            for e in P_.iterdir():
                if str(e) != W and not e.is_symlink():
                    os.chmod(e, 0o700 if e.is_dir() else 0o600)
        except Exception:
            pass


_NETNS = {}


def _require_netns():
    """setpriv mode has no bubblewrap: the box gets an empty network namespace from `unshare --net` (root / CAP_SYS_ADMIN,
    as setpriv --reuid already needs). The bash tool promises the model "no network", so refuse to run without it."""
    if "ok" not in _NETNS:
        try:
            probe = ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "unshare", "-Urn", "true"] if SETPRIV_USERNS else ["unshare", "--net", "true"]
            _NETNS["ok"] = subprocess.run(probe, capture_output=True, timeout=60).returncode == 0
        except Exception:
            _NETNS["ok"] = False
    if not _NETNS["ok"]:
        raise SystemExit("LC_SANDBOX=setpriv needs `unshare --net` (root or CAP_SYS_ADMIN) so that the sandbox has no network; "
                         "it is not available here, refusing to run. Use the default bubblewrap sandbox or run with that privilege.")


def _stray_tmp_sweep(work, log=None):
    """setpriv mode shares the host /tmp and /var/tmp (bwrap mounts its own): at the end of a session, top-level entries there owned
    by this session's sandbox uid (unique per run with LC_ISOLATE) are moved into <work>/stray_tmp/<tmp|var_tmp>/ (one log row)."""
    if os.environ.get("LC_SANDBOX") != "setpriv" or not R6_ISO:
        return []
    W = str(Path(work).resolve()); ent = _UIDS.get(W)
    if not ent:
        return []
    uid = ent[0]; moved = []
    for d in ("/tmp", "/var/tmp"):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            p = os.path.join(d, n)
            try:
                if os.lstat(p).st_uid != uid:
                    continue
                dst = Path(W) / "stray_tmp" / d.strip("/").replace("/", "_"); dst.mkdir(parents=True, exist_ok=True)
                for q in (dst.parent, dst):
                    os.chown(q, uid, uid)
                shutil.move(p, str(dst / n)); moved.append(p)
            except OSError as e:
                moved.append(f"{p} (not moved: {e})")
    if moved:
        if log:
            log(dict(type="stray_tmp", uid=uid, n=len(moved), moved=moved[:200]))
        print(f"[ds] stray_tmp: {len(moved)} entries of uid {uid} moved into {W}/stray_tmp", flush=True)
    return moved


def _sandbox(work, command, timeout):
    if os.environ.get("LC_SANDBOX") == "setpriv":   # setpriv mode: for a container without bwrap / user namespaces -> unprivileged uid 65534;
        _require_netns()
        W = str(Path(work).resolve())                 # the home directory is 0700, so the box sees only its work dir and the conda root
        if R6_ISO:   # r6 a: own uid per run, work 0700
            uid, par = _UIDS.get(W) or register_sandbox(W); _isolate(W, uid, par)
        else:
            uid = 65534; subprocess.run(["chown", "-R", "65534:65534", W], capture_output=True)
        cmd = ["env", "-i", f"HOME={W}", "PATH=" + os.environ.get("PV_CONDA_ROOT", os.path.expanduser("~/miniconda3")) + "/bin:/usr/bin:/bin", "LANG=C.UTF-8", "USER=nobody", "TERM=dumb", f"MPLCONFIGDIR={W}/.mpl",
               "OMP_NUM_THREADS=4", "OPENBLAS_NUM_THREADS=4", "MKL_NUM_THREADS=4", "nice", "-n", "15", "timeout", "-s", "KILL", str(int(timeout) + 5),
               *(["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups", "unshare", "-Urnp", "--fork", "--kill-child", "--"] if SETPRIV_USERNS else
                 ["unshare", "--net", "--", "setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups"]), "bash", "-c", command]
        t = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 30, stdin=subprocess.DEVNULL, errors="replace", cwd=W)
            out, rc = (p.stdout or "") + (("\n[stderr]\n" + p.stderr) if p.stderr.strip() else ""), p.returncode
            if rc == -9 or rc == 137:
                out += f"\n[timeout after {timeout}s]"
        except subprocess.TimeoutExpired as e:
            out, rc = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) + f"\n[timeout after {timeout}s]", 124
        return out, rc, round(time.time() - t, 1)
    if os.environ.get("LC_SANDBOX") == "userns":   # unprivileged: own user + network namespace (no network), work dir as cwd / HOME
        W = str(Path(work).resolve())
        cmd = ["env", "-i", f"HOME={W}", "PATH=" + os.environ.get("PV_CONDA_ROOT", os.path.expanduser("~/miniconda3")) + "/bin:/usr/bin:/bin", "LANG=C.UTF-8", "TERM=dumb", f"MPLCONFIGDIR={W}/.mpl",
               "OMP_NUM_THREADS=4", "OPENBLAS_NUM_THREADS=4", "MKL_NUM_THREADS=4", "nice", "-n", "15", "timeout", "-s", "KILL", str(int(timeout) + 5),
               "unshare", "-Urnp", "--fork", "--kill-child", "--", "bash", "-c", command]   # own pid ns: background children end with the command
        t = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 30, stdin=subprocess.DEVNULL, errors="replace", cwd=W)
            out, rc = (p.stdout or "") + (("\n[stderr]\n" + p.stderr) if p.stderr.strip() else ""), p.returncode
            if rc == -9 or rc == 137:
                out += f"\n[timeout after {timeout}s]"
        except subprocess.TimeoutExpired as e:
            out, rc = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) + f"\n[timeout after {timeout}s]", 124
        return out, rc, round(time.time() - t, 1)
    H = os.environ.get("PV_SANDBOX_HOME", os.path.expanduser("~")); W = str(Path(work).resolve())
    cmd = ["env", "-i", f"HOME={H}", f"PATH={H}/miniconda3/bin:/usr/bin:/bin", "LANG=C.UTF-8", "USER=pvuser", "TERM=dumb",
           "OMP_NUM_THREADS=4", "OPENBLAS_NUM_THREADS=4", "MKL_NUM_THREADS=4",
           "nice", "-n", "15", "bwrap", "--ro-bind", "/usr", "/usr", "--ro-bind", "/bin", "/bin", "--ro-bind", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
           "--ro-bind", "/etc", "/etc", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/home", "--tmpfs", "/root", "--tmpfs", "/mnt",
           "--ro-bind", f"{H}/miniconda3", f"{H}/miniconda3", "--bind", W, W, "--chdir", W,
           "--unshare-pid", "--unshare-ipc", "--unshare-net", "--die-with-parent", "bash", "-c", command]
    t = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL, errors="replace")
        out, rc = (p.stdout or "") + (("\n[stderr]\n" + p.stderr) if p.stderr.strip() else ""), p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) + f"\n[timeout after {timeout}s]", 124
    return out, rc, round(time.time() - t, 1)


_GATE = {"used": False}
_FRAG_RE = re.compile(r"^fragments\b.*:\s*(\d+)\s*$", re.M)   # r5 fix: the r4 regex fragments[^:]*: stopped at "definition:" -> never matched the v4 line (frag always 0)


def _ad_items(out):
    """AD a-f of the CURRENT version from `./blk ad` / `./blk metrics` output. r5 fix: blk also prints a '[start: ... a:FAIL ...]' line;
    dict(re.findall(...)) over the whole output let those start values overwrite the current ones."""
    long = {}
    for l in (out or "").splitlines():   # `./blk ad`: one line per item, "AD (a) surfaces ... -> PASS"
        m = re.match(r"\s*AD \(([a-f])\).*->\s*(PASS|FAIL)", l)
        if m:
            long[m.group(1)] = m.group(2)
    if long:
        return long
    for l in (out or "").splitlines():   # `./blk metrics`: compact "a:PASS b:FAIL ..." (skip the "[start: ...]" line)
        if l.lstrip().startswith("[start"):
            continue
        m = re.findall(r"\b([a-f]):(PASS|FAIL)\b", l)
        if len(m) >= 3:
            return dict(m)
    return {}


def _finish_gate(work):
    """ds_loop C: one-time finish gate (LC_FINISH_GATE=1). Runs sil_check on the delivered scene.json vs the start (scene_auto.json);
    rejects the FIRST finish if fragments / tilted solids remain or the photo silhouette got clearly worse than the start."""
    try:
        if not (Path(work) / "sil_check.py").exists():
            return None
        fo, _, _ = _sandbox(work, "python sil_check.py frag scene.json", 300)
        a, _, _ = _sandbox(work, "python sil_check.py check scene.json | tail -n 2", 600)
        b, _, _ = _sandbox(work, "python sil_check.py check scene_auto.json | tail -n 2", 600)
        nf = int(_FRAG_RE.search(fo).group(1)); nt = int(re.search(r"tilted solids[^:]*: (\d+)", fo).group(1))
        def mean(t):
            m = re.search(r"MEAN\s+sky_iou ([0-9.]+)\s+over_sky ([0-9.]+)%\s+missing ([0-9.]+)%", t); return tuple(float(x) for x in m.groups()) if m else None
        ma, mb = mean(a), mean(b); night = "NIGHT" in a
        why = []
        if nf: why.append(f"{nf} fragments (referee definition) remain")
        if nt: why.append(f"{nt} tilted / sloped big solids remain")
        if ma and mb and not night:
            if ma[1] > mb[1] + 1.0: why.append(f"photo-sky coverage got worse than the start: over_sky {ma[1]:.2f}% vs start {mb[1]:.2f}% (crowns / blocks in the sky)")
            if ma[2] > mb[2] + 1.0: why.append(f"photo structure left empty got worse than the start: missing {ma[2]:.2f}% vs start {mb[2]:.2f}% (deleted / too low buildings, trees, poles)")
        if (Path(work) / "obj_audit.py").exists():   # D2: inventory gate
            ao, _, _ = _sandbox(work, "python obj_audit.py scene.json", 300)
            nfl = len(re.findall(r"TREE floating", ao)); ndup = len(re.findall(r"POLE duplicate", ao))
            m = re.search(r"trees (\d+) / (\d+)", ao)
            if nfl: why.append(f"{nfl} floating tree crowns (no trunk to the ground)")
            if ndup: why.append(f"{ndup} duplicate pole pairs (< 1 m apart)")
            if m and int(m.group(1)) > 2.5 * int(m.group(2)) + 10: why.append(f"{m.group(1)} trees vs {m.group(2)} at the start - crowns / hedges split into many trees?")
            fo = fo + "\n" + "\n".join(l for l in ao.splitlines() if "floating" in l or "duplicate" in l or l.startswith("objects"))[:1500]
        if not why:
            return None
        return ("FINISH REJECTED (one-time delivery gate): " + "; ".join(why) + ".\n" + fo[-1500:] + "\n" + a[-600:] +
                "\nFix these (python sil_check.py check scene.json names the objects / areas), re-run the final ./blk metrics + ./blk ad on the delivered file, "
                "update NOTES.md, then call finish again (the second finish is accepted).")
    except Exception as e:
        return None


# ---- r4: repeatable delivery gate (fragments, referee definition) + automatic object / eave alarms; all OFF unless the env says so
R4_FRAG = os.environ.get("LC_FRAG_GATE") == "1"
R4_ALARMS = [c.strip() for c in os.environ.get("LC_ALARMS", "").split(";") if c.strip()]   # e.g. "python obj_alarm.py scene.json;python eave_check.py audit scene.json"
R4_MAX = int(os.environ.get("LC_GATE_MAX", "3"))
_R4 = {"rejects": 0}


def _alarm_text(work, brief=True):
    out = []
    for c in R4_ALARMS:
        try:
            o, rc, _ = _sandbox(work, c + (" --brief" if brief else ""), 300)
        except Exception as e:
            o = f"alarm tool error: {e}"
        out.append(f"$ {c}\n" + o.strip()[-3500:])
    return "\n".join(out)


def _r4_gate(work):
    """r4 finish gate: rejects finish while (a) the referee fragment count of scene.json > 0 (LC_FRAG_GATE=1) or (b) an alarm tool reports
    UNRESOLVED alarms (each alarm must be fixed or acknowledged with a reason in alarm_ack.json). At most LC_GATE_MAX rejections, then accepted."""
    if _R4["rejects"] >= R4_MAX or not (R4_FRAG or R4_ALARMS):
        return None, {}
    why = []; txt = []; info = {}
    try:
        if R4_FRAG:
            fo, _, _ = _sandbox(work, "python sil_check.py frag scene.json", 300)
            m = _FRAG_RE.search(fo); nf = int(m.group(1)) if m else 0; info["frag"] = nf
            if nf:
                why.append(f"{nf} fragments (referee definition, parts included)"); txt.append(fo[-2500:])
        if R4_ALARMS:
            at = _alarm_text(work, brief=False); un = [int(x) for x in re.findall(r"UNRESOLVED (\d+)", at)]; info["unresolved"] = sum(un)
            if sum(un):
                why.append(f"{sum(un)} unresolved alarms"); txt.append(at[-5000:])
    except Exception as e:
        return None, dict(err=str(e))
    if not why:
        return None, info
    _R4["rejects"] += 1; info["reject"] = _R4["rejects"]
    return ("FINISH REJECTED (delivery gate %d/%d): " % (_R4["rejects"], R4_MAX) + "; ".join(why) + ".\n" + "\n".join(txt) +
            "\nFix each item (fragments: thicken to >= 0.10 m, merge into the parent, or delete; alarms: fix the object, or - only when the photo / "
            "points show the alarm is wrong - add \"CODE:id\": \"reason with frames / numbers\" to alarm_ack.json). Then re-run the final ./blk metrics + "
            "./blk ad on the delivered scene.json, update NOTES.md (list each alarm and what you did), and call finish again."), info


# ---- v6 slab gate: thin building plates seen edge-on by every camera ("knife blades" of far buildings); OFF unless LC_SLAB_GATE=1
R6_SLAB = os.environ.get("LC_SLAB_GATE") == "1"
R6_SLAB_MAX = int(os.environ.get("LC_SLAB_MAX", "2"))
_SLAB = {"rejects": 0}
_SLAB_RE = re.compile(r"^SLABS (\d+)\s*$", re.M)
SLAB_FIX = ("Fix each listed blade: give the far building a real depth (BU.facade_object / a solid footprint behind the wall line; depth from "
            "multi-frame triangulation of a side / back corner, the side returns of the same block, the LiDAR behind the wall or the map, else a "
            "4 m minimum), or turn the plate to face the cameras, or merge it into the neighbouring block. Do NOT change building heights for this.")


def _slab_count(out):
    m = _SLAB_RE.findall(out or "")
    return int(m[-1]) if m else None


def _slab_gate(work):
    """v6 finish gate: rejects finish while `python slab_check.py scene.json` reports SLABS > 0 (at most LC_SLAB_MAX times, then accepted).
    Skipped (accepted) when slab_check.py is not in the work dir."""
    if not R6_SLAB or _SLAB["rejects"] >= R6_SLAB_MAX or not (Path(work) / "slab_check.py").exists():
        return None, {}
    try:
        so, _, _ = _sandbox(work, "python slab_check.py scene.json", 300)
    except Exception as e:
        return None, dict(err=str(e)[:300])
    n = _slab_count(so); info = dict(slabs=n)
    if not n:
        return None, info
    _SLAB["rejects"] += 1; info["reject"] = _SLAB["rejects"]
    return (f"FINISH REJECTED (slab gate {_SLAB['rejects']}/{R6_SLAB_MAX}): {n} building blades (thin tall plates every camera sees edge-on, "
            "not closed into a volume).\n$ python slab_check.py scene.json\n" + so.strip()[-3000:] + "\n" + SLAB_FIX +
            " Then re-run the final ./blk metrics + ./blk ad on the delivered scene.json, update NOTES.md and call finish again."), info


# ---- v6 dyn guard: vehicles / people come from the start init; the model must not add or delete them. OFF unless LC_DYN_GUARD=1
R6_DYN = os.environ.get("LC_DYN_GUARD") == "1"
R6_DYN_MAX = int(os.environ.get("LC_DYN_MAX", "2"))
_DYN = {"rejects": 0}
_DYN_RE = re.compile(r"^DYN_DIFF (\d+)\s*$", re.M)
DYN_CMD = "python dyn_check.py scene.json --start scene_auto.json"
R6_GCOVER = os.environ.get("LC_GCOVER") == "1"   # k (R7G): final check includes gcover
GCOVER_CMD = "python ground_cover.py scene.json"
GTOPO_CMD = "python gnd_topo.py check scene.json"   # r11 B: stage-check token `gtopo` (v11/gnd_topo.py; only used by a stage file that names it, tool missing -> skipped)
_GCOVER_RE = re.compile(r"^GCOVER_MIN60 \S+ MIN100 \S+ (PASS|FAIL)\s*$", re.M)
_GCOVER_VAL = re.compile(r"^GROUND_COVER60 ([0-9.]+) COVER100 ([0-9.]+)\s*$", re.M)
DYN_FIX = ("Vehicles (car / truck / bus / van / motorcycle / bicycle ...) and people (person / pedestrian / cyclist) come from the start scene "
           "(detections / ad_smpl) and are not yours to add or delete: copy every MISSING object back from scene_auto.json unchanged (same id), "
           "delete every NEW vehicle / person you added.")


def _dyn_count(out):
    m = _DYN_RE.findall(out or "")
    return int(m[-1]) if m else None


def _dyn_gate(work):
    """v6 finish gate: rejects finish while `python dyn_check.py scene.json --start scene_auto.json` reports DYN_DIFF > 0 (at most
    LC_DYN_MAX times; after that accepted with info['capped_fail'] = True so the caller records dyn: fail in qualified.json).
    Skipped (accepted) when dyn_check.py is not in the work dir."""
    if not R6_DYN or not (Path(work) / "dyn_check.py").exists():
        return None, {}
    try:
        so, _, _ = _sandbox(work, DYN_CMD, 300)
    except Exception as e:
        return None, dict(err=str(e)[:300])
    n = _dyn_count(so); info = dict(dyn_diff=n)
    if not n:
        return None, info
    if _DYN["rejects"] >= R6_DYN_MAX:
        info["capped_fail"] = True; info["text"] = so.strip()[-600:]
        return None, info
    _DYN["rejects"] += 1; info["reject"] = _DYN["rejects"]
    return (f"FINISH REJECTED (dyn gate {_DYN['rejects']}/{R6_DYN_MAX}): {n} vehicles / people added or deleted vs the start scene.\n$ "
            + DYN_CMD + "\n" + so.strip()[-3000:] + "\n" + DYN_FIX +
            " Then re-run the final ./blk metrics + ./blk ad on the delivered scene.json, update NOTES.md and call finish again."), info


# ---- v8 (R8V): building volumes + window evidence. OFF unless LC_BLDVOL=1 / LC_WINEV=1
R8_BLDVOL = os.environ.get("LC_BLDVOL") == "1"
R8_BLDVOL_MAX = int(os.environ.get("LC_BLDVOL_MAX", "2"))
R8_BLDVOL_THR = int(os.environ.get("LC_BLDVOL_THR", "0"))   # v8/bldvol_calib.md: R1B 25 % quantile on its 60 scenes = 0
R8_WINEV = os.environ.get("LC_WINEV") == "1"
R8_WINEV_MAX = int(os.environ.get("LC_WINEV_MAX", "2"))
_BV = {"rejects": 0}; _WV = {"rejects": 0}
_BV_RE = re.compile(r"^THIN_NEAR (\d+)\s*$", re.M)
_WV_RE = re.compile(r"^WIN_UNBACKED (\d+)\s*$", re.M)
BV_CMD = "python bld_vol_check.py scene.json"
WV_CMD = "python win_evidence.py --verify scene.json"
BV_FIX = ("Fix each listed group: ONE closed volume per building - merge the plates of a group with "
          "`AL.building.merge_facades_to_prism(objects, ids)` (depth from evidence: your measured depth >= 2 m, side returns, building LiDAR "
          "behind the wall, else the 4.0 m gold-calibrated minimum) or rebuild it with `AL.building.building_prism(id, footprint_xy, base_z, "
          "height)` from a measured footprint (L / concave shapes as a polygon). Do NOT change building heights for this.")
WV_FIX = ("Windows only where win_evidence.py observed them: re-run `python win_evidence.py scene.json` after the LAST building edit, delete "
          "the unbacked window objects and rebuild panels with `AL.building.apply_window_evidence(objects, 'win_evidence.json')` (or "
          "window_panels with the printed rows / cols / cells). No extra windows, no gap filling, no default storey height.")


def _bv_count(out):
    m = _BV_RE.findall(out or "")
    return int(m[-1]) if m else None


def _wv_count(out):
    m = _WV_RE.findall(out or "")
    return int(m[-1]) if m else None


def _bldvol_gate(work):
    """v8 finish gate: rejects finish while `python bld_vol_check.py scene.json` reports THIN_NEAR > LC_BLDVOL_THR (at most LC_BLDVOL_MAX
    times, then accepted). Skipped (accepted) when bld_vol_check.py is not in the work dir."""
    if not R8_BLDVOL or _BV["rejects"] >= R8_BLDVOL_MAX or not (Path(work) / "bld_vol_check.py").exists():
        return None, {}
    try:
        so, _, _ = _sandbox(work, BV_CMD, 600)
    except Exception as e:
        return None, dict(err=str(e)[:300])
    n = _bv_count(so); info = dict(thin_near=n, thr=R8_BLDVOL_THR)
    if n is None or n <= R8_BLDVOL_THR:
        return None, info
    _BV["rejects"] += 1; info["reject"] = _BV["rejects"]
    return (f"FINISH REJECTED (bldvol gate {_BV['rejects']}/{R8_BLDVOL_MAX}): {n} thin building facades near the camera path are not closed "
            f"into a volume (allowed {R8_BLDVOL_THR}).\n$ {BV_CMD}\n" + so.strip()[-3500:] + "\n" + BV_FIX +
            " Then re-run the final ./blk metrics + ./blk ad on the delivered scene.json, update NOTES.md and call finish again."), info


def _winev_gate(work):
    """v8 finish gate: rejects finish while `python win_evidence.py --verify scene.json` reports WIN_UNBACKED > 0 (at most LC_WINEV_MAX
    times). Skipped when win_evidence.py is not in the work dir."""
    if not R8_WINEV or _WV["rejects"] >= R8_WINEV_MAX or not (Path(work) / "win_evidence.py").exists():
        return None, {}
    try:
        so, _, _ = _sandbox(work, WV_CMD, 600)
    except Exception as e:
        return None, dict(err=str(e)[:300])
    n = _wv_count(so); info = dict(win_unbacked=n)
    if not n:
        return None, info
    _WV["rejects"] += 1; info["reject"] = _WV["rejects"]
    return (f"FINISH REJECTED (window evidence gate {_WV['rejects']}/{R8_WINEV_MAX}): {n} window panels are not on an observed cell.\n$ {WV_CMD}\n"
            + so.strip()[-3000:] + "\n" + WV_FIX + " Then re-run the final ./blk metrics + ./blk ad, update NOTES.md and call finish again."), info


R8_BLD_API = """
========== v8 BUILDING API (astra_lib is in your cwd: `import astra_lib as AL`; v8/astra_lib 0.3) ==========
- `AL.building.building_prism(id, poly_xy, base_z, height, category='building', provenance='...')` -> ONE closed building volume (poly
  footprint extruded by height; rectangle, L-shape or concave polygon; raises ValueError for a footprint short side < 1 m).
- `new_objects, prisms, log = AL.building.merge_facades_to_prism(objects, ids, depth=None)` -> merges the thin facade plates `ids` of ONE
  building (a group printed by `python bld_vol_check.py scene.json`) into one prism: collinear plates -> front wall line on the camera side
  + block behind it; plates in several directions (corner / L / U) -> unioned blocks (polygon footprint). depth = your measured depth
  (>= 2 m) else evidence (side returns, building LiDAR behind the wall, else 4.0 m gold-calibrated minimum); heights unchanged.
- `AL.building.facade_depth(sc, a, b, base, top)` -> (depth, note) for your own footprints (sc = AL.Scene('.')).
"""
R8_WIN_API = """- `python win_evidence.py scene.json` (run AFTER the last building edit) -> per building face the OBSERVED window rows (z0, z1), columns
  (s0, s1 along poly edge `face` from its first vertex) and cells, from the photo SAM3 window masks projected on YOUR faces; writes
  win_evidence.json. `NO_WINDOW_EVIDENCE` = build no windows.
- `wins, log = AL.building.apply_window_evidence(objects, 'win_evidence.json')` -> one window object per face (5 cm panels proud of the
  wall, wall NOT cut, category building, role window_panels); or `AL.building.window_panels(building_obj, face, rows, cols, cells=[...])`.
- `python win_evidence.py --verify scene.json` -> WIN_UNBACKED N (panels not on an observed cell; must be 0).
"""


# ---- r5 harness fixes; every switch OFF unless its env var is "1"
R5_BLIND = os.environ.get("LC_BLIND_GATE") == "1"        # D1: refuse `blk metrics` when nothing was viewed since the previous metrics run
R5_ROUND = os.environ.get("LC_ROUND") == "1"             # D1: `blk round <scene> [f1 f2 f3]` = metrics + ad + 3 key-frame views in one call
R5_WALK = os.environ.get("LC_WALK_GATE") == "1"          # D3: finish needs all key frames rendered + metrics + ad AFTER the last scene.json change
R5_WALK_MAX = int(os.environ.get("LC_WALK_MAX", "2"))    #     at most this many walk rejections, then finish is accepted
R5_ADV = os.environ.get("LC_SWEEP_ADVANCE") == "1"       # D5: anti-sweep -> roll back to the best snapshot + move on (next phase / next stage)
R5_ADV_MAX = int(os.environ.get("LC_SWEEP_ADV_MAX", "3"))#     at most this many advances (then the old WRAP / stop behaviour)
R5_ENV = os.environ.get("LC_ENV_HINT") == "1"            # D4: sandbox libraries / data paths / dsutil.py helpers in the system prompt
R5_RESEAT = os.environ.get("LC_RESEAT_HINT") == "1"      # ground changed -> tool result reminds: re-seat paint + re-anchor objects
R5_LIBAPI = os.environ.get("LC_LIBAPI", "")              # path (relative to this file) of LIB_API.md -> appended to the system prompt
TEMPLATE = HERE / os.environ.get("LC_TEMPLATE", "r5/WORKFLOW_TEMPLATE.md")   # @tmpl P1 in a stage file picks '## P1 ...' from it
GROUND_CATS = {"road", "sidewalk", "terrain", "curb", "ground", "parking", "driveway", "median", "grass"}

# ---- r6 switches; all OFF unless "1" (LC_ISOLATE: see _sandbox)
R6_EVID = os.environ.get("LC_EVIDENCE_CHECKS") == "1"    # b: sil / eave / objalarm = evidence, evtable token
R6_QUAL = os.environ.get("LC_QUALIFIED") == "1"          # c: <run>/qualified.json
R6_RFOCUS = os.environ.get("LC_ROUND_FOCUS") == "1"      # d: round frames cover the changed objects
R6_RESERVE = os.environ.get("LC_BLK_RESERVE") == "1"     # e: blk / call reserve for the final stage
R6_NONFINAL_BLK = int(os.environ.get("LC_NONFINAL_BLK", "160"))
R6_FMIN_BLK, R6_FMIN_CALLS = (int(x) for x in os.environ.get("LC_FINAL_MIN", "40,30").split(","))
R6_DEDUP = os.environ.get("LC_CHECK_DEDUP") == "1"       # g: reuse metrics / ad output of an unchanged scene.json
R6_PARALLEL = [x for x in os.environ.get("LC_PARALLEL", "").split("|") if x.strip()]   # h: e.g. trees|buildings
BLK_TOTAL = 200
EVID_TAG = "EVIDENCE (not a pass condition; resolve or write why it is uncertain)"
# h: which objects a parallel branch contributes (obj_alarm.py TREE_RE + shrub / hedge / bush; building / wall / facade)
PAR_CATS = {"trees": re.compile(r"(?<!s)tree|palm|vegetation|crown|trunk|branch|foliage|canopy_tree|shrub|hedge|bush", re.I),
            "buildings": re.compile(r"building|wall|facade", re.I)}
PAR_LABEL = {"trees": "vegetation (tree / palm / vegetation / crown / trunk / shrub / hedge / bush ...)",
             "buildings": "building / wall / facade"}
_QLOCK = threading.Lock()


def _qual_update(run, stage=None, value=None, final=None, why=None, dyn=None, force=False):
    """c: update <run>/qualified.json; unqualified = some stage 'fail' or final not 'ok' (or dyn 'fail', j: dyn guard, sticky).
    force=True writes even without LC_QUALIFIED (used by the dyn guard)."""
    if not R6_QUAL and not force:
        return
    with _QLOCK:
        p = Path(run) / "qualified.json"
        try:
            Q = json.loads(p.read_text())
        except Exception:
            Q = dict(stages={}, final=None, notes=[])
        if stage is not None:
            Q["stages"][stage] = value
        if final is not None:
            Q["final"] = final
        if why:
            Q["notes"].append(why[:300])
        if dyn is not None:
            Q["dyn"] = dyn
        Q["unqualified"] = any(v == "fail" for v in Q["stages"].values()) or (Q.get("final") not in (None, "ok")) or Q.get("dyn") == "fail"
        Q["t"] = round(time.time(), 1)
        p.write_text(json.dumps(Q, indent=1, ensure_ascii=False))


def _obj_pts(o):
    """representative world points of one scene object (box / part centres, polygon vertices) -> list of [x, y, z]."""
    pts = []
    for b in o.get("boxes") or []:
        if isinstance(b, dict) and b.get("center") is not None and (b.get("frame", -1) == -1 or not pts):
            pts.append(list(b["center"])[:3])
    for q in o.get("parts") or []:
        if isinstance(q, dict) and q.get("center") is not None:
            pts.append(list(q["center"])[:3])
    poly = o.get("poly") or o.get("polygon") or o.get("footprint")
    if isinstance(poly, list) and poly and isinstance(poly[0], (list, tuple)):
        zb = float(o.get("z0", o.get("base_z", 0.0)) or 0.0)
        V = [list(v)[:3] if len(v) >= 3 else [v[0], v[1], zb] for v in poly if len(v) >= 2]
        step = max(1, len(V) // 8)
        pts += V[::step]
        if V:
            pts.append([sum(v[i] for v in V) / len(V) for i in range(3)])
        h = o.get("height")
        if V and isinstance(h, (int, float)):   # facade / extrusion: also its top
            pts.append([pts[-1][0], pts[-1][1], pts[-1][2] + 0.5 * float(h)])
    c = o.get("center")
    if not pts and isinstance(c, list) and len(c) >= 3:
        pts.append(c[:3])
    return [p for p in pts if len(p) == 3 and all(isinstance(x, (int, float)) for x in p)]


def _obj_index(path):
    """scene.json -> {key: (md5, points, category)}; key = id (duplicates get #k)."""
    import hashlib
    try:
        S = json.load(open(path))
    except Exception:
        return None
    objs = S.get("objects", []) if isinstance(S, dict) else S
    out = {}
    for o in objs:
        if not isinstance(o, dict):
            continue
        k = str(o.get("id")); k0 = k; n = 1
        while k in out:
            n += 1; k = f"{k0}#{n}"
        out[k] = (hashlib.md5(json.dumps(o, sort_keys=True).encode()).hexdigest(), _obj_pts(o), str(o.get("category", "?")))
    return out


def _visible_map(work, frames, objs):
    """{frame: [keys]} of objs {key: points} whose points project into that key frame (cameras.json, OpenCV c2w, K in width x height)."""
    import numpy as np
    try:
        C = json.load(open(Path(work) / "cameras.json"))
    except Exception:
        return {}
    Wd, Ht = float(C.get("width", 1024)), float(C.get("height", 576)); cams = {int(c["frame"]): c for c in C.get("frames", [])}
    keys = [k for k, p in objs.items() if p]
    if not keys:
        return {f: [] for f in frames}
    P = np.array([q for k in keys for q in objs[k]], float); owner = np.array([i for i, k in enumerate(keys) for _ in objs[k]])
    vis = {}
    for f in frames:
        c = cams.get(int(f))
        if c is None:
            vis[f] = []; continue
        M = np.linalg.inv(np.array(c["c2w"], float)); Xc = P @ M[:3, :3].T + M[:3, 3]
        uv = Xc @ np.array(c["K"], float).T; z = Xc[:, 2]; uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
        ok = (z > 0.5) & (z < 150) & (uv[:, 0] >= 0) & (uv[:, 0] < Wd) & (uv[:, 1] >= 0) & (uv[:, 1] < Ht)
        vis[f] = [keys[i] for i in sorted(set(owner[ok].tolist()))]
    return vis


def _merge_branch_scenes(base, branches):
    """h: base scene dict + {stage: branch scene dict or None} -> (merged scene, report dict). Objects of a branch's class come from that
    branch, every other object keeps its base version; an object whose base category was outside the branch's class keeps its base version
    (branch reclassification dropped); id clashes get a __<stage> suffix."""
    def cls(o):
        c = str(o.get("category", ""))
        return next((n for n in branches if PAR_CATS[n].search(c)), None)
    bobj = [o for o in base.get("objects", []) if isinstance(o, dict)]
    bcls = {str(o.get("id")): cls(o) for o in bobj}
    bjs = {str(o.get("id")): json.dumps(o, sort_keys=True) for o in bobj}
    out = [o for o in bobj if cls(o) is None]; ids = {str(o.get("id")) for o in out}; rep = {}
    for n, S in branches.items():
        r = dict(base_n=sum(1 for o in bobj if cls(o) == n))
        if S is None:
            add = [o for o in bobj if cls(o) == n]; r["fallback"] = "branch scene.json unreadable - base objects of this class kept"
        else:
            so = [o for o in S.get("objects", []) if isinstance(o, dict)]
            add = []; rec = []; foreign = 0
            for o in so:
                i = str(o.get("id")); c = cls(o)
                if c == n and (i not in bcls or bcls[i] == n):
                    add.append(o)
                elif c == n:
                    rec.append(i)
                elif bjs.get(i) != json.dumps(o, sort_keys=True):
                    foreign += 1
            sids = {str(o.get("id")) for o in so}
            foreign += sum(1 for i, c in bcls.items() if c != n and i not in sids)   # foreign deletions
            r.update(branch_n=len(add), reclassified_dropped=rec[:30], n_reclassified_dropped=len(rec), foreign_changes_dropped=foreign,
                     new=sum(1 for o in add if str(o.get("id")) not in bcls), changed=sum(1 for o in add if str(o.get("id")) in bjs and bjs[str(o.get("id"))] != json.dumps(o, sort_keys=True)),
                     removed=sum(1 for i, c in bcls.items() if c == n and i not in {str(o.get("id")) for o in add}))
        ren = 0
        for o in add:
            i = str(o.get("id"))
            if i in ids:
                o = dict(o, id=f"{i}__{n}"); ren += 1
            ids.add(str(o.get("id"))); out.append(o)
        r["renamed"] = ren; rep[n] = r
    M = dict(base); M["objects"] = out
    return M, rep

ENV_HINT = """
========== SANDBOX ENVIRONMENT (read once; saves failed calls) ==========
- Every bash call starts in the scene work directory (its cwd); everything for this task is inside it. Use relative paths; do not cd
  elsewhere and never search the file system outside it (other directories are not part of the task and are off-limits).
- Write files ONLY inside the work directory (scratch files: ./tmp/). Never write to /tmp, /var/tmp or any other path; files
  left there are moved into stray_tmp/ of the work directory when the session ends.
- `python` (= the conda python in the bash tool description; both are the same env) has numpy 2.2, scipy 1.17, opencv, shapely 2.2,
  matplotlib, PIL. NOT available: sklearn, trimesh, open3d, torch - do not import them. Clustering: scipy.cluster.hierarchy /
  scipy.spatial.cKDTree, or `from dsutil import dbscan` (dsutil.py is in your cwd: dbscan(xy, eps, min_pts) -> labels, -1 = noise).
- shapely 2: `.geoms` exists only on Multi* / GeometryCollection; use `from dsutil import iter_geoms; for g in iter_geoms(geom): ...`.
  `from dsutil import load_points; L = load_points('.')` returns a dict with the LiDAR / label point layers that exist in this scene
  (P = points.npz P; lidar_seg = newlabels/points.npz lidar_seg (Waymo only; absent on nuScenes); ground = ad_ref/ground.npz G;
  static_xyz / static_sem / seg_classes = newlabels/points_static_sem.npz) and prints what it found with `python -c "import dsutil; dsutil.describe('.')"`.
- PIXEL COORDINATES: cameras.json K / width / height are in the 1024-wide space (Waymo 1024x683, nuScenes 1024x576) =
  newlabels/frames/*.jpg; the key-frame photos frames/*.jpg are 0.9375x smaller (960 wide). Pixel numbers you read off frames/*.jpg
  must be multiplied by 1024/960 before a ray / projection with K (sc.ray, sc.atdepth, FB.facade_from_pixel_span, eave_check.py ray);
  or read them off newlabels/frames/*.jpg directly.
- scene.json objects use the key "category" (not "cat"); read FORMAT.md once for the part / polygon keys instead of guessing them
  (KeyError 'poly' and similar key guesses were a frequent waste of calls).
"""


def _scene_sig(work):
    """(md5 of scene.json bytes, md5 of its ground objects) or (None, None)."""
    import hashlib
    p = Path(work) / "scene.json"
    try:
        b = p.read_bytes()
    except Exception:
        return None, None
    h = hashlib.md5(b).hexdigest(); g = None
    if R5_RESEAT:
        try:
            S = json.loads(b); objs = S.get("objects", []) if isinstance(S, dict) else S
            G = sorted(json.dumps(o, sort_keys=True) for o in objs if str(o.get("category", "")).lower() in GROUND_CATS)
            g = (hashlib.md5("\n".join(G).encode()).hexdigest(), len(G))
        except Exception:
            g = None
    return h, g


def _cat_diff(work):
    """category -> (start count, now count, changed objects) vs scene_auto.json; used by the sweep-advance message."""
    try:
        A = json.load(open(Path(work) / "scene_auto.json")); B = json.load(open(Path(work) / "scene.json"))
        A = {o.get("id"): json.dumps(o, sort_keys=True) for o in A.get("objects", [])}; Bo = B.get("objects", [])
        from collections import defaultdict
        st = defaultdict(lambda: [0, 0, 0])
        for i, s in A.items():
            st[json.loads(s).get("category", "?")][0] += 1
        for o in Bo:
            c = o.get("category", "?"); st[c][1] += 1
            if A.get(o.get("id")) != json.dumps(o, sort_keys=True):
                st[c][2] += 1
        rows = sorted(st.items(), key=lambda kv: -max(kv[1][0], kv[1][1]))
        touched = [f"{c} {a}->{b} ({ch} new/changed)" for c, (a, b, ch) in rows if ch or a != b]
        untouched = [f"{c} ({a})" for c, (a, b, ch) in rows if not ch and a == b]
        return "categories changed vs the start: " + ("; ".join(touched[:18]) or "none") + "\ncategories still exactly as in the start scene: " + (", ".join(untouched[:25]) or "none")
    except Exception as e:
        return f"(category diff unavailable: {e})"


def r5_notes(staged=False):
    """extra system-prompt text for the enabled r5 switches (empty when all are off)."""
    t = []
    if R5_BLIND or R5_ROUND:
        t.append("- LOOK BEFORE YOU MEASURE: " + ("before every `./blk metrics` run the harness checks that you looked at the result of your "
                 "last edit - at least one `./blk view` (or view_image / view_images of a render) since the previous metrics run; otherwise "
                 "the metrics run is refused (no blk call is spent). " if R5_BLIND else "")
                 + ("The quickest correct round check is the blk tool with `round scene.json [f1 f2 f3]` (blk tool only, not in bash): "
                    "metrics + ad + `./blk view` of up to 3 key frames in ONE call (give the frames where you changed things; without frames "
                    + ("the harness picks the <= 3 key frames that show most of the objects you added / changed / deleted since the last round or "
                       "metrics run (one of them rendered with --ids) and lists which changed ids each frame shows - check each of them in the "
                       "render; with no changed object visible it picks the key frames rendered least recently). " if R6_RFOCUS else
                       "the harness picks the 3 key frames rendered least recently, so repeated rounds sweep all 16). ") if R5_ROUND else "")
                 + "After each round write one line in PLAN.md: 'saw X in frame F -> next Y'.")
    if R5_WALK:
        t.append("- 16-FRAME WALK BEFORE DELIVERY: finish is accepted only when, AFTER THE LAST CHANGE to scene.json, every key frame "
                 "(frames/*.jpg) was rendered with `./blk view scene.json <frame>` and `./blk metrics scene.json` + `./blk ad scene.json` ran on "
                 "that file. Cheapest: ONE bash call `for f in <the 16 key frames>; do ./blk view scene.json $f -o walk/w_$f.png; done`, then "
                 "view_images [\"walk/*.png\"] (one contact sheet), fix what you see, and re-walk only if you changed scene.json. Do the walk "
                 "early enough to fix what it shows (Astra starts it at ~84 % of the session).")
    if R5_ADV:
        t.append("- ANTI-SWEEP ADVANCE: when the metrics runs without progress reach the limit, the harness rolls scene.json back to the "
                 "best snapshot (most AD items, then lowest err_c) and moves you on " + ("to the next stage" if staged else "to the next phase "
                 "that is not done yet (ground, paint, poles / signals, trees, near buildings, far buildings / skyline, shape pass, 16-frame walk)")
                 + " - it does not stop the session. Parameter sweeps therefore cost you the remaining work of that phase, not more score.")
    if R5_RESEAT:
        t.append("- GROUND EDITS MOVE EVERYTHING ON IT: after a change of road / sidewalk / terrain / curb objects the harness reminds you to "
                 "re-seat the paint and re-anchor trees, poles, walls and static objects onto the new surface before the next metrics run.")
    if R6_EVID:
        t.append("- ALARMS ARE EVIDENCE, NOT GOALS: obj_alarm.py / eave_check.py / sil_check.py outputs in a stage check are clues where to "
                 "look (marked EVIDENCE); they never fail a stage. For each one: look at the photo and fix the object, or write in PLAN.md why "
                 "it is still uncertain. Do not delete or shrink objects just to silence an alarm. Hard stage conditions are only metrics, the "
                 "AD items of the stage, fragments and the instance table (evtable: every row of `python evidence_table.py check scene.json` "
                 "has a decision keep / add / drop / uncertain with evidence in evidence_decisions.json).")
    if R6_RESERVE:
        t.append(f"- BLK RESERVE: all stages before the final one may use at most {R6_NONFINAL_BLK} of the {BLK_TOTAL} blk calls (a round counts "
                 f"5); the final stage always keeps >= {R6_FMIN_BLK} blk calls and >= {R6_FMIN_CALLS} model calls for the walk and the delivery checks.")
    if R6_SWEEP:
        t.append(f"- STOP A HYPOTHESIS EARLY: after {SWEEP_WARN} metrics runs in a row without progress the current hypothesis is considered "
                 "failed: change the evidence (other frames / points / photo), the method, or the defect you work on - never re-tune the same "
                 "parameter.")
    if R6_SLAB:
        t.append("- FAR BUILDINGS ARE BLOCKS WITH A DEPTH, NEVER THIN PLATES: a building made from photo rays / a label box must be a solid "
                 "footprint behind its wall line, not a 0.2-0.4 m plate - a plate along the viewing ray is a knife blade fanned out from the "
                 "camera in every other view. This overrides the thin-skin advice for buildings (METHOD 1.3 'thin band 0.2 m when depth is "
                 "unknown', SNIPPETS D7 / 'kept thin skins'). `python slab_check.py scene.json` must end with SLABS 0 (the harness rejects "
                 f"finish otherwise, at most {R6_SLAB_MAX} times). " + SLAB_FIX)
    if R6_DYN:
        t.append("- VEHICLES AND PEOPLE COME FROM THE START, NEVER ADD OR DELETE THEM (车辆和行人来自起点，不许增删): every car / truck / bus / "
                 "van / motorcycle / bicycle / person / pedestrian / cyclist in scene_auto.json stays in the delivered scene.json with its id; "
                 "do not add new ones (also not from photos) and do not delete or re-make them. `python dyn_check.py scene.json --start "
                 f"scene_auto.json` must end with DYN_DIFF 0 (the harness rejects finish otherwise, at most {R6_DYN_MAX} times).")
    if R8_BLDVOL:
        t.append("- EVERY BUILDING IS ONE CLOSED VOLUME (每栋楼只能是一个闭合体): a building is ONE poly+height prism (AL.building.building_prism; "
                 "L-shaped / concave buildings = one polygon footprint), never a set of 0.1-0.5 m facade plates. Merge the facade plates of a "
                 "building into its volume (AL.building.merge_facades_to_prism) with a depth from evidence (multi-frame triangulation of a side "
                 "/ back corner, side returns, LiDAR behind the wall; else the 4.0 m gold-calibrated minimum the function applies). This "
                 "overrides the thin-skin advice for buildings (METHOD 1.3 / SNIPPETS D7). `python bld_vol_check.py scene.json` must end with "
                 f"THIN_NEAR <= {R8_BLDVOL_THR} (the harness rejects finish otherwise, at most {R8_BLDVOL_MAX} times). " + BV_FIX)
    if R8_WINEV:
        t.append("- WINDOWS ONLY FROM PHOTO EVIDENCE (只建观测到的窗): you cannot see photos, so window positions come ONLY from `python "
                 "win_evidence.py scene.json` (SAM3 window masks of the photos projected on your building faces). Build exactly the printed "
                 "observed cells as 5 cm panels proud of the wall (AL.building.apply_window_evidence / window_panels; the wall is NOT cut); "
                 "never extrapolate, never fill gaps of the grid, never assume a storey height; NO_WINDOW_EVIDENCE = no windows. Do the "
                 "windows LAST, after the building volumes are final (the evidence is tied to the face geometry). `python win_evidence.py "
                 f"--verify scene.json` must end with WIN_UNBACKED 0 (the harness rejects finish otherwise, at most {R8_WINEV_MAX} times).")
    s = ("\n========== r5 HARNESS RULES (enforced by the harness) ==========\n" + "\n".join(t) + "\n") if t else ""
    if R8B_TMPL and os.path.exists(TMPL_DOC):   # r8b
        s += "\n" + open(TMPL_DOC).read()
    if R5_ENV:
        s += ENV_HINT
    if R8_BLDVOL:
        s += R8_BLD_API + (R8_WIN_API if R8_WINEV else "")
    if R5_LIBAPI and (HERE / R5_LIBAPI).exists():
        s += ("\n========== LIB_API.md (astra_lib is in your cwd: `import astra_lib as AL`; prefer these measured, tested functions over "
              "re-writing them; when one fails or returns None, fall back to the 'without the function' steps) ==========\n"
              + (HERE / R5_LIBAPI).read_text())
    return s


def _key_frames(work):
    fs = sorted(int(m.group(1)) for f in Path(work, "frames").glob("*.jpg") for m in [re.search(r"(\d+)\.jpg$", f.name)] if m)
    return fs


def _trunc(s, n=12000):
    return s if len(s) <= n else s[: n // 2] + f"\n... [{len(s) - n} chars cut] ...\n" + s[-n // 2:]


def _inside(work, p):
    q = (Path(work) / p).resolve()
    q.relative_to(Path(work).resolve())
    return q


def _img_part(path, maxw=1600):
    import cv2
    im = cv2.imread(str(path))
    if im is None:
        return None
    h, w = im.shape[:2]
    if w > maxw:
        im = cv2.resize(im, (maxw, int(h * maxw / w)))
    ok, b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b.tobytes()).decode()}}


def _sheet(work, pats, cols=4, out_dir=".ds_sheets", roots=()):
    """H4: contact sheet of up to 16 images (paths / globs inside the work dir), each labelled with its file name; returns its path.
    r6: roots = further allowed directories (a parallel branch may show images of the main work dir)."""
    import cv2, numpy as np
    W = Path(work).resolve(); files = []
    def _ok(q):
        for r in (W,) + tuple(roots):
            try:
                q.relative_to(r); return True
            except ValueError:
                pass
        raise ValueError(f"{q} is outside the work directory")
    for p in pats:
        hits = sorted(_glob.glob(str(W / p))) if any(c in p for c in "*?[") else [str(W / p)]
        for h in hits:
            q = Path(h).resolve(); _ok(q)
            if q.is_file() and q not in files:
                files.append(q)
    files = files[:16]
    if not files:
        raise FileNotFoundError(f"no image matches {pats}")
    cols = max(1, min(int(cols or 4), len(files))); cw = 1600 // cols; ims = []
    for f in files:
        im = cv2.imread(str(f))
        if im is None:
            continue
        h, w = im.shape[:2]; im = cv2.resize(im, (cw, max(1, int(h * cw / w))))
        cv2.rectangle(im, (0, 0), (cw, 22), (0, 0, 0), -1); cv2.putText(im, f.name[:40], (4, 16), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        ims.append(im)
    ch = max(i.shape[0] for i in ims); rows = []
    for r in range(0, len(ims), cols):
        row = [np.pad(i, ((0, ch - i.shape[0]), (0, 0), (0, 0))) for i in ims[r:r + cols]]
        row += [np.zeros((ch, cw, 3), np.uint8)] * (cols - len(row)); rows.append(np.hstack(row))
    od = W / out_dir; od.mkdir(exist_ok=True); op = od / f"sheet_{int(time.time() * 1000) % 10**9}.jpg"
    cv2.imwrite(str(op), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return op, [(f.relative_to(W).as_posix() if str(f).startswith(str(W) + "/") else f.name) for f in files]


def _post(body, log):
    data = json.dumps(body).encode()
    for k in range(40):   # was 8 (~10 min); an endpoint outage outlasted it -> ~70 min of patience now
        req = urllib.request.Request(API, data=data, headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(req, timeout=1800))
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:1500]; log(dict(type="http_error", code=e.code, body=msg))
            if e.code in (400, 401, 402, 403, 422):
                raise RuntimeError(f"HTTP {e.code}: {msg}")
        except Exception as e:
            log(dict(type="net_error", err=str(e)[:500]))
        time.sleep(min(120, 10 * 2 ** k))
    raise RuntimeError("DeepSeek API unreachable after retries")


_RE_M = re.compile(r"err_c ([0-9.]+).*?hole ([0-9.]+)")


def _compact(msgs, upto):
    """H5: compact msgs[2:upto] in place (system + task kept verbatim); returns chars removed."""
    n0 = len(json.dumps(msgs, ensure_ascii=False))
    img_turns = [i for i, m in enumerate(msgs[:upto]) if isinstance(m.get("content"), list)]
    keep_img = set(img_turns[-2:])
    for i in range(2, upto):
        m = msgs[i]
        if m["role"] == "assistant":
            m.pop("reasoning_content", None)
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                try:
                    a = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    continue
                if fn["name"] == "write_file" and len(a.get("content", "")) > 300:
                    a["content"] = f"[{len(a['content'])} chars written to {a.get('path')}; omitted from history, the file is on disk]"
                elif fn["name"] == "bash" and len(a.get("command", "")) > 1500:
                    c = a["command"]; a["command"] = c[:600] + f"\n... [{len(c) - 1200} chars of this command omitted from history] ...\n" + c[-600:]
                else:
                    continue
                fn["arguments"] = json.dumps(a, ensure_ascii=False)
        elif m["role"] == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 2000:
            c = m["content"]; m["content"] = c[:900] + f"\n... [{len(c) - 1800} chars omitted from history] ...\n" + c[-900:]
        elif m["role"] == "user" and isinstance(m.get("content"), list) and i not in keep_img:
            names = [c.get("text", "") for c in m["content"] if c.get("type") == "text"]
            m["content"] = "[images omitted from history: " + " ".join(names)[:400] + "]"
    return n0 - len(json.dumps(msgs, ensure_ascii=False))


# ================================================================================================================================
# r5: STAGED harness. LC_STAGED=1 turns it on; without it ds_runner below behaves exactly like ds_agent_loop.ds_runner.
#   Stage file (LC_STAGES, default STAGES_R4X.md next to this file) = markdown with this convention:
#     ## COMMON                      text put at the top of EVERY stage's system prompt (optional)
#     ## STAGE <name> calls=N blk=N effort=E check=SPEC retry=R      one section per stage, in order; the last one is the final stage
#     <stage sub-prompt (English); free markdown, ### sub-headings allowed>
#     @method 1.2 1.7      -> replaced by those sections of LC_METHOD (heading token match, e.g. "### 1.2 ..."; the section runs to the next
#                             heading of the same or higher level; headings inside ``` fences are ignored)
#     @snippets D1-D5 T1   -> replaced by those sections of LC_SNIPPETS (ranges like D1-D5 expand to D1 D2 .. D5)
#     @file v4/sec_T.md    -> replaced by that file (path relative to this directory)
#   header keys (all optional): calls (model calls, default 40), blk (blk calls, default 30), effort (none|low|high|xhigh|max, default
#   LC_EFFORT), check (default none), retry (times a failed check sends the model back into the stage, default 1).
#   check SPEC = tokens joined by '+':  metrics | ad:<items, e.g. acf> | gate (err_c / hole targets of TASK.md) | frag (sil_check frag = 0)
#                | sil (sil_check MEAN over_sky / missing not worse than scene_auto.json by > 1 pt) | eave | objalarm (UNRESOLVED = 0)
#                | final (= metrics+ad:abcdef+gate+frag+sil+eave+objalarm) | none.   Tools whose .py is not in the work dir are skipped.
#   Budgets scale with LC_STAGE_SCALE (e.g. 0.3 for a smoke test).  Global limits (300 calls, money cap, wall, anti-sweep) still apply;
#   when one hits (or WRAP UP) in a non-final stage, the session jumps to the final stage.
STAGED = os.environ.get("LC_STAGED") == "1"
STAGES_FILE = HERE / os.environ.get("LC_STAGES", "STAGES_R4X.md")
STAGE_SCALE = float(os.environ.get("LC_STAGE_SCALE", "1"))
STAGE_GRACE = int(os.environ.get("LC_STAGE_GRACE", "4"))
EFFORTS = ("none", "low", "high", "xhigh", "max")   # vLLM 0.13.1 DeepSeek V4.1: low|high|xhigh|max (+none = no thinking); 'medium' is a 400
_TOKSPLIT = re.compile(r"[\s,]+")

STAGE_DONE_TOOL = {"type": "function", "function": {"name": "stage_done", "description":
    "Call when the goal of the CURRENT stage is met (or nothing more can be done in it). The harness then runs this stage's automatic "
    "check; if it passes (or the stage's retries are used up) the session moves to the next stage with a fresh conversation - only FILES "
    "carry over, so update PLAN.md first. summary = what you did, what passed / failed, what is left open for later stages.",
    "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}}

HARNESS_STAGED = """You are an expert 3D scene-reconstruction engineer working autonomously in a sandboxed scene directory. You act only through
the tools (bash / read_file / write_file / blk / view_image / view_images / stage_done / finish). The user message is the task (TASK.md, also
in your cwd) followed by the CURRENT STAGE block. The work is split into STAGES (one goal each, e.g. opening / ground / buildings / objects /
paint / final). The stage text below is how an expert (Astra) did this part on these kinds of scenes; it may contain code the expert really
wrote. Follow it; TASK.md wins where they disagree.

How this staged harness works (read once):
- Work ONLY on the current stage's goal; later stages handle the rest (listed in the stage block). Each stage has its own budget of model
  calls and blk calls (shown in [STATUS]). When the goal is met, update PLAN.md and call stage_done(summary). The harness then runs the
  stage's automatic check; if it fails you get ONE chance to fix it inside the stage. Then the next stage starts with a NEW, EMPTY
  conversation: only files survive (scene.json, your scripts, PLAN.md, decisions.jsonl, NOTES.md) plus a short handoff the harness writes
  (your stage_done summary, the check result, PLAN.md, the tail of decisions.jsonl, the latest metrics / ad lines).
- finish exists only in the FINAL stage; there the harness runs the full delivery check before accepting it.
- Every few calls you get a [STATUS] message (calls, blk calls, money, latest `./blk metrics` / `./blk ad`, the lowest-err_c snapshot).
  When it says STAGE BUDGET REACHED, write PLAN.md and call stage_done; when it says WRAP UP / LIMIT, do the final checks + NOTES.
- Anti-sweep rule: a `./blk metrics` run counts as progress only if more AD items pass than before or err_c drops below 0.99 x the best;
  after several runs without progress the stage is closed. Shape work does not move err_c - do not sweep parameters for it.
- After every `./blk metrics scene.json` the harness saves scene.json to .ds_snap/ (path in STATUS); roll back with `cp .ds_snap/mNNN.json scene.json`.
- Long stages are compacted now and then (old reasoning / outputs / images dropped). Keep everything important in FILES; PLAN.md = current
  stage, gate table (err_c, hole, AD a-f), failure table, what is open, next step.
- You may issue several independent tool calls in one reply.
"""


def _md_sections(text):
    """[(level, token, section_text)] for every markdown heading outside ``` fences; token = first word without trailing . or :"""
    lines = text.splitlines(); heads = []; fence = False
    for i, l in enumerate(lines):
        if l.strip().startswith("```"):
            fence = not fence; continue
        if not fence:
            m = re.match(r"^(#{1,6})\s+(\S+)", l)
            if m:
                heads.append((i, len(m.group(1)), m.group(2).rstrip(".:")))
    out = []
    for j, (i, lv, tok) in enumerate(heads):
        end = next((i2 for (i2, lv2, _) in heads[j + 1:] if lv2 <= lv), len(lines))
        out.append((lv, tok, "\n".join(lines[i:end]).rstrip()))
    return out


def _expand_toks(toks):
    out = []
    for t in toks:
        m = re.match(r"^([A-Za-z]+)(\d+)-\1?(\d+)$", t)
        out += [f"{m.group(1)}{k}" for k in range(int(m.group(2)), int(m.group(3)) + 1)] if m else [t]
    return out


def _pick_sections(text, toks):
    secs = _md_sections(text); got = []; miss = []
    for t in _expand_toks(toks):
        hit = [s for s in secs if s[1] == t]
        (got.append(hit[0][2]) if hit else miss.append(t))
    return "\n\n".join(got), miss


def _expand_body(body, mtext, stext):
    out = []; miss = []
    for l in body.splitlines():
        m = re.match(r"^@(method|snippets|file|tmpl)\s+(.+)$", l.strip())
        if not m:
            out.append(l); continue
        kind, arg = m.group(1), m.group(2).strip()
        if kind == "tmpl":   # r5: sections of the teacher workflow template (LC_TEMPLATE); Chinese statistics lines and --- rules dropped
            if not TEMPLATE.exists():
                miss.append("tmpl:" + arg); continue
            txt, ms = _pick_sections(TEMPLATE.read_text(), [t for t in _TOKSPLIT.split(arg) if t])
            txt = "\n".join(x for x in txt.splitlines() if not x.startswith("统计") and x.strip() != "---")
            out.append(txt); miss += [f"tmpl:{x}" for x in ms]
        elif kind == "file":
            p = HERE / arg
            (out.append(p.read_text().split("<!-- CHANGELOG_BEGIN -->")[0].rstrip()) if p.exists() else miss.append("file:" + arg))
        else:
            txt, ms = _pick_sections(mtext if kind == "method" else stext, [t for t in _TOKSPLIT.split(arg) if t])
            out.append(txt); miss += [f"{kind}:{x}" for x in ms]
    return "\n".join(out).strip(), miss


def parse_stages(path, mtext, stext):
    """-> (common_text, [stage dict], missing refs). Convention in the module comment above."""
    txt = Path(path).read_text().split("<!-- CHANGELOG_BEGIN -->")[0]
    common = ""; stages = []; miss = []
    for b in re.split(r"(?m)^## ", txt)[1:]:
        head, _, body = b.partition("\n"); hs = head.split()
        if not hs:
            continue
        if hs[0].upper() == "COMMON":
            common, ms = _expand_body(body, mtext, stext); miss += ms
        elif hs[0].upper() == "STAGE":
            kv = dict(x.split("=", 1) for x in hs[2:] if "=" in x)
            text, ms = _expand_body(body, mtext, stext); miss += [f"{hs[1]}:{x}" for x in ms]
            eff = kv.get("effort", EFFORT)
            assert eff in EFFORTS, ("stage effort must be one of", EFFORTS, eff)
            stages.append(dict(name=hs[1], calls=max(6, round(int(kv.get("calls", 40)) * STAGE_SCALE)), blk=max(4, round(int(kv.get("blk", 30)) * STAGE_SCALE)),
                               effort=eff, check=kv.get("check", "none"), retry=int(kv.get("retry", 1)), text=text))
    assert stages, f"no '## STAGE <name>' sections in {path}"
    return common, stages, miss


def _targets_of(prompt):
    try:
        return float(re.search(r"-> target <= ([0-9]+\.[0-9]+)", prompt).group(1)), float(re.search(r"b\. hole <= ([0-9]+\.[0-9]+)", prompt).group(1))
    except Exception:
        return None, None


def _sil_mean(t):
    m = re.search(r"MEAN\s+sky_iou ([0-9.]+)\s+over_sky ([0-9.]+)%\s+missing ([0-9.]+)%", t or "")
    return tuple(float(x) for x in m.groups()) if m else None


def ds_runner(work, prompt, run, tag, resume=None, timeout=MAX_WALL, **kw):
    """drop-in for run_dual.agent_runner. resume = path of a saved conversation (continue it with `prompt` as a new user turn).
    r5: LC_STAGED=1 -> staged session (see the module comment); a resume call (driver 'Not finished yet') continues the last stage unstaged."""
    work = Path(work); run = Path(run); t0 = time.time()
    SUB = kw.get("_sub")   # r6 h: this call is one parallel branch (dict from run_parallel) - never the final stage, no finish
    MAINW = Path(SUB["main_work"]).resolve() if SUB else work.resolve()
    if os.environ.get("LC_SANDBOX") == "setpriv":
        _require_netns()
    if os.environ.get("LC_SANDBOX") == "setpriv" and R6_ISO:
        if SUB:
            register_sandbox(work, uid=SUB["uid"], branch=True)
        else:
            register_sandbox(work)
    evp0 = run / f"events_{tag}.jsonl"
    if evp0.exists() and (not resume or ((run / f"prompt_{tag}.txt").exists() and (run / f"prompt_{tag}.txt").read_text() == prompt)):
        ev = [json.loads(l) for l in open(evp0)]
        end = [e for e in ev if e["type"] == "end"]
        if end:
            e = end[-1]; R = [x for x in ev if x["type"] == "response"]; T = [x for x in ev if x["type"] == "tool"]
            last = next((x.get("content") for x in reversed(R) if x.get("content")), "") or ""
            fin = [x for x in T if x["name"] == "finish"]
            if fin and isinstance(fin[-1].get("args"), dict):
                last = fin[-1]["args"].get("summary", last)
            st0 = next(x for x in ev if x["type"] == "start")
            print(f"[ds] {tag}: reusing the finished session in {evp0.name} (no API calls)", flush=True)
            return dict(tag=tag, thread=str(run / "conversation.json"), usage=e["usage"], secs=round(ev[-1]["t"] - st0["t"]), n_commands=sum(1 for x in T if x["name"] in ("bash", "blk")),
                        n_turns=e["calls"], rc=0 if e["finished"] else 1, stopped=e["why"], last_message=last, stderr=e["why"] or "", cmd=f"{MODEL} effort={EFFORT}",
                        cost_cny=e["cost_cny"], balance=[st0.get("balance"), e.get("balance")], n_blk_tool=sum(1 for x in T if x["name"] == "blk"), model=MODEL, effort=EFFORT,
                        reused_after_driver_crash=True), ""
    (run / f"prompt_{tag}.txt").write_text(prompt)
    evp = run / f"events_{tag}.jsonl"; fe = open(evp, "a")
    def log(d):
        d["t"] = round(time.time(), 2)
        if SUB:
            d["branch"] = SUB["name"]
        fe.write(json.dumps(d, ensure_ascii=False) + "\n"); fe.flush()
    convp = run / (f"conversation_{tag}.json" if SUB else "conversation.json")

    def inside(p):   # a branch may also show images / read files of the main work dir (.blk, blk_out, newlabels are links to it)
        try:
            return _inside(work, p)
        except ValueError:
            if SUB:
                q = (work / p).resolve(); q.relative_to(MAINW); return q
            raise
    mtext = METHOD.read_text().split("<!-- CHANGELOG_BEGIN -->")[0].rstrip(); stext = SNIPS.read_text()
    staged = STAGED and not (resume and Path(resume).exists())
    R5N = r5_notes(staged)
    system = HARNESS + mtext + "\n\n========== SNIPPETS.md (code appendix of METHOD.md) ==========\n" + stext + R5N
    ST = dict(i=0, c0=0, b0=0, grace=None, retries=0, extra_c=0, extra_b=0, hist=[], effort=EFFORT)
    if staged:
        common, STAGES, smiss = parse_stages(STAGES_FILE, mtext, stext)
        tg_err, tg_hole = _targets_of(prompt)
        if SUB:   # r6 h: a branch runs only its own stage(s)
            STAGES_ALL = STAGES; STAGES = [x for x in STAGES if x["name"] in SUB["stages"]]
    PAR = dict(on=False, idx=[], done=False)
    if staged and not SUB and R6_PARALLEL:
        _ix = [next((j for j, x in enumerate(STAGES) if x["name"] == n), None) for n in R6_PARALLEL]
        if None not in _ix and len(_ix) >= 2 and sorted(_ix) == list(range(min(_ix), min(_ix) + len(_ix))) and max(_ix) < len(STAGES) - 1 \
                and all(n in PAR_CATS for n in R6_PARALLEL):
            PAR.update(on=True, idx=sorted(_ix))
        else:
            print(f"[ds] {tag}: LC_PARALLEL={R6_PARALLEL} ignored (stages must exist, be consecutive, not final, and be in {sorted(PAR_CATS)})", flush=True)
    TOOLS_S = TOOLS[:-1] + [STAGE_DONE_TOOL]   # non-final stage: stage_done instead of finish
    if not staged:
        tg_err, tg_hole = _targets_of(prompt)   # r6: run_check (qualified.json) is also used unstaged

    def stage_msgs(i, handoff=""):
        S = STAGES[i]; SL = STAGES_ALL if SUB else STAGES; n = len(SL)   # r6 h: a branch shows the whole stage list
        i = next(j for j, x in enumerate(SL) if x["name"] == S["name"])
        later = ", ".join(s["name"] for s in SL[i + 1:]) or "none (this is the final stage)"
        sysm = (HARNESS_STAGED + "\n========== COMMON RULES (all stages) ==========\n" + common + R5N +
                f"\n\n========== CURRENT STAGE {i + 1}/{n}: {S['name']} ==========\n" + S["text"])
        (run / (f"system_prompt_br_{S['name']}.txt" if SUB else f"system_prompt_s{i + 1}_{S['name']}.txt")).write_text(sysm)
        blk_line = (f"budget for this stage: {S['calls']} model calls, {S['blk']} blk calls; automatic check at the end: {S['check']}.\n"
                    f"Your work directory (the cwd of every bash call; all files of the earlier stages are there) is {work.resolve()} - use relative paths.")
        um = (prompt + f"\n\n==================== CURRENT STAGE {i + 1}/{n}: {S['name']} ====================\n"
              f"Stages: " + " -> ".join(("[" + s["name"] + "]") if j == i else s["name"] for j, s in enumerate(SL)) + f". Later stages: {later}.\n"
              + blk_line + "\n" + ("Call finish when the delivery is complete (final checks on the delivered scene.json, NOTES.md, decisions.jsonl)."
                                   if i == n - 1 and not SUB else "Call stage_done(summary) when this stage's goal is met.")
              + (("\n\n" + SUB["note"]) if SUB else "")
              + ("\n\n" + handoff if handoff else "\n(First stage: start by reading the inputs as the stage text says.)"))
        return [{"role": "system", "content": sysm}, {"role": "user", "content": um}]

    if resume and Path(resume).exists():
        msgs = json.load(open(resume))
        for m in msgs:
            if isinstance(m.get("content"), list):
                m["content"] = [c if c.get("type") == "text" else {"type": "text", "text": f"[image {c.get('path', '')} omitted]"} for c in m["content"]]
        msgs.append({"role": "user", "content": os.environ.get("LC_RESUME_NOTE") or prompt})   # infra resume: a short note instead of the whole TASK again
    elif staged:
        msgs = stage_msgs(0, SUB["handoff"] if SUB else ""); ST["effort"] = STAGES[0]["effort"]
        (run / (f"system_prompt_{tag}.txt" if SUB else "system_prompt.txt")).write_text(msgs[0]["content"])
    else:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        (run / "system_prompt.txt").write_text(system)
    b0 = balance(); log(dict(type="start", model=MODEL, effort=EFFORT, balance=b0, peak=peak(), method=METHOD.name, snippets=SNIPS.name, max_cny=MAX_CNY,
                             staged=staged, stages=([dict({k: v for k, v in s.items() if k != "text"}, chars=len(s["text"])) for s in STAGES] if staged else None),
                             stages_file=(STAGES_FILE.name if staged else None), stages_missing_refs=(smiss if staged else None),
                             r5=dict(blind=R5_BLIND, round=R5_ROUND, walk=R5_WALK, adv=R5_ADV, env=R5_ENV, reseat=R5_RESEAT, libapi=R5_LIBAPI, frag=R4_FRAG,
                                     alarms=R4_ALARMS, template=(TEMPLATE.name if staged else None)), system_chars=len(msgs[0]["content"]),
                             r6=dict(isolate=R6_ISO, uid=(_UIDS.get(str(work.resolve())) or [None])[0], evidence=R6_EVID, qualified=R6_QUAL, round_focus=R6_RFOCUS,
                                     reserve=(R6_NONFINAL_BLK, R6_FMIN_BLK, R6_FMIN_CALLS) if R6_RESERVE else None, sweep=(SWEEP_WARN, SWEEP_WRAP, SWEEP_STOP),
                                     sweep_hypo=R6_SWEEP, dedup=R6_DEDUP, slab=((R6_SLAB, R6_SLAB_MAX) if R6_SLAB else None), dyn=((R6_DYN, R6_DYN_MAX) if R6_DYN else None), gcover=R6_GCOVER, bldvol=((R8_BLDVOL_THR, R8_BLDVOL_MAX) if R8_BLDVOL else None), winev=(R8_WINEV_MAX if R8_WINEV else None), parallel=(PAR["idx"] if PAR["on"] else None),
                                     sub=({k: v for k, v in SUB.items() if k not in ("handoff", "note")} if SUB else None))))
    if staged:
        log(dict(type="stage_start", i=1, name=STAGES[0]["name"], effort=STAGES[0]["effort"], calls=STAGES[0]["calls"], blk=STAGES[0]["blk"], check=STAGES[0]["check"],
                 at_call=SUB["ncall0"] if SUB else 0))
    U = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0, reasoning_output_tokens=0); cost = 0.0; cost_off = 0.0
    ncall = ncmd = nblk = 0; last = ""; why = None; grace = None; finished = False; wrapped = False
    if SUB:   # a branch counts on from the main session's totals (its own limits are SUB calls_end / cny_end / blk_end)
        ncall = SUB["ncall0"]; cost = SUB["cost0"]
    snapd = work / ".ds_snap"; snapd.mkdir(exist_ok=True); snaps = []; last_m = last_ad = ""; last_status = 0; n_compact = 0; last_pt = 0
    prev_pt = 0; just_compacted = False   # V3-2
    SW = dict(best_np=-1, best_err=9.9, streak=0, warned=False, wrapped=False, stopped=False, log=[])   # V3-3

    def save_conv(path=None):
        slim = []
        for m in msgs:
            if isinstance(m.get("content"), list):
                m = dict(m, content=[c if c.get("type") == "text" else {"type": "image", "path": c.get("_path", "?")} for c in m["content"]])
            slim.append(m)
        (path or convp).write_text(json.dumps(slim, ensure_ascii=False, indent=0))

    def note_blk(cmdline, out):
        nonlocal last_m, last_ad
        if " metrics" in f" {cmdline}" and (work / "scene.json").exists():
            m = _RE_M.search(out)
            if m:
                k = len(snaps) + 1; sp = snapd / f"m{k:03d}.json"; shutil.copy2(work / "scene.json", sp)
                ln = [l for l in out.splitlines() if "err_c" in l]; last_m = (ln[0] if ln else m.group(0))[:300]
                items = _ad_items(out); npass = sum(v == "PASS" for v in items.values()); e_ = float(m.group(1))
                snaps.append(dict(k=k, path=f".ds_snap/{sp.name}", err_c=float(m.group(1)), hole=float(m.group(2)), call=ncall, npass=(npass if items else None)))
                prog = (items and npass > SW["best_np"]) or e_ < 0.99 * SW["best_err"]
                if items: SW["best_np"] = max(SW["best_np"], npass)
                SW["best_err"] = min(SW["best_err"], e_); SW["streak"] = 0 if prog else SW["streak"] + 1
                SW["log"].append(dict(call=ncall, err_c=e_, npass=npass, progress=bool(prog), streak=SW["streak"]))   # V3-3
                adl = [l for l in out.splitlines() if l.strip().startswith("AD")]
                if adl:
                    last_ad = adl[0][:400]
                if R6_RFOCUS:   # r6 d: "changed since the last round / metrics" is measured from here
                    R6["rsnap"] = _obj_index(work / "scene.json") or R6["rsnap"]
        if re.search(r"(^|\s)ad\s", f" {cmdline} "):
            adl = [l for l in out.splitlines() if "AD" in l and ("PASS" in l or "FAIL" in l)]
            if adl:
                last_ad = adl[-1][:400]

    def stage_line():
        if not staged:
            return ""
        S = STAGES[ST["i"]]
        return (f"STAGE {ST['i'] + 1}/{len(STAGES)} {S['name']}: model calls {ncall - ST['c0']}/{S['calls'] + ST['extra_c']}, "
                f"blk calls {ncmd_blk[0] - ST['b0']}/{S['blk'] + ST['extra_b']}.\n")

    def status_msg(extra=""):
        best = min(snaps, key=lambda s: (s["err_c"], s["hole"])) if snaps else None
        s = (f"[STATUS after {ncall} model calls] blk calls used about {ncmd_blk[0]}/{BLK_TOTAL}"
             + (f" (stages before the final one may use up to {R6_NONFINAL_BLK}; a round counts 5)" if R6_RESERVE and staged else "") + ", "
             f"budget used ¥{cost:.2f} of the ¥{MAX_CNY:g} cap for this scene ({cost / MAX_CNY * 100:.0f}%), metrics runs without progress in a row {SW['streak']}, summed prompt {U['input_tokens'] / 1e6:.1f} M tokens, "
             f"elapsed {(time.time() - t0) / 60:.0f} min.\n" + stage_line() +
             f"latest blk metrics: {last_m or 'n/a'}\nlatest blk ad: {last_ad or 'n/a'}\n"
             + (f"snapshots: {len(snaps)}; lowest err_c so far {best['err_c']:.4f} (hole {best['hole']:.4f}; AD not recorded per snapshot) = {best['path']}; latest = {snaps[-1]['path']} "
                f"(err_c {snaps[-1]['err_c']:.4f}, hole {snaps[-1]['hole']:.4f}).\n" if best else "")
             + extra + "Keep PLAN.md current. Continue.")
        return s
    ncmd_blk = [SUB["blk0"] if SUB else 0]
    R6 = dict(mcache=None, adcache=None, rsnap=(_obj_index(work / "scene.json") if R6_RFOCUS else None), wrap_call=None, sub_done=False,
              floor_c0=None, dedup_hits=0, focus_rounds=0)
    if SUB:   # the branch's stage budget counts from the fork, not from call 0
        ST["c0"], ST["b0"] = ncall, ncmd_blk[0]; last_status = ncall

    # ---------------- r5 harness-fix state + helpers (all inert unless the LC_* switch is on)
    KF = _key_frames(work)
    R5 = dict(viewed=True, n_metrics=0, blind_refusals=0, sig=_scene_sig(work), last_change=0, walk_frames=set(), walk_m=False, walk_ad=False,
              walk_rejects=0, adv=0, rendered={}, n_round=0, reseat_hints=0)

    def r5_after_tool(fn, cmd, out):
        """bookkeeping after each tool call: views, scene.json changes (walk reset + ground-change hint), metrics / ad on scene.json."""
        hint = ""
        if fn in ("view_image", "view_images"):
            R5["viewed"] = True
        elif cmd is not None and fn in ("bash", "blk"):
            c_ = cmd if fn == "bash" else "./blk " + cmd
            pv = [m.start() for m in re.finditer(r"(?:^|[\s;&|(])(?:\./)?blk\s+view\b", c_)]
            pm = [m.start() for m in re.finditer(r"(?:^|[\s;&|(])(?:\./)?blk\s+metrics\b", c_)]
            if fn == "blk" and cmd.startswith("round"):
                pm, pv = [0], [1]
            if pm and out and "err_c" in out:
                R5["n_metrics"] += len(pm)
            if pm or pv:
                R5["viewed"] = bool(pv) and (not pm or max(pv) > max(pm)) if pm else True
        if fn in ("bash", "write_file", "blk"):
            sig = _scene_sig(work)
            if sig[0] != R5["sig"][0]:
                R5["last_change"] = ncall; R5["walk_frames"] = set(); R5["walk_m"] = R5["walk_ad"] = False
                if R5_RESEAT and sig[1] and R5["sig"][1] and sig[1][0] != R5["sig"][1][0]:
                    R5["reseat_hints"] += 1
                    hint = (f"\n[harness] the GROUND changed in this step ({sig[1][1]} road / sidewalk / terrain / curb objects now, "
                            f"{R5['sig'][1][1]} before). Paint, trees, poles, walls and static objects stand on it: re-seat the paint "
                            "(PA.reseat_paint(paint, GR.Surface(ground_objects)) or your own draping code, SNIPPETS F14) and re-anchor trees / "
                            "poles / static objects (TR.reanchor_trees / MI.reground, SNIPPETS F6b) onto the NEW surface before the next metrics "
                            "run; people keep their boxes (change the ground under them, not the person).")
                R5["sig"] = sig
        if cmd is not None and out:
            views = re.findall(r"(?:^|[\s;&|(])(?:\./)?blk\s+view\s+(\S+)", cmd) if fn == "bash" else ([cmd.split()[1]] if cmd.startswith("view") and len(cmd.split()) > 1 else [])
            frames = [int(x) for x in re.findall(r"(?m)^frame (\d+) \(", out)]
            for f in frames:
                R5["rendered"][f] = ncall
            if frames and views and all(v.strip("'\"") in ("scene.json", "./scene.json") for v in views):
                R5["walk_frames"].update(frames)
            for what in ("metrics", "ad"):
                tg = re.findall(r"(?:^|[\s;&|(])(?:\./)?blk\s+%s\s+(\S+)" % what, cmd) if fn == "bash" else ([cmd.split()[1]] if cmd.startswith(what + " ") else [])
                if tg and all(v.strip("'\"") in ("scene.json", "./scene.json") for v in tg) and ("err_c" in out if what == "metrics" else "AD (" in out):
                    R5["walk_m" if what == "metrics" else "walk_ad"] = True
        return hint

    def r5_blind_refuse(cmd):
        """D1 gate: text of the refusal, or None (metrics allowed). cmd = blk args or a bash command."""
        if not R5_BLIND:
            return None
        c0 = cmd.split("<<")[0]   # r5int fix: text after a heredoc start (python strings mentioning './blk metrics') is not a command
        has_m = re.search(r"(?:^|[;&|(]|&&|\s)\./blk\s+metrics\b", c0) or cmd.strip().startswith("metrics")
        if not has_m:
            return None
        if R5["n_metrics"] == 0 or R5["viewed"] or re.search(r"blk\s+view\b", cmd.split("metrics")[0]):
            return None
        R5["blind_refusals"] += 1
        log(dict(type="r5_blind_refuse", n=ncall, cmd=cmd[:300], refusals=R5["blind_refusals"]))
        return ("REFUSED by the harness (look-before-measure rule): you have not looked at any render since the previous `./blk metrics`. "
                "Look at what your last edit did first - `./blk view scene.json <frame>` of 2-3 frames where you changed things (or the blk tool "
                + ("`round scene.json f1 f2 f3`, which does metrics + ad + 3 views in one call" if R5_ROUND else "view") +
                "), write one line in PLAN.md 'saw X -> next Y', then measure. Nothing was run; no blk call was spent.")

    def r5_round(args):
        """blk `round <scene> [frames]` -> (text, images)."""
        a = args.split()[1:]; sc_ = a[0] if a else "scene.json"; fr = [int(x) for x in a[1:4] if x.lstrip("-").isdigit()]
        focus = ""; ids_f = None
        if R6_RFOCUS:   # r6 d: frames that show the objects changed since the last round / metrics
            try:
                now = _obj_index(work / sc_) or {}; old = R6["rsnap"] or {}
                add = [k_ for k_ in now if k_ not in old]; mod = [k_ for k_ in now if k_ in old and now[k_][0] != old[k_][0]]
                dele = [k_ for k_ in old if k_ not in now]
                ch = {k_: now[k_][1] for k_ in add + mod}; ch.update({k_: old[k_][1] for k_ in dele})
                tagk = {**{k_: "+" for k_ in add}, **{k_: "~" for k_ in mod}, **{k_: "-" for k_ in dele}}
                catk = {**{k_: old[k_][2] for k_ in dele}, **{k_: now[k_][2] for k_ in add + mod}}
                gnd = lambda x: str(catk.get(x, "")).lower() in GROUND_CATS or str(catk.get(x, "")).lower() in ("marking", "crosswalk", "lane", "paint")
                srt = lambda L: sorted(L, key=lambda x: (gnd(x), x))   # objects before ground / paint pieces in the lists
                pool = KF or [0]; vis = _visible_map(work, pool, ch) if ch else {}
                if not fr and any(vis.values()):
                    cov = set(); fr = []
                    for _ in range(min(3, len(pool))):
                        wt = lambda X: sum(0.05 if gnd(x) else 1.0 for x in X)   # ground / paint pieces count 1/20 of an object
                        f_ = max((f for f in pool if f not in fr), key=lambda f: (wt(set(vis.get(f, [])) - cov), wt(vis.get(f, [])), -R5["rendered"].get(f, -1)))
                        fr.append(f_); cov |= set(vis.get(f_, []))
                    ids_f = fr[0]; fr.sort(); R6["focus_rounds"] += 1
                if ch:
                    seen = set(x for f in pool for x in vis.get(f, []))
                    L_ = [f"changes since the last round / metrics run: {len(add)} added (+), {len(mod)} changed (~), {len(dele)} deleted (-) objects."]
                    for f in (fr or []):
                        v = srt(vis.get(f) or _visible_map(work, [f], ch).get(f, []))
                        L_.append(f"  frame {f}{' (--ids view)' if f == ids_f else ''}: {len(v)} changed objects in view "
                                  f"({sum(1 for x in v if not gnd(x))} not ground / paint): "
                                  + ", ".join(tagk[x] + x.split('#')[0] + f"({catk.get(x, '?')})" for x in v[:30]) + (" ..." if len(v) > 30 else ""))
                    nv = srt([x for x in ch if x not in seen])
                    if nv:
                        L_.append(f"  not in any key frame ({len(nv)}): " + ", ".join(tagk[x] + x.split('#')[0] for x in nv[:20]) + (" ..." if len(nv) > 20 else ""))
                    focus = "\n".join(L_) + "\n"
                else:
                    focus = "no object changed since the last round / metrics run.\n"
            except Exception as e:
                focus = f"(changed-object frame choice unavailable: {type(e).__name__}: {e})\n"
        if not fr:
            pool = KF or [0]
            fr = sorted(pool, key=lambda f: (R5["rendered"].get(f, -1), abs(f - pool[len(pool) // 2])))[:3]; fr.sort()
        R5["n_round"] += 1; k = R5["n_round"]; (work / "rounds").mkdir(exist_ok=True)
        cmd = (f"./blk metrics {sc_} && ./blk ad {sc_} && " + " && ".join(f"./blk view {sc_} {f}{' --ids' if f == ids_f else ''} -o rounds/r{k:02d}_f{f:04d}{'_ids' if f == ids_f else ''}.png" for f in fr))
        out, rc, secs = _sandbox(work, cmd, 1800)
        ncmd_blk[0] += max(5, 2 + len(fr)) if R6_RESERVE else 2 + len(fr)
        if R6_DEDUP and sc_ in ("scene.json", "./scene.json") and rc == 0:
            sig_ = _scene_sig(work)[0]; R6["mcache"] = (sig_, out); R6["adcache"] = (sig_, out)
        return (f"[round {k}: {sc_} metrics + ad + views of frames {fr}; exit {rc}, {secs}s]\n" + focus + _trunc(out)), cmd, out

    def r5_best_snapshot():
        cands = [s for s in snaps]
        if not cands:
            return None
        return min(cands, key=lambda s: (-(s.get("npass") if s.get("npass") is not None else -1), s["err_c"], s["hole"]))

    def r5_rollback():
        """roll scene.json back to the best snapshot when it is clearly better than the latest one -> text."""
        b = r5_best_snapshot()
        if not b or not snaps:
            return "no snapshots yet - scene.json kept."
        L_ = snaps[-1]
        better = ((b.get("npass") or -1) > (L_.get("npass") or -1)) or (b["err_c"] < 0.99 * L_["err_c"] and (b.get("npass") or -1) >= (L_.get("npass") or -1))
        if not better or b is L_:
            return f"the latest snapshot {L_['path']} (err_c {L_['err_c']:.4f}, AD pass {L_.get('npass')}) is the best one - scene.json kept as it is."
        bk = snapd / f"pre_rollback_{R5['adv'] + 1}.json"
        shutil.copy2(work / "scene.json", bk); shutil.copy2(work / b["path"], work / "scene.json")
        R5["sig"] = _scene_sig(work); R5["last_change"] = ncall; R5["walk_frames"] = set(); R5["walk_m"] = R5["walk_ad"] = False
        log(dict(type="r5_rollback", n=ncall, to=b["path"], err_c=b["err_c"], npass=b.get("npass"), from_err_c=L_["err_c"], from_npass=L_.get("npass"), backup=str(bk.name)))
        return (f"scene.json was ROLLED BACK to {b['path']} (err_c {b['err_c']:.4f}, hole {b['hole']:.4f}, AD pass {b.get('npass')}); the version "
                f"you had (err_c {L_['err_c']:.4f}, AD pass {L_.get('npass')}) is saved as .ds_snap/{bk.name}. Note: shape work done after "
                f"{b['path']} is in that backup - re-apply only the evidence-backed parts with a short script if needed.")

    def r5_walk_missing():
        miss = [f for f in KF if f not in R5["walk_frames"]]
        why = []
        if miss:
            why.append(f"{len(miss)} of {len(KF)} key frames not rendered from the delivered scene.json since its last change (call {R5['last_change']}): {miss}")
        if not R5["walk_m"]:
            why.append("no `./blk metrics scene.json` since the last change")
        if not R5["walk_ad"]:
            why.append("no `./blk ad scene.json` since the last change")
        return why

    # ---------------- r5 staged helpers
    def run_check(spec):
        """harness-side stage check -> (ok, text, info). blk calls made here count against the budget."""
        toks = [t for t in spec.split("+") if t and t != "none"]
        if "final" in toks:
            toks = [t for t in toks if t != "final"] + ["metrics", "ad:abcdef", "gate", "frag", "sil", "eave", "objalarm"] + (["slab"] if R6_SLAB else []) + (["dyn"] if R6_DYN else []) + (["gcover"] if R6_GCOVER else []) + (["bldvol"] if R8_BLDVOL else []) + (["winev"] if R8_WINEV else [])
        seen = set(); toks = [t for t in toks if not (t in seen or seen.add(t))]
        ok = True; txt = []; info = {}
        need_m = "metrics" in toks or "gate" in toks; need_ad = any(t.startswith("ad") for t in toks)
        mo = ado = ""
        sig_ = _scene_sig(work)[0] if R6_DEDUP else None
        if need_m:
            if R6_DEDUP and R6["mcache"] and R6["mcache"][0] == sig_ and _RE_M.search(R6["mcache"][1] or ""):   # r6 g
                mo = R6["mcache"][1]; R6["dedup_hits"] += 1; reuse = " (reused: scene.json unchanged since this run - no blk call)"
            else:
                mo, rc, _ = _sandbox(work, "./blk metrics scene.json", 1000); ncmd_blk[0] += 1; note_blk("metrics scene.json", mo); reuse = ""
                if R6_DEDUP and _RE_M.search(mo):
                    R6["mcache"] = (sig_, mo)
            m = _RE_M.search(mo); info["err_c"], info["hole"] = (float(m.group(1)), float(m.group(2))) if m else (None, None)
            R5["walk_m"] = R5["walk_m"] or bool(m)
            txt.append("$ ./blk metrics scene.json" + reuse + "\n" + "\n".join(l for l in mo.splitlines() if not l.startswith("image:"))[-1500:])
        if need_ad:
            if R6_DEDUP and R6["adcache"] and R6["adcache"][0] == sig_ and _ad_items(R6["adcache"][1]):   # r6 g
                ado = R6["adcache"][1]; R6["dedup_hits"] += 1; reuse = " (reused: scene.json unchanged since this run - no blk call)"
            else:
                ado, rc, _ = _sandbox(work, "./blk ad scene.json", 1000); ncmd_blk[0] += 1; note_blk("ad scene.json", ado); reuse = ""
                if R6_DEDUP and _ad_items(ado):
                    R6["adcache"] = (sig_, ado)
            items = _ad_items(ado); info["ad"] = items; R5["walk_ad"] = R5["walk_ad"] or bool(items)
            txt.append("$ ./blk ad scene.json" + reuse + "\n" + "\n".join(l for l in ado.splitlines() if l.startswith("AD") or " -> " in l)[-1800:])
        for t in toks:
            if t.startswith("ad:"):
                bad = [c for c in t[3:] if info.get("ad", {}).get(c) != "PASS"]
                if bad:
                    ok = False; txt.append(f"CHECK FAIL: AD items {','.join(bad)} not PASS (required in this stage: {t[3:]})")
            elif t == "gate":
                e_, h_ = info.get("err_c"), info.get("hole")
                if tg_err is None or e_ is None:
                    txt.append("gate: targets or metrics not parsed - skipped")
                else:
                    info["gate"] = dict(err_c=e_ <= tg_err, hole=h_ <= tg_hole)
                    if not (e_ <= tg_err and h_ <= tg_hole):
                        ok = False; txt.append(f"CHECK FAIL: gate err_c {e_:.4f} (target <= {tg_err}) hole {h_:.4f} (target <= {tg_hole})")
            elif t == "frag" and (work / "sil_check.py").exists():
                fo, _, _ = _sandbox(work, "python sil_check.py frag scene.json", 300)
                m = _FRAG_RE.search(fo); nf = int(m.group(1)) if m else 0; info["frag"] = nf
                if nf:
                    ok = False; txt.append(f"CHECK FAIL: {nf} fragments (referee definition)\n" + fo[-1500:])
            elif t == "sil" and (work / "sil_check.py").exists():
                a, _, _ = _sandbox(work, "python sil_check.py check scene.json | tail -n 2", 600)
                b, _, _ = _sandbox(work, "python sil_check.py check scene_auto.json | tail -n 2", 600)
                ma, mb = _sil_mean(a), _sil_mean(b); info["sil"] = dict(now=ma, start=mb, night="NIGHT" in a)
                if ma and mb and "NIGHT" not in a:
                    pre = EVID_TAG + ": " if R6_EVID else "CHECK FAIL: "   # r6 b: silhouette = evidence only
                    if ma[1] > mb[1] + 1.0:
                        ok = ok and R6_EVID; txt.append(pre + f"over_sky {ma[1]:.2f}% vs start {mb[1]:.2f}% (blocks / crowns in the photo sky)")
                    if ma[2] > mb[2] + 1.0:
                        ok = ok and R6_EVID; txt.append(pre + f"missing {ma[2]:.2f}% vs start {mb[2]:.2f}% (photo structure left empty)")
                txt.append("$ python sil_check.py check (MEAN): now " + str(ma) + " start " + str(mb))
            elif t in ("eave", "objalarm"):
                f = "eave_check.py" if t == "eave" else "obj_alarm.py"
                if not (work / f).exists():
                    txt.append(f"{t}: {f} not in the work dir - skipped"); continue
                c = "python eave_check.py audit scene.json" if t == "eave" else "python obj_alarm.py scene.json"
                o, _, _ = _sandbox(work, c, 600); un = [int(x) for x in re.findall(r"UNRESOLVED (\d+)", o)]; info[t] = sum(un) if un else None
                if un and sum(un) and R6_EVID:   # r6 b: alarms = evidence, never a pass condition
                    txt.append(f"{EVID_TAG}: {sum(un)} {t} alarms\n$ {c}\n" + o.strip()[-3000:])
                elif un and sum(un):
                    ok = False; txt.append(f"CHECK FAIL: {sum(un)} unresolved {t} alarms\n$ {c}\n" + o.strip()[-3000:])
                else:
                    txt.append(f"$ {c}: " + (o.strip().splitlines()[-1] if o.strip() else "no output"))
            elif t == "slab":   # v6 slab fix: no building blades
                if not (work / "slab_check.py").exists():
                    info["slab"] = "skipped"; txt.append("slab: slab_check.py not in the work dir - skipped"); continue
                so, _, _ = _sandbox(work, "python slab_check.py scene.json", 300)
                ns = _slab_count(so); info["slab"] = ns
                if ns:
                    ok = False; txt.append(f"CHECK FAIL: {ns} building blades (python slab_check.py scene.json: SLABS {ns})\n" + so.strip()[-2500:] + "\n" + SLAB_FIX)
                else:
                    txt.append(f"$ python slab_check.py scene.json: SLABS {ns}")
            elif t == "dyn":   # v6 dyn guard: no vehicles / people added or deleted vs the start
                if not (work / "dyn_check.py").exists():
                    info["dyn"] = "skipped"; txt.append("dyn: dyn_check.py not in the work dir - skipped"); continue
                so, _, _ = _sandbox(work, DYN_CMD, 300)
                nd = _dyn_count(so); info["dyn"] = nd
                if nd:
                    ok = False; txt.append(f"CHECK FAIL: {nd} vehicles / people added or deleted ({DYN_CMD}: DYN_DIFF {nd})\n" + so.strip()[-2500:] + "\n" + DYN_FIX)
                else:
                    txt.append(f"$ {DYN_CMD}: DYN_DIFF {nd}")
            elif t == "gcover":   # R7G: ground cover within 60 / 100 m of the camera path
                if not (work / "ground_cover.py").exists():
                    info["gcover"] = "skipped"; txt.append("gcover: ground_cover.py not in the work dir - skipped"); continue
                so, _, _ = _sandbox(work, GCOVER_CMD, 600)
                mg = _GCOVER_RE.findall(so or ""); mv = _GCOVER_VAL.findall(so or "")
                info["gcover"] = [float(x) for x in mv[-1]] if mv else None
                if mg and mg[-1] == "FAIL":
                    ok = False; txt.append(f"CHECK FAIL: ground cover around the camera path below the threshold ({GCOVER_CMD})\n" + so.strip()[-2500:])
                else:
                    txt.append(f"$ {GCOVER_CMD}: " + "\n".join(so.strip().splitlines()[-2:]))
            elif t == "bldvol":   # v8 (R8V): every building one closed volume
                if not (work / "bld_vol_check.py").exists():
                    info["bldvol"] = "skipped"; txt.append("bldvol: bld_vol_check.py not in the work dir - skipped"); continue
                so, _, _ = _sandbox(work, BV_CMD, 600)
                nb = _bv_count(so); info["bldvol"] = nb
                if nb is not None and nb > R8_BLDVOL_THR:
                    ok = False; txt.append(f"CHECK FAIL: {nb} thin building facades not closed into a volume ({BV_CMD}: THIN_NEAR {nb}, allowed {R8_BLDVOL_THR})\n" + so.strip()[-2500:] + "\n" + BV_FIX)
                else:
                    txt.append(f"$ {BV_CMD}: THIN_NEAR {nb}")
            elif t == "winev":   # v8 (R8V2): windows only on observed cells
                if not (work / "win_evidence.py").exists():
                    info["winev"] = "skipped"; txt.append("winev: win_evidence.py not in the work dir - skipped"); continue
                so, _, _ = _sandbox(work, WV_CMD, 600)
                nw = _wv_count(so); info["winev"] = nw
                if nw:
                    ok = False; txt.append(f"CHECK FAIL: {nw} window panels not on an observed cell ({WV_CMD}: WIN_UNBACKED {nw})\n" + so.strip()[-2500:] + "\n" + WV_FIX)
                else:
                    txt.append(f"$ {WV_CMD}: WIN_UNBACKED {nw}")
            elif t in ("r12pick", "r12postad"):   # a candidate / post version was adopted (or a written r12_reject)
                adl = work / "tmpl" / "r12" / "adopted.jsonl"
                names = [json.loads(l).get("name", "") for l in adl.read_text().splitlines() if l.strip()] if adl.exists() else []
                dec = (work / "decisions.jsonl").read_text(errors="replace") if (work / "decisions.jsonl").exists() else ""
                hit = [n for n in names if (n.startswith("post/") if t == "r12postad" else not n.startswith("post/") and n != "clip")]
                info[t] = hit[-1] if hit else None
                if info[t] and t == "r12postad":   # the delivered scene must still be the adopted post version (R12A: adopted, then reverted)
                    try:
                        _pp = work / "tmpl" / "r12" / "post" / ("_prep/ty" if info[t] == "post/ty" else info[t].split("/", 1)[1]) / "scene.json"
                        _ia = {o.get("id") for o in json.loads(_pp.read_text())["objects"]}
                        _ib = {o.get("id") for o in json.loads((work / "scene.json").read_text())["objects"]}
                        _fr = len(_ia & _ib) / max(1, len(_ia))
                        if _fr < 0.8:
                            txt.append(f"r12postad: scene.json keeps only {_fr:.0%} of the object ids of the adopted {info[t]} - the post was reverted"); info[t] = None
                    except Exception as _e:
                        txt.append(f"r12postad: could not compare with the adopted post ({_e!r})")
                if not info[t] and "r12_reject" in dec:
                    info[t] = "r12_reject"
                if not info[t]:
                    ok = False
                    txt.append("CHECK FAIL: R12 CANDIDATE DECISION missing: adopt one of the building candidates (`tmpl adopt own|fp3|fp4` - own = your "
                               "buildings after the reference clip chain), or write a decisions.jsonl line containing r12_reject with the frames that show "
                               "why every candidate is wrong." if t == "r12pick" else
                               "CHECK FAIL: R12 POST DECISION missing: the delivered scene.json must be the adopted post version (`tmpl adopt post/<the postab rule "
                               "choice>`, or post/ty when no set is <= ty; small later fixes are fine). The post's many small ground patches are expected "
                               "(the reference does the same) - do not revert it for the object count. Or write a decisions.jsonl line containing "
                               "r12_reject with the frames that show what the post broke.")
                else:
                    txt.append(f"{t}: {info[t]}")
            elif t in ("r12cand", "r12post"):   # r12 (G3)
                r12 = work / "tmpl" / "r12"
                if t == "r12cand":
                    nc = len(list(r12.glob("cand/*/check.json"))); info[t] = nc
                    if nc < 2:
                        ok = False; txt.append(f"CHECK FAIL: R12 CANDIDATE PASS not done ({nc} candidates in tmpl/r12/cand). Do it now: `tmpl begin`, `tmpl cand own`, "
                                               "`tmpl cand fp3`, `tmpl cand fp4`, `tmpl cands`, `tmpl top own,fp3,fp4`, look at 2-3 frames of the best rows, then "
                                               "`tmpl adopt <name>` or keep your own, with the evidence in decisions.jsonl.")
                    else:
                        txt.append(f"r12cand: {nc} candidates built")
                else:
                    npst = len(list(r12.glob("post/*/f16/f16_log.json"))); info[t] = npst
                    if npst < 1:
                        ok = False; txt.append("CHECK FAIL: R12 POST PASS not done. Do it now: `tmpl post`; if it reports anything worse than ty run `tmpl postab`; "
                                               "`tmpl adopt post/<SUB>` (the rule choice, or nothing), then `tmpl check` + `tmpl registry`, then the walk / metrics / ad.")
                    else:
                        txt.append(f"r12post: {npst} post runs")
            elif t == "gtopo":   # r11 B: ground topology + marking types vs YOUR ground_topology.json (v11/gnd_topo.py)
                if not (work / "gnd_topo.py").exists():
                    info["gtopo"] = "skipped"; txt.append("gtopo: gnd_topo.py not in the work dir - skipped"); continue
                so, _, _ = _sandbox(work, GTOPO_CMD, 600)
                mg = re.findall(r"GTOPO_FAIL (\d+)", so or ""); ng = int(mg[-1]) if mg else None; info["gtopo"] = ng
                if ng is None or ng > 0:
                    ok = False; txt.append(f"CHECK FAIL: ground topology / marking types ({GTOPO_CMD}: GTOPO_FAIL {ng})\n" + so.strip()[-3000:])
                else:
                    txt.append(f"$ {GTOPO_CMD}: GTOPO_FAIL 0")
            elif t in ("vegtmpl", "gndchk", "gndtmpl"):   # r11: vegetation templates / ground self-check / tmpl gnd adopted
                if t == "vegtmpl":
                    if not R11_VEGT:
                        info[t] = "skipped"; txt.append("vegtmpl: LC_VEG_TMPL_GATE off - skipped"); continue
                    vb, vi = R11V.check(work); info[t] = vi
                    if vb:
                        ok = False; txt.append(f"CHECK FAIL: {len(vb)} of {vi['veg']} vegetation objects are not template objects:\n" + R11V.text(vb) + "\nNext: " + R11V.RECIPE)
                    else:
                        txt.append(f"vegtmpl: all {vi['veg']} vegetation objects are template objects ({vi['ok_template']} templated, {vi['ok_tool_keep']} kept by a tool rule)")
                    continue
                if not R11_GSC:
                    info[t] = "skipped"; txt.append(f"{t}: LC_GND_SELFCHECK off - skipped"); continue
                fl, gi = R11G.check(str(work / "scene.json"), str(work / "ad_ref" / "adref.json")); fl = [f for f in fl if not f.startswith("G0")]
                info[t] = dict(gi, fails=len(fl))
                if fl:
                    ok = False; txt.append("CHECK FAIL: ground self-check on scene.json (python gnd_selfcheck.py scene.json):\n" + "\n".join("  " + f[:900] for f in fl))
                else:
                    txt.append(f"ground self-check: OK ({json.dumps(gi)})")
                if t == "gndtmpl":
                    _r11_state(work); gids = R11ST.get("gf_ids")
                    if not R11ST.get("gnd_ok") or not R11ST.get("merge_ok"):
                        ok = False; txt.append("CHECK FAIL: the template ground pass is mandatory in this stage: `tmpl begin` -> `tmpl gnd` -> `tmpl merge` (the harness "
                                               "self-checks the merge output) -> `cp scene_tmpl.json scene.json` (no `tmpl gnd` + TMPL_MERGE OK yet)")
                    elif gids:
                        try:
                            cur = {str(o.get("id")) for o in json.load(open(work / "scene.json")).get("objects", [])}
                        except Exception:
                            cur = set()
                        fr = sum(1 for i in gids if i in cur) / len(gids); info[t]["gf_adopted"] = round(fr, 3)
                        if fr < 0.9:
                            ok = False; txt.append(f"CHECK FAIL: only {fr:.0%} of the {len(gids)} gfill_ pieces of your last TMPL_MERGE OK are in scene.json - adopt the merge "
                                                   "(`cp scene_tmpl.json scene.json`) or redo begin -> gnd -> merge on the current ground")
            elif t == "evtable" or t.startswith("evtable:"):   # r6 b: instance correspondence table must be fully decided
                if not (work / "evidence_table.py").exists():
                    info["evtable"] = "skipped"; txt.append("evtable: evidence_table.py not in the work dir - skipped"); continue
                cats = t.split(":", 1)[1] if ":" in t else ""
                c = "python evidence_table.py check scene.json" + (f" --cats {cats}" if cats else "")
                o, rc_, _ = _sandbox(work, c, 600)
                if cats and "EVTABLE" not in o and ("unrecognized" in o or "usage" in o.lower()):   # tool without --cats on check
                    c = "python evidence_table.py check scene.json"; o, rc_, _ = _sandbox(work, c, 600)
                lines = [l for l in o.strip().splitlines() if l.strip()]; lastl = lines[-1] if lines else ""
                mm = re.search(r"UNDECIDED (\d+)", lastl); info["evtable"] = dict(last=lastl[:200], undecided=int(mm.group(1)) if mm else None)
                if not (work / "evidence_decisions.json").exists():
                    ok = False; txt.append(f"CHECK FAIL: evidence_decisions.json missing - build the instance table (`python evidence_table.py table scene.json"
                                           f"{' --cats ' + cats if cats else ''}`) and record a decision for every row "
                                           "({row_id: {decision: keep|add|drop|uncertain, frames: [...], evidence: '...'}})\n$ " + c + "\n" + o.strip()[-1500:])
                elif not mm or int(mm.group(1)) > 0:
                    ok = False; txt.append(f"CHECK FAIL: instance table not fully decided (last line: {lastl[:200] or 'no EVTABLE line'})\n$ {c}\n" + o.strip()[-2500:])
                else:
                    txt.append(f"$ {c}: {lastl}")
        info["ok"] = ok
        return ok, "\n".join(txt), info

    def handoff_text(prev, why_, summary, ctext):
        h = ["==================== HANDOFF FROM THE PREVIOUS STAGES (written by the harness) ===================="]
        for x in ST["hist"]:
            h.append(f"- stage {x['i']} {x['name']}: ended by {x['why']}; check {'PASS' if x.get('ok') else 'FAIL' if x.get('ok') is False else 'n/a'}; "
                     f"summary: {(x.get('summary') or '')[:600]}")
        h.append(f"\nLast stage ({prev}) check output:\n{(ctext or 'n/a')[-3500:]}")
        best = min(snaps, key=lambda s: (s["err_c"], s["hole"])) if snaps else None
        h.append(f"\nlatest blk metrics: {last_m or 'n/a'}\nlatest blk ad: {last_ad or 'n/a'}")
        if best:
            h.append(f"lowest-err_c snapshot {best['path']} (err_c {best['err_c']:.4f}, hole {best['hole']:.4f}); latest {snaps[-1]['path']}.")
        p = work / "PLAN.md"
        if p.exists():
            t = p.read_text(errors="replace"); h.append("\n----- PLAN.md" + (f" (last 6000 of {len(t)} chars)" if len(t) > 6000 else "") + " -----\n" + t[-6000:])
        else:
            h.append("\n(PLAN.md does not exist yet - create it.)")
        d = work / "decisions.jsonl"
        if d.exists():
            L = [l[:500] for l in d.read_text(errors="replace").splitlines() if l.strip()][-8:]
            h.append("\n----- decisions.jsonl (last %d lines) -----\n" % len(L) + "\n".join(L))
        h.append("\nscene.json on disk is the current version (all earlier work is in it). Start this stage by re-reading what you need.")
        return "\n".join(h)

    R12_AUTO = dict(x.split(":", 1) for x in os.environ.get("LC_R12_AUTO", "").split(",") if ":" in x)   # r12b: {stage: cand|postab}
    R12_SEQ = dict(cand=["begin", "cand own", "cand fp3", "cand fp4", "cands", "top own,fp3,fp4", "ruleadopt cand"], postab=["postab", "ruleadopt post"])   # r12c

    def r12b_auto(nm):
        """harness pre-run of the tmpl candidate / post pass when stage nm opens (zero model calls)."""
        seq = R12_SEQ.get(R12_AUTO.get(nm, ""))
        if not seq or SUB:
            return ""
        out = [f"\n==================== HARNESS PRE-RUN for the {nm} stage (the harness ran these tmpl commands on scene.json as it entered this "
               f"stage; zero model calls, not in your budget). The LAST command ADOPTED the zero-token rule choice: scene.json IS that version now "
               f"(keep it unless the photos clearly show it wrong - then `tmpl adopt <other>` and a decisions.jsonl line with r12_override + frames) ===================="]
        for line in seq:
            t_ = time.time(); res = _tmpl_call(work, line)
            log(dict(type="tool", n=ncall, name="tmpl", args=dict(args=line), result=res[-6000:], auto=True, t=str(time.time())))
            if line.startswith("cand "):
                keep = "\n".join(l for l in res.splitlines() if l.startswith(("[tmpl", "candidate ", "  traj", "  merge", "TMPL_")) or "build:" in l)
            else:
                keep = res
            out.append(f"$ tmpl {line}\n{keep.strip()[-3500:]}")
            print(f"[ds] {tag}: r12b auto tmpl {line} ({round(time.time() - t_)} s)", flush=True)
        return "\n".join(out)

    def next_stage(why_, summary, ctext, cinfo):
        """close the current stage, open the next one: fresh conversation (files carry over)."""
        nonlocal msgs, last_status, just_compacted, wrapped
        S = STAGES[ST["i"]]
        save_conv(run / (f"conversation_{tag}_{S['name']}.json" if SUB else f"conversation_s{ST['i'] + 1}_{S['name']}.json"))
        ST["hist"].append(dict(i=ST["i"] + 1, name=S["name"], why=why_, summary=summary, ok=cinfo.get("ok") if cinfo else None,
                               calls=ncall - ST["c0"], blk=ncmd_blk[0] - ST["b0"], info=cinfo))
        log(dict(type="stage_end", i=ST["i"] + 1, name=S["name"], why=why_, summary=(summary or "")[:2000], check=cinfo, calls=ncall - ST["c0"], blk=ncmd_blk[0] - ST["b0"]))
        _okv = cinfo.get("ok") if cinfo else None
        _qual_update(run, S["name"], "n/a" if _okv is None else ("ok" if _okv else "fail"), why=None if _okv is not False else f"{S['name']}: {why_}")   # r6 c
        if SUB and ST["i"] >= len(STAGES) - 1:   # r6 h: a branch ends after its last stage
            R6["sub_done"] = True; return
        ho = handoff_text(S["name"], why_, summary, ctext)
        ST.update(i=ST["i"] + 1, c0=ncall, b0=ncmd_blk[0], grace=None, retries=0, extra_c=0, extra_b=0)
        if PAR["on"] and not PAR["done"] and ST["i"] == PAR["idx"][0]:   # r6 h: the parallel group runs as branches, then the stage after it opens
            ho = run_parallel(ho)
        N = STAGES[ST["i"]]; ST["effort"] = N["effort"]
        try:
            ho += r12b_auto(N["name"])   # r12b
        except Exception as _e:
            ho += f"\n[harness pre-run error: {_e!r}]"
        msgs = stage_msgs(ST["i"], ho); last_status = ncall; just_compacted = True
        SW.update(streak=0, warned=False); wrapped = False   # anti-sweep and WRAP state are per stage
        log(dict(type="stage_start", i=ST["i"] + 1, name=N["name"], effort=N["effort"], calls=N["calls"], blk=N["blk"], check=N["check"], at_call=ncall,
                 handoff_chars=len(ho), handoff_head=ho[:1500]))
        print(f"[ds] {tag}: stage {S['name']} -> {ST['i'] + 1} {N['name']} ({why_}" + (", via the parallel branches" if PAR["done"] and ST["i"] == PAR["idx"][-1] + 1 else "")
              + f") at call {ncall}, blk {ncmd_blk[0]}", flush=True)
        if R6_RESERVE and is_final() and R6["floor_c0"] is None:
            R6["floor_c0"] = ncall

    def grant_retry(S):
        """a failed stage check sends the model back: make sure it has max(6, calls/3) calls and max(4, blk/3) blk calls left in the stage."""
        ST["extra_c"] = max(0, ncall - ST["c0"] - S["calls"]) + max(6, S["calls"] // 3)
        ST["extra_b"] = max(0, ncmd_blk[0] - ST["b0"] - S["blk"]) + max(4, S["blk"] // 3)

    def is_final():
        if SUB:   # r6 h: a branch never holds the final stage
            return False
        return (not staged) or ST["i"] == len(STAGES) - 1

    def jump_final(why_):
        """a global limit / WRAP in a non-final stage: run its check for the record (no retry) and go straight to the final stage."""
        ok, ctext, cinfo = run_check(STAGES[ST["i"]]["check"]) if STAGES[ST["i"]]["check"] != "none" else (None, "", {})
        log(dict(type="stage_check", i=ST["i"] + 1, name=STAGES[ST["i"]]["name"], ok=ok, info=cinfo, text=ctext[-3000:], forced=True))
        if SUB:   # a branch hitting its limit just ends (the main session continues after the merge)
            next_stage(why_, "(branch cut: " + why_ + ")", ctext, cinfo); R6["sub_done"] = True; return
        while ST["i"] < len(STAGES) - 2:   # skipped stages are recorded as such
            S = STAGES[ST["i"]]
            ST["hist"].append(dict(i=ST["i"] + 1, name=S["name"], why=why_, summary="(stage cut by a global limit)", ok=ok, calls=ncall - ST["c0"], blk=ncmd_blk[0] - ST["b0"]))
            log(dict(type="stage_end", i=ST["i"] + 1, name=S["name"], why=why_, summary="", check=cinfo))
            _qual_update(run, S["name"], "skipped" if ok is None else ("ok" if ok else "fail"))   # r6 c
            ST["i"] += 1; ok, cinfo = None, {}
            ST["c0"], ST["b0"] = ncall, ncmd_blk[0]
        next_stage(why_, "(stage cut: " + why_ + ")", ctext, cinfo)
        if R6_RESERVE:   # r6 e: the final stage keeps >= R6_FMIN_CALLS model calls / R6_FMIN_BLK blk calls (squeezed from the global caps)
            Sf = STAGES[ST["i"]]
            ST["extra_c"] = max(0, R6_FMIN_CALLS - Sf["calls"]); ST["extra_b"] = max(0, min(R6_FMIN_BLK, BLK_TOTAL - ncmd_blk[0]) - Sf["blk"])
            R6["floor_c0"] = ncall
            log(dict(type="r6_final_reserve", at_call=ncall, blk=ncmd_blk[0], final_calls=Sf["calls"] + ST["extra_c"], final_blk=Sf["blk"] + ST["extra_b"]))

    def run_parallel(ho_prev):
        """r6 h: run the stages PAR['idx'] as concurrent branches in copies of the work dir, merge them by category class, run metrics + ad
        on the merged scene.json; returns the handoff text for the stage after the group (ST is moved there)."""
        nonlocal ncall, cost, cost_off, ncmd, nblk
        import hashlib, traceback
        PAR["done"] = True
        names = [STAGES[j]["name"] for j in PAR["idx"]]; W = work.resolve(); brr = W / "_br"; brr.mkdir(exist_ok=True)
        base_b = (W / "scene.json").read_bytes(); shutil.copy2(W / "scene.json", snapd / "fork_base.json")
        rd = lambda f: (W / f).read_text(errors="replace") if (W / f).exists() else ""
        base_plan, base_dec, base_ev = rd("PLAN.md"), rd("decisions.jsonl"), rd("evidence_decisions.json")
        SKIP = {".blk", "blk_out", ".ds_snap", ".ds_sheets", "_br", "newlabels", "rounds", "walk", "__pycache__", ".mpl"}
        LINK = (".blk", "blk_out", "newlabels")
        def files_of(root):
            out = {}
            for q in Path(root).rglob("*"):
                rel = q.relative_to(root)
                if rel.parts[0] in SKIP or q.is_symlink() or not q.is_file() or q.stat().st_size > 5_000_000:
                    continue
                out[rel.as_posix()] = hashlib.md5(q.read_bytes()).hexdigest()
            return out
        fork_files = files_of(W)
        uid = (_UIDS.get(str(W)) or [None])[0]; n_ = len(names); res = {}; th = []; dirs = {}
        later = " -> ".join(x["name"] for x in STAGES[PAR["idx"][-1] + 1:])
        share_c = max(12, (MAX_CALLS - ncall - R6_FMIN_CALLS) // n_)
        share_b = max(6, ((R6_NONFINAL_BLK if R6_RESERVE else BLK_TOTAL - 10) - ncmd_blk[0]) // n_)
        share_y = (max(0.0, WRAP_FRAC * MAX_CNY - cost) / n_) if MAX_CNY else 1e9
        for k, n in enumerate(names):
            bd = brr / n
            if bd.exists():
                shutil.move(str(bd), str(brr / f"{n}_old{int(time.time())}"))
            shutil.copytree(W, bd, symlinks=True, ignore=lambda d, fs: [f for f in fs if Path(d).resolve() == W and f in SKIP])
            for l_ in LINK:
                if (W / l_).exists():
                    os.symlink(str(W / l_), str(bd / l_))
            dirs[n] = bd
            others = [m for m in names if m != n]
            note = (f"==================== PARALLEL BRANCH '{n}' (written by the harness) ====================\n"
                    f"This stage runs AT THE SAME TIME as the stage(s) {', '.join(others)} in a separate copy of the scene directory (your cwd, "
                    f"{bd}). When all branches are done the harness MERGES them into the main scene.json: from YOUR scene.json only the "
                    f"{PAR_LABEL[n]} objects are kept; every other object (ground, paint, poles, "
                    + ", ".join(PAR_LABEL[m] for m in others) + ", ...) is taken from the version before the fork, so changes you make to "
                    f"other categories are DROPPED (also deletions and re-categorisations of non-{n} objects). Change only {PAR_LABEL[n]} objects; "
                    "reading the others is fine. What you add to PLAN.md and decisions.jsonl is appended to the main files; put only rows of your "
                    "categories into evidence_decisions.json. Images of blk calls may appear under blk_out/ from the other branch too - use -o "
                    f"with your own file names. Stages after the merge: {later}.")
            sub = dict(name=n, stages=[n], main_work=str(W), uid=uid, ncall0=ncall, cost0=cost, blk0=ncmd_blk[0], calls_end=ncall + share_c,
                       cny_end=cost + share_y, blk_end=ncmd_blk[0] + share_b, handoff=ho_prev, note=note, branch_dir=str(bd))
            def _go(n=n, bd=bd, sub=sub):
                try:
                    r, _ = ds_runner(bd, prompt, run, f"{tag}_br_{n}", timeout=max(600, timeout - (time.time() - t0)), _sub=sub)
                    res[n] = r
                except Exception as e:
                    res[n] = dict(error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2000:])
            log(dict(type="branch_start", branch=n, dir=str(bd), at_call=ncall, blk=ncmd_blk[0], calls_end=sub["calls_end"], blk_end=sub["blk_end"],
                     cny_end=round(sub["cny_end"], 3), events=f"events_{tag}_br_{n}.jsonl"))
            t_ = threading.Thread(target=_go, name=f"branch_{n}", daemon=True); t_.start(); th.append(t_)
            print(f"[ds] {tag}: branch {n} started in {bd}", flush=True)
        for t_ in th:
            t_.join()
        c_before, b_before, y_before = ncall, ncmd_blk[0], cost
        for n in names:
            r = res.get(n) or {}
            if "error" in r:
                log(dict(type="branch_error", branch=n, err=r["error"], tb=r.get("tb"))); continue
            ncall += r.get("n_turns", c_before) - c_before; cost += max(0.0, r.get("cost_cny", y_before) - y_before)
            cost_off += r.get("cost_cny_offpeak", 0); ncmd_blk[0] += r.get("blk_total", b_before) - b_before
            ncmd += r.get("n_commands", 0); nblk += r.get("n_blk_tool", 0)
            for kk in U:
                U[kk] += (r.get("usage") or {}).get(kk, 0)
            for h in r.get("stages") or []:
                ST["hist"].append(dict(h, i=PAR["idx"][names.index(n)] + 1, branch=n))
            log(dict(type="branch_end", branch=n, calls=r.get("n_turns", c_before) - c_before, blk=r.get("blk_total", b_before) - b_before,
                     cost=round(r.get("cost_cny", y_before) - y_before, 4), stopped=r.get("stopped"), stages=r.get("stages"), last_m=r.get("last_m"), last_ad=r.get("last_ad")))
        # ---- merge
        base = json.loads(base_b); BS = {}
        for n in names:
            try:
                S_ = json.load(open(dirs[n] / "scene.json")); assert isinstance(S_, dict) and isinstance(S_.get("objects"), list); BS[n] = S_
            except Exception as e:
                BS[n] = None; log(dict(type="branch_scene_unreadable", branch=n, err=str(e)[:300]))
        M_, rep = _merge_branch_scenes(base, BS)
        shutil.copy2(W / "scene.json", snapd / "pre_merge.json")
        tmp = W / "scene.json.merge_tmp"; tmp.write_text(json.dumps(M_)); json.load(open(tmp)); os.replace(tmp, W / "scene.json")
        plan = base_plan; dec = base_dec; ev = {}
        try:
            ev = json.loads(base_ev) if base_ev.strip() else {}
        except Exception:
            ev = {}
        ev0 = json.dumps(ev, sort_keys=True); ev_clash = []; copied = []
        for n in names:
            bd = dirs[n]; bt = lambda f: (bd / f).read_text(errors="replace") if (bd / f).exists() else ""
            p_ = bt("PLAN.md"); add = p_[len(base_plan):] if p_.startswith(base_plan) else p_
            if add.strip():
                plan += f"\n\n## [harness merge] PLAN.md additions of the parallel branch '{n}'\n" + add.strip() + "\n"
            d_ = bt("decisions.jsonl"); bl = set(base_dec.splitlines())
            nl = (d_[len(base_dec):].splitlines() if d_.startswith(base_dec) else [l for l in d_.splitlines() if l not in bl])
            dec += ("" if dec.endswith("\n") or not dec else "\n") + "".join(l + "\n" for l in nl if l.strip())
            try:
                e_ = json.loads(bt("evidence_decisions.json") or "{}")
                for kk, vv in (e_.items() if isinstance(e_, dict) else []):
                    b0_ = json.loads(ev0).get(kk)
                    if vv != b0_:
                        if kk in ev and ev[kk] != b0_ and ev[kk] != vv:
                            ev_clash.append(kk)
                        ev[kk] = vv
            except Exception as e:
                log(dict(type="branch_evidence_unreadable", branch=n, err=str(e)[:200]))
            bf = files_of(bd)
            for rel, h_ in bf.items():
                if rel in ("scene.json", "PLAN.md", "decisions.jsonl", "evidence_decisions.json") or fork_files.get(rel) == h_:
                    continue
                dst = W / rel
                if rel in fork_files or dst.exists():
                    dst = dst.with_name(dst.stem + f"__{n}" + dst.suffix)
                dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(bd / rel, dst); copied.append(str(dst.relative_to(W)))
        (W / "PLAN.md").write_text(plan); (W / "decisions.jsonl").write_text(dec)
        if ev or base_ev:
            (W / "evidence_decisions.json").write_text(json.dumps(ev, indent=1, ensure_ascii=False))
        moved = {}
        for k, n in enumerate(names):   # branch dirs leave the main work dir (manifests / uploads) -> <run dir>/work_b<k>
            dst = W.parent / f"work_b{k + 1}"
            if dst.exists():
                dst = W.parent / f"work_b{k + 1}_{int(time.time())}"
            try:
                shutil.move(str(dirs[n]), str(dst)); moved[n] = str(dst); _UIDS.pop(str(dirs[n].resolve()), None)
            except Exception as e:
                moved[n] = f"not moved: {e}"
        R5["sig"] = _scene_sig(work); R5["last_change"] = ncall; R5["walk_frames"] = set(); R5["walk_m"] = R5["walk_ad"] = False
        ok, ctext, cinfo = run_check("metrics+ad")
        mtxt = ("PARALLEL MERGE (harness): branches " + ", ".join(names) + " were merged into scene.json by category class.\n" +
                "\n".join(f"- {n}: {PAR_LABEL[n]} objects {r_.get('base_n')} before -> {r_.get('branch_n', r_.get('base_n'))} after "
                          f"(new {r_.get('new', 0)}, changed {r_.get('changed', 0)}, removed {r_.get('removed', 0)}); dropped: "
                          f"{r_.get('foreign_changes_dropped', 0)} changes to other categories, {r_.get('n_reclassified_dropped', 0)} re-categorised objects; "
                          f"ids renamed {r_.get('renamed', 0)}" + (f"; {r_['fallback']}" if r_.get("fallback") else "") for n, r_ in rep.items()) +
                (f"\nfiles from the branches copied into the work dir: {', '.join(copied[:20])}" if copied else "") +
                (f"\nevidence rows changed in both branches (later branch kept): {ev_clash[:10]}" if ev_clash else "") +
                "\nmetrics + ad on the merged scene.json:\n")
        log(dict(type="merge", branches=names, report=rep, check=cinfo, copied=copied[:50], evidence_clash=ev_clash, moved=moved,
                 calls=ncall - c_before, blk=ncmd_blk[0] - b_before, objects=len(M_.get("objects", []))))
        print(f"[ds] {tag}: parallel {names} merged ({len(M_.get('objects', []))} objects), check {cinfo.get('err_c')} {cinfo.get('ad')}", flush=True)
        ST.update(i=PAR["idx"][-1] + 1, c0=ncall, b0=ncmd_blk[0], grace=None, retries=0, extra_c=0, extra_b=0)
        return handoff_text("parallel " + " + ".join(names), "merge", "", mtxt + ctext)

    while True:
        if R6["sub_done"]:   # r6 h: branch finished its stage(s)
            finished = True; break
        lim = None
        Sc = STAGES[ST["i"]] if staged else None
        # r6 e: the first R6_FMIN_CALLS calls of the final stage (or after a non-staged WRAP) are not cut by the call / money caps
        floor = R6_RESERVE and ((staged and is_final() and R6["floor_c0"] is not None and ncall - R6["floor_c0"] < R6_FMIN_CALLS)
                                or (not staged and R6["wrap_call"] is not None and ncall - R6["wrap_call"] < R6_FMIN_CALLS))
        wrap_hit = bool(MAX_CNY and cost >= WRAP_FRAC * MAX_CNY) and not SUB
        if ncall >= MAX_CALLS and not floor: lim = f"model-call limit {MAX_CALLS}"
        elif U["input_tokens"] >= MAX_PROMPT_TOK: lim = f"prompt-token limit {MAX_PROMPT_TOK:,}"
        elif U["output_tokens"] >= MAX_OUT_TOK: lim = f"output-token limit {MAX_OUT_TOK:,}"
        elif time.time() - t0 > timeout: lim = f"wall-clock limit {timeout // 60} min"
        elif STOPF.exists(): lim = "operator stop"
        elif MAX_CNY and cost >= MAX_CNY and not floor: lim = f"per-scene budget cap ¥{MAX_CNY:g} (API-price equivalent)"
        elif SUB and (ncall >= SUB["calls_end"] or cost >= SUB["cny_end"] or ncmd_blk[0] >= SUB["blk_end"]):
            lim = f"branch share of the session budget (calls {ncall}/{SUB['calls_end']}, blk {ncmd_blk[0]}/{SUB['blk_end']}, ¥{cost:.2f}/{SUB['cny_end']:.2f})"
        elif R6_RESERVE and staged and not is_final() and ncmd_blk[0] >= R6_NONFINAL_BLK:
            lim = f"blk reserve: {ncmd_blk[0]} of the {R6_NONFINAL_BLK} blk calls allowed before the final stage used"
        elif SW["streak"] >= SWEEP_STOP and is_final(): lim = f"anti-sweep stop: {SW['streak']} metrics runs in a row without progress"   # V3-3
        elif staged and is_final() and (ncall - ST["c0"] >= Sc["calls"] + ST["extra_c"] or ncmd_blk[0] - ST["b0"] >= Sc["blk"] + ST["extra_b"]):
            lim = f"final-stage budget ({Sc['calls']} calls / {Sc['blk']} blk)"
        elif ncall and ncall % 15 == 0:
            b = balance()
            if b is not None and b < MIN_BALANCE:
                lim = f"account balance ¥{b:.2f} < ¥{MIN_BALANCE:g}"
        if R6_RESERVE and not staged and not wrapped and ncmd_blk[0] >= R6_NONFINAL_BLK and msgs[-1]["role"] != "user":   # r6 e (unstaged)
            wrapped = True; R6["wrap_call"] = ncall; log(dict(type="r6_blk_reserve_wrap", n=ncall, blk=ncmd_blk[0]))
            msgs.append({"role": "user", "content": f"WRAP UP (blk reserve): {ncmd_blk[0]} of {BLK_TOTAL} blk calls are used; the last "
                         f"{BLK_TOTAL - R6_NONFINAL_BLK} are kept for the delivery. Stop optimising: pick the best snapshot, do the final 16-frame walk "
                         "with view_images, final ./blk metrics + ./blk ad on the delivered scene.json, NOTES.md, decisions.jsonl, then finish."})
        if staged and not is_final() and msgs[-1]["role"] != "assistant":
            if lim or wrap_hit:
                jump_final("global limit: " + (lim or f"WRAP_FRAC {WRAP_FRAC} of the money cap")); lim = None
                if R6["sub_done"]:
                    continue
                if wrap_hit:
                    wrapped = True
                    msgs.append({"role": "user", "content": "WRAP UP: most of this scene's budget is used. Do the final checks on the best version, "
                                                            "NOTES.md, decisions.jsonl, then finish."})
                continue
            Sc = STAGES[ST["i"]]
            sweep_end = SW["streak"] >= SWEEP_WRAP
            if sweep_end and R5_ADV and R5["adv"] < R5_ADV_MAX:   # r5 D5: roll back to the best snapshot and open the next stage now
                rb = r5_rollback(); R5["adv"] += 1
                log(dict(type="r5_sweep_advance", n=ncall, stage=Sc["name"], streak=SW["streak"], rollback=rb[:300], adv=R5["adv"]))
                ok, ctext, cinfo = run_check(Sc["check"]) if Sc["check"] != "none" else (None, "", {})
                log(dict(type="stage_check", i=ST["i"] + 1, name=Sc["name"], ok=ok, info=cinfo, text=ctext[-3000:], forced=True))
                next_stage("anti-sweep advance (%d metrics runs without progress)" % SW["streak"],
                           "(anti-sweep: the harness closed this stage) " + rb, ctext, cinfo)
                continue
            if ST["grace"] is None and (ncall - ST["c0"] >= Sc["calls"] + ST["extra_c"] or ncmd_blk[0] - ST["b0"] >= Sc["blk"] + ST["extra_b"] or sweep_end):
                ST["grace"] = ncall + STAGE_GRACE
                r_ = "anti-sweep: %d metrics runs without progress" % SW["streak"] if sweep_end else "stage budget used"
                log(dict(type="stage_budget", i=ST["i"] + 1, name=Sc["name"], why=r_, at_call=ncall))
                msgs.append({"role": "user", "content": f"STAGE BUDGET REACHED ({r_}). Stop this stage now: make sure scene.json is the best valid "
                             f"version (snapshots in STATUS), write PLAN.md (what is done, what is open for later stages), then call stage_done "
                             f"(at most {STAGE_GRACE} more calls)."})
            elif ST["grace"] is not None and ncall >= ST["grace"]:
                ok, ctext, cinfo = run_check(Sc["check"]) if Sc["check"] != "none" else (None, "", {})
                log(dict(type="stage_check", i=ST["i"] + 1, name=Sc["name"], ok=ok, info=cinfo, text=ctext[-3000:], forced=True))
                next_stage("budget (stage_done not called)", "(no stage_done summary - the stage budget ran out)", ctext, cinfo)
                continue
        if lim and grace is None:
            why = lim; grace = ncall + 8; log(dict(type="limit", why=lim))
            msgs.append({"role": "user", "content": f"LIMIT REACHED ({lim}). Stop exploring: make sure scene.json is the best valid version (see the snapshots), "
                                                       "write decisions.jsonl and NOTES.md now (at most a few tool calls), then call finish."})
        elif grace is None and ncall and (ncall - last_status >= STATUS_EVERY or (not wrapped and wrap_hit)
                                           or (not SW["warned"] and SW["streak"] >= SWEEP_WARN) or (not wrapped and SW["streak"] >= SWEEP_WRAP and is_final())) \
                and msgs[-1]["role"] != "user":
            extra = ""
            if not SW["warned"] and SW["streak"] >= SWEEP_WARN and SW["streak"] < SWEEP_WRAP and R6_SWEEP:   # r6 f
                SW["warned"] = True
                extra += (f"SWEEP WARNING - STOP THE CURRENT HYPOTHESIS: your last {SW['streak']} `./blk metrics` runs brought no new AD item and "
                          f"no >=1 % err_c gain, so the idea you are testing did not work. Change the evidence (other frames, the points, the photo), "
                          f"the method, or the defect you work on - do not tune the same parameter again. Write in PLAN.md which hypothesis "
                          f"failed and what you try instead. After {SWEEP_WRAP} such runs "
                          + ("this stage is closed" + (" (after a rollback to the best snapshot)" if R5_ADV else "") if staged and not is_final()
                             else "the harness rolls back to the best snapshot and moves you on" if (R5_ADV and R5["adv"] < R5_ADV_MAX)
                             else "the session goes to WRAP UP") + ".\n")
            elif not SW["warned"] and SW["streak"] >= SWEEP_WARN and SW["streak"] < SWEEP_WRAP:   # V3-3
                SW["warned"] = True
                extra += (f"SWEEP WARNING: your last {SW['streak']} `./blk metrics` runs brought no new AD item and no >=1 % err_c gain. Stop tuning "
                          f"parameters. Finish any shape items still open (METHOD 1.8), then wrap up; after {SWEEP_WRAP} such runs the session goes to WRAP UP.\n"
                          if not staged and not (R5_ADV and R5["adv"] < R5_ADV_MAX) else
                          f"SWEEP WARNING: your last {SW['streak']} `./blk metrics` runs brought no new AD item and no >=1 % err_c gain. Stop tuning "
                          f"parameters; after {SWEEP_WRAP} such runs the harness rolls back to the best snapshot and moves you to the next phase.\n"
                          if not staged else
                          f"SWEEP WARNING: your last {SW['streak']} `./blk metrics` runs brought no new AD item and no >=1 % err_c gain. Stop tuning "
                          f"parameters; after {SWEEP_WRAP} such runs this stage is closed" + (" (after a rollback to the best snapshot)" if R5_ADV else "") + ".\n")
            if not wrapped and SW["streak"] >= SWEEP_WRAP and is_final() and R5_ADV and R5["adv"] < R5_ADV_MAX:   # r5 D5
                rb = r5_rollback(); R5["adv"] += 1; st_ = SW["streak"]; SW.update(streak=0, warned=False)
                log(dict(type="r5_sweep_advance", n=ncall, stage=(STAGES[ST["i"]]["name"] if staged else None), streak=st_, rollback=rb[:300], adv=R5["adv"]))
                extra += (f"ANTI-SWEEP ADVANCE ({st_} metrics runs without progress): stop the current line of work. {rb}\n"
                          + ("This is the final stage: do the 16-frame walk on scene.json now, fix what it shows, final ./blk metrics + ./blk ad, NOTES.md, finish.\n"
                             if staged else
                             "Move on to the next phase that is NOT done yet (order: ground, paint, poles / signals, trees, near buildings, far "
                             "buildings / skyline, shape pass, 16-frame walk + NOTES) - check PLAN.md. Evidence from the scene:\n" + _cat_diff(work) + "\n"
                             "Write in PLAN.md which phase you start now and why; do not return to the parameter you were sweeping.\n"))
            elif not wrapped and SW["streak"] >= SWEEP_WRAP and is_final():
                wrapped = True; log(dict(type="sweep_wrap", streak=SW["streak"]))
                extra += ("WRAP UP (anti-sweep): no progress for many metrics runs. Pick the best snapshot (gate a/b met and AD items passing), do the "
                          "final 16-frame walk with view_images, final ./blk metrics + ./blk ad, write NOTES.md, then finish.\n")
            if not wrapped and wrap_hit:
                wrapped = True; R6["wrap_call"] = ncall
                extra = ("WRAP UP: you have used most of this scene's budget. Stop optimising now: pick the best snapshot (gate a/b met and AD items "
                         "passing), do the final 16-frame walk with view_images, final ./blk metrics + ./blk ad, write NOTES.md, then finish.\n")
            comp = ""
            if last_pt >= COMPACT_AT:
                removed = _compact(msgs, max(2, len(msgs) - 6)); n_compact += 1; just_compacted = True
                comp = f"(History compacted #{n_compact}: older reasoning / file contents / long outputs / old images were dropped. Re-read PLAN.md if needed.)\n"
                log(dict(type="compact", n=n_compact, removed_chars=removed, prompt_before=last_pt))
            sm = status_msg(comp + extra); msgs.append({"role": "user", "content": sm}); last_status = ncall
            log(dict(type="status", n=ncall, text=sm))
        if grace is not None and ncall >= grace:
            log(dict(type="hard_stop", why=why)); break
        eff = ST["effort"] if staged else EFFORT
        body = {"model": MODEL, "messages": [{k: v for k, v in m.items() if not k.startswith("_")} for m in msgs],
                "tools": (TOOLS if is_final() else TOOLS_S), "reasoning_effort": eff}
        body.update(EXTRA_BODY)   # V3-1
        if os.environ.get("LC_NO_EFFORT"):
            body.pop("reasoning_effort", None)
        body["messages"] = [dict(m, content=[{k: v for k, v in c.items() if not k.startswith("_")} for c in m["content"]]) if isinstance(m.get("content"), list) else m
                            for m in body["messages"]]
        tc0 = time.time()
        try:
            d = _post(body, log)
        except RuntimeError as e:
            why = f"api_error: {e}"[:400]; log(dict(type="fatal", err=why)); break
        ncall += 1
        u = d.get("usage", {}) or {}
        if "prompt_cache_hit_tokens" not in u and not ((u.get("prompt_tokens_details") or {}).get("cached_tokens")):
            u["_approx_hit"] = 0 if just_compacted else min(prev_pt, u.get("prompt_tokens", 0))   # V3-2
        just_compacted = False; prev_pt = u.get("prompt_tokens", 0)
        c = cost_cny(u, tc0); cost += c; cost_off += cost_cny(u, tc0, True); last_pt = u.get("prompt_tokens", 0)
        U["input_tokens"] += u.get("prompt_tokens", 0); U["cached_input_tokens"] += u.get("prompt_cache_hit_tokens", 0)
        U["output_tokens"] += u.get("completion_tokens", 0); U["reasoning_output_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
        ch = d["choices"][0]; m = ch["message"]
        if m.get("reasoning_content") is None and m.get("reasoning"):   # V3-1 vLLM returns the thinking as "reasoning"
            m["reasoning_content"] = m.pop("reasoning")
        am = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content") is not None:
            am["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            am["tool_calls"] = m["tool_calls"]
        msgs.append(am)
        log(dict(type="response", n=ncall, secs=round(time.time() - tc0, 1), usage=u, cost_cny=round(c, 5), peak=peak(tc0), finish=ch.get("finish_reason"),
                 content=m.get("content"), reasoning=m.get("reasoning_content"), tool_calls=m.get("tool_calls"), **({"stage": ST["i"] + 1} if staged else {})))
        if m.get("content"):
            last = m["content"]
        tcs = m.get("tool_calls") or []
        if not tcs:
            if grace is not None or finished:
                break
            msgs.append({"role": "user", "content": "Continue working with the tools. When scene.json, decisions.jsonl and NOTES.md are written, call finish."
                         if is_final() else "Continue working with the tools. When this stage's goal is met, update PLAN.md and call stage_done."})
            continue
        imgs = []; advance = None
        for tc in tcs:
            fn = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except Exception as e:
                args = None; res = f"bad JSON arguments: {e}"
            if args is not None:
                try:
                    if staged and fn == "stage_done" and is_final():
                        fn = "finish"   # the final stage has no stage_done; treat it as finish
                    refuse = r5_blind_refuse(args["command"]) if fn == "bash" else (r5_blind_refuse(args["args"]) if fn == "blk" else None)
                    if refuse:
                        res = refuse
                    elif fn == "blk" and R5_ROUND and args["args"].strip().startswith("round"):
                        ncmd += 1; nblk += 1
                        res, rcmd, out = r5_round(args["args"].strip())
                        imgs += [l[7:].strip() for l in out.splitlines() if l.startswith("image: ")]
                        note_blk(rcmd, out); res += r5_after_tool("bash", rcmd, out)
                        if R4_ALARMS:
                            res += "\n[AUTO ALARMS after ./blk metrics - fix each, or acknowledge it with a reason in alarm_ack.json]\n" + _trunc(_alarm_text(work), 6000)
                    elif fn == "bash":
                        ncmd += 1; to = max(10, min(1800, int(args.get("timeout_s") or 600)))
                        out, rc, secs = _sandbox(work, args["command"], to); res = f"[exit {rc}, {secs}s]\n" + _trunc(out)
                        if "./blk " in args["command"] or "blk view" in args["command"]:
                            # r5: a bash loop runs ./blk many times from one textual occurrence -> count what the output shows too
                            ncmd_blk[0] += max(len(re.findall(r"\./blk\s", args["command"])), sum(1 for l in out.splitlines() if l.startswith("image: ")) + len(re.findall(r"(?m)^referee frames", out)))
                            for l in out.splitlines():
                                if l.startswith("image: "):
                                    imgs.append(l[7:].strip())
                            note_blk(args["command"], out)
                            if R4_ALARMS and re.search(r"\./blk\s+metrics", args["command"]):
                                res += "\n[AUTO ALARMS after ./blk metrics - fix each, or acknowledge it with a reason in alarm_ack.json]\n" + _trunc(_alarm_text(work), 6000)
                        res += r5_after_tool("bash", args["command"], out)
                    elif fn == "blk":
                        ncmd += 1; nblk += 1; ncmd_blk[0] += 1
                        out, rc, secs = _sandbox(work, "./blk " + args["args"], 1000); res = f"[exit {rc}, {secs}s]\n" + _trunc(out)
                        imgs += [l[7:].strip() for l in out.splitlines() if l.startswith("image: ")]
                        _a = args["args"].split()
                        if R6_DEDUP and len(_a) == 2 and _a[0] in ("metrics", "ad") and _a[1] in ("scene.json", "./scene.json"):   # r6 g
                            if (_a[0] == "metrics" and _RE_M.search(out)) or (_a[0] == "ad" and _ad_items(out)):
                                R6["mcache" if _a[0] == "metrics" else "adcache"] = (_scene_sig(work)[0], out)
                        note_blk(args["args"], out); res += r5_after_tool("blk", args["args"].strip(), out)
                        if R4_ALARMS and args["args"].strip().startswith("metrics"):
                            res += "\n[AUTO ALARMS after ./blk metrics - fix each, or acknowledge it with a reason in alarm_ack.json]\n" + _trunc(_alarm_text(work), 6000)
                    elif fn == "tmpl" and R8B_TMPL:   # r8b template tools (harness-side)
                        ncmd += 1; res = _tmpl_call(work, args.get("args", ""))
                    elif fn == "read_file":
                        p = inside(args["path"]); lines = p.read_text(errors="replace").splitlines()
                        o = max(1, int(args.get("offset") or 1)); n = int(args.get("limit") or 400)
                        res = _trunc("\n".join(f"{i:6d}| {l}" for i, l in enumerate(lines[o - 1:o - 1 + n], o)) + f"\n[{len(lines)} lines total]", 30000)
                    elif fn == "write_file":
                        p = _inside(work, args["path"]); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(args["content"])
                        res = f"wrote {p.relative_to(work.resolve())} ({len(args['content'])} chars)" + r5_after_tool("write_file", None, "")
                    elif fn == "view_image":
                        p = inside(args["path"]); imgs.append(str(p)); res = f"image {args['path']} shown below"; r5_after_tool("view_image", None, "")
                    elif fn == "view_images":
                        sp, used = _sheet(work, list(args.get("paths") or []), args.get("cols") or 4, roots=((MAINW,) if SUB else ()))
                        imgs.append(str(sp)); res = f"contact sheet of {len(used)} images shown below (row-major): " + ", ".join(used); r5_after_tool("view_images", None, "")
                    elif fn == "stage_done" and staged:
                        Sc = STAGES[ST["i"]]
                        ok, ctext, cinfo = run_check(Sc["check"]) if Sc["check"] != "none" else (True, "(no check for this stage)", {"ok": True})
                        log(dict(type="stage_check", i=ST["i"] + 1, name=Sc["name"], ok=ok, info=cinfo, text=ctext[-3000:], retry=ST["retries"]))
                        if not ok and ST["retries"] < Sc["retry"]:
                            ST["retries"] += 1; ST["grace"] = None
                            grant_retry(Sc)
                            res = (f"STAGE CHECK FAILED ({Sc['name']}, retry {ST['retries']}/{Sc['retry']}): the harness ran `{Sc['check']}`:\n{ctext[-5000:]}\n"
                                   f"Fix the failing items inside this stage (you have about {max(6, Sc['calls'] // 3)} more model calls), re-check, update PLAN.md, "
                                   f"then call stage_done again (the next call moves on even if the check still fails).")
                        else:
                            advance = (args.get("summary") or "", ctext, cinfo, "stage_done" + ("" if ok else " (check still failing)"))
                            res = "ok - next stage"
                    elif fn == "stage_done":
                        res = "stage_done is not available in this session; call finish when done."
                    elif fn == "finish":
                        if staged and not is_final():
                            res = "finish is only available in the final stage; call stage_done(summary) to close this stage."
                        else:
                            gate = None
                            if staged and ST["retries"] < STAGES[ST["i"]]["retry"] and STAGES[ST["i"]]["check"] != "none":
                                ok, ctext, cinfo = run_check(STAGES[ST["i"]]["check"])
                                log(dict(type="stage_check", i=ST["i"] + 1, name=STAGES[ST["i"]]["name"], ok=ok, info=cinfo, text=ctext[-3000:], retry=ST["retries"]))
                                if not ok:
                                    ST["retries"] += 1; grant_retry(STAGES[ST["i"]]); grace = None
                                    gate = res = (f"FINISH REJECTED (final stage check, once): the harness ran `{STAGES[ST['i']]['check']}`:\n{ctext[-5000:]}\n"
                                                  "Fix what you can (or document why not in NOTES.md 未达标原因), re-run the final ./blk metrics + ./blk ad on the "
                                                  "delivered scene.json, update NOTES.md, then call finish again (the next finish passes this check).")
                            if not gate:
                                gate = _finish_gate(work) if (os.environ.get("LC_FINISH_GATE") == "1" and not _GATE["used"]) else None
                                if gate:
                                    _GATE["used"] = True; res = gate
                                elif R4_FRAG or R4_ALARMS:
                                    gate, ginfo = _r4_gate(work); log(dict(type="r4_gate", n=ncall, info=ginfo, rejected=bool(gate)))
                                    if gate:
                                        grace = None; res = gate   # a reject gives the model room to fix (a hit limit re-arms its 8-call grace)
                            if not gate and R8B_TMPL and R11_TMPL_GATE:   # r8b: template gate (fresh merge after the last object edit + obj items > 0)
                                gate, tinfo = RG.gate(work, TMPL_GATE_MAX); log(dict(type="r8b_tmpl_gate", n=ncall, info=tinfo, rejected=bool(gate)))
                                if gate:
                                    grace = None; res = gate
                            if not gate and R9_POLE:   # r9 B: tall-pole classification gate
                                gate, pinfo = RG.pole_gate(work); log(dict(type="r9_pole_gate", n=ncall, info=pinfo, rejected=bool(gate)))
                                if gate:
                                    grace = None; res = gate
                            if not gate and R11_VEGT:   # r11: vegetation template gate (v11/veg_tmpl_gate.py)
                                gate, vinfo = R11V.gate(work, tmpl_call=_tmpl_call); log(dict(type="r11_veg_tmpl_gate", n=ncall, info=vinfo, rejected=bool(gate)))
                                if vinfo.get("auto_tmpl"):   # after the last reject the harness templates the rest (same tmpl tools)
                                    _a = vinfo["auto_tmpl"]; log(dict(type="auto_tmpl", n=ncall, n_set=len(_a.get("set") or {}), set=_a.get("set"),
                                                                      removed=_a.get("removed", []), merge_ok=_a.get("merge_ok"), end_bad=_a.get("end_bad")))
                                if gate:
                                    grace = None; res = gate
                            if not gate and R6_SLAB:   # v6 slab fix
                                gate, sinfo = _slab_gate(work); log(dict(type="r6_slab_gate", n=ncall, info=sinfo, rejected=bool(gate)))
                                if gate:
                                    grace = None; res = gate
                            if not gate and R6_DYN:   # v6 dyn guard
                                gate, dinfo = _dyn_gate(work); log(dict(type="r6_dyn_gate", n=ncall, info=dinfo, rejected=bool(gate)))
                                if gate:
                                    grace = None; res = gate
                                elif dinfo.get("capped_fail"):
                                    _qual_update(run, dyn="fail", why=f"dyn guard: DYN_DIFF {dinfo.get('dyn_diff')} at the accepted finish "
                                                 f"(after {R6_DYN_MAX} rejects)", force=True)
                            if not gate and R8_BLDVOL:   # v8 building volumes
                                gate, binfo = _bldvol_gate(work); log(dict(type="r8_bldvol_gate", n=ncall, info=binfo, rejected=bool(gate)))
                                if gate:
                                    grace = None; res = gate
                            if not gate and R8_WINEV:    # v8 window evidence
                                gate, winfo = _winev_gate(work); log(dict(type="r8_winev_gate", n=ncall, info=winfo, rejected=bool(gate)))
                                if gate:
                                    grace = None; res = gate
                            if not gate and R5_WALK and R5["walk_rejects"] < R5_WALK_MAX:
                                wm = r5_walk_missing()
                                log(dict(type="r5_walk_gate", n=ncall, missing=wm, rejects=R5["walk_rejects"], frames_seen=sorted(R5["walk_frames"]), last_change=R5["last_change"]))
                                if wm:
                                    R5["walk_rejects"] += 1; grace = None
                                    kf = " ".join(str(f) for f in KF)
                                    gate = res = (f"FINISH REJECTED (16-frame walk gate {R5['walk_rejects']}/{R5_WALK_MAX}): " + "; ".join(wm) + ".\n"
                                                  f"Do the walk on the delivered file now: bash `mkdir -p walk; for f in {kf}; do ./blk view scene.json $f -o walk/w_$f.png; done; "
                                                  "./blk metrics scene.json; ./blk ad scene.json`, then view_images [\"walk/*.png\"] and go through the visual checklist; "
                                                  "fix what you see (each fix = change scene.json = walk again), save final_metrics.txt / final_ad.txt, update NOTES.md "
                                                  "(VISUAL CHECKLIST with frames), then call finish again.")
                            if not gate:
                                finished = True; last = args.get("summary", "") or last; res = "ok"
                                if R6_QUAL:   # r6 c: an accepted finish whose delivery check fails is recorded as unqualified
                                    try:
                                        _fs = STAGES[ST["i"]]["check"] if staged else "final"
                                        okf, ctf, cif = run_check("final" if _fs == "none" else _fs)
                                        _qual_update(run, stage=(STAGES[ST["i"]]["name"] if staged else None), value=("ok" if okf else "fail"),
                                                     final="ok" if okf else "fail", why=None if okf else "final check failing at the accepted finish: "
                                                     + " | ".join(l for l in ctf.splitlines() if l.startswith("CHECK FAIL"))[:250])
                                        log(dict(type="r6_qualified", n=ncall, ok=okf, info=cif, text=ctf[-2000:]))
                                    except Exception as e:
                                        log(dict(type="r6_qualified", n=ncall, err=str(e)[:300]))
                                if staged:
                                    ST["hist"].append(dict(i=ST["i"] + 1, name=STAGES[ST["i"]]["name"], why="finish", summary=args.get("summary", ""), calls=ncall - ST["c0"], blk=ncmd_blk[0] - ST["b0"]))
                                    log(dict(type="stage_end", i=ST["i"] + 1, name=STAGES[ST["i"]]["name"], why="finish", calls=ncall - ST["c0"], blk=ncmd_blk[0] - ST["b0"]))
                    else:
                        res = f"unknown tool {fn}"
                except Exception as e:
                    res = f"tool error: {type(e).__name__}: {e}"
            if R8B_TMPL and R11_TMPL_GATE and fn in ("bash", "write_file") and isinstance(res, str):   # r8b: first object-class write after the last merge
                try:
                    _sp, _spi = RG.second_pass(work, _tmpl_call)
                    if _sp:
                        res += _sp; log(dict(type="r8b_second_pass", n=ncall, info=_spi))
                except Exception as e:
                    log(dict(type="r8b_second_pass_err", n=ncall, err=str(e)[:300]))
            if R9_VEG and isinstance(res, str) and ((fn == "bash" and "blk metrics" in str((args or {}).get("command", ""))) or
                                                    (fn == "blk" and str((args or {}).get("args", "")).strip().startswith("metrics"))):   # r9 A
                try:
                    _vt, _vi = RG.veg_check(work)
                    if _vt:
                        res += _vt
                    log(dict(type="r9_veg_check", n=ncall, info=_vi))
                except Exception as e:
                    log(dict(type="r9_veg_check_err", n=ncall, err=str(e)[:300]))
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": res})
            log(dict(type="tool", n=ncall, name=fn, args=args, result=res[:4000]))
        if advance:
            next_stage(advance[3], advance[0], advance[1], advance[2]); save_conv()
            continue
        if imgs:
            parts = [{"type": "text", "text": "Images from the tool calls above:"}]
            for ip in imgs[:6]:
                try:
                    ip_ = inside(ip)
                    pt = _img_part(ip_)
                except Exception:
                    pt = None
                if pt:
                    pt["_path"] = str(ip); parts += [{"type": "text", "text": str(Path(ip).name)}, pt]
            if len(parts) > 1:
                msgs.append({"role": "user", "content": parts})
        if ncall % 5 == 0:
            save_conv()
        if finished:
            break
    save_conv()
    if staged and not SUB:
        save_conv(run / f"conversation_s{ST['i'] + 1}_{STAGES[ST['i']]['name']}.json")
    if not SUB and not finished:
        _qual_update(run, final="no_finish", why=f"session ended without an accepted finish: {why}")
    _stray_tmp_sweep(work, log)
    b1 = balance()
    log(dict(type="end", why=why, finished=finished, calls=ncall, usage=U, cost_cny=round(cost, 4), cost_cny_offpeak=round(cost_off, 4), balance=b1,
             n_compact=n_compact, snapshots=snaps, sweep=SW, stages=(ST["hist"] if staged else None),
             r5=dict(blind_refusals=R5["blind_refusals"], walk_rejects=R5["walk_rejects"], advances=R5["adv"], rounds=R5["n_round"], reseat_hints=R5["reseat_hints"],
                     walk_frames=sorted(R5["walk_frames"]), last_change=R5["last_change"]),
             r6=dict(blk_total=ncmd_blk[0], dedup_hits=R6["dedup_hits"], focus_rounds=R6["focus_rounds"], floor_c0=R6["floor_c0"], wrap_call=R6["wrap_call"],
                     parallel_done=PAR["done"])))
    fe.close()
    print(f"[ds] {tag}: calls {ncall} cmds {ncmd} prompt {U['input_tokens']:,} hit {U['cached_input_tokens']:,} out {U['output_tokens']:,} "
          f"cost ¥{cost:.3f} (off-peak ¥{cost_off:.3f}) balance ¥{b0}->¥{b1} compactions {n_compact} why={why}" + (f" stages {len(ST['hist'])}/{len(STAGES)}" if staged else ""), flush=True)
    return dict(tag=tag, thread=str(convp), usage=U, secs=round(time.time() - t0), n_commands=ncmd, n_turns=ncall, rc=0 if finished else 1, stopped=why,
                last_message=last, stderr=(why or ""), cmd=f"{MODEL} effort={EFFORT}", cost_cny=round(cost, 4), cost_cny_offpeak=round(cost_off, 4), balance=[b0, b1],
                n_blk_tool=nblk, model=MODEL, effort=EFFORT, n_compact=n_compact, method=METHOD.name, blk_total=ncmd_blk[0], last_m=last_m, last_ad=last_ad,
                **({"staged": True, "stages": [{k: v for k, v in h.items() if k != "info"} for h in ST["hist"]]} if staged else {})), ""

#!/usr/bin/env python3
"""DeepSeek teacher for teacher_run.py (open-model branch of the driving harness).

Use as the teacher command:  TEACHER_CMD="python <dir>/ds_teacher.py"  (teacher_run.py --teacher ... works the same way).
It reads the task text on stdin, works in the current directory (the teacher work directory) and runs the staged DeepSeek
agent ds_agent_r12c.ds_runner with the R12C profile (stages STAGES_R12C.md, method METHOD_R1B.md, template tools v12/).
A second call in the same work directory (teacher_run's follow-up "not finished yet") continues the saved conversation.

env: DS_LOOP_DIR   directory of ds_agent_r12c.py (default: the directory of this file)
     V2B_DS_API    DeepSeek-compatible base URL (or LC_API_URL = full chat/completions URL); LC_KEY_FILE = file with the API
                   key, or LC_NO_KEY=1 when a local relay adds the key
     DS_TEACHER_RUN  run directory for prompts / events / conversation (default <work>/../ds_run)
     every LC_* variable below can be overridden from the environment (LC_MAX_CNY = cost cap per call, default 3).
     LC_MAX_CNY is checked on the agent's own cost estimate, which counts prompt tokens as cache hits only when the endpoint
                   reports them (prompt_cache_hit_tokens); behind a relay that does not report cache hits every prompt token
                   counts as a miss and the default stops a session early: raise the cap (the sample runs used 10).
     LC_SANDBOX    how the agent's shell commands are isolated: bwrap (default), setpriv (needs root) or userns
                   (`unshare -Urnp`: unprivileged user + network + pid namespace, for containers where bwrap cannot mount).
                   userns isolates network, user and processes ONLY: the commands read every file the account running the agent can read.
                   For file isolation without bwrap run the driver as root with LC_SANDBOX=setpriv (own sandbox uid per run,
                   work dir 0700) and, when root cannot create a network namespace, LC_SETPRIV_USERNS=1 (setpriv to that uid,
                   then `unshare -Urnp`). The work directory and PV_CONDA_ROOT must then sit where that uid can reach them, and
                   everything it must not read (other work trees, gold answers, other projects) must not be world-readable."""
import os, shutil, sys
from pathlib import Path

R12C = dict(   # profile R12C = R5S + R12 + R12B + R12C
    LC_FRAG_GATE="1", LC_BLIND_GATE="1", LC_ROUND="1", LC_WALK_GATE="1", LC_SWEEP_ADVANCE="1", LC_ENV_HINT="1", LC_RESEAT_HINT="1",
    LC_STAGED="1", LC_LIBAPI="r5/LIB_API.md", LC_TEMPLATE="r5/WORKFLOW_TEMPLATE.md",
    LC_TMPL="1", LC_TMPL_GATE="0", LC_TMPL_TIMEOUT="1800",
    LC_TMPL_CLI="v12/r12c_tools.py", LC_TMPL_DOC="v12/TOOLS_DS_r12c.md", LC_STAGES="STAGES_R12C.md",
    LC_TMPL_CMDS="begin,cand,cands,top,adopt,clip,post,postab,check,registry,ruleadopt", LC_R12_AUTO="shape:cand,final:postab",
    LC_METHOD="METHOD_R1B.md", LC_SNIPPETS="SNIPPETS_R1B.md", LC_STAGE_SCALE="0.5", LC_MAX_CNY="3",
    LOOP_TOOLS="shape_tools.py,v4/sil_check.py,v4/obj_alarm.py,v4/eave_check.py,dsutil.py,r5g5/astra_lib")
for k, v in R12C.items():
    os.environ.setdefault(k, v)

work = Path.cwd().resolve()
loop = Path(os.environ.get("DS_LOOP_DIR") or os.path.dirname(os.path.abspath(__file__))).resolve()
run = Path(os.environ.get("DS_TEACHER_RUN") or work.parent / "ds_run").resolve(); run.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("LC_RUNS", str(run.parent))
sys.path.insert(0, str(loop))
import ds_agent_r12c as DA

for t in os.environ["LOOP_TOOLS"].split(","):   # tool files the method text refers to, copied into the work directory
    s = loop / t
    if s.is_dir():
        shutil.copytree(s, work / s.name, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    elif t:
        shutil.copy2(s, work / s.name)

prompt = sys.stdin.read()
n = len(list(run.glob("prompt_std*.txt"))) + 1
conv = run / "conversation.json"
res, _ = DA.ds_runner(work, prompt, run, f"std{n}", resume=str(conv) if n > 1 and conv.exists() else None)
print(f"\n[ds_teacher] std{n} rc={res.get('rc')} stopped={res.get('stopped')} calls={res.get('n_turns')} cost_cny={res.get('cost_cny')}"
      f" model={res.get('model')}\n\n{res.get('last_message') or ''}", flush=True)
sys.exit(0 if res.get("rc") == 0 else 1)

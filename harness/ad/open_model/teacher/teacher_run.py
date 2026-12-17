#!/usr/bin/env python3
"""One teacher round on one outdoor segment.

The teacher is a coding agent (any agent command line tool, given with --teacher / TEACHER_CMD) working inside a local
work directory. It edits
scene.json with python and asks for renders / metrics / checks through the `blk` client, whose requests this
driver forwards to the tool server (blk_srv_w80.py) on the compute machine and answers in the work directory.

  python teacher_run.py --key spatialvid_skt-TAG --round 1 --start START.json --out OUT --work WORK --brief BRIEF \
      [--host HOST] [--env ENV_SH] [--gpu N] [--items ITEMS.json] [--prev PREV_OUT] [--execs 150] [--minutes 90]

  round 1   start = the automatic start scene (prep_gold.py); acceptance gate: err_c at least 25 % below the start and
            at most the absolute limit, hole at most min(max(.005, start/3), absolute limit), >= 3 logged rounds,
            every `blk ad` item passes.
  round 2   start = the round-1 scene (--prev = round-1 OUT); items from fb_gold.py (--items); gate: not worse than the
            start, items passing at the start keep passing.
  round 3   start = the post-processed scene; items = prompts/round3_common_items.txt + --items (scan results).

Paths --start, --out, --brief, --prev are on the compute machine (--host, reached with ssh; omit --host when
everything runs on one machine). --env is a shell file sourced there before the server starts (it must set
V2B_PROJ and the PV_PY_* interpreters). The agent command comes from --teacher (or TEACHER_CMD); it gets the prompt on stdin
and runs with the work directory as its current directory (also in $TEACHER_WORK); give it write access to that
directory only and no network. A local adapter module teacher_adapter_local.py, when present, replaces the generic one. Results: OUT/final/{scene.json, NOTES.md, decisions.jsonl}, OUT/phase.json."""
import argparse, json, os, re, shlex, shutil, signal, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import box_guard
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABS_DEFAULT = (0.1606, 0.0668)   # P90 of final err_c / hole of earlier gold segments (absolute gate)
NOTE = ("NOTE ({desc}packaged in the SpatialVID format): NO metric depth sensor. World units are the package's own SfM units "
        "(VGGT-Omega poses, relative scale; scale_ref.metres_per_unit in scene_auto.json converts to metres and every threshold of "
        "`blk ad` is in metres after that conversion), so judge sizes relative to the scene. The scene is the WHOLE clip ({nfr} frames, "
        "~1.5 fps). points.npz and blk metrics use the package pseudo depth (median of 3 monocular / multi-view models, SfM-scaled): "
        "where it clearly contradicts the photos, trust the photos and say so. The start was produced by the current automatic walking "
        "pipeline (r11: buildings / shopfronts / vehicles / objects / temporal multi-person SMPL people) on this package, followed by "
        "the deterministic track stitch W118.")
DOMAINS = {  # tool server, staging pack root and prompt folder per domain (paths under $V2B_PROJ)
    "outdoor": dict(srv_dir="code/blockout_gold/outdoor_gold_v27/srv_og2", srv="data/_scout/walk80_gold/code/blk_srv_w80.py",
                    stage="data/_scout/walk80_gold/teacher/_staging", prompts="prompts", abs_gate=True, brief=True),
    "indoor": dict(srv_dir="code/blockout_gold/indoor_v30/srv", srv="code/blockout_gold/indoor_v30/srv/blk_srv_in.py",
                   stage="data/indoor_v30/gold/_staging", prompts="prompts_indoor", abs_gate=False, brief=False),
    # driving (nuScenes / Waymo): v2far tool server with the hd renderer and AD items; task text from ad_prompt.py (production driver text)
    "driving": dict(srv_dir="code/blockout_gold/gold_seqrun_v20/v2far", srv="code/blockout_gold/gold_seqrun_v20/v2far/blk_srv_far.py",
                    stage="blockout/gold_seqrun_v20/v2far/_staging", adref="blockout/gold_seqrun_v20/v2far/_adref", kit="kit_driving",
                    prompts=None, abs_gate=False, brief=False),
}
RITEMS = ("R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "R10", "R11", "R14", "R15", "R16")


class Remote:
    """shell on the compute machine (ssh HOST, or local)"""
    def __init__(self, host, env, prefix=""):
        self.host, self.env, self.prefix = host, env, prefix

    def wrap(self, cmd):
        pre = f". {shlex.quote(self.env)} && " if self.env else ""
        sh = (self.prefix + " " if self.prefix else "") + "bash -c " + shlex.quote(pre + cmd)
        return ["ssh", "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=60", self.host, sh] if self.host else ["bash", "-c", sh]

    def run(self, cmd, check=True, **kw):
        r = subprocess.run(self.wrap(cmd), capture_output=True, text=True, stdin=subprocess.DEVNULL, **kw)
        if check and r.returncode:
            raise RuntimeError(f"remote command failed ({r.returncode}): {cmd}\n{r.stderr[-800:]}")
        return r

    @staticmethod
    def _retry(fn, what):
        for i in range(3):  # ssh to the compute machine can drop a connection now and then
            try:
                return fn()
            except (RuntimeError, subprocess.CalledProcessError) as e:
                if i == 2:
                    raise
                print(f"{what} failed, retrying:", e, flush=True); time.sleep(30)

    def pull(self, rdir, ldir, names=".", optional=False):
        def one():  # optional=True: names that do not exist are skipped (tar --ignore-failed-read)
            Path(ldir).mkdir(parents=True, exist_ok=True)
            p = subprocess.Popen(self.wrap(f"cd -P \"{rdir}\" && tar chf - {'--ignore-failed-read ' if optional else ''}{names}"), stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
            subprocess.run(["tar", "xmf", "-", "-C", str(ldir)], stdin=p.stdout, check=True); p.wait()
            if p.returncode:
                raise RuntimeError(f"pull {rdir} failed")
        self._retry(one, f"pull {rdir}")

    def push(self, ldir, names, rdir):
        def one():
            self.run(f"mkdir -p \"{rdir}\"")
            t = subprocess.Popen(["tar", "czf", "-", *names], cwd=ldir, stdout=subprocess.PIPE)  # scene JSON compresses ~10x
            subprocess.run(self.wrap(f"cd \"{rdir}\" && tar xzf -"), stdin=t.stdout, check=True); t.wait()
        self._retry(one, f"push to {rdir}")


class Srv:
    """the tool server: JSON lines on stdin / stdout"""
    def __init__(self, rem, key, base, out, gpu, dom):
        cmd = (f"mkdir -p {out} && cd $V2B_PROJ/{dom['srv_dir']} && "
               f"CUDA_VISIBLE_DEVICES={gpu} HG_TORCH_GPUS={gpu} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0 "
               f"${{PV_PY_MAIN:-python}} -u $V2B_PROJ/{dom['srv']} --key {key} --base {base} --out {out} 2>>{out}/server.log")
        self.p = subprocess.Popen(rem.wrap(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.lock = threading.Lock(); self._read()

    def _read(self):
        l = self.p.stdout.readline()
        if not l:
            raise RuntimeError("tool server closed the pipe (see server.log in --out)")
        return json.loads(l)

    def call(self, tool, args=None):
        with self.lock:
            self.p.stdin.write(json.dumps(dict(tool=tool, args=args or {})) + "\n"); self.p.stdin.flush()
            r = self._read()
        if r.get("fatal"):
            raise RuntimeError(r["text"])
        import base64
        r["images"] = [base64.b64decode(x) for x in r.get("images", [])]
        return r

    def close(self):
        try:
            self.p.stdin.close(); self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


class Daemon(threading.Thread):
    """answers ./blk requests (work/.blk/req -> work/.blk/resp), keeps per-round scene snapshots in work/.blk/rounds"""
    def __init__(self, srv, work, log, budget):
        super().__init__(daemon=True); self.srv, self.work, self.budget = srv, Path(work), budget
        self.log = open(log, "a"); self.n = 0; self.stop = False; self._last = None; self._k = 0
        for d in (".blk/req", ".blk/resp", ".blk/rounds", "blk_out"):
            (self.work / d).mkdir(parents=True, exist_ok=True)
        self.snap((self.work / "scene_auto.json").read_bytes(), first=True)

    def snap(self, data, first=False):
        import hashlib
        h = hashlib.sha256(data).hexdigest()
        if h == self._last:
            return
        if not first:
            self._k += 1
        (self.work / ".blk/rounds" / f"r{self._k}_scene.json").write_bytes(data); self._last = h

    def handle(self, q):
        import cv2, numpy as np
        self.n += 1
        if self.n > self.budget:
            return dict(ok=False, text=f"blk budget of {self.budget} calls used up: write scene.json, decisions.jsonl and NOTES.md now.", images=[])
        sp = Path(q["scene"])
        try:
            sp.resolve().relative_to(self.work.resolve()); raw = sp.read_bytes(); scene = json.loads(raw)
        except Exception as e:
            return dict(ok=False, text=f"cannot read scene {sp}: {e}", images=[])
        if q["cmd"] in ("metrics", "ad"):
            self.snap(raw)
        r = self.srv.call("eval_scene", dict(scene=scene, what=q["cmd"], frame=q.get("frame", 0), mode=q.get("mode", "all"), region=q.get("region")))
        imgs = []
        for k, data in enumerate(r["images"]):
            out = q.get("out") or str(self.work / "blk_out" / f"{q['cmd']}_{q.get('frame', 'x')}_{q['id']}{'_' + str(k) if k else ''}.png")
            try:
                Path(out).resolve().relative_to(self.work.resolve())
            except ValueError:
                out = str(self.work / "blk_out" / Path(out).name)
            cv2.imwrite(out, cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)); imgs.append(out)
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
                self.log.write(json.dumps(dict(n=self.n, secs=round(time.time() - t, 1), cmd=q["cmd"], scene=Path(q["scene"]).name,
                                               frame=q.get("frame"), ok=r["ok"], text=r["text"][:300])) + "\n"); self.log.flush()
            time.sleep(0.2)


def fill(t, v):
    def rep(m):
        k, spec = m.group(1), m.group(2) or ""
        if k not in v:
            return m.group(0)
        return format(v[k], spec[1:]) if spec else str(v[k])
    t = re.sub(r"\{(\w+)(:[^{}]*)?\}", rep, t)
    left = sorted(set(re.findall(r"\{(st_R\w+|key|note|execs|minutes|nkf|feedback_items|err_c0|target_err_c|abs_err_c|hole0|target_hole|abs_hole|err_c_cap|hole_cap|hole_note|ad_line)(?::[^{}]*)?\}", t)))
    if left:
        raise SystemExit(f"prompt placeholders left: {left}")
    return t


def run_teacher(cmd, work, prompt, run, k, execs, minutes, resume=None):
    """generic adapter: TEACHER command with the prompt on stdin, the work directory as its current (writable) directory;
    its stdout is logged and its last non-empty output paragraph is kept as the final message. A follow-up call (resume)
    starts the command again with the follow-up prompt; the agent continues from the files in the work directory."""
    argv = shlex.split(cmd)
    outp, errp = run / f"events_{k}.jsonl", run / f"stderr_{k}.txt"
    t0 = time.time(); why = None
    with open(outp, "w") as fo, open(errp, "w") as fe:
        p = subprocess.Popen(argv, cwd=work, stdin=subprocess.PIPE, stdout=fo, stderr=fe, text=True, start_new_session=True,
                             env=dict(os.environ, TEACHER_WORK=str(work)))
        p.stdin.write(prompt); p.stdin.close()
        while p.poll() is None:
            if time.time() - t0 > minutes * 60:
                why = "time cap"; os.killpg(p.pid, signal.SIGTERM); break
            time.sleep(5)
        p.wait()
    paras = [x.strip() for x in outp.read_text(errors="replace").split("\n\n") if x.strip()]
    return dict(thread=None, last_message=paras[-1] if paras else "", secs=round(time.time() - t0), n_commands=None, stopped=why, rc=p.returncode)


try:   # a local adapter for a specific agent CLI, if one is installed next to this file
    from teacher_adapter_local import run_teacher  # noqa: F811
except ImportError:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True); ap.add_argument("--round", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--start", required=True); ap.add_argument("--out", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--brief"); ap.add_argument("--domain", choices=sorted(DOMAINS), default="outdoor"); ap.add_argument("--note-json", help="indoor: start_entry.json on the compute machine (its note goes into the task)"); ap.add_argument("--host"); ap.add_argument("--env"); ap.add_argument("--remote-prefix", default="", help="command prefix on the compute machine, e.g. a runuser call"); ap.add_argument("--gpu", default="0")
    ap.add_argument("--items"); ap.add_argument("--prev"); ap.add_argument("--desc", default="")
    ap.add_argument("--abs-gate", nargs=2, type=float, default=ABS_DEFAULT, metavar=("ERR_C", "HOLE"))
    ap.add_argument("--execs", type=int); ap.add_argument("--minutes", type=int); ap.add_argument("--blk-budget", type=int, help="blk calls (default 200; driving round 2: 150)")
    ap.add_argument("--teacher", default=os.environ.get("TEACHER_CMD"), required=not os.environ.get("TEACHER_CMD"))
    ap.add_argument("--dry", action="store_true", help="build the work dir and TASK.md, no agent")
    a = ap.parse_args()
    try:   # the blk daemon decodes / writes the tool server's images with them; without them every blk request fails
        import cv2, numpy  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"teacher_run.py needs numpy and cv2 in its python ({e}): run it with e.g. $PV_PY_MAIN")
    execs = a.execs or (150 if a.round <= 2 else 120); minutes = a.minutes or (90 if a.round <= 2 else 40)
    if a.domain == "driving":  # production driving driver: no shell-execution cap, 5 h timeout per teacher call
        execs = a.execs or 10 ** 9; minutes = a.minutes or 300
    rem = Remote(a.host, a.env, a.remote_prefix); work = Path(a.work); run = work.parent / (work.name + "_run"); run.mkdir(parents=True, exist_ok=True)
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"{work} is not empty: use a fresh work directory per round")
    work.mkdir(parents=True, exist_ok=True)
    dom = DOMAINS[a.domain]; stage = f"$V2B_PROJ/{dom['stage']}/{a.key}"
    if not dom["abs_gate"] and tuple(a.abs_gate) == ABS_DEFAULT:
        a.abs_gate = [float("inf"), float("inf")]  # indoor gate: relative to the start only
    for i in range(3):  # a dropped ssh connection closes the pipe before the server starts
        try:
            srv = Srv(rem, a.key, a.start, a.out, a.gpu, dom); break
        except RuntimeError as e:
            if i == 2:
                raise
            print("tool server start failed, retrying:", e, flush=True); time.sleep(30)
    info = json.loads(srv.call("info")["text"]); ad0 = json.loads(srv.call("ad_eval")["text"])
    srv.call("export", {"out": f"{a.out}/materials"})
    rem.pull(f"{a.out}/materials", work)
    shutil.copy(work / "scene_auto.json", work / "scene.json")
    if a.brief:
        rem.pull(a.brief, work / "brief")
        if (work / "brief" / "q").exists():
            shutil.move(str(work / "brief" / "q"), work / "q"); os.chmod(work / "q", 0o755)
        shutil.rmtree(work / "brief" / "prev", ignore_errors=True)
    elif dom["brief"]:
        raise SystemExit("--brief is required for the outdoor domain (prep_gold.py / fb_gold.py output)")
    for n in ("FORMAT.md", "blk"):
        shutil.copy(HERE / dom.get("kit", "kit") / n, work / n)
    os.chmod(work / "blk", 0o755)
    if dom.get("adref"):
        rem.pull(f"$V2B_PROJ/{dom['adref']}/{a.key}", work / "ad_ref", "adref.json ground.npz")
    rem.pull(f"{stage}/materials", work / "newlabels"); rem.pull(f"{stage}/bridge", work / "bridge")
    for bad in ("newlabels/scene_init.json", "newlabels/scene.json", "newlabels/referee"):
        assert not (work / bad).exists(), bad
    if a.round > 1:
        assert a.prev, "--prev (previous round OUT) is required for rounds 2 and 3"
        rem.pull(f"{a.prev}/final", work / "prev", "NOTES.md decisions.jsonl", optional=True)  # a stopped session may leave no NOTES.md

    ref = info.get("referee") or {}; e0, h0 = float(ref.get("err_c", "nan")), float(ref.get("hole", "nan"))
    st = {}
    for k in RITEMS:
        s = ((ad0.get("items") or {}).get(k) or {}).get("status")
        st["st_" + k] = {"pass": "PASS", "fail": "FAIL"}.get(s, "NA") if s else ("PASS" if (ad0.get("pass_items") or ad0.get("pass") or {}).get(k) else "NA")
    nfr = int(info.get("n_frames") or 0)
    v = dict(key=a.key, execs=execs, minutes=minutes, nkf=len(list((work / "frames").glob("*.jpg"))),
             note=NOTE.format(desc=(a.desc.rstrip("; ") + "; ") if a.desc else "", nfr=nfr), **st)
    if a.note_json:
        v["note"] = json.loads(rem.run(f"cat \"{a.note_json}\"").stdout)["note"].replace("{nfr}", str(nfr))
    ae, ah = a.abs_gate
    a.blk_budget = a.blk_budget or (150 if a.domain == "driving" and a.round > 1 else 200)
    if a.domain == "driving":  # production driver text: round 1 = std (strict gate + AD card + checklist), round 2 = fbfix on failing items
        sys.path.insert(0, str(HERE)); import ad_prompt as AP
        if a.round == 1:
            prompt, (e0, h0, et, ht) = AP.std4_prompt(a.key, info, ad0, work, a.blk_budget); items = []
        else:
            fb = json.loads(rem.run(f"cat \"{a.items}\"").stdout); items = fb["items"]
            prompt, (e0, h0, et, ht) = AP.task_fbfix(a.key, info, ad0, work, a.blk_budget, items, fb.get("ad_lines") or {})
    elif a.round == 1:
        et, ht = min(0.75 * e0, ae), min(max(0.005, h0 / 3), ah)
        v.update(err_c0=e0, hole0=h0, target_err_c=et, abs_err_c=ae, target_hole=ht, abs_hole=ah)
        tpl = "round1_std.txt"; items = []
    else:
        items = json.loads(rem.run(f"cat \"{a.items}\"").stdout)["items"] if a.items else []
        if a.round == 3:
            items = (HERE / dom["prompts"] / "round3_common_items.txt").read_text().splitlines() + items
        et = min(e0, ae); ht = min(h0, ah) if h0 > ah else h0
        passd = ad0.get("pass_items") or ad0.get("pass") or {}
        v.update(err_c_cap=et, hole_cap=ht, hole_note=(f" (hole is a FEEDBACK item: target {ht:.4f}, start {h0:.4f})" if h0 > ah else ""),
                 ad_line=" ".join(f"{k}:{'PASS' if ok else 'FAIL'}" for k, ok in passd.items()),
                 feedback_items="\n".join(f"   - {x}" for x in items if x.strip()))
        tpl = "round2_feedback.txt" if a.round == 2 else "round3_targeted.txt"
    if a.domain != "driving":
        prompt = fill((HERE / dom["prompts"] / tpl).read_text(), v)
    (work / "TASK.md").write_text(prompt)
    if a.dry:
        print("DRY", work / "TASK.md", len(prompt), "chars; start err_c", e0, "hole", h0); srv.close(); return

    d = Daemon(srv, work, run / "blk_log.jsonl", a.blk_budget); d.start()
    sessions = [run_teacher(a.teacher, work, prompt, run, "r1", execs, minutes)]
    for i in range(2):
        missing = [f for f in ("NOTES.md", "decisions.jsonl", "scene.json") if not (work / f).exists()]
        if not missing or sessions[-1]["stopped"]:
            break
        sessions.append(run_teacher(a.teacher, work, "Not finished yet: " + ", ".join(missing) + " missing. Please complete the task.",
                                    run, f"r{i + 2}", execs, 15, resume=sessions[-1]["thread"]))
    d.stop = True; d.join(timeout=15)
    loc = lambda x: (x or "").replace(str(work) + "/", "").replace(str(work), ".")
    for s_ in sessions:
        s_["last_message"] = loc(s_["last_message"])
    (run / "last_message.txt").write_text(sessions[-1]["last_message"])
    scene = json.load(open(work / "scene.json"))
    bg = box_guard.guard(scene)   # malformed object boxes are repaired from the parts or dropped (box_guard.py)
    if bg["changed"]:
        (work / "scene.json").write_text(json.dumps(scene)); (run / "box_guard.json").write_text(json.dumps(bg, indent=1))
        print("BOX_GUARD", json.dumps({k: bg[k] for k in ("n_repaired", "n_dropped_boxes", "n_dropped_objects")}), flush=True)
    d.snap((work / "scene.json").read_bytes())

    m = srv.call("eval_scene", dict(scene=scene, what="metrics"))["text"]
    e1, a1, h1 = (float(x) for x in re.search(r"err_c ([0-9.]+) absrel ([0-9.]+) hole ([0-9.]+)", m).groups())
    adf = json.loads(srv.call("ad_eval", dict(scene=scene))["text"])
    rounds = set()
    if (work / "decisions.jsonl").exists():
        for l in (work / "decisions.jsonl").read_text().splitlines():
            try:
                j = json.loads(l)
                if j.get("round") is not None:
                    rounds.add(str(j["round"]))
            except Exception:
                pass
    pe = adf.get("pass_items") or adf.get("pass") or {}; p0 = ad0.get("pass_items") or ad0.get("pass") or {}
    # metrics come back with 4 decimals: compare with half a unit of slack
    gate = dict(round=a.round, start=dict(err_c=e0, hole=h0), end=dict(err_c=e1, absrel=a1, hole=h1), target_err_c=round(et, 5), target_hole=round(ht, 5),
                pass_err_c=e1 <= et + 5e-5, pass_hole=h1 <= ht + 5e-5, rounds_logged=len(rounds), pass_rounds=len(rounds) >= 3,
                ad_end=pe, regressed=[k for k, ok in p0.items() if ok and not pe.get(k, False)], ad_all_pass=bool(adf.get("all_pass")))
    gate["pass"] = gate["pass_err_c"] and gate["pass_hole"] and gate["pass_rounds"] and (gate["ad_all_pass"] if a.round == 1 else not gate["regressed"])
    if a.domain == "driving":  # production gate: every AD item passes in both rounds; the AD text feeds the next round's items
        gate["pass"] = gate["pass_err_c"] and gate["pass_hole"] and gate["pass_rounds"] and gate["ad_all_pass"]
        gate["ad_text"] = adf.get("text", "")
    names = [f for f in ("scene.json", "NOTES.md", "decisions.jsonl", "TASK.md") if (work / f).exists()]
    for f in ("NOTES.md", "decisions.jsonl"):
        if (work / f).exists():
            (work / f).write_text(loc((work / f).read_text()))
    rem.push(str(work), names, f"{a.out}/final")
    rem.push(str(work), [".blk/rounds"], f"{a.out}/final")
    if a.domain == "driving":  # as production: held-out final_test metrics (start vs result) and the start / result comparison image
        srv.call("final_free", dict(scene=scene, out=f"{a.out}/final"))
        srv.call("compare5", dict(scenes=[["start", a.start], [f"round{a.round}", f"{a.out}/final/scene.json"]], out=f"{a.out}/final/compare.png"))
    res = dict(key=a.key, round=a.round, gate=gate, items=items, blk_calls=d.n, sessions=sessions, box_guard=bg)
    (run / "phase.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    rem.push(str(run), ["phase.json", "blk_log.jsonl", "last_message.txt"], a.out)
    srv.close()
    print("ROUND", a.round, a.key, json.dumps({k: gate[k] for k in ("start", "end", "pass", "rounds_logged", "regressed")}), flush=True)


if __name__ == "__main__":
    main()

# GATE-DS GT2: versioned copy of registry_eval3/run_registry.py; probes via probe_gt2.py (no gold reference, DS evidence).
#!/usr/bin/env python
"""Run the whole defect_registry on one version directory (or a {key: scene.json} plan file).
For every scene: all geometry detectors (probe.py, G2 gold of the key as reference for the *_ref detectors).
For every case: class-wide hits (whole scene, all scenes) + the checker's named instance (named scene, named ROI).
Outputs runs/<label>/{scenes/<key>.json, summary.json, SUMMARY.md}; appends one line per case to defect_registry/history.jsonl and to
the case YAML's passing_history (append-only; status untouched -- only the checker closes a case).
  python run_registry.py --version DIR|PLAN.json --label NAME [--keys FILE] [-j 16] [--nosky]"""
import argparse, collections, datetime, json, os, sys
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/registry_eval3')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yaml
import regcore as RC
REG = f"{RC.OUT}/defect_registry"


def probe_many_gt2(jobs, nproc=16, extra=()):
    """GT2: regcore.probe_many with probe_gt2.py (own grid/Z, DS-evidence replacements); no cache reuse."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    def one(j):
        sc, out = j
        os.makedirs(os.path.dirname(out), exist_ok=True)
        env = dict(os.environ, RE3_THREADS="3")
        r = subprocess.run(["nice", "-n", "8", RC.PY, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds/probe_gt2.py'), "--scene", sc, "--out", out, *extra], capture_output=True, text=True, env=env, cwd=(os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/registry_eval3'))
        return sc, r.returncode, (r.stdout.strip().splitlines() or [""])[-1][-300:] + (r.stderr[-500:] if r.returncode else "")
    with ThreadPoolExecutor(nproc) as ex:
        return list(ex.map(one, jobs))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--version", required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--keys", default=""); ap.add_argument("-j", type=int, default=16); ap.add_argument("--nosky", action="store_true")
    ap.add_argument("--no_history", action="store_true"); ap.add_argument("--add_dets", default="", help="(re)compute only these detectors, merged into cached scene results")
    a = ap.parse_args()
    keys = open(a.keys).read().split() if a.keys else None
    plan = RC.resolve_version(a.version, keys)
    od = f"{RC.OUT}/runs/{a.label}"; os.makedirs(f"{od}/scenes", exist_ok=True)
    json.dump(dict(version=a.version, n=len(plan), plan=plan), open(f"{od}/plan.json", "w"), indent=1)
    print(a.label, "scenes", len(plan), flush=True)
    jobs = [(p, f"{od}/scenes/{k}.json") for k, p in plan.items()]
    extra = ("--nosky",) if a.nosky else ()
    if a.add_dets:
        extra = ("--nosky", "--det", a.add_dets)
    for r in probe_many_gt2(jobs, a.j, extra):
        if r[1]:
            print("ERR", r[0], r[2][-300:], flush=True)
    cases = [yaml.safe_load(open(f"{REG}/{f}")) for f in sorted(os.listdir(REG)) if f.endswith(".yaml")]
    fc = json.load(open(f"{REG}/fixture_check_latest.json")) if os.path.exists(f"{REG}/fixture_check_latest.json") else {}
    S = {}; scenes = {}
    for k in plan:
        f = f"{od}/scenes/{k}.json"
        if os.path.exists(f):
            scenes[k] = json.load(open(f))
    now = (datetime.datetime.now().strftime("%m-%d %H:%M") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None)
    for y in cases:
        cid = y["id"]; names = y["detector"]["names"]; row = dict(id=cid, title=y["title"], severity=y["severity"], user_ref=y["user_ref"])
        if y["severity"] == "manual" or not names:
            row.update(result="manual", note="not scene geometry, no automatic detection; closed manually")
        elif names[0] == "meta:registry_fixtures":
            gate = [c for c in cases if c["severity"] == "gate"]
            okn = sum(1 for c in gate if (fc.get(c["id"]) or {}).get("ok")); row.update(result=("pass" if okn == len(gate) else "fail"),
                                                                                       note=f"gate case fixture self-check {okn}/{len(gate)} passed; all cases have been run for this version")
        elif names[0] == "meta:eval_selftest":
            st = f"{RC.OUT}/selftest/SELFTEST.json"
            if os.path.exists(st):
                s = json.load(open(st)); row.update(result=("pass" if s.get("v3_ground_monotonic") else "fail"), note=s.get("summary", ""))
            else:
                row.update(result="pending", note="selftest not finished")
        else:
            hits = {}; tot = 0; errs = 0
            for k, d in scenes.items():
                sc = json.load(open(d["scene"]))
                c, parts = RC.case_count(dict(detector=names), d["det"], sc, None)
                if c is None:
                    errs += 1; continue
                if c:
                    hits[k] = c; tot += c
            named = None
            nk = (y.get("named") or {}).get("key")
            if nk and nk in scenes:
                d = scenes[nk]; sc = json.load(open(d["scene"]))
                c, parts = RC.case_count(dict(detector=names), d["det"], sc, (y.get("named") or {}).get("roi"))
                named = dict(key=nk, roi=(y.get("named") or {}).get("roi"), count=c, parts=parts)
            row.update(result=("hit" if tot else "clean"), n_hits=tot, n_scenes_hit=len(hits), n_scenes=len(scenes), errors=errs,
                       top=sorted(hits.items(), key=lambda x: -x[1])[:8], named=named, fixture_ok=(fc.get(cid) or {}).get("ok"))
        S[cid] = row
        if not a.no_history:
            h = dict(at=now, version=a.label, result=row.get("result"), n_hits=row.get("n_hits"), n_scenes_hit=row.get("n_scenes_hit"),
                     named_count=(row.get("named") or {}).get("count"))
            open(f"{REG}/history.jsonl", "a").write(json.dumps(dict(id=cid, **h), ensure_ascii=False) + "\n")
            yp = f"{REG}/{cid}.yaml"; yy = yaml.safe_load(open(yp)); yy.setdefault("passing_history", []).append(h)
            yaml.safe_dump(yy, open(yp, "w"), allow_unicode=True, sort_keys=False)
    json.dump(dict(label=a.label, version=a.version, at=now, n_scenes=len(scenes), cases=S), open(f"{od}/summary.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{od}/SUMMARY.md", "w") as f:
        f.write(f"# defect_registry run result: {a.label} ({(now + ', ') if now else ''}{len(scenes)} scenes)\n\nversion: `{a.version}`\n\n")
        f.write("| case | feedback # | issue | severity | fixture self-check | feedback location (scene/view) | full-run hits (scenes / instances) | scene with most hits |\n|---|---|---|---|---|---|---|---|\n")
        for cid, r in S.items():
            nm = r.get("named"); nms = "—"
            if nm:
                nms = f"{'still present' if nm['count'] else 'gone'} ({nm['count']}) {nm['key'][:20]} {json.dumps(nm['roi']) if nm['roi'] else 'full view'}"
            elif r.get("result") in ("manual", "pass", "fail", "pending"):
                nms = r.get("note", "")
            else:
                nms = "this version has no such scene"
            fo = {True: "pass", False: "fail", None: "—"}[r.get("fixture_ok")] if "fixture_ok" in r else "—"
            hs = f"{r.get('n_scenes_hit', '—')} / {r.get('n_hits', '—')}" if "n_hits" in r else r.get("result")
            top = ", ".join(f"{k[:18]}:{v}" for k, v in (r.get("top") or [])[:4])
            f.write(f"| {cid} | {','.join(map(str, r['user_ref']))} | {r['title']} | {r['severity']} | {fo} | {nms} | {hs} | {top} |\n")
    print(open(f"{od}/SUMMARY.md").read())


if __name__ == "__main__":
    main()

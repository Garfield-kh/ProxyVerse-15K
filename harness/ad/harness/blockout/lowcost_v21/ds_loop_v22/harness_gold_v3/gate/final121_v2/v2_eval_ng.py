#!/usr/bin/env python
# NG (non-gold key support, VAL64): versioned copy of gate/final121_v2/v2_eval.py (hard = rv2_hardcheck_ng.py). Only change: env path overrides for keys absent from the gold-built dirs
#   (DS_KEYROOT/<k>/inputs.json, DS_MATROOT/<k>/mat). Gold121 keys / overrides unset -> identical behaviour to the original.
"""v2_eval.py (FINAL121_v2 W4): the four per-scene comparison metrics, same code for every version (base / variant / module).

  python v2_eval.py --rd ROUND_TAG_DIR --labels L1,L2 --keys KEYFILE --name EVALNAME [-j N] [--full]
    ROUND_TAG_DIR/<k>/<label>/scene.json must exist (labels missing for a key are skipped) and ROUND_TAG_DIR/<k>/inputs.json
    (a copy of FINAL121's) is needed by traj_replay.
  writes ROUND_TAG_DIR/_eval/EVALNAME/{ca/<label>/<k>.json, traj/<label>/, hard/<label>/<k>.json, metrics.json}
    metrics.json = {key: {label: {gates, traj, hard, reg: {Dxx: n, ...}}}}
  Metrics:
    gates = sum of check_all "gates" (CHECK_F16=0 unless --full) ; traj = traj_replay n_viol (non-pedestrian strict, composed scene)
    hard  = rv2_hardcheck bldkit thin3+floating+tilted+over ;  reg = registry gate cases, per case count (run_registry, no history)
  worse(cand, base) = any of gates / traj / hard larger, or any registry gate case larger (missing value = worse).
"""
import argparse, json, os, subprocess, sys, socket
from concurrent.futures import ThreadPoolExecutor
P = os.environ["V2B_PROJ"]; C3 = f"{P}/code/blockout_gold/gold_v2_bld/v3"
PY = os.environ.get("PV_PY_MAIN", sys.executable); GPY = os.environ.get("PV_PY_GEOMCHK", sys.executable)
A = f"{C3}/blk_b"; RV = f"{C3}/exp_v24/review_v2"; RE = f"{C3}/exp_v24/registry_eval3"
RE_OUT = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/gold_v2_bld/exp_v24/registry_eval3')
ENV = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", NUMBA_NUM_THREADS="2",
           XDG_CACHE_HOME=(os.environ.get("PV_LOCAL_DIR") or "/tmp") + "/w4cache", MPLCONFIGDIR=(os.environ.get("PV_LOCAL_DIR") or "/tmp") + "/w4cache/mpl", CUDA_VISIBLE_DEVICES="")
GATE_KEYS = ("gates", "traj", "hard")


def sh(cmd, log, env=ENV, cwd=None, timeout=None, retries=0):
    # timeout: kill the whole process group (shell + nice + python + Pool workers); a dead Pool worker makes
    # check_all hang forever in imap (seen: nuscenes_scene-0703 11h, waymo_2265… 30h at 0% CPU)
    import signal
    for attempt in range(retries + 1):
        with open(log, "w" if attempt == 0 else "a") as f:
            p = subprocess.Popen(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd, start_new_session=True)
            try:
                return p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
                f.write(f"\nSH_TIMEOUT {timeout}s attempt {attempt + 1}/{retries + 1}\n")
    return 124


def worse(c, b):
    """reasons why candidate metrics c are worse than base metrics b (empty = not worse)"""
    if not c:
        return ["candidate metrics missing"]
    if not b:
        return ["base metrics missing"]
    out = []
    for m in GATE_KEYS:
        if c.get(m) is None:
            out.append(f"{m} missing")
        elif b.get(m) is not None and c[m] > b[m]:
            out.append(f"{m} {b[m]}->{c[m]}")
    cr, br = c.get("reg"), b.get("reg")
    if cr is None:
        out.append("reg missing")
    elif br is not None:
        for cid, n in br.items():
            if isinstance(n, int) and cr.get(cid) is not None and cr[cid] > n:
                out.append(f"reg {cid} {n}->{cr[cid]}")
    return out


def worse_fast(c, b):
    """I1 per-module fast gate: any check_all gate ITEM larger (item missing = 0), traj / hard larger, or a metric missing."""
    if not c:
        return ["candidate metrics missing"]
    if not b:
        return ["base metrics missing"]
    out = []
    for m in ("traj", "hard"):
        if c.get(m) is None:
            out.append(f"{m} missing")
        elif b.get(m) is not None and c[m] > b[m]:
            out.append(f"{m} {b[m]}->{c[m]}")
    ci, bi = c.get("gi"), b.get("gi")
    if ci is None:
        out.append("gates missing")
    elif bi is not None:
        for it, n in ci.items():
            if (n or 0) > (bi.get(it) or 0):
                out.append(f"gate {it} {bi.get(it) or 0}->{n}")
    return out


def score(m):
    return (m.get("hard") or 0) + (m.get("traj") or 0) + (m.get("gates") or 0) + sum((m.get("reg") or {}).values())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rd", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--keys", required=True); ap.add_argument("--name", required=True); ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--full", action="store_true", help="check_all with the f16 report items (CHECK_F16 on)")
    ap.add_argument("--outdir", default="", help="write here instead of RD/_eval/NAME")
    ap.add_argument("--no_reuse", action="store_true"); ap.add_argument("--tools", default="ca,traj,hard,reg"); ap.add_argument("--jr", type=int, default=0, help="registry procs (default 2*j)")
    a = ap.parse_args()
    keys = open(a.keys).read().split(); labels = a.labels.split(",")
    E = a.outdir or f"{a.rd}/_eval/{a.name}"; os.makedirs(E, exist_ok=True); os.makedirs((os.environ.get("PV_LOCAL_DIR") or "/tmp") + "/w4cache/mpl", exist_ok=True)
    have = {L: [k for k in keys if os.path.exists(f"{a.rd}/{k}/{L}/scene.json")] for L in labels}
    for L, ks in have.items():
        open(f"{E}/keys_{L}.txt", "w").write("\n".join(ks) + "\n")
    host = (os.environ.get("PV_HOST_TAG") or "local")
    sys.path.insert(0, RE)

    def done(tool, L, ks):      # reuse: outputs of this eval name already complete for this label (delete RD/_eval/NAME to force)
        if a.no_reuse:
            return False
        if tool == "ca":
            return all(os.path.exists(f"{E}/ca/{L}/{k}.json") for k in ks)
        if tool == "traj":
            return all(os.path.exists(f"{E}/traj/{L}/per_key/{k}.json") for k in ks)
        if tool == "hard":
            return all(os.path.exists(f"{E}/hard/{L}/{k}.json") for k in ks)
        lab = f"V2E_{os.path.basename(a.rd)}_{a.name}_{L}"
        return os.path.exists(f"{RE_OUT}/runs/{lab}/report.md") or all(os.path.exists(f"{RE_OUT}/runs/{lab}/scenes/{k}.json") for k in ks) and \
            os.path.exists(f"{E}/reglabel_{L}.txt")
    env_ca = dict(ENV) if a.full else dict(ENV, CHECK_F16="0")

    def t_ca():
        for L, ks in have.items():
            if ks and not done("ca", L, ks):
                sh(f"nice -n 6 {GPY} {C3}/exp_v24/geom_checks/check_all.py " + " ".join(f"{a.rd}/{k}/{L}/scene.json" for k in ks)
                   + f" --tag {L} --out {E}/ca --jobs {a.j}", f"{E}/ca_{L}.log", env=env_ca, timeout=max(1800, 120 * len(ks)), retries=1)

    def t_traj():
        for L, ks in have.items():
            if ks and not done("traj", L, ks):
                sh(f"nice -n 6 {PY} {A}/traj_replay_final.py --round {a.rd} --keys {E}/keys_{L}.txt --out {E}/traj/{L} --procs {a.j} --sub {L}", f"{E}/traj_{L}.log")

    def t_hard():
        jobs = [(L, k) for L, ks in have.items() for k in ks if not (not a.no_reuse and os.path.exists(f"{E}/hard/{L}/{k}.json"))]
        for L in have:
            os.makedirs(f"{E}/hard/{L}", exist_ok=True)

        def one(x):
            L, k = x
            sh(f"nice -n 6 {PY} {os.path.dirname(os.path.abspath(__file__))}/rv2_hardcheck_ng.py {k} {L} {a.rd}/{k}/{L}/scene.json {E}/hard/{L}/{k}.json", f"{E}/hard/{L}/{k}.log")
        with ThreadPoolExecutor(a.j) as ex:
            list(ex.map(one, jobs))

    def t_reg():          # labels run concurrently (one registry run per label; total procs ~ jr)
        todo = [(L, ks) for L, ks in have.items() if ks and not done("reg", L, ks)]
        nsc = sum(len(ks) for _, ks in todo) or 1; jr = a.jr or int(os.environ.get("V2_JR", 3 * a.j))

        def one(x):
            L, ks = x
            json.dump({k: f"{a.rd}/{k}/{L}/scene.json" for k in ks}, open(f"{E}/PLAN_{L}.json", "w"), indent=1)
            lab = f"V2E_{os.path.basename(a.rd)}_{a.name}_{L}"
            open(f"{E}/reglabel_{L}.txt", "w").write(lab)
            jj = max(1, min(len(ks), round(jr * len(ks) / nsc)))
            sh(f"nice -n 6 {PY} run_registry.py --version {E}/PLAN_{L}.json --label {lab} -j {jj} --no_history", f"{E}/reg_{L}.log", cwd=RE)
        with ThreadPoolExecutor(max(1, len(todo))) as ex:
            list(ex.map(one, todo))

    with ThreadPoolExecutor(4) as ex:
        tl = a.tools.split(",")
        fs = [ex.submit(f) for t, f in (("ca", t_ca), ("traj", t_traj), ("hard", t_hard), ("reg", t_reg)) if t in tl]
        for f in fs:
            f.result()
    # collect (registry per-case counts need regcore -> main python)
    rc = subprocess.run([PY, os.path.abspath(__file__), "--collect", E, a.rd, ",".join(labels), a.keys], env=ENV, capture_output=True, text=True)
    print(rc.stdout[-3000:], rc.stderr[-3000:])


def collect(E, rd, labels, keyfile):
    sys.path.insert(0, RE)
    import yaml
    import regcore as RC
    REG = f"{RC.OUT}/defect_registry"
    cases = [yaml.safe_load(open(f"{REG}/{f}")) for f in sorted(os.listdir(REG)) if f.endswith(".yaml")]
    gate = [c for c in cases if c["severity"] == "gate" and c["detector"]["names"] and not c["detector"]["names"][0].startswith("meta:")]
    # the gate set is pinned per round (RD/_drv/REG_GATES.json, written on first use): cases other workers add mid-round do not change
    # the comparison inside a round (base and candidates always judged on the same set)
    pin = f"{rd}/_drv/REG_GATES.json"
    if os.path.exists(pin):
        ids = set(json.load(open(pin))); gate = [c for c in gate if c["id"] in ids]
    else:
        os.makedirs(os.path.dirname(pin), exist_ok=True); json.dump(sorted(c["id"] for c in gate), open(pin, "w"))
    keys = open(keyfile).read().split(); out = {}
    for L in labels.split(","):
        labf = f"{E}/reglabel_{L}.txt"; lab = open(labf).read().strip() if os.path.exists(labf) else None
        for k in keys:
            if not os.path.exists(f"{rd}/{k}/{L}/scene.json"):
                continue
            m = {}
            f = f"{E}/ca/{L}/{k}.json"
            if os.path.exists(f):
                g = json.load(open(f)); m["gates"] = sum((g.get("gates") or {}).values()); m["gi"] = dict(g.get("gates") or {})
            f = f"{E}/traj/{L}/per_key/{k}.json"
            if os.path.exists(f):
                m["traj"] = ((json.load(open(f)).get("versions") or {}).get("SNAP17") or {}).get("n_viol")
            f = f"{E}/hard/{L}/{k}.json"
            if os.path.exists(f):
                kt = json.load(open(f)).get("kit") or {}
                if kt:
                    m["hard"] = sum(int(kt.get(x) or 0) for x in ("thin3", "floating", "tilted", "over"))
            f = f"{RC.OUT}/runs/{lab}/scenes/{k}.json" if lab else ""
            if lab and os.path.exists(f):
                try:
                    d = json.load(open(f)); sc = json.load(open(d["scene"])); reg = {}
                    for c in gate:
                        n, _ = RC.case_count(dict(detector=c["detector"]["names"]), d["det"], sc, None)
                        if isinstance(n, int):
                            reg[c["id"]] = n
                    m["reg"] = reg
                except Exception as e:
                    m["reg_err"] = str(e)[:200]
            out.setdefault(k, {})[L] = m
    json.dump(out, open(f"{E}/metrics.json", "w"), indent=1)
    miss = {(k, L): [x for x in ("gates", "traj", "hard", "reg") if x not in m] for k, v in out.items() for L, m in v.items()}
    miss = {f"{k}|{L}": x for (k, L), x in miss.items() if x}
    print("COLLECT", E, "scenes", sum(len(v) for v in out.values()), "missing", json.dumps(miss)[:2000])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--collect":
        collect(*sys.argv[2:6])
    else:
        main()

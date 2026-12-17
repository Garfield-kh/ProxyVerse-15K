#!/usr/bin/env python
"""choose_v2.py (FINAL121_v2 W4) -- "a step made it worse -> skip only that step", automatic and generic.

  python choose_v2.py --rd ROUND_TAG_DIR --keys KEYFILE [-j N] [--frozen FROZENKEYS]
For every key:
  base   = FINAL121 current version (FINAL121_expertb/<k>/inputs.json "new"), copied to RD/<k>/base/scene.json and re-checked with the
           same code as every candidate (v2_eval.py).
  full   = f16v2 (C2/f16v2/f16_post.py) on FINAL121_expertb/<k>/ty/scene.json with --skip R (frozen-building keys: --frozen = skip R,K and
           no C guards) -> RD/<k>/f16v2_full.
  If full is not worse than base on all four metrics (check_all gates, traj_replay n_viol, rv2 hard, every registry gate case) -> pick it.
  Otherwise ablation by --skip (no per-key cases): level 1 = every single step of A,B,T,K,C,F,E,H,G skipped (K never for frozen keys);
  level 2 = pairs among the steps whose single skip improved a failing metric (x every other step if fewer than 2 helpers; <= 12 pairs);
  level 3 = all helpers skipped together.  Among the variants with all four <= base, the fewest skipped steps win (tie: lowest
  total of the metrics, then step order).  None -> base is kept.
  The pick is copied to RD/<k>/f16v2/scene.json (+ f16_log.json); RD/_stage/f16v2_<host>.json records variants / metrics / reasons.
"""
import argparse, json, os, shutil, subprocess, sys, itertools
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_eval as VE
P = os.environ["V2B_PROJ"]; R0 = f"{P}/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_expertb"
C2 = os.path.dirname(os.path.abspath(__file__)); F16 = f"{C2}/f16v2/f16_post.py"
STEPS = ["A", "B", "T", "K", "C", "F", "E", "H", "G", "W"]      # W = pseudo-step: the v2 C guards (corridor / sheet / keep-all-components)


def prep_key(rd, k):
    os.makedirs(f"{rd}/{k}", exist_ok=True)
    d = json.load(open(f"{R0}/{k}/inputs.json"))
    if not os.path.exists(f"{rd}/{k}/inputs.json"):
        json.dump(d, open(f"{rd}/{k}/inputs.json", "w"), indent=1)
    if not os.path.exists(f"{rd}/{k}/base/scene.json"):
        os.makedirs(f"{rd}/{k}/base", exist_ok=True); shutil.copy(d["new"], f"{rd}/{k}/base/scene.json")
        open(f"{rd}/{k}/base/SRC.txt", "w").write(d["new"] + "\n")
    return d


def report_of(d):
    return os.path.dirname(d.get("new_premerge_ty") or d["new"]) + "/merge_report.json"


def label_of(skips):
    return "f16v2_full" if not skips else "f16v2_s" + "".join(sorted(skips, key=STEPS.index))


def run_f16(rd, k, skips, frozen):
    L = label_of(skips); out = f"{rd}/{k}/{L}"
    if os.path.exists(f"{out}/scene.json"):
        return L
    d = json.load(open(f"{R0}/{k}/inputs.json"))
    sk = ",".join(["R"] + sorted(skips, key=STEPS.index))
    fr = " --frozen" if frozen else ""
    cmd = (f"nice -n 6 {VE.GPY} {F16} --in {R0}/{k}/ty/scene.json --out {out} --key {k} --report {report_of(d)} --skip {sk}{fr}")
    VE.sh(cmd, f"{rd}/{k}/{L}.log", env=dict(VE.ENV, OMP_NUM_THREADS="4"))
    return L


def evaluate(rd, keys_labels, name, j):
    """keys_labels: {key: [labels]} -> metrics {key: {label: m}}"""
    labels = sorted({L for v in keys_labels.values() for L in v})
    if not labels:
        return {}
    E = f"{rd}/_eval/{name}"; os.makedirs(E, exist_ok=True)
    kf = f"{E}/keys_all.txt"; open(kf, "w").write("\n".join(keys_labels) + "\n")
    VE.sh(f"{sys.executable} {C2}/v2_eval.py --rd {rd} --labels {','.join(labels)} --keys {kf} --name {name} -j {j}", f"{E}/eval.log")
    return json.load(open(f"{E}/metrics.json")) if os.path.exists(f"{E}/metrics.json") else {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rd", required=True); ap.add_argument("--keys", required=True)
    ap.add_argument("-j", type=int, default=6); ap.add_argument("--jf", type=int, default=8, help="parallel f16 runs (4 threads each)")
    ap.add_argument("--frozen", default=f"{P}/blockout/gold_seqrun_v20/gold_new/rounds/FP2r10c16/keys16.txt")
    ap.add_argument("--host", default=(os.environ.get("PV_HOST_TAG") or f"pid{os.getpid()}")); ap.add_argument("--max-level", dest="max_level", type=int, default=3,
                                                                       help="0 = no ablation (worse -> base)")
    a = ap.parse_args()
    keys = open(a.keys).read().split(); frozen = set(open(a.frozen).read().split())
    for k in keys:
        prep_key(a.rd, k)
    H = a.host; st = {k: dict(frozen=k in frozen, variants={}) for k in keys}

    def f16_batch(jobs):      # [(k, skips)]
        with ThreadPoolExecutor(a.jf) as ex:
            return list(ex.map(lambda x: (x[0], run_f16(a.rd, x[0], x[1], x[0] in frozen)), jobs))

    # level 0
    f16_batch([(k, ()) for k in keys])
    M = evaluate(a.rd, {k: ["base", "f16v2_full"] for k in keys}, f"f16v2_L0_{H}", a.j)
    for k in keys:
        st[k]["base"] = M.get(k, {}).get("base"); m = M.get(k, {}).get("f16v2_full")
        st[k]["variants"]["f16v2_full"] = dict(skip=[], m=m, worse=VE.worse(m, st[k]["base"]))
    bad = [k for k in keys if st[k]["variants"]["f16v2_full"]["worse"] and st[k]["base"]]
    print("L0 worse", len(bad), {k: st[k]["variants"]["f16v2_full"]["worse"] for k in bad}, flush=True)

    def cand_steps(k):
        return [s for s in STEPS if not (st[k]["frozen"] and s in ("K", "W"))]

    def ok_variants(k):
        return [L for L, v in st[k]["variants"].items() if not v["worse"]]

    def run_level(jobs, name):
        res = f16_batch(jobs); kl = {}
        for (k, sk), (_, L) in zip(jobs, res):
            kl.setdefault(k, []).append(L)
        Mx = evaluate(a.rd, kl, name, a.j)
        for (k, sk), (_, L) in zip(jobs, res):
            m = Mx.get(k, {}).get(L)
            st[k]["variants"][L] = dict(skip=list(sk), m=m, worse=VE.worse(m, st[k]["base"]))

    if a.max_level < 1:
        bad = []      # no ablation: worse keys keep base (pick step below)
    # level 1
    if bad:
        run_level([(k, (s,)) for k in bad for s in cand_steps(k)], f"f16v2_L1_{H}")
    bad2 = [k for k in bad if not ok_variants(k)]
    helpers = {}
    for k in bad2:
        fm = st[k]["variants"]["f16v2_full"]["m"] or {}; b = st[k]["base"] or {}
        fail = [m for m in VE.GATE_KEYS if (fm.get(m) or 0) > (b.get(m) or 0)]
        failc = [c for c, n in (b.get("reg") or {}).items() if ((fm.get("reg") or {}).get(c) or 0) > n]
        hs = []
        for s in cand_steps(k):
            v = st[k]["variants"].get(label_of((s,)))
            vm = (v or {}).get("m") or {}
            if any((vm.get(m) if vm.get(m) is not None else 1e9) < (fm.get(m) or 0) for m in fail) or \
               any(((vm.get("reg") or {}).get(c, 1e9)) < ((fm.get("reg") or {}).get(c) or 0) for c in failc):
                hs.append(s)
        helpers[k] = hs
    # level 2
    jobs = []
    for k in bad2:
        hs = helpers[k]
        pairs = list(itertools.combinations(hs, 2)) if len(hs) >= 2 else [(h, s) for h in hs for s in cand_steps(k) if s != h]
        jobs += [(k, tuple(sorted(p, key=STEPS.index))) for p in pairs[:12]]
    if jobs:
        run_level(jobs, f"f16v2_L2_{H}")
    # level 3
    bad3 = [k for k in bad2 if not ok_variants(k) and len(helpers[k]) >= 3]
    if bad3:
        run_level([(k, tuple(helpers[k])) for k in bad3], f"f16v2_L3_{H}")
    # pick
    for k in keys:
        oks = ok_variants(k)
        if not st[k]["base"]:
            oks = []          # base metrics missing -> cannot prove "not worse" -> keep base
        if oks:
            pick = min(oks, key=lambda L: (len(st[k]["variants"][L]["skip"]), VE.score(st[k]["variants"][L]["m"] or {}),
                                           [STEPS.index(s) for s in st[k]["variants"][L]["skip"]]))
        else:
            pick = "base"
        st[k]["pick"] = pick; st[k]["skip"] = st[k]["variants"][pick]["skip"] if pick != "base" else None
        st[k]["helpers"] = helpers.get(k)
        dst = f"{a.rd}/{k}/f16v2"
        if os.path.exists(f"{dst}/scene.json"):
            os.rename(dst, f"{dst}.bak_{os.getpid()}")
        os.makedirs(dst, exist_ok=True)
        shutil.copy(f"{a.rd}/{k}/{pick}/scene.json", f"{dst}/scene.json")
        if os.path.exists(f"{a.rd}/{k}/{pick}/f16_log.json"):
            shutil.copy(f"{a.rd}/{k}/{pick}/f16_log.json", f"{dst}/f16_log.json")
        json.dump(dict(pick=pick, skip=st[k]["skip"], m=(st[k]["variants"].get(pick) or {}).get("m") if pick != "base" else st[k]["base"]),
                  open(f"{dst}/PICK.json", "w"), indent=1)
    os.makedirs(f"{a.rd}/_stage", exist_ok=True)
    json.dump(st, open(f"{a.rd}/_stage/f16v2_{H}.json", "w"), indent=1)
    from collections import Counter
    print("CHOOSE_V2_DONE", H, len(keys), dict(Counter(st[k]["pick"] for k in keys)), flush=True)


if __name__ == "__main__":
    main()

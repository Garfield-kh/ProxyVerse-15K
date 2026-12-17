#!/usr/bin/env python
# NG (non-gold key support, VAL64): versioned copy of g4/g12/v2_modules_g12.py; only change: module eval runs harness_gold_v3/gate/final121_v2/v2_eval_ng.py (sha-identical copy of C2 v2_eval.py + DS_MATROOT hard-check mat). Gold121 keys -> identical behaviour.
"""v2_modules.py (FINAL121_v2; W4, gating rewritten by I1): run C2/modules/ORDER.txt in order on top of RD/<k>/f16v2.

  python v2_modules.py --rd RD --keys KEYFILE [-j N] [--jm N] [--jr N] [--order FILE] [--frozen FROZENKEYS] [--rb_rounds 2] [--deadline EPOCH]
ORDER.txt: one module per line, '#' comments / blank lines ignored:   [py=main|geomchk] m_<name> [extra args ...]
  call: <python> C2/modules/m_<name>.py --in <prev accepted>/scene.json --out RD/<k>/m_<name> --key <k> [--frozen] [extra args]
Gate (I1):
 1. per module, FAST: check_all gate counts per ITEM, traj_replay n_viol, rv2 hard of the module output vs the last accepted stage
    (v2_eval.worse_fast); any larger / failed / no scene -> module skipped for that key.  (The W1 ground chain is ONE module, m_w1chain.)
 2. registry once per key on the composed final (RD/<k>/final) vs FINAL121 base (RD/<k>/base, same code, same round, base registry
    runs in the background while the modules run).  Full worse (v2_eval.worse: gates total / traj / hard / every pinned registry gate case).
 3. rollback if worse: drop the LAST accepted non-ground module (ground = m_w1chain, always kept while any non-ground module remains),
    re-run the accepted modules after it on the shortened chain (RD/<k>/rb<r>_<module>), registry + fast again, up to --rb_rounds.
    In the same round candidate B = the chain WITHOUT the ground modules (= last accepted non-ground stage, no re-run) is judged too;
    A (keeps the ground fixes) wins if not worse, else B; neither -> next round drops the next non-ground module.  Still worse at the
    end -> v2_choose keeps FINAL121 for that key.  Rounds that would start after --deadline are not started.
Writes RD/<k>/final/{scene.json,STAGES.json}, RD/_stage/modules_<host>.json (per key: chain, log, m (final, incl. reg), base_m).
"""
import argparse, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
V2B_PROJ_ROOT = os.environ["V2B_PROJ"]
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2'))   # G4 copy: v2_eval / choose_v2 from the FINAL121_v2 dir
import v2_eval as VE
import choose_v2 as CV
C2 = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2'); MDS = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/code/modules_ds')   # G4: modules named *_ds come from MDS
G12M = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g12/mods')   # G12mods: staged modules (looked up first)
GROUND = ("m_w1chain", "m_w1chain_ds", "m_w1chain2_ds")   # G5V: + m_w1chain2_ds


def mdir(nm):
    return G12M if os.path.exists(f"{G12M}/{nm}.py") else (MDS if nm.endswith("_ds") else C2 + "/modules")


def parse_order(f):
    out = []
    for ln in open(f).read().splitlines():
        ln = ln.split("#", 1)[0].strip()
        if not ln:
            continue
        t = ln.split(); py = VE.GPY
        if t[0].startswith("py="):
            py = os.environ.get("PV_PY_" + t[0][3:].upper().replace("-", "_").replace(".", "_"), sys.executable); t = t[1:]
        if t and t[0] != "f16v2":
            nm = t[0] if t[0].startswith("m_") else "m_" + t[0]
            out.append(dict(name=nm, args=t[1:], py=py))
    return out


def ev(rd, kl, name, j, tools, jr=0):
    labels = sorted({L for v in kl.values() for L in v})
    if not labels or not kl:
        return {}
    E = f"{rd}/_eval/{name}"; os.makedirs(E, exist_ok=True)
    kf = f"{E}/keys_all.txt"; open(kf, "w").write("\n".join(kl) + "\n")
    VE.sh(f"{sys.executable} {V2B_PROJ_ROOT}/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/final121_v2/v2_eval_ng.py --rd {rd} --labels {','.join(labels)} --keys {kf} --name {name} -j {j} --tools {tools}"
          + (f" --jr {jr}" if jr else ""), f"{E}/eval.log")
    return json.load(open(f"{E}/metrics.json")) if os.path.exists(f"{E}/metrics.json") else {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rd", required=True); ap.add_argument("--keys", required=True)
    ap.add_argument("-j", type=int, default=6); ap.add_argument("--jm", type=int, default=8); ap.add_argument("--jr", type=int, default=0)
    ap.add_argument("--jrb", type=int, default=12, help="registry procs of the background base run")
    ap.add_argument("--order", default=f"{C2}/modules/ORDER.txt"); ap.add_argument("--frozen", default=CV.P + "/blockout/gold_seqrun_v20/gold_new/rounds/FP2r10c16/keys16.txt")
    ap.add_argument("--host", default=(os.environ.get("PV_HOST_TAG") or f"pid{os.getpid()}")); ap.add_argument("--rb_rounds", type=int, default=int(os.environ.get("RB_ROUNDS", 1)))
    ap.add_argument("--deadline", type=float, default=0)
    a = ap.parse_args()
    keys = [k for k in open(a.keys).read().split() if os.path.exists(f"{a.rd}/{k}/f16v2/scene.json")]
    frozen = set(open(a.frozen).read().split()); H = a.host
    mods = parse_order(a.order) if os.path.exists(a.order) else []
    MD = {m["name"]: m for m in mods}
    T = lambda: time.strftime("%H:%M:%S")
    bg = ThreadPoolExecutor(1)
    fut_base = bg.submit(ev, a.rd, {k: ["base"] for k in keys}, f"I1_base_{H}", a.j, "ca,traj,hard,reg", a.jrb)
    M0 = ev(a.rd, {k: ["f16v2"] for k in keys}, f"I1_fast0_f16v2_{H}", a.j, "ca,traj,hard")
    cur = {k: "f16v2" for k in keys}; curm = {k: (M0.get(k) or {}).get("f16v2") for k in keys}
    chain = {k: ["f16v2"] for k in keys}; log = {k: [] for k in keys}

    def run_mod(md, k, inp, out):
        if os.path.exists(f"{out}/scene.json"):
            return
        fr = " --frozen" if k in frozen else ""
        VE.sh(f"nice -n 6 {md['py']} {mdir(md['name'])}/{md['name']}.py --in {inp} --out {out} --key {k}{fr} " + " ".join(md["args"]),
              f"{out}.log", env=dict(VE.ENV, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4"))

    for mi, md in enumerate(mods):
        L = md["name"]
        with ThreadPoolExecutor(a.jm) as ex:
            list(ex.map(lambda k: run_mod(md, k, f"{a.rd}/{k}/{cur[k]}/scene.json", f"{a.rd}/{k}/{L}"), keys))
        got = [k for k in keys if os.path.exists(f"{a.rd}/{k}/{L}/scene.json")]
        Mx = ev(a.rd, {k: [L] for k in got}, f"I1_fast{mi + 1}_{L}_{H}", a.j, "ca,traj,hard") if got else {}
        for k in keys:
            if k not in got:
                log[k].append(dict(module=L, action="skipped_no_output")); continue
            m = (Mx.get(k) or {}).get(L); w = VE.worse_fast(m, curm[k])
            if w:
                log[k].append(dict(module=L, action="skipped_worse", why=w[:8]))
            else:
                log[k].append(dict(module=L, action="accepted")); cur[k] = L; curm[k] = m; chain[k].append(L)
        print(T(), "MODULE", L, "accepted", sum(1 for k in keys if cur[k] == L), "/", len(keys), flush=True)

    def place(k, src, lab):            # copy a candidate scene to a uniform label dir (registry runs per label)
        d = f"{a.rd}/{k}/{lab}"
        if os.path.exists(d):
            os.rename(d, f"{d}.bak_{os.getpid()}_{int(time.time())}")
        os.makedirs(d); shutil.copy(f"{a.rd}/{k}/{src}/scene.json", f"{d}/scene.json")

    for k in keys:
        place(k, cur[k], "final")
    MF = ev(a.rd, {k: ["final"] for k in keys}, f"I1_regfinal_{H}", a.j, "reg", a.jr)
    MB = fut_base.result(); bg.shutdown()
    basem = {k: (MB.get(k) or {}).get("base") for k in keys}
    fm = {k: dict(curm[k] or {}, reg=((MF.get(k) or {}).get("final") or {}).get("reg")) if curm[k] else None for k in keys}
    for k in keys:
        if fm[k] and fm[k].get("reg") is None:
            fm[k].pop("reg")
    wz = {k: VE.worse(fm[k], basem[k]) for k in keys}
    rb = {k: [] for k in keys}
    print(T(), "REG final worse than base:", sum(1 for k in keys if wz[k]), flush=True)
    for r in range(1, a.rb_rounds + 1):
        bad = [k for k in keys if wz[k] and basem[k] and len(chain[k]) > 1]
        if not bad or (a.deadline and time.time() > a.deadline):
            break
        newc = {}
        for k in bad:
            ng = [x for x in chain[k][1:] if x not in GROUND]; gr = [x for x in chain[k][1:] if x in GROUND]
            drop = ng[-1] if ng else None
            if drop:
                i = chain[k].index(drop); newc[k] = (drop, chain[k][:i], chain[k][i + 1:])
            else:
                newc[k] = (None, None, None)
            # candidate B (always, when the chain has a ground module): the chain without the ground modules = the last accepted
            # non-ground stage (already composed, no re-run).  Taken only if A (drop last non-ground, ground re-run) is still worse.
            if gr:
                nog = [x for x in chain[k] if x not in GROUND]; place(k, nog[-1], f"rb{r}g")

        def redo(k):
            drop, head, tail = newc[k]
            if drop is None:
                return None
            prev = head[-1]; labs = list(head)
            for L in tail:
                nl = f"rb{r}_{L}"; run_mod(MD[L], k, f"{a.rd}/{k}/{prev}/scene.json", f"{a.rd}/{k}/{nl}")
                if not os.path.exists(f"{a.rd}/{k}/{nl}/scene.json"):
                    return None
                prev = nl; labs.append(nl)
            place(k, prev, f"rb{r}"); return labs
        with ThreadPoolExecutor(a.jm) as ex:
            labs = dict(zip(bad, ex.map(redo, bad)))
        kl = {}
        for k in bad:
            if labs[k]:
                kl.setdefault(k, []).append(f"rb{r}")
            if os.path.exists(f"{a.rd}/{k}/rb{r}g/scene.json"):
                kl.setdefault(k, []).append(f"rb{r}g")
        Mr = ev(a.rd, kl, f"I1_rb{r}_{H}", a.j, "ca,traj,hard,reg", a.jr) if kl else {}
        for k in bad:
            drop = newc[k][0]
            mA = (Mr.get(k) or {}).get(f"rb{r}"); wA = VE.worse(mA, basem[k]) if labs[k] else ["not tried"]
            mB = (Mr.get(k) or {}).get(f"rb{r}g"); wB = VE.worse(mB, basem[k]) if f"rb{r}g" in kl.get(k, []) else ["not tried"]
            rec = dict(round=r, dropped=drop, worse=wA[:8], worse_noground=wB[:8])
            if not wA:
                rec["took"] = "drop_last_nonground"
                log[k] = [dict(x, action="rolled_back") if x["module"] == drop and x["action"] == "accepted" else x for x in log[k]]
                chain[k] = [x for x in chain[k] if x != drop]; cur[k] = labs[k][-1]; fm[k] = mA; wz[k] = wA; place(k, f"rb{r}", "final")
            elif not wB:
                rec["took"] = "drop_ground"
                log[k] = [dict(x, action="rolled_back") if x["module"] in GROUND and x["action"] == "accepted" else x for x in log[k]]
                chain[k] = [x for x in chain[k] if x not in GROUND]; cur[k] = chain[k][-1]; fm[k] = mB; wz[k] = wB; place(k, f"rb{r}g", "final")
            elif drop:        # neither: keep shortening from the non-ground end (ground kept), next round
                rec["took"] = "none (next round drops further)"
                log[k] = [dict(x, action="rolled_back") if x["module"] == drop and x["action"] == "accepted" else x for x in log[k]]
                chain[k] = [x for x in chain[k] if x != drop]
                if labs[k]:
                    cur[k] = labs[k][-1]; fm[k] = mA; wz[k] = wA; place(k, f"rb{r}", "final")
            else:
                rec["took"] = "none"
            rb[k].append(rec)
        print(T(), f"ROLLBACK round {r}: tried", len(bad), "now ok", sum(1 for k in bad if not wz[k]), flush=True)
    for k in keys:
        json.dump(dict(stage=cur[k], chain=chain[k], modules=log[k], rollback=rb[k], m=fm[k], base_m=basem[k], worse_vs_base=wz[k]),
                  open(f"{a.rd}/{k}/final/STAGES.json", "w"), indent=1)
    os.makedirs(f"{a.rd}/_stage", exist_ok=True)
    json.dump(dict(order=[m["name"] for m in mods], keys={k: dict(final_stage=cur[k], chain=chain[k], log=log[k], rollback=rb[k], m=fm[k],
                                                                    base_m=basem[k], worse_vs_base=wz[k]) for k in keys}),
              open(f"{a.rd}/_stage/modules_{H}.json", "w"), indent=1)
    print(T(), "V2_MODULES_DONE", H, len(keys), flush=True)


if __name__ == "__main__":
    main()

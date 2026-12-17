

import argparse, collections, copy, glob, json, math, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); C8 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(C8, "v8b"))
import r8b_tools as RT
sys.dont_write_bytecode = True
P = (__import__('os').environ['V2B_PROJ']); CB = f"{P}/code/blockout_gold"; C3 = f"{CB}/gold_v2_bld/v3"; F1 = f"{C3}/fp1"
OPY = ((__import__('os').environ.get('PV_PY_MAIN') or 'python')); GPY = ((__import__('os').environ.get('PV_PY_GEOMCHK') or 'python'))
GEN = dict(fp2=f"{F1}/fp2_build_r10.py", fp3=f"{F1}/fp3_build.py", fp4=f"{C3}/exp_v24/fp4_arrangement/fp4_build_v7.py")
ROAD_CLIP = f"{F1}/road_clip.py"; RCA = f"{C3}/teacher_b/road_clip_all.py"; CHECKS = f"{C3}/checks"
CHECK_ALL = f"{C3}/exp_v24/geom_checks/check_all.py"; F16 = f"{C3}/exp_v24/final16_fix/f16_post.py"
OTD = f"{CB}/gold_seqrun_v20/object_tmpl"; TYP = f"{OTD}/tree_yield_post.py"; PREP = f"{C3}/teacher_b/prep_data.py"; BLDKIT = f"{C3}/teacher_b/kit/bldkit.py"
REG = f"{C3}/exp_v24/registry_eval3"
OLD = ("begin", "veh", "obj", "gnd", "merge", "bld", "bldtype")
NEW = ("cand", "cands", "top", "adopt", "clip", "post", "postab", "check", "registry")
HARD_KEYS = ("thin3", "floating", "tilted", "over")
jl, jd = RT.jl, RT.jd
import re as _re

for _d in ("/blockout/lowcost_v21/ds_loop_v22/code", "/blockout/lowcost_v21/relay_v21/srv_am_v21"):
    RT.ALLOW.append(_re.compile(rf"^{_re.escape(os.path.realpath(P + _d))}/[^ ]*\.py$"))

def R(*a):
    return RT.T("r12", *a)

def log(msg):
    print(msg, flush=True)

def child(py, script, args, logf, env=None, timeout=1200, cwd=None):

    os.makedirs(os.path.dirname(logf), exist_ok=True)
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", CUDA_VISIBLE_DEVICES="", **(env or {}))
    with open(logf, "w") as f:
        try:
            p = subprocess.run([py, os.path.abspath(__file__), "_run", "--work", RT.WORK, script] + [str(x) for x in args], stdout=f, stderr=subprocess.STDOUT,
                               env=e, cwd=cwd or os.path.dirname(logf), timeout=timeout, stdin=subprocess.DEVNULL)
            return p.returncode
        except subprocess.TimeoutExpired:
            f.write(f"\n[r12 timeout {timeout}s]\n"); return 124

def tail(f, n=3):
    try:
        return " | ".join(open(f, errors="replace").read().strip().splitlines()[-n:])[-400:]
    except Exception:
        return ""

def ensure_mat(key):
    M = R("mat")
    if not os.path.exists(f"{M}/data/zone.npz"):
        rc = child(OPY, PREP, [key, RT.base_path(), M], R("logs", "prep_mat.log"))
        if rc != 0:
            raise SystemExit("mat preparation failed: " + tail(R("logs", "prep_mat.log")))
    if not os.path.exists(f"{M}/bldkit.py"):
        shutil.copyfile(BLDKIT, f"{M}/bldkit.py")
    return M

HARD_SRC = """import sys, json
sys.path.insert(0, sys.argv[1]); import bldkit as B
m = B.metrics(B.jl(sys.argv[2])); L = m.get('lists') or {}
json.dump(dict(counts={k: len(L.get(k) or []) for k in ('thin3', 'fins', 'floating', 'tilted', 'frag', 'over')},
               lists={k: [dict((a, b) for a, b in r.items() if a in ('id', 'part')) for r in (L.get(k) or [])][:30] for k in L}), open(sys.argv[3], 'w'), default=float)
"""

def hard(key, scene, out):
    M = ensure_mat(key); h = R("_h_hard.py")
    if not os.path.exists(h):
        open(h, "w").write(HARD_SRC)
    rc = child(OPY, h, [M, scene, out], out + ".log", cwd=M)
    return (jl(out, {}) or {}).get("counts") if rc == 0 else None

def traj_count(key, scene):
    sys.path.insert(0, CHECKS)
    import traj_clip as TC
    boxes, _, _ = TC.TR.load_tracks(key)
    n, ev = TC.strict_count(boxes, jl(scene))
    return n

def check_all(key, scene, out_dir, tag="c"):
    os.makedirs(f"{out_dir}/in/{key}/s", exist_ok=True); sp = f"{out_dir}/in/{key}/s/scene.json"
    shutil.copyfile(scene, sp)
    rc = child(GPY, CHECK_ALL, [sp, "--tag", tag, "--out", out_dir, "--jobs", "2", "--keep_v3d"], f"{out_dir}/check_all.log", timeout=1500)
    f = f"{out_dir}/{tag}/{key}.json"
    if rc != 0 or not os.path.exists(f):
        return None
    c = jl(f, {}) or {}
    gv = c.get("violations") or []
    return dict(counts=c.get("counts") or {}, gates=c.get("gates") or {},
                oob_bld=sum(1 for x in gv if x.get("check") == "OOB_ROAD" and x.get("severity") == "gate" and x.get("category") in ("building", "house")),
                THIN=(c.get("counts") or {}).get("THIN", 0), V601=sum(1 for x in gv if str(x.get("check")).startswith("V3D_601")))

def full_check(key, scene, d):

    os.makedirs(d, exist_ok=True)
    ca = check_all(key, scene, f"{d}/ca")
    try:
        tj = traj_count(key, scene)
    except Exception as e:
        tj = dict(error=repr(e)[:200])
    hd = hard(key, scene, f"{d}/hard.json")
    res = dict(scene=os.path.relpath(scene, RT.WORK), check_all=ca, traj=tj, hard=hd,
               hard_sum=(sum(int(hd.get(k) or 0) for k in HARD_KEYS) if hd else None),
               gates_sum=(sum((ca or {}).get("gates", {}).values()) if ca else None))
    jd(res, f"{d}/check.json"); return res

def fmt_check(r):
    ca = r.get("check_all") or {}; t = r.get("traj"); h = r.get("hard") or {}
    tv = t.get("n_viol_nonped") if isinstance(t, dict) and "n_viol_nonped" in t else t
    g = ", ".join(f"{k} {v}" for k, v in sorted((ca.get("gates") or {}).items()))
    return (f"traj nonped viol {tv} | hard(thin3+floating+tilted+over) {r.get('hard_sum')} {dict((k, h.get(k)) for k in ('thin3', 'fins', 'floating', 'tilted', 'frag', 'over'))} | "
            f"check_all gates {r.get('gates_sum')} [{g}] | bld OOB_ROAD gate {ca.get('oob_bld')} THIN {ca.get('THIN')} V3D_601 {ca.get('V601')}")

def tnum(t):
    if isinstance(t, dict):
        return t.get("n_viol_nonped", t.get("n_viol")) if "error" not in t else None
    return t

def merge_bld(key, bld_scene, O, base=None):
    sys.path.insert(0, OTD); sys.path.insert(0, RT.SNAP)
    import merge_gold3 as MG
    B = base or RT.base_path(); os.makedirs(O, exist_ok=True)
    argv = ["merge_gold3.py", "--key", key, "--base", B, "--out", O, "--bld", bld_scene, "--vt", B, "--ot", B]
    rc = 0
    try:
        RT.run_argv(MG.main, argv)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
    if not os.path.exists(f"{O}/scene.json"):
        try:
            RT.run_argv(MG.main, argv + ["--write_on_fail"])
        except SystemExit:
            pass
    rep = jl(f"{O}/merge_report.json", {}) or {}
    st = rep.get("status") or ("ok" if rc == 0 else "FAIL")
    return st if rc == 0 else f"FAIL({st})"

def clip_chain(key, src, d, steps=("road", "traj", "road", "rca")):
    os.makedirs(d, exist_ok=True); cur = src; info = []
    for i, s in enumerate(steps):
        o = f"{d}/s{i}_{s}.json"
        if s == "road":
            rc = child(OPY, ROAD_CLIP, [key, cur, o, f"{d}/s{i}_road_rep.json"], f"{d}/s{i}_road.log")
            if rc != 0 or not os.path.exists(o):
                shutil.copyfile(cur, o); info.append(f"road_clip rc{rc} (kept input)")
            else:
                r = jl(f"{d}/s{i}_road_rep.json", {}) or {}
                info.append(f"road_clip {len(r.get('changed') or [])} cut/{len(r.get('removed') or [])} removed" if r else "road_clip ok")
        elif s == "traj":
            sys.path.insert(0, CHECKS)
            import traj_clip as TC
            k_, t_, e_ = TC.clip_one((key, "c", cur, f"{d}/tc"))
            tc = f"{d}/tc/{key}/c/scene_tc.json"
            if e_ or not os.path.exists(tc):
                shutil.copyfile(cur, o); info.append("traj_clip ERR " + str(e_).strip().splitlines()[-1][:120] if e_ else "traj_clip no output")
            else:
                shutil.copyfile(tc, o); r = jl(f"{d}/tc/{key}/c/traj_clip.json", {}) or {}
                info.append(f"traj_clip viol {r.get('before', {}).get('n_viol_nonped')}->{r.get('after', {}).get('n_viol_nonped')} cut {r.get('n_changed')} removed {r.get('n_removed')}")
        elif s == "rca":
            rc = child(GPY, RCA, [cur, o, f"{d}/s{i}_rca_rep.json"], f"{d}/s{i}_rca.log")
            if rc != 0 or not os.path.exists(o):
                shutil.copyfile(cur, o); info.append(f"road_clip_all rc{rc} (kept input)")
            else:
                r = jl(f"{d}/s{i}_rca_rep.json", {}) or {}
                info.append("road_clip_all " + ", ".join(f"{k} {len(v)}" for k, v in r.items() if isinstance(v, list)))
        cur = o
    shutil.copyfile(cur, f"{d}/clipped.json")
    return f"{d}/clipped.json", info

def do_cand(a):
    key = RT.key_of(a); name = a.name; B = RT.base_path()
    if name not in ("own", "fp2", "fp3", "fp4"):
        raise SystemExit("cand NAME: own | fp2 | fp3 | fp4")
    d = R("cand", name); t0 = time.time()
    if os.path.exists(d):
        os.makedirs(R("_old"), exist_ok=True); shutil.move(d, R("_old", f"cand_{name}_{time.strftime('%H%M%S')}"))
    os.makedirs(d)
    if name == "own":
        built = B
    else:
        src = B
        frm = a.frm or ("fp2" if name in ("fp3", "fp4") else "own")
        if name != "fp2" and frm == "fp2":
            sp = R("cand", "fp2", "build", "scene.json")
            if not os.path.exists(sp) or (jl(R("cand", "fp2", "meta.json"), {}) or {}).get("base_md5") != RT.md5f(B):
                log("building fp2 first (FINAL121: FP3 / FP4 are built on the FP2 r10 layer)")
                os.makedirs(R("cand", "fp2", "build"), exist_ok=True)
                rc = child(OPY, GEN["fp2"], ["--key", key, "--src", B, "--out", R("cand", "fp2", "build")], R("cand", "fp2", "build.log"),
                           env=dict(FP1_PRIOR="knn", FP2_G2FLOOR="0"))
                if rc != 0 or not os.path.exists(sp):
                    raise SystemExit("fp2 build failed: " + tail(R("cand", "fp2", "build.log")))
                jd(dict(base_md5=RT.md5f(B), name="fp2", from_="own", t=time.strftime("%m-%d %H:%M:%S")), R("cand", "fp2", "meta.json"))
            src = sp
        os.makedirs(f"{d}/build", exist_ok=True)
        rc = child(OPY, GEN[name], ["--key", key, "--src", src, "--out", f"{d}/build"], f"{d}/build.log", env=dict(FP1_PRIOR="knn", FP2_G2FLOOR="0"))
        built = f"{d}/build/scene.json"
        if rc != 0 or not os.path.exists(built):
            raise SystemExit(f"{name} build failed: " + tail(f"{d}/build.log", 6))
        log(f"{name} build: {tail(f'{d}/build.log', 1)[:300]}")
    clipped, info = clip_chain(key, built, f"{d}/clip")
    log("clip chain: " + "; ".join(info))
    st = merge_bld(key, clipped, f"{d}/merge")
    S = f"{d}/merge/scene.json"
    if not os.path.exists(S):
        raise SystemExit(f"TMPL_CAND FAIL {name}: merge wrote nothing ({st}); see tmpl/r12/cand/{name}/merge/merge_report.json")
    shutil.copyfile(S, f"{d}/scene.json")
    r = full_check(key, f"{d}/scene.json", f"{d}/chk"); r["merge"] = st; r["name"] = name; r["sec"] = round(time.time() - t0, 1)
    nb = sum(1 for o in jl(f"{d}/scene.json")["objects"] if RT.is_bld(o)); r["n_bld"] = nb
    jd(r, f"{d}/check.json"); jd(dict(base_md5=RT.md5f(B), name=name, from_=a.frm, t=time.strftime("%m-%d %H:%M:%S")), f"{d}/meta.json")
    log(f"candidate {name}: buildings {nb}, merge {st}\n  {fmt_check(r)}")
    if str(st).startswith("FAIL"):
        mr = jl(f"{d}/merge/merge_report.json", {}) or {}
        for k_ in ("conflicts", "dup_ids", "duplicates", "interpenetration"):
            for x in (mr.get(k_) or [])[:4]:
                log(f"  merge {k_}: {json.dumps(x, default=str)[:220]}")
        log("  (FINAL121 rule: a merge-FAIL candidate ranks last; scene.json above is the --write_on_fail version)")
    log(f"view it: ./blk view tmpl/r12/cand/{name}/scene.json <frame> -o cand_{name}_<frame>.png ; plan: tmpl top {name},own")
    log(f"TMPL_CAND OK {name} merge {st} traj {tnum(r.get('traj'))} hard {r.get('hard_sum')} gates {r.get('gates_sum')} ({r['sec']} s)")

def rank_key(r):
    ca = r.get("check_all") or {}; h = r.get("hard") or {}
    t = tnum(r.get("traj"))
    return (int(str(r.get("merge", "")).startswith("FAIL")), int((t if t is not None else 1) > 0), r.get("hard_sum") if r.get("hard_sum") is not None else 999,
            int((ca.get("oob_bld") if ca else 1) > 0), ca.get("THIN", 999) if ca else 999, ca.get("V601", 999) if ca else 999,
            h.get("thin3") or 0, (h.get("fins") or 0) + (h.get("floating") or 0) + (h.get("tilted") or 0))

def do_cands(a):
    rows = []
    bm = RT.md5f(RT.base_path())
    for d in sorted(glob.glob(R("cand", "*", "check.json"))):
        r = jl(d, {}) or {}; m = jl(os.path.join(os.path.dirname(d), "meta.json"), {}) or {}
        r["stale"] = m.get("base_md5") != bm; rows.append(r)
    if not rows:
        print("no candidates yet: tmpl cand own / fp3 / fp4"); print("TMPL_CANDS 0"); return 1
    rows.sort(key=rank_key)
    print("FINAL121 pick order (merge FAIL last -> traj non-ped violations -> hard items -> building OOB_ROAD gate -> THIN -> V3D_601 -> thin3 -> fins+floating+tilted).")
    print("This is the zero-token ranking only; YOU decide after looking at the frames / plan (err_c: ./blk metrics tmpl/r12/cand/<n>/scene.json).")
    print("| rank | cand | bld | merge | traj | hard | gates | OOB bld | THIN | V601 | thin3 | fins+flt+tilt | stale |")
    for i, r in enumerate(rows):
        ca = r.get("check_all") or {}; h = r.get("hard") or {}
        print(f"| {i + 1} | {r.get('name')} | {r.get('n_bld')} | {r.get('merge')} | {tnum(r.get('traj'))} | {r.get('hard_sum')} | {r.get('gates_sum')} | {ca.get('oob_bld')} | "
              f"{ca.get('THIN')} | {ca.get('V601')} | {h.get('thin3')} | {(h.get('fins') or 0) + (h.get('floating') or 0) + (h.get('tilted') or 0)} | {'STALE' if r.get('stale') else ''} |")
    print(f"TMPL_CANDS {len(rows)} first {rows[0].get('name')}")

def do_top(a):
    import numpy as np, cv2
    names = RT.parse_ids(a.name or "own")
    sc = {n: jl(R("cand", n, "scene.json") if n not in ("scene", "base") else (os.path.join(RT.WORK, "scene.json") if n == "scene" else RT.base_path())) for n in names}
    sc = {n: s for n, s in sc.items() if s}
    if not sc:
        raise SystemExit("no such candidate")
    sys.path.insert(0, f"{C3}/exp_v24/geom_checks")
    import gclib as G
    first = next(iter(sc.values()))
    cams = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in first.get("frames") or []])
    lo = cams[:, :2].min(0) - 80; hi = cams[:, :2].max(0) + 80; res = 0.25 * max(1.0, (hi - lo).max() / 600)
    W, H = [int(x) for x in np.ceil((hi - lo) / res)]
    tiles = []
    for n, s in sc.items():
        im = np.full((H, W, 3), 245, np.uint8)
        def px(q):
            q = (np.asarray(q, float)[:, :2] - lo) / res; return np.stack([q[:, 0], H - 1 - q[:, 1]], 1).astype(np.int32)
        for o in s["objects"]:
            c = str(o.get("category", "")).lower()
            col = None
            if c in G.DRIVE_CATS:
                col = (200, 200, 200)
            elif c in G.BLD_CATS:
                col = (200, 90, 60)
            elif c == "wall":
                col = (160, 160, 40)
            elif o.get("kind") in ("dynamic",):
                col = None
            if col is None:
                continue
            if "poly" in o:
                cv2.fillPoly(im, [px(o["poly"])], col)
            for b in (o.get("parts") or []):
                if "center" in b and "size" in b:
                    q, _, _ = RT_rect(b)
                    cv2.fillPoly(im, [px(q)], col); cv2.polylines(im, [px(q)], True, (20, 30, 90) if c in G.BLD_CATS else col, 1)
        cv2.polylines(im, [px(cams)], False, (0, 0, 255), 2)
        cv2.putText(im, n, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        tiles.append(im)
    out = R(f"top_{'_'.join(sc)}.png"); cv2.imwrite(out, np.concatenate(tiles, 1))
    print(f"plan view (blue = buildings, teal = walls, grey = road, red = camera path; {res:.2f} m/px): {os.path.relpath(out, RT.WORK)}")
    print("TMPL_TOP OK")

def RT_rect(b):
    import numpy as np
    c = np.asarray(b["center"], float); s = np.abs(np.asarray(b["size"], float)); Rm = np.asarray(b.get("R", np.eye(3)), float)
    q = np.array([c + Rm @ (s * np.array([i, j, 0]) / 2) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return q, c[2] - s[2] / 2, c[2] + s[2] / 2

def src_of(n):
    if n == "clip":
        return R("clip", "scene.json")
    if n.startswith("post/"):
        return R("post", n.split("/", 1)[1], "scene.json")
    return R("cand", n, "scene.json")

def do_adopt(a):
    s = src_of(a.name)
    if not os.path.exists(s):
        raise SystemExit(f"nothing to adopt at {os.path.relpath(s, RT.WORK)}")
    if a.name not in ("clip",) and not a.name.startswith("post/"):
        m = jl(R("cand", a.name, "meta.json"), {}) or {}
        if m.get("base_md5") != RT.md5f(RT.base_path()):
            raise SystemExit(f"candidate {a.name} was built from an older tmpl/base.json: re-run `cand {a.name}` (or `begin` first if you edited scene.json)")
    sj = os.path.join(RT.WORK, "scene.json"); os.makedirs(RT.T("_old"), exist_ok=True)
    shutil.copyfile(sj, RT.T("_old", f"scene_before_adopt_{a.name.replace('/', '_')}_{time.strftime('%H%M%S')}.json")); shutil.copyfile(s, sj)
    open(R("adopted.jsonl"), "a").write(json.dumps(dict(t=time.strftime("%m-%d %H:%M:%S"), name=a.name, md5=RT.md5f(sj))) + "\n")
    print(f"scene.json <- {os.path.relpath(s, RT.WORK)} (previous scene.json in tmpl/_old/). Run `tmpl begin` before other tmpl layer tools, then ./blk metrics + views.")
    print(f"TMPL_ADOPT OK {a.name}")

def do_clip(a):
    key = RT.key_of(a); sj = os.path.join(RT.WORK, "scene.json"); d = R("clip")
    if os.path.exists(d):
        os.makedirs(R("_old"), exist_ok=True); shutil.move(d, R("_old", f"clip_{time.strftime('%H%M%S')}"))
    steps = tuple(RT.parse_ids(a.steps or "road,traj,road,rca"))
    if any(s not in ("road", "traj", "rca") for s in steps):
        raise SystemExit("--steps: road, traj, rca (comma list, order kept)")
    out, info = clip_chain(key, sj, d, steps)
    shutil.copyfile(out, f"{d}/scene.json")
    r = full_check(key, f"{d}/scene.json", f"{d}/chk")
    print("clip chain on scene.json: " + "; ".join(info)); print("  " + fmt_check(r))
    print("TMPL_CLIP OK -> tmpl/r12/clip/scene.json (adopt clip to use it)")

def reg_counts(key, scene, d):
    os.makedirs(d, exist_ok=True)
    rc = child(OPY, f"{REG}/probe.py", ["--scene", scene, "--out", f"{d}/probe.json", "--ref", "none", "--nosky", "--key", key], f"{d}/probe.log", timeout=1500)
    det = (jl(f"{d}/probe.json", {}) or {}).get("det")
    if rc != 0 or det is None:
        return None
    sys.path.insert(0, REG)
    import regcore as RC, cases as CS
    S = jl(scene); out = {}
    for c in CS.CASES:
        names = c.get("detector") or []
        if c.get("severity") not in ("gate", "report") or not names or str(names[0]).startswith("meta:"):
            continue
        try:
            n, _ = RC.case_count(dict(detector=names), det, S, None)
        except Exception:
            n = None
        out[c["id"]] = dict(n=n, sev=c["severity"], cls=c.get("cls"), title=c.get("title"), det=names)
    jd(out, f"{d}/registry.json"); return out

def reg_gate(rg):
    return None if rg is None else sum(int(v["n"] or 0) for v in rg.values() if v["sev"] == "gate")

def post_prep(key, src, d):

    if os.path.exists(d):
        os.makedirs(R("_old"), exist_ok=True); shutil.move(d, R("_old", f"post_prep_{time.strftime('%H%M%S')}"))
    os.makedirs(d)
    st = merge_bld(key, src, f"{d}/merge", base=src)
    mi = f"{d}/merge/scene.json" if os.path.exists(f"{d}/merge/scene.json") else src
    rc = child(OPY, TYP, ["--in", mi, "--out", f"{d}/ty", "--report", f"{d}/merge/merge_report.json"], f"{d}/ty.log")
    ty = f"{d}/ty/scene.json" if os.path.exists(f"{d}/ty/scene.json") else mi
    return dict(merge=st, ty_rc=rc, ty=ty, report=f"{d}/merge/merge_report.json", ty_line=tail(f"{d}/ty.log", 1)[:200])

def f16_one(key, pp, sub, skip):
    d = R("post", sub)
    if os.path.exists(d):
        os.makedirs(R("_old"), exist_ok=True); shutil.move(d, R("_old", f"post_{sub}_{time.strftime('%H%M%S')}"))
    os.makedirs(d)
    rc2 = child(GPY, F16, ["--in", pp["ty"], "--out", f"{d}/f16", "--key", key, "--report", pp["report"], "--skip", skip], f"{d}/f16.log", timeout=1500)
    out = f"{d}/f16/scene.json" if os.path.exists(f"{d}/f16/scene.json") else pp["ty"]
    shutil.copyfile(out, f"{d}/scene.json")
    summ = ((jl(f"{d}/f16/f16_log.json", {}) or {}).get("summary") or {})
    return dict(sub=sub, skip=skip, f16_rc=rc2, f16_status=summ.get("status"), f16_line=tail(f"{d}/f16.log", 1)[:300], **pp)

def post_eval(key, scene, d):
    r = full_check(key, scene, f"{d}/chk"); r["registry"] = reg_counts(key, scene, f"{d}/reg"); r["reg_gate"] = reg_gate(r["registry"])
    jd(r, f"{d}/check.json"); return r

def four(r):
    return dict(gates=r.get("gates_sum"), traj=tnum(r.get("traj")), hard=r.get("hard_sum"), reg_gate=r.get("reg_gate"))

def do_post(a):
    key = RT.key_of(a); sj = os.path.join(RT.WORK, "scene.json"); skip = a.skip or "R"; sub = a.sub or ("p_" + skip.replace(",", ""))
    t0 = time.time(); pp = post_prep(key, sj, R("post", "_prep")); p = f16_one(key, pp, sub, skip); d = R("post", sub)
    r = post_eval(key, f"{d}/scene.json", d); b = post_eval(key, pp["ty"], R("post", "_prep", "tyck"))
    print(f"post {sub}: merge self-test {p['merge']}, tree_yield rc {p['ty_rc']}, f16_post --skip {skip} rc {p['f16_rc']} status {p['f16_status']}")
    print("  f16: " + p["f16_line"])
    print("  ty  (before f16): " + json.dumps(four(b)))
    print("  f16 (result)    : " + json.dumps(four(r)))
    worse = [k for k, v in four(r).items() if v is not None and four(b)[k] is not None and v > four(b)[k]]
    print("  worse than ty: " + (", ".join(worse) if worse else "none") + ("  -> run `tmpl postab` to find the step and skip only that step" if worse else ""))
    print(f"TMPL_POST OK {sub} worse {len(worse)} ({round(time.time() - t0)} s) -> tmpl/r12/post/{sub}/scene.json ; `adopt post/{sub}` to use it")

def do_postab(a):
    key = RT.key_of(a); sj = os.path.join(RT.WORK, "scene.json"); t0 = time.time()
    sets = [s.strip() for s in (a.sets or "R;R,C;R,K;R,C,K").split(";") if s.strip()]
    from concurrent.futures import ThreadPoolExecutor
    pp = post_prep(key, sj, R("post", "_prep"))
    with ThreadPoolExecutor(min(4, len(sets))) as ex:
        res = list(ex.map(lambda s: f16_one(key, pp, "ab_" + s.replace(",", ""), s), sets))
    with ThreadPoolExecutor(min(4, len(sets) + 1)) as ex:
        evs = list(ex.map(lambda p: post_eval(key, R("post", p["sub"], "scene.json"), R("post", p["sub"])), res))
        base = post_eval(key, pp["ty"], R("post", "_prep", "tyck"))
    b4 = four(base); rows = []
    print("rule: a step that makes check_all gates / traj violations / hard / registry gate WORSE than ty is skipped")
    print("alone; among the sets with all four <= ty take the one that skips the fewest steps.  ty = " + json.dumps(b4))
    print("| set (--skip) | gates | traj | hard | reg_gate | all <= ty | f16 status |")
    for p, r in zip(res, evs):
        f = four(r); ok = all(f[k] is None or b4[k] is None or f[k] <= b4[k] for k in f); rows.append((p, f, ok))
        print(f"| {p['skip']} | {f['gates']} | {f['traj']} | {f['hard']} | {f['reg_gate']} | {'yes' if ok else 'NO'} | {p['f16_status']} |")
    okr = [x for x in rows if x[2]]
    ch = min(okr, key=lambda x: (len(x[0]["skip"].split(",")), x[0]["skip"])) if okr else None
    if ch:
        print(f"rule choice: --skip {ch[0]['skip']} -> `adopt post/{ch[0]['sub']}`")
    else:
        print("rule choice: no set keeps all four <= ty -> keep the ty version (post sets all worse); `adopt` nothing or inspect the frames")
    print(f"TMPL_POSTAB OK {len(rows)} sets choice {ch[0]['sub'] if ch else 'none'} ({round(time.time() - t0)} s)")

def do_check(a):
    key = RT.key_of(a); s = RT.inside(a.name or "scene.json")
    d = R("chk", time.strftime("%H%M%S")); r = full_check(key, s, d)
    ca = r.get("check_all") or {}
    print(fmt_check(r)); print("check_all counts: " + json.dumps(ca.get("counts") or {}))
    print(f"TMPL_CHECK OK traj {tnum(r.get('traj'))} hard {r.get('hard_sum')} gates {r.get('gates_sum')} (details {os.path.relpath(d, RT.WORK)}/check.json)")

def do_registry(a):
    key = RT.key_of(a); s = RT.inside(a.name or "scene.json"); d = R("reg", time.strftime("%H%M%S"))
    rg = reg_counts(key, s, d)
    if rg is None:
        raise SystemExit("registry probe failed: " + tail(f"{d}/probe.log", 4))
    hit = {k: v for k, v in rg.items() if v["n"]}
    print("defect registry (class-wide, no gold reference: *_ref detectors skipped)")
    for k, v in sorted(hit.items()):
        print(f"  {k} [{v['sev']}] {v['cls']} {v['title'][:40]}: {v['n']}")
    print(f"TMPL_REGISTRY OK gate_hits {reg_gate(rg)} cases_hit {len(hit)}/{len(rg)} (details {os.path.relpath(d, RT.WORK)}/registry.json)")

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_run":
        w = sys.argv[3]; script = sys.argv[4]; RT.install_guard(w)
        import runpy
        sys.argv = [script] + sys.argv[5:]; sys.path.insert(0, os.path.dirname(script))
        runpy.run_path(script, run_name="__main__"); return
    if len(sys.argv) > 1 and sys.argv[1] in OLD:
        os.execv(sys.executable, [sys.executable, os.path.join(C8, "v8b", "r8b_tools.py")] + sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=NEW); ap.add_argument("name", nargs="?", default="")
    ap.add_argument("--work", default="."); ap.add_argument("--key", default=""); ap.add_argument("--from", dest="frm", default="")
    ap.add_argument("--steps", default=""); ap.add_argument("--skip", default=""); ap.add_argument("--sub", default=""); ap.add_argument("--sets", default="")
    a = ap.parse_args()
    if a.skip and any(s not in "ABTCFEHGKRD" or len(s) != 1 for s in RT.parse_ids(a.skip)):
        raise SystemExit("--skip: comma list of f16 steps A,B,T,C,F,E,H,G,K,R,D")
    RT.install_guard(a.work); os.makedirs(RT.T(), exist_ok=True); os.makedirs(R(), exist_ok=True)
    os.chdir(RT.WORK)
    fn = dict(cand=do_cand, cands=do_cands, top=do_top, adopt=do_adopt, clip=do_clip, post=do_post, postab=do_postab, check=do_check, registry=do_registry)[a.cmd]
    rc = fn(a)
    sys.exit(rc if isinstance(rc, int) else 0)

if __name__ == "__main__":
    main()

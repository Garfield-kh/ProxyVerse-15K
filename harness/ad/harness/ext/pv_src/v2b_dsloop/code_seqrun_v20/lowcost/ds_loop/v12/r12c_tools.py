

import collections, json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r12b_tools as TB
T = TB.T; RT = T.RT; jl, jd = T.jl, T.jd
POSTAB_THREADS = int(os.environ.get("R12C_POSTAB_THREADS", "8"))
TREE_RULES = ("crown_cap", "trunk_inside")

_merge0 = T.merge_bld

def _tree_only(rep):
    if rep.get("conflicts") or rep.get("dup_ids") or rep.get("duplicates"):
        return False
    ip = rep.get("interpenetration") or []
    if not ip:
        return False
    for x in ip:
        cats = {str(x.get("a_cat", "")).lower(), str(x.get("b_cat", "")).lower()}
        r = str(x.get("rule", ""))
        if not (cats & {"building", "house"}) or not (cats & {"tree", "palm tree", "palm"}) or not any(t in r for t in TREE_RULES):
            return False
    return True

def merge_bld(key, bld_scene, O, base=None):
    st = _merge0(key, bld_scene, O, base=base)
    if base is not None or not str(st).startswith("FAIL"):
        return st
    rep = jl(f"{O}/merge_report.json", {}) or {}
    if not _tree_only(rep) or not os.path.exists(f"{O}/scene.json"):
        return st
    ty = f"{O}/ty"
    if os.path.exists(ty):
        shutil.move(ty, f"{O}/ty_old_{time.strftime('%H%M%S')}")
    rc = T.child(T.OPY, T.TYP, ["--in", f"{O}/scene.json", "--out", ty, "--report", f"{O}/merge_report.json"], f"{O}/ty.log")
    lg = jl(f"{ty}/tree_yield_log.json", {}) or {}
    ck = (lg.get("check") or {}); af = ck.get("after") or {}
    ok = rc == 0 and os.path.exists(f"{ty}/scene.json") and af.get("merge_trunk_inside", 1) == 0 and af.get("merge_crown_cap", 1) == 0\
        and not ck.get("new_other_conflicts")
    sm = lg.get("summary") or {}
    if not ok:
        T.log(f"  r12c: merge FAIL is only building-vs-your-tree pairs; tree_yield_post did not clear them (rc {rc}, after {json.dumps(af)}) -> stays FAIL")
        return st
    shutil.copyfile(f"{O}/scene.json", f"{O}/scene_mergefail.json"); shutil.copyfile(f"{ty}/scene.json", f"{O}/scene.json")
    n = len(rep.get("interpenetration") or [])
    T.log(f"  r12c: merge FAIL was {n} building-vs-your-tree pair(s) only -> trees yielded (tree_yield_post: moved {sm.get('moved')}, "
          f"scaled {sm.get('scaled')}); merge rule (a)/(c) now 0 -> status ok_ty")
    return f"ok_ty({n})"

T.merge_bld = merge_bld
_rank0 = T.rank_key

def rank_key(r):

    k = _rank0(r)
    return k[:3] + (int(str(r.get("merge", "")).startswith("ok_ty")),) + k[3:]

T.rank_key = rank_key

_cand0 = T.do_cand

def do_cand(a):
    sj = os.path.join(RT.WORK, "scene.json"); S = jl(sj)
    c = collections.Counter(o.get("id") for o in S["objects"]); dup = [k for k, v in c.items() if v > 1 and k is not None]
    if dup:
        seen = collections.Counter(); ren = []
        for o in S["objects"]:
            i = o.get("id")
            if i in dup:
                seen[i] += 1
                if seen[i] > 1:
                    o["id"] = f"{i}_dup{seen[i]}"; ren.append(o["id"])
        os.makedirs(RT.T("_old"), exist_ok=True); shutil.copyfile(sj, RT.T("_old", f"scene_before_dedup_{time.strftime('%H%M%S')}.json"))
        jd(S, sj); RT.do_begin(None, quiet=True)
        T.log(f"r12c: scene.json had {len(dup)} duplicate object id(s) ({', '.join(map(str, dup[:6]))}) - renamed the extra copies "
              f"({', '.join(ren[:6])}) and re-ran begin (duplicate ids make every candidate merge FAIL)")
    return _cand0(a)

T.do_cand = do_cand

def _postab_core(a):
    key = RT.key_of(a); sj = os.path.join(RT.WORK, "scene.json"); t0 = time.time()
    sets = [s.strip() for s in (a.sets or TB.SETS).split(";") if s.strip()]
    from concurrent.futures import ThreadPoolExecutor
    pp = T.post_prep(key, sj, T.R("post", "_prep"))
    with ThreadPoolExecutor(min(POSTAB_THREADS, len(sets))) as ex:
        res = list(ex.map(lambda s: T.f16_one(key, pp, "ab_" + s.replace(",", ""), s), sets))
    with ThreadPoolExecutor(min(POSTAB_THREADS, len(sets) + 1)) as ex:
        fb = ex.submit(T.post_eval, key, pp["ty"], T.R("post", "_prep", "tyck"))
        evs = list(ex.map(lambda p: T.post_eval(key, T.R("post", p["sub"], "scene.json"), T.R("post", p["sub"])), res))
        base = fb.result()
    b4 = T.four(base); rows = []
    print("rule: a step that makes check_all gates / traj violations / hard / registry gate WORSE than ty is skipped")
    print("alone; among the sets with all four <= ty take the one that skips the fewest steps.  ty = " + json.dumps(b4))
    print("| set (--skip) | gates | traj | hard | reg_gate | all <= ty | f16 status |")
    for p, r in zip(res, evs):
        f = T.four(r); ok = all(f[k] is None or b4[k] is None or f[k] <= b4[k] for k in f); rows.append((p, f, ok))
        print(f"| {p['skip']} | {f['gates']} | {f['traj']} | {f['hard']} | {f['reg_gate']} | {'yes' if ok else 'NO'} | {p['f16_status']} |")
    okr = [x for x in rows if x[2]]
    ch = min(okr, key=lambda x: (len(x[0]["skip"].split(",")), x[0]["skip"])) if okr else None
    choice = ("post/" + ch[0]["sub"]) if ch else "post/ty"
    jd(dict(t=time.strftime("%m-%d %H:%M:%S"), choice=choice, ty=b4, md5_in=RT.md5f(sj),
            rows=[dict(skip=p["skip"], four=f, ok=ok) for p, f, ok in rows]), T.R("post", "postab_choice.json"))
    if ch:
        print(f"rule choice: --skip {ch[0]['skip']} -> `adopt post/{ch[0]['sub']}`")
    else:
        print("rule choice: no set keeps all four <= ty -> `adopt post/ty` (tree_yield only, as the reference did)")
    print(f"TMPL_POSTAB OK {len(rows)} sets choice {choice} ({round(time.time() - t0)} s)")

def do_postab(a):
    print("(R12C: the sets also skip H (ground apron) / G (ground patches); if no set is <= ty, the rule choice is post/ty, the tree-yield-only version.)")
    return _postab_core(a)

T.do_postab = do_postab

def do_ruleadopt(what):
    rc_path = T.R("rule_choice.json"); rc = jl(rc_path, {}) or {}
    if what == "cand":
        bm = RT.md5f(RT.base_path()); rows = []
        for f in sorted(__import__("glob").glob(T.R("cand", "*", "check.json"))):
            r = jl(f, {}) or {}; m = jl(os.path.join(os.path.dirname(f), "meta.json"), {}) or {}
            if m.get("base_md5") == bm:
                rows.append(r)
        if not rows:
            print("ruleadopt cand: no non-stale candidate (run `tmpl cand own` / fp3 / fp4 first)"); print("TMPL_RULEADOPT FAIL cand none"); return 1
        rows.sort(key=T.rank_key); name = rows[0].get("name")
        order = [f"{r.get('name')}({r.get('merge')})" for r in rows]
    elif what == "post":
        pc = jl(T.R("post", "postab_choice.json"), {}) or {}
        name = pc.get("choice")
        if not name:
            print("ruleadopt post: no postab choice yet (run `tmpl postab`)"); print("TMPL_RULEADOPT FAIL post none"); return 1
        if pc.get("md5_in") != RT.md5f(os.path.join(RT.WORK, "scene.json")):
            print("ruleadopt post: scene.json changed after the postab run - run `tmpl postab` again"); print("TMPL_RULEADOPT FAIL post stale"); return 1
        order = [f"{r['skip']}:{'ok' if r['ok'] else 'worse'}" for r in pc.get("rows", [])]
    else:
        raise SystemExit("ruleadopt cand|post")

    class _A:
        pass
    aa = _A(); aa.name = name; aa.key = ""; aa.frm = ""
    T.do_adopt(aa)
    if what == "cand":
        RT.do_begin(None, quiet=True)
    rc[what] = dict(t=time.strftime("%m-%d %H:%M:%S"), name=name, order=order, md5=RT.md5f(os.path.join(RT.WORK, "scene.json")))
    jd(rc, rc_path)
    print(f"rule choice adopted: {name}  (order: {', '.join(order)})" + ("; tmpl/base.json re-frozen" if what == "cand" else ""))
    print(f"TMPL_RULEADOPT OK {what} {name}")

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "ruleadopt":
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("name", nargs="?", default="cand"); ap.add_argument("--work", default=".")
        ap.add_argument("--key", default="")
        a = ap.parse_args()
        RT.install_guard(a.work); os.makedirs(RT.T(), exist_ok=True); os.makedirs(T.R(), exist_ok=True); os.chdir(RT.WORK)
        rc = do_ruleadopt(a.name)
        sys.exit(rc if isinstance(rc, int) else 0)
    T.main()

if __name__ == "__main__":
    main()

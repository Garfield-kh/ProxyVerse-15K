#!/usr/bin/env python
"""lowcost_v21: score init / teacher / DeepSeek [/ third] of one scene with EXACTLY the teacher scoring code, into lowcost_v21/eval/<key>.json
(never touches hd_v20/eval or indoor_v20/eval).
  driving (waymo / nuscenes): eval_h.py functions = FE.counts (fragments), FE.score (final_test err_c / absrel / hole, CPU raster),
          FE.ad_check (AD a-e), road_flat.check (AD f, road flatness), people_check  -- as post_b30.sh does it.
  indoor (scannetpp / ca1m): eval_in.py functions = in_check.InCheck.check (indoor checks a-e incl. floor flatness, fragments,
          duplicates), FE.counts; final_test = the run's std/metrics.json written by the tool server's final_free (as eval_in.py).
  python eval_lc.py --key K [--arm deepseek --arm third]   (init and expert are scored too unless --skip-base)"""
import argparse, json, os, sys, time
P = os.environ["V2B_PROJ"]; C = f"{P}/code/blockout_gold/gold_seqrun_v20"
G = f"{P}/blockout/gold_seqrun_v20"; LC = f"{P}/blockout/lowcost_v21"; OUT = f"{LC}/eval"
EXPERT = {  # the teacher run of each pick (std, first round)
    "waymo_30779396576054160_1880_000_1900_000": "src-a", "waymo_13619063687271391084_1519_680_1539_680": "src-b",
    "waymo_4537254579383578009_3820_000_3840_000": "src-b", "nuscenes_scene-0553": "src-a", "nuscenes_scene-0399": "src-a",
    "nuscenes_scene-0916": "src-a", "scannetpp_d6bb698875": "src-a", "scannetpp_95d525fbfd": "src-a",
    "scannetpp_10242d1eaf": "src-b", "ca1m_42897890": "src-a", "ca1m_48458714": "src-a", "ca1m_43649451": "src-a"}


def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d


def arms(key, extra):
    ds = key.split("_")[0]; a = EXPERT[key]
    if ds in ("waymo", "nuscenes"):
        st = jl(f"{LC}/deepseek/{key}/state.json") or {}
        init = st.get("start_scene") or f"{G}/v2far/{key}/init_scene.json"
        out = [("init", init, None), ("expert", f"{G}/batch30_v20/{a}/{key}/std/scene.json", None)]
    else:
        IN = f"{G}/indoor_v20"
        out = [("init", f"{IN}/{key}/init_scene.json", (f"{IN}/{a}/{key}/std/metrics.json", "start")),
               ("expert", f"{IN}/{a}/{key}/std/scene.json", (f"{IN}/{a}/{key}/std/metrics.json", "free"))]
    for x in extra:
        out.append((x, f"{LC}/{x}/{key}/std/scene.json", (f"{LC}/{x}/{key}/std/metrics.json", "free")))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--skip-base", action="store_true"); a = ap.parse_args()
    key = a.key; ds = key.split("_")[0]; os.makedirs(OUT, exist_ok=True); fn = f"{OUT}/{key}.json"
    res = jl(fn) or dict(key=key, src_label=EXPERT[key])
    todo = [x for x in arms(key, a.arm) if not (a.skip_base and x[0] in ("init", "expert") and x[0] in res)]
    if ds in ("waymo", "nuscenes"):
        sys.path.insert(0, f"{C}/v2far/hd"); sys.path.insert(0, f"{C}/v2far")
        import eval_h as EH, road_flat as RF
        for tag, p, _ in todo:
            if not os.path.exists(p):
                print("missing", tag, p); continue
            sc = json.load(open(p)); t0 = time.time()
            r = dict(scene=p, counts=EH.FE.counts(sc, True)); r["counts"].pop("dup_detail", None)
            r["score"] = EH.FE.score(key, sc, "cpu"); r["ad"] = EH.FE.ad_check(key, sc); r["people"] = EH.people_check(sc)
            try:
                r["flat"] = RF.check(key, sc)
            except Exception as e:
                r["flat"] = dict(pass_=None, line=f"flatness check failed: {e}")
            r["final_test"] = (r["score"] or {}).get("final_test"); r["secs"] = round(time.time() - t0, 1); res[tag] = r
            print(key, tag, r["final_test"], "frag", r["counts"]["frag_obj_5cm_1L"], r["ad"].get("line", ""), r["flat"].get("line", ""), flush=True)
            json.dump(res, open(fn + ".tmp", "w"), indent=1, default=float); os.replace(fn + ".tmp", fn)
    else:
        sys.exit("indoor keys (ScanNet++ / CA-1M) of the low-cost loop are not part of this release (indoor/eval_in.py not shipped)")
        sys.path.insert(0, f"{C}/indoor")
        import eval_in as EI, in_check as IC
        Ck = IC.InCheck(f"{G}/indoor_v20/_staging/{key}")
        for tag, p, (mp, vk) in todo:
            if not os.path.exists(p):
                print("missing", tag, p); continue
            sc = json.load(open(p)); r_, _ = Ck.check(sc); cn = EI.FE.counts(sc, False); cn.pop("dup_detail", None)
            V = (jl(mp) or {}).get("versions") or {}
            res[tag] = dict(scene=p, final_test=(V.get(vk) or {}).get("final_test"), incheck={x: r_[x] for x in r_ if x not in ("dup_detail",)},
                            in_line=Ck.line(r_), in_text=Ck.text(r_), counts=cn)
            print(key, tag, res[tag]["final_test"], res[tag]["in_line"], "frag", cn["frag_obj_5cm_1L"], flush=True)
            json.dump(res, open(fn + ".tmp", "w"), indent=1, default=float); os.replace(fn + ".tmp", fn)


if __name__ == "__main__":
    main()

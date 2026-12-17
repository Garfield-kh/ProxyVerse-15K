#!/usr/bin/env python
"""[gold_new eval_g2: copy of object_tmpl/eval_ot.py; merged G2 scenes change the object count (buildings/vehicles), so the per-family / per-object part is only computed when counts match, else famid = all 0 (err_c and counts unchanged in meaning)]
object_tmpl: err_c before / after on the sensor (LiDAR) depth of the standard frame sets (final_test, referee),
same renderer / adapter / frame sets / gt_depth as fc_eval.score (eval_far adapter on v2far/_staging), plus:
  obj_err_c[fam] : the same err_c restricted to pixels that a REPLACED object of that family covers in EITHER render
                   (fam = tree / sign / light / furniture / all)
  counts         : fc_eval.counts (fragments frag_obj_5cm_1L / frag_prim_5cm_1L, objects)
  python eval_g2.py --key K --base A.json --new B.json --out OUT.json"""
import argparse, json, os, sys, time
import numpy as np
P = os.environ["V2B_PROJ"]
sys.path.insert(0, f"{P}/code/blockout_gold/gold_seqrun_v20/v2far")
import eval_far as EF
FE = EF.FE
FAMS = ("tree", "sign", "light", "furniture")


def run(key, scenes, famid, device):
    import gpu_render as GR, people_patch
    people_patch.install(GR); ad = FE.adapter(key); fs = ad.frame_sets(); scale = ad.ref_scale; R = GR.Raster(device)
    out = {}
    for name in ("final_test", "referee"):
        fr = fs[name]; rend = {}
        for tag, sc in scenes.items():
            rend[tag] = GR.passes(json.loads(json.dumps(sc)), fr, scale, raster=R, scene_dir=None)
        keys = ["all"] + list(FAMS); rep = famid > 0; nobj = len(famid)
        pe = {t: np.zeros(nobj) for t in scenes}; pn = np.zeros(nobj)
        acc = {t: dict(e=0.0, n=0, **{f"e_{k}": 0.0 for k in keys}, **{f"n_{k}": 0 for k in keys}) for t in scenes}
        for f in fr:
            gts = None; fm = {}
            for tag, ps in rend.items():
                d, i = ps[f][:2]
                if gts is None:
                    gts = ad.gt_depth(f, d.shape[1], d.shape[0])
                fi = famid[np.clip(i - 1, -1, len(famid) - 1)] * (i > 0)
                for k_, v in enumerate(FAMS, 1):
                    fm[(tag, v)] = fi == k_
            valid = gts > 0
            masks = {v: np.logical_or.reduce([fm[(t, v)] for t in scenes]) for v in FAMS}
            masks["all"] = np.logical_or.reduce(list(masks.values()))
            ids = {t: np.clip(rend[t][f][1] - 1, -1, nobj - 1) for t in scenes}
            own = np.where(rep[ids["new"]] & (ids["new"] >= 0), ids["new"], np.where(rep[ids["base"]] & (ids["base"] >= 0), ids["base"], -1))
            om = valid & (own >= 0); pn += np.bincount(own[om], minlength=nobj)
            for tag, ps in rend.items():
                d, i = ps[f][:2]; d = np.abs(d)
                e = np.where(i > 0, np.minimum(np.abs(d - gts) / np.maximum(gts, 1e-6), 1.0), 1.0)
                pe[tag] += np.bincount(own[om], weights=e[om], minlength=nobj)
                a = acc[tag]; a["e"] += float(e[valid].sum()); a["n"] += int(valid.sum())
                for k in keys:
                    m = valid & masks[k]; a[f"e_{k}"] += float(e[m].sum()); a[f"n_{k}"] += int(m.sum())
        out[name] = {t: dict(err_c=a["e"] / max(a["n"], 1), n_px=a["n"], n_frames=len(fr),
                             obj_err_c={k: (a[f"e_{k}"] / a[f"n_{k}"] if a[f"n_{k}"] else None) for k in keys},
                             obj_px={k: a[f"n_{k}"] for k in keys}) for t, a in acc.items()}
        out[name]["per_object"] = {str(j): dict(px=int(pn[j]), base=float(pe["base"][j]), new=float(pe["new"][j])) for j in np.nonzero(pn)[0]}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--base", required=True); ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); a = ap.parse_args(); t0 = time.time()
    scenes = {"base": json.load(open(a.base)), "new": json.load(open(a.new))}
    nb, nn = len(scenes["base"]["objects"]), len(scenes["new"]["objects"])
    if nb == nn: famid = np.array([FAMS.index(o["obj_tmpl"]["family"]) + 1 if "obj_tmpl" in o else 0 for o in scenes["new"]["objects"]] + [0])
    else: famid = np.zeros(max(nb, nn) + 1, dtype=int)
    res = dict(key=a.key, base=a.base, new=a.new, rule=__doc__)
    res["score"] = run(a.key, scenes, famid, a.device)
    res["counts"] = {}
    for t, sc in scenes.items():
        c = FE.counts(sc, True); c.pop("dup_detail", None); res["counts"][t] = c
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    s = res["score"]["final_test"]
    fmt = lambda x: "-" if x is None else "%.4f" % x
    print(a.key, "final_test err_c %.4f -> %.4f" % (s["base"]["err_c"], s["new"]["err_c"]),
          " ".join(f"{k} {fmt(s['base']['obj_err_c'][k])}->{fmt(s['new']['obj_err_c'][k])}" for k in ("all",) + FAMS),
          "frag", res["counts"]["base"].get("frag_obj_5cm_1L"), "->", res["counts"]["new"].get("frag_obj_5cm_1L"),
          res["counts"]["base"].get("frag_prim_5cm_1L"), "->", res["counts"]["new"].get("frag_prim_5cm_1L"), res["secs"], "s", flush=True)


if __name__ == "__main__":
    main()

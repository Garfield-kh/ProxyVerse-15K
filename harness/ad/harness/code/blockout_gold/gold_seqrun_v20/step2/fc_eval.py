

import argparse, json, os, sys, time, glob
import numpy as np
P = (__import__('os').environ['V2B_PROJ'])
O = f"{P}/blockout/init_seq_vs_clip_v20"
FC = f"{P}/blockout/gold_seqrun_v20/step2/_facade_check"
for p in (f"{P}/archive/workspace_v14/harness_gt_v33", f"{P}/code/common/scripts", f"{P}/code/blockout_gold/blk_v17"):
    sys.path.insert(0, p)
OUTDOOR = {"waymo": True, "nuscenes": True, "ca1m": False, "scannetpp": False}
ANON = {"other_structure", "other_object", "unknown_object", "unknown", "object", "box", "other", "clutter", ""}
GROUNDISH = {"ground", "road", "sidewalk", "terrain", "floor", "crosswalk", "road_marking", "curb", "water", "grass", "parking"}

def adapter(key):
    import pkg_adapter as PA
    ds, seq = key.split("_", 1)
    PA.ST = f"{O}/staging/a"; PA.OUTDOOR = dict(PA.OUTDOOR, **OUTDOOR)
    cls = type(f"A_{ds}", (PA.PkgAdapter,), {"ds": ds})
    return cls(seq)

def score(key, sc, device):
    import hg_core as C, gpu_render as GR, people_patch
    people_patch.install(GR); ad = adapter(key); fs = ad.frame_sets(); scale = ad.ref_scale; R = GR.Raster(device); r = {}
    for name in ("final_test", "referee"):
        fr = fs[name]; ps = GR.passes(json.loads(json.dumps(sc)), fr, scale, raster=R, scene_dir=None); tot = np.zeros(5)
        for f in fr:
            d, i = ps[f][:2]; d = np.abs(d); tot += C.frame_stats(d, i, ad.gt_depth(f, d.shape[1], d.shape[0]))
        r[name] = C.summarize(tot); r[name]["n_frames"] = len(fr)
    return r

def adref(key):

    out = f"{O}/adref/{key}"
    if os.path.exists(f"{out}/lidar_rays.npz"):
        return out
    import prep_adref as PAD, vol_check as VC
    ds = key.split("_")[0]; st = f"{O}/staging/a/{key}"
    os.makedirs(f"{st}/bridge", exist_ok=True)
    if not os.path.exists(f"{st}/bridge/LABELS_TO_SCENE.json"):
        json.dump(dict(kind="identity", T_pkg_to_scene=np.eye(4).tolist(), note="init_seq_vs_clip_v20: inits are built in package coordinates"),
                  open(f"{st}/bridge/LABELS_TO_SCENE.json", "w"))
    src = open(PAD.__file__).read()
    a1 = 'st = f"{R19}/_staging/{key}"'; a2 = 'f"{R19}_strict1/{ds}/scenes/{key}/materials/'
    assert src.count(a1) == 1 and src.count(a2) == 2
    src = src.replace(a1, f'st = "{st}"').replace(a2, 'f"{M}/')
    ns = {"__name__": "prep_adref_v20"}; exec(compile(src, PAD.__file__, "exec"), ns)
    ns["OUT"] = f"{O}/adref"; sys.argv = [sys.argv[0], "--key", key]; ns["main"]()
    Ov, X, FI = VC.make_rays(f"{st}/materials", np.eye(4), ds)
    Pp = np.load(f"{st}/materials/points.npz")["P"].astype(np.float32)
    np.savez_compressed(f"{out}/lidar_rays.npz", O=Ov.astype(np.float32), X=X, fi=FI, P=Pp)
    return out

def ad_check(key, sc):
    import ad_check2 as A
    ref = adref(key); ad = A.ADCheck(ref); ad.set_init({"objects": []})
    r, _ = ad.check(sc)
    keep = {k: v for k, v in r.items() if not isinstance(v, (list, dict)) or k == "pass"}
    keep["vol_rows"] = [{k: v for k, v in x.items() if k in ("id", "category", "why", "V", "fail", "reasons")} for x in (r.get("vol_rows") or [])][:40] if isinstance(r.get("vol_rows"), list) else None
    keep["line"] = ad.line(r)
    return keep

def parts_of(o):
    ps = o.get("parts") or o.get("boxes") or []
    out = []
    for p in ps:
        c = np.array(p["center"], float); s = np.abs(np.array(p["size"], float)); R = np.array(p.get("R", np.eye(3)), float)
        out.append((c, s, R))
    return out

def inside(X, parts):
    m = np.zeros(len(X), bool)
    for c, s, R in parts:
        l = (X - c) @ R; m |= np.all(np.abs(l) <= s / 2 + 1e-6, 1)
    return m

def sample(parts, n, rng):
    vols = np.array([np.prod(s) for _, s, _ in parts]); w = vols / max(vols.sum(), 1e-12); X = []
    for (c, s, R), k in zip(parts, rng.multinomial(n, w)):
        if k:
            X.append((rng.random((k, 3)) - 0.5) * s @ R.T + c)
    return np.concatenate(X) if X else np.zeros((0, 3))

def counts(sc, outdoor):
    import hg_core as C
    nb = nobj = 0; frag_obj = frag_prim = 0; anon = 0; stat = []; cats = {}
    for o in sc["objects"]:
        if "poly" in o or not o.get("boxes") or o.get("kind") in ("dynamic", "human"):
            continue
        nobj += 1; cat = str(o.get("category", "")); cats[cat] = cats.get(cat, 0) + 1
        try:
            bl = C.obj_boxes(o)
        except Exception:
            bl = o["boxes"]
        for b in bl:
            nb += 1; s = np.sort(np.array(b["size"], float))
            if s[0] < 0.05 or np.prod(s) < 0.001:
                frag_prim += 1
        try:
            lo, hi = C.obj_aabb(o); e = np.sort(np.asarray(hi) - np.asarray(lo))
            if e[0] < 0.05 or np.prod(e) < 0.001:
                frag_obj += 1
        except Exception:
            lo = hi = None
        if cat in ANON:
            anon += 1
        if lo is not None and cat not in GROUNDISH:
            stat.append((o.get("id"), cat, np.asarray(lo, float), np.asarray(hi, float), parts_of(o)))

    rng = np.random.default_rng(0); dup_pairs = []; vol = {}
    for i in range(len(stat)):
        for j in range(i + 1, len(stat)):
            a, b = stat[i], stat[j]
            if a[1] != b[1] or np.any(a[3] < b[2]) or np.any(b[3] < a[2]):
                continue
            Pa, Pb = a[4], b[4]
            if not Pa or not Pb:
                continue
            va = sum(np.prod(s) for _, s, _ in Pa); vb = sum(np.prod(s) for _, s, _ in Pb)
            Xa = sample(Pa, 1500, rng); Xb = sample(Pb, 1500, rng)
            fa = inside(Xa, Pb).mean(); fb = inside(Xb, Pa).mean()
            inter = 0.5 * (fa * va + fb * vb); iou = inter / max(va + vb - inter, 1e-12)
            cont = fa if va <= vb else fb
            if iou >= 0.5 or cont >= 0.8:
                dup_pairs.append(dict(a=a[0], b=b[0], cat=a[1], iou=round(float(iou), 3), contain=round(float(cont), 3)))
    dup_objs = sorted({p["a"] for p in dup_pairs} | {p["b"] for p in dup_pairs}, key=str)
    nd = sum(1 for o in sc["objects"] if o.get("kind") in ("dynamic", "human"))
    return dict(objects=nobj, boxes=nb, dynamic=nd, poly=sum(1 for o in sc["objects"] if "poly" in o), frag_obj_5cm_1L=frag_obj, frag_prim_5cm_1L=frag_prim,
                anonymous=anon, dup_pairs=len(dup_pairs), dup_objects=len(dup_objs), dup_detail=dup_pairs[:60], cats=cats)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    ds = a.key.split("_")[0]; R = f"{FC}/runs/{a.key}/{a.arm}"
    if os.path.exists(f"{R}/eval.json") and not a.force:
        print("done", a.key, a.arm); return
    sc = json.load(open(f"{R}/init_old.json")); t0 = time.time(); out = dict(key=a.key, arm=a.arm)
    out["counts"] = counts(sc, OUTDOOR[ds]); t1 = time.time()
    out["score"] = score(a.key, sc, a.device); t2 = time.time()
    if ds in ("waymo", "nuscenes"):
        out["ad"] = ad_check(a.key, sc)
    t3 = time.time(); out["secs"] = dict(counts=round(t1 - t0, 1), score=round(t2 - t1, 1), ad=round(t3 - t2, 1))
    json.dump(out, open(f"{R}/eval.json", "w"), indent=1, default=float)
    s = out["score"]["final_test"]
    print("eval", a.key, a.arm, "err_c %.4f hole %.4f" % (s["err_c"], s["hole"]), {k: out["counts"][k] for k in ("objects", "frag_obj_5cm_1L", "anonymous", "dup_objects")},
          out.get("ad", {}).get("line", ""), out["secs"], flush=True)

if __name__ == "__main__":
    main()

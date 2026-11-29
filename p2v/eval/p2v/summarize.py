"""Aggregate per-clip metric json files into the proxy-to-video tables.

Per column: mean over clips, except rotation = median over clips of the per-clip mean rotation error and failure rate = share of clips
with rotation error > 90 deg; 95% intervals by clip-level bootstrap. Only clips present in all files of all listed methods are used.
--subsets: physai, waymo, nuscenes, nymeria-unseen_home, nymeria-seen_home, outdoor, or "all" (all keys of --keys pooled; paper tables).
--objpos_json: one merged object-recall json for all methods (from object_recall.py). --fvd 1 adds <runs>/<method>/fvd_<subset>.json.
  python summarize.py --index test_index.json --runs <runs> --methods a,b --subsets all --keys keys.txt [--objpos_json objA.json] [--fvd 1]
"""
import json, os, sys, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def subset_of(e): return f"nymeria-{e.get('test_tier')}" if e.get("domain") == "indoor" else e.get("subset") or e["key"].split("_")[0]
ap = argparse.ArgumentParser(); ap.add_argument("--methods", required=True); ap.add_argument("--subsets", default="physai,waymo,nuscenes")
ap.add_argument("--title", default="Proxy-to-video results"); ap.add_argument("--runs", required=True, help="directory with <method>/{metrics_a4,metrics_a0,lpips,struct}.json"); ap.add_argument("--keys", default="")
ap.add_argument("--index", required=True, help="test index json (gives the subset of every key)")
ap.add_argument("--pairs", default=""); ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--seed", type=int, default=1_114, help="bootstrap seed")
ap.add_argument("--fvd", type=int, default=0); ap.add_argument("--no_ci", action="store_true"); ap.add_argument("--sup", type=int, default=1); ap.add_argument("--objpos", type=int, default=1); ap.add_argument("--objpos_json", default="")
a = ap.parse_args()
E = {e["key"]: e for e in json.load(open(a.index)) if e["split"].startswith("test")}
KL = None
if a.keys:
    KL = [l.strip() for l in open(a.keys) if l.strip()]
    bad = [k for k in KL if k not in E]; assert not bad, f"keys not in the test split: {bad[:5]}"
KS = set(KL) if KL else set(E)
EXP = {}
for k in KS: EXP[subset_of(E[k])] = EXP.get(subset_of(E[k]), 0) + 1
EXP["all"] = len(KS)
meths = a.methods.split(","); REF = ["_real", "_blockout"]
def ld(m, f):
    p = f"{a.runs}/{m}/{f}"
    return (p, {k: v for k, v in json.load(open(p)).items() if k != "_meta"}) if os.path.exists(p) else (p, None)
D = {m: {f: ld(m, f + ".json") for f in ("metrics_a4", "metrics_a0", "lpips", "struct", "objpos")} for m in meths}
if a.objpos_json:
    _oj = {k: v for k, v in json.load(open(a.objpos_json)).items() if k != "_meta"}
    for m in meths: D[m]["objpos"] = (a.objpos_json, _oj)
def val(m, f, k, key):
    src = m if m not in REF else meths[0]
    d = D[src][f][1]
    if not d or k not in d: return None
    v = d[k].get(m); v = v.get(key) if isinstance(v, dict) else None
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v
def stat(x, how):
    return float(x.mean()) if how == "mean" else float(np.median(x)) if how == "median" else float((x > 90).mean())
def vec(m, f, key, ks):
    return np.array([np.nan if (v := val(m, f, k, key)) is None else v for k in ks], float)
def boot_ci(x, how, idx):
    ok = np.isfinite(x)
    bs = [stat(x[i][ok[i]], how) for i in idx if ok[i].any()]
    return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if bs else (None, None)
def f1(v, key, how):
    if v is None: return "—"
    if how == "fail": return f"{100 * v:.1f}%"
    return f"{v:.2f}" if ("rot" in key or "jump" in key or "psnr" in key) else f"{v:.4f}"
def cell(x, key, how, idx, n):
    ok = np.isfinite(x)
    if not ok.any(): return "—"
    v = stat(x[ok], how); s = f1(v, key, how)
    if not a.no_ci and idx is not None:
        lo, hi = boot_ci(x, how, idx); s += f" [{f1(lo, key, how)}, {f1(hi, key, how)}]"
    if ok.sum() != n: s += f" (n={int(ok.sum())})"
    return s
MAIN = [("ATE↓", "metrics_a4", "ate_rel", "mean"), ("Rot.° median↓", "metrics_a4", "rot_deg", "median"), ("failure rate↓", "metrics_a4", "rot_deg", "fail"),
        ("depth AbsRel vs real↓", "struct", "depth_absrel_vs_real_excl0", "mean"),
        ("PSNR↑", "metrics_a4", "psnr_vs_real_excl0", "mean"), ("SSIM↑", "metrics_a4", "ssim_vs_real_excl0", "mean"), ("LPIPS↓", "lpips", "lpips_vs_real_excl0", "mean"),
        ("first-frame PSNR", "metrics_a4", "first_psnr", "mean")]
SUP = [("depth AbsRel vs proxy↓ (target = _real row, not 0)", "metrics_a4", "depth_absrel_vs_blockout_excl0", "mean"), ("first-frame jump (0→1)", "metrics_a4", "first_jump", "mean"), ("ATE (anchor 0)↓", "metrics_a0", "ate_rel", "mean"), ("Rot.° median (anchor 0)↓", "metrics_a0", "rot_deg", "median"), ("failure rate (anchor 0)↓", "metrics_a0", "rot_deg", "fail"),
       ("ATE (incl. frame 0 / anchor 0)↓", "metrics_a0", "ate_rel", "mean"),
       ("ATE vs Pi3X proxy camera (anchor 4)", "metrics_a4", "ate_rel_proxycam", "mean"), ("Rot.° median vs Pi3X proxy camera (anchor 4)", "metrics_a4", "rot_deg_proxycam", "median"),
       ("ATE vs Pi3X proxy camera (anchor 0)", "metrics_a0", "ate_rel_proxycam", "mean"), ("Rot.° median vs Pi3X proxy camera (anchor 0)", "metrics_a0", "rot_deg_proxycam", "median"),
       ("PSNR (incl. frame 0)", "metrics_a4", "psnr_vs_real_incl0", "mean"), ("LPIPS (incl. frame 0)", "lpips", "lpips_vs_real_incl0", "mean"), ("edge F1 vs real", "struct", "edge_f1_vs_real_excl0", "mean")]
SUP = [c for c in SUP if c[0] != "ATE (incl. frame 0 / anchor 0)↓"]
AOBJ = [("object recall@0.5↑", "objpos", "recall_excl0", "mean"), ("object centre offset / diagonal↓", "objpos", "cen_off_excl0", "mean")]
AOBJ_SUP = [("object precision@0.5↑ (unannotated vehicles count as false positives)", "objpos", "precision_excl0", "mean")]
if not a.objpos: AOBJ = []; AOBJ_SUP = []
NA = {"_real": ("psnr", "ssim", "lpips", "first_psnr", "depth_absrel_vs_real", "edge"), "_blockout": ("first_psnr", "first_jump")}
pairs = [p.split("-", 1) for p in a.pairs.split(",") if p]
for p in pairs: assert p[0] in meths + REF and p[1] in meths + REF, f"pair {p}: method not in --methods"
out = [f"# {a.title}", "", (f"keys: {len(KL)} from {os.path.basename(a.keys)}" if KL else "keys: whole test split"),
       f"Intervals: clip-level bootstrap 95% ({a.boot} resamples, seed {a.seed}, same indices for all methods and paired differences). Per-frame metrics start at frame 1.", ""]
for s in a.subsets.split(","):
    sk = sorted(k for k in KS if s == "all" or subset_of(E[k]) == s)
    have = {m: set(D[m]["metrics_a4"][1] or {}) & set(D[m]["metrics_a0"][1] or {}) & set(D[m]["lpips"][1] or {}) & set(D[m]["struct"][1] or {}) for m in meths}
    ks = [k for k in sk if all(k in have[m] for m in meths)]
    n = len(ks); full = n == EXP.get(s, 0)
    idx = np.random.default_rng(a.seed).integers(0, n, size=(a.boot, n)) if n else None
    out += [f"## {s} (n = {n} / expected {EXP.get(s, 0)}, {'complete' if full else 'INCOMPLETE'})", ""]
    blocks = [("Main (camera on frames 4..48 anchored at frame 4; per-frame metrics from frame 1)", MAIN + (AOBJ if not s.startswith("nymeria") else []))]
    if a.sup: blocks.append(("Supplementary", SUP + (AOBJ_SUP if not s.startswith("nymeria") else [])))
    for title, cols in blocks:
        out += [f"### {title}", "", "| method | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for m in meths + REF:
            cells = []
            for _, f, key, how in cols:
                if m in NA and key.startswith(NA[m]): cells.append("—"); continue
                cells.append(cell(vec(m, f, key, ks), key, how, idx, n) if n else "—")
            out.append(f"| {m} | " + " | ".join(cells) + " |")
        out.append("")
        if pairs and n:
            out += [f"Paired differences ({title.split()[0]}; same {n} clips, A − B, [95% interval])", "", "| pair | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
            for A_, B_ in pairs:
                cells = []
                for _, f, key, how in cols:
                    if any(mm in NA and key.startswith(NA[mm]) for mm in (A_, B_)): cells.append("—"); continue
                    xa, xb = vec(A_, f, key, ks), vec(B_, f, key, ks); ok = np.isfinite(xa) & np.isfinite(xb)
                    if not ok.any(): cells.append("—"); continue
                    d0 = stat(xa[ok], how) - stat(xb[ok], how)
                    bs = [stat(xa[i][ok[i]], how) - stat(xb[i][ok[i]], how) for i in idx if ok[i].any()]
                    lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
                    g = (lambda v: f"{100 * v:+.1f}pt") if how == "fail" else (lambda v: f"{v:+.2f}" if ("rot" in key or "jump" in key or "psnr" in key) else f"{v:+.4f}")
                    cells.append(f"{g(d0)} [{g(lo)}, {g(hi)}]" + ("" if ok.sum() == n else f" (n={int(ok.sum())})"))
                out.append(f"| {A_} − {B_} | " + " | ".join(cells) + " |")
            out.append("")
    if a.sup and n:
        key = "depth_absrel_vs_blockout_excl0"; xr = vec("_real", "metrics_a4", key, ks)
        out += [f"Depth AbsRel vs proxy: method − _real (supplementary; same {n} clips, difference of clip means, [95% interval])", "", "| method | method − _real |", "|---|---|"]
        for m in meths + ["_blockout"]:
            xa = vec(m, "metrics_a4", key, ks); ok = np.isfinite(xa) & np.isfinite(xr)
            if not ok.any(): out.append(f"| {m} | — |"); continue
            d0 = xa[ok].mean() - xr[ok].mean(); bs = [xa[i][ok[i]].mean() - xr[i][ok[i]].mean() for i in idx if ok[i].any()]
            out.append(f"| {m} | {d0:+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]" + ("" if ok.sum() == n else f" (n={int(ok.sum())})") + " |")
        out.append("")
    if a.fvd:
        fv = []
        for m in meths:
            p = f"{a.runs}/{m}/fvd_{s}.json"
            if os.path.exists(p):
                F = json.load(open(p)).get(m, {})
                fv.append(f"- {m}: FVD {F.get('fvd', float('nan')):.1f} (bootstrap 95% [{F.get('boot_p2_5', float('nan')):.1f}, {F.get('boot_p97_5', float('nan')):.1f}], n_real {F.get('n_real')} / n_gen {F.get('n_gen')}) `{os.path.basename(p)}`")
        if fv: out += ["FVD (I3D, 16 frames from frame 1, paired clip bootstrap 1000):", ""] + fv + [""]
    rc = sorted({(D[meths[0]]['metrics_a4'][1] or {}).get(k, {}).get('ref_cam') for k in ks} - {None})
    out += [f"Reference camera (ATE / rotation): {', '.join(rc)} (scene_json = scene camera; pi3_on_proxy = Pi3X on the proxy video)", ""]
out += ["## Sources (each number aggregates these json files over the listed keys; _real / _blockout come from the first method's files)", ""]
for m in meths:
    for f, (p, d) in D[m].items(): out.append(f"- {m} {f}: `{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}`" + ("" if d else " (missing)"))
print("\n".join(out))

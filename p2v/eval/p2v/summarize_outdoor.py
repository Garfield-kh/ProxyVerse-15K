"""Outdoor proxy-to-video table with the keyframe-based camera columns (paper setting for the outdoor test clips).

Same aggregation as summarize.py (clip mean; rotation = median over clips of the per-clip mean rotation error; failure rate = share of
clips with rotation error > 90 deg; clip-level bootstrap 95% intervals), but the camera columns come from keyframe_camera.py:
  --cam_main C  (keyframe + PnP frames, metrics_kfC.json; paper Rot. / ATE)
  --cam_sup I,A,B,P  supplementary: I = keyframe + interpolated frames (metrics_kfI.json), A = keyframes only (metrics_kfA.json),
                     B = standard frames 4,8,...,48 (metrics_a4.json), P = PnP frames only (metrics_kfP.json).
All variants drop frame 0 and anchor at the first remaining frame. Each subset lists the number of poses per clip of every variant.
Only clips present in metrics_a4 / metrics_a0 / lpips / struct and in the camera files of --cam_main and --cam_sup (except P) of all
methods are used. Subsets: all (paper), fps15 (clips at about 15 fps), fps12 (about 12 fps).
  python summarize_outdoor.py --index test_index.json --runs <runs> --methods a,b --keys keys_outdoor.txt [--pairs a-b] [--fvd 1]
"""
import json, os, sys, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--methods", required=True); ap.add_argument("--subsets", default="all")
ap.add_argument("--title", default="Proxy-to-video results, outdoor"); ap.add_argument("--runs", required=True, help="directory with <method>/{metrics_a4,metrics_a0,lpips,struct,metrics_kfC,...}.json"); ap.add_argument("--keys", default="")
ap.add_argument("--index", required=True, help="test index json (gives the fps of every key)")
ap.add_argument("--pairs", default=""); ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--seed", type=int, default=1_114, help="bootstrap seed")
ap.add_argument("--fvd", type=int, default=0); ap.add_argument("--no_ci", action="store_true"); ap.add_argument("--sup", type=int, default=1)
ap.add_argument("--cam_main", default="C"); ap.add_argument("--cam_sup", default="I,A,B,P")
a = ap.parse_args()
E = {e["key"]: e for e in json.load(open(a.index)) if e["split"].startswith("test")}
def fps_group(k): return "15" if float(E[k]["fps"]) > 14 else "12"
def in_sub(k, s): return {"all": True, "fps15": fps_group(k) == "15", "fps12": fps_group(k) == "12"}[s]
KL = None
if a.keys:
    KL = [l.strip() for l in open(a.keys) if l.strip()]
    bad = [k for k in KL if k not in E]; assert not bad, f"keys not in the test split: {bad[:5]}"
KS = set(KL) if KL else set(E)
EXP = {}
for s_ in a.subsets.split(","): EXP[s_] = sum(in_sub(k, s_) for k in KS)
meths = a.methods.split(","); REF = ["_real", "_blockout"]
def ld(m, f):
    p = f"{a.runs}/{m}/{f}"
    return (p, {k: v for k, v in json.load(open(p)).items() if k != "_meta"}) if os.path.exists(p) else (p, None)
D = {m: {f: ld(m, f + ".json") for f in ("metrics_a4", "metrics_a0", "lpips", "struct", "metrics_kfC", "metrics_kfA", "metrics_kfP", "metrics_kfI")} for m in meths}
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
CAMV = {"C": ("metrics_kfC", "keyframe+PnP"), "I": ("metrics_kfI", "keyframe+interp"), "A": ("metrics_kfA", "keyframes only"), "B": ("metrics_a4", "frames 4..48"), "P": ("metrics_kfP", "PnP only")}
def camcols(v): f, t = CAMV[v]; return [(f"ATE↓ ({t})", f, "ate_rel", "mean"), (f"Rot.° median↓ ({t})", f, "rot_deg", "median"), (f"failure rate↓ ({t})", f, "rot_deg", "fail")]
CAM_SUP = [v for v in a.cam_sup.split(",") if v]; NEED = [CAMV[v][0] for v in [a.cam_main] + CAM_SUP if v != "P"]
MAIN = camcols(a.cam_main) + [("depth AbsRel vs real↓", "struct", "depth_absrel_vs_real_excl0", "mean"),
        ("PSNR↑", "metrics_a4", "psnr_vs_real_excl0", "mean"), ("SSIM↑", "metrics_a4", "ssim_vs_real_excl0", "mean"), ("LPIPS↓", "lpips", "lpips_vs_real_excl0", "mean"),
        ("first-frame PSNR", "metrics_a4", "first_psnr", "mean")]
SUP = [("depth AbsRel vs proxy↓ (target = _real row, not 0)", "metrics_a4", "depth_absrel_vs_blockout_excl0", "mean"), ("first-frame jump (0→1)", "metrics_a4", "first_jump", "mean"), ("ATE (anchor 0)↓", "metrics_a0", "ate_rel", "mean"), ("Rot.° median (anchor 0)↓", "metrics_a0", "rot_deg", "median"), ("failure rate (anchor 0)↓", "metrics_a0", "rot_deg", "fail"),
       ("ATE vs Pi3X proxy camera (anchor 4)", "metrics_a4", "ate_rel_proxycam", "mean"), ("Rot.° median vs Pi3X proxy camera (anchor 4)", "metrics_a4", "rot_deg_proxycam", "median"),
       ("ATE vs Pi3X proxy camera (anchor 0)", "metrics_a0", "ate_rel_proxycam", "mean"), ("Rot.° median vs Pi3X proxy camera (anchor 0)", "metrics_a0", "rot_deg_proxycam", "median"),
       ("PSNR (incl. frame 0)", "metrics_a4", "psnr_vs_real_incl0", "mean"), ("LPIPS (incl. frame 0)", "lpips", "lpips_vs_real_incl0", "mean"), ("edge F1 vs real", "struct", "edge_f1_vs_real_excl0", "mean")]
SUP = sum((camcols(v) for v in CAM_SUP), []) + [(c[0].replace("(anchor 0)", "(frames 0..48, anchor 0)"), *c[1:]) for c in SUP]
NA = {"_real": ("psnr", "ssim", "lpips", "first_psnr", "depth_absrel_vs_real", "edge"), "_blockout": ("first_psnr", "first_jump")}
pairs = [p.split("-", 1) for p in a.pairs.split(",") if p]
for p in pairs: assert p[0] in meths + REF and p[1] in meths + REF, f"pair {p}: method not in --methods"
out = [f"# {a.title}", "", (f"keys: {len(KL)} from {os.path.basename(a.keys)}" if KL else "keys: whole test split"),
       f"Intervals: clip-level bootstrap 95% ({a.boot} resamples, seed {a.seed}, same indices for all methods and paired differences). Per-frame metrics start at frame 1.", ""]
for s in a.subsets.split(","):
    sk = sorted(k for k in KS if in_sub(k, s))
    have = {m: set(D[m]["metrics_a4"][1] or {}) & set(D[m]["metrics_a0"][1] or {}) & set(D[m]["lpips"][1] or {}) & set(D[m]["struct"][1] or {}) & set.intersection(*[set(D[m][f][1] or {}) for f in NEED]) for m in meths}
    ks = [k for k in sk if all(k in have[m] for m in meths)]
    n = len(ks); full = n == EXP.get(s, 0)
    idx = np.random.default_rng(a.seed).integers(0, n, size=(a.boot, n)) if n else None
    out += [f"## {s} (n = {n} / expected {EXP.get(s, 0)}, {'complete' if full else 'INCOMPLETE'})", ""]
    def npose(v):
        if v == "B": return "12 per clip (frames 4,8,...,48)"
        d = D[meths[0]][CAMV[v][0]][1] or {}; x = np.array([d[k]["n_pose"] for k in ks if k in d and "n_pose" in d[k]])
        if not len(x): return "(missing)"
        return f"median {int(np.median(x))}, min {int(x.min())}, max {int(x.max())}; clips skipped for < 3 poses: {int((x < 3).sum())}; distribution " + ", ".join(f"{int(u)} x {int(c)} clips" for u, c in zip(*np.unique(x, return_counts=True)))
    out += ["Poses per clip used for alignment (frame 0 dropped): " + "; ".join(f"{v} ({CAMV[v][1]}) {npose(v)}" for v in [a.cam_main] + CAM_SUP), ""]
    blocks = [(f"Main (camera = {CAMV[a.cam_main][1]}, frame 0 dropped, anchor = first remaining frame; per-frame metrics from frame 1)", MAIN)]
    if a.sup: blocks.append(("Supplementary", SUP))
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
out += ["", "Notes: the outdoor clips are zero-shot for the driving baseline; window = 49 consecutive frames from frame 0 at the clip's own frame rate;",
        "reference camera = per-frame c2w of the outdoor scene (ATE is relative, independent of scene units). The reference trajectory has its own",
        "error (leave-one-out estimate, upper bound): translation about 0.05 m median / 0.2 m p90; rotation 0.105 deg median / 0.38 deg p90 on PnP",
        "frames and 0.252 deg / 1.22 deg on interpolated frames. PnP frames are more accurate in rotation, so the main columns use keyframe + PnP frames.", ""]
print("\n".join(out))



import json, os, re
HERE = os.path.dirname(os.path.abspath(__file__)); T = json.load(open(HERE + "/thr9b.json"))
def cls(st):
    return re.sub(r"_?v?\d+[A-Z]*$", "", st)
def pick(d, c):
    return d.get(c, d.get("*"))
def checks(stage, A, B, i0=None, i1=None, prior=()):
    c = cls(stage); f = []
    for p in prior:
        for bad in T["order"].get(c, []):
            if p.startswith(bad) and p != stage: f.append(f"order: {stage} after {p}"); break
    if A["road_m2"] >= T["road_small_base_m2"]:
        lo, hi = pick(T["road_ratio"], c); r = B["road_m2"] / max(A["road_m2"], 1)
        if r < lo or r > hi: f.append(f"road_ratio {r:.3f} ({A['road_m2']:.0f}->{B['road_m2']:.0f}) outside [{lo},{hi}]")
    if A["marks"] >= T["marks_min_base"] and c != "MARK_DEDUP":
        mx = pick(T["marks_ratio_max"], c); r = B["marks"] / max(A["marks"], 1)
        if r > mx: f.append(f"marks_ratio {r:.2f} ({A['marks']}->{B['marks']}) > {mx}")
    if i0 is not None and i1 is not None and i0 != "" and i1 != "":
        dm = pick(T["iou_drop_max"], c)
        if float(i0) - float(i1) > dm: f.append(f"road_iou_gold {float(i0):.3f}->{float(i1):.3f} drop > {dm}")
    k = "bld" if any(stage.startswith(x) for x in T["bld_stages"]) else "*"
    if B["bld_small"] - A["bld_small"] > T["bld_small_inc_max"][k]: f.append(f"bld_small {A['bld_small']}->{B['bld_small']} inc > {T['bld_small_inc_max'][k]}")
    if A["bld_parts"] >= 10 and B["bld_parts"] / max(A["bld_parts"], 1) > T["bld_parts_ratio_max"][k]: f.append(f"bld_parts {A['bld_parts']}->{B['bld_parts']} ratio > {T['bld_parts_ratio_max'][k]}")
    return f

def checks2(a2, b2):

    f = []
    d = b2["ovh_m2"] - a2["ovh_m2"]
    if d > T["overhead_inc_m2"] and b2["ovh_n"] > a2["ovh_n"]: f.append(f"overhead +{d:.0f} m2 ({a2['ovh_n']}->{b2['ovh_n']})")
    if a2.get("narrow") is not None and b2.get("narrow") is not None and b2["narrow"] - a2["narrow"] > T["narrow_inc_max"]: f.append(f"road45.NARROW {a2['narrow']}->{b2['narrow']}")
    for t in ("veh", "ped"):
        x, y = a2.get(f"gt_{t}_cov"), b2.get(f"gt_{t}_cov")
        if x is not None and y is not None and x - y > T["gt_cov_drop_max"]: f.append(f"GT {t} coverage {x}->{y} of {a2.get('gt_' + t)} (missing {b2.get('miss_' + t, [])[:5]})")
    return f
def relative(Bflat, Cflat):

    f = []
    for m in T["relative_metrics"]:
        b, c = Bflat.get(m), Cflat.get(m)
        if isinstance(b, (int, float)) and isinstance(c, (int, float)) and c > b: f.append(f"{m} {b}->{c} (relative to input)")
    return f



import json, os, re
HERE = os.path.dirname(os.path.abspath(__file__)); GD = json.load(open(HERE + "/gold_dist_physai.json"))
CAP = "quick.D46 quick.D45 quick.D42_74_n reg.ground_gap.n reg.ground_broken.n".split()
ERR_REVIEW_MAX = 0.03
def num(x):
    if isinstance(x, (int, float)) and not isinstance(x, bool): return float(x)
    return float(x) if re.match(r"^-?[\d.]+$", str(x)) else None
def cap(i, b): return max(b or 0, GD[i]["p90"])
def classify(kind, item, b, c, e0=None, e1=None):
    if kind in ("infra", "not_computed"): return "keep"
    c, b = num(c), num(b)
    if kind == "noinc" and item in CAP and c is not None and c <= cap(item, b): return "drop"
    if kind == "noinc" and item == "reg.ground_holes.n" and c is not None and c <= cap(item, b): return "review"
    if item == "sky.sky_below_horizon.n" and c is not None and c <= cap(item, b): return "review"
    if kind == "errc": return "review" if e1 - e0 <= ERR_REVIEW_MAX else "keep"
    if item in ("marks_ratio", "road_ratio"): return "review"
    return "keep"
def decide(reasons, e0=None, e1=None):

    if not reasons: return "PASS"
    o = [classify(x["kind"], x["item"], x.get("b"), x.get("c"), e0, e1) for x in reasons]
    if "keep" in o: return "FAIL"
    return "REVIEW" if "review" in o else "PASS"
SEV = (("n_block", "n_block"), ("ba_fwd", "block_ahead_fwd"), ("n_ego", "n_ego"), ("traj", "traj_support"), ("nan_inf", "nan_inf"))
def veto(a, b): return [n for k, n in SEV if (b.get(k) or 0) > (a.get(k) or 0)]

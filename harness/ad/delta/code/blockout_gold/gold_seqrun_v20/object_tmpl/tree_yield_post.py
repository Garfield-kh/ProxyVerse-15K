

import argparse, copy, json, math, os, sys, time, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import merge_gold3 as M

BLD = ("building", "house")
DRIVE = ("road", "crosswalk")
PERSON = ("person", "pedestrian", "human")
MAXD, STEP = 1.5, 0.1
ANG = (0, 30, -30, 60, -60)
SMIN, SSTEP = 0.60, 0.05
TRUNK_T, CAP_ENC, CAP_V, OV10_ENC, OV10_V = 0.2, 0.5, 0.5, 0.10, 0.05

def seed(s):
    M.RNG = np.random.default_rng(zlib.crc32(s.encode()))

def is_bld(o):
    return str(o.get("category", "")).lower() in BLD

def has_solid(o):
    S = M.solids(o) if (M.static(o) or o.get("parts")) else []
    if "poly" in o and not M.prism(o):
        return False
    return bool(S)

def trunk_idx(o):
    out = []
    for i, p in enumerate(o.get("parts") or []):
        sz = p["size"]; ax = p.get("axis"); ax = 2 if ax is None else int(ax)
        if p.get("shape", "box") == "cyl" and ax == 2 and max(sz[0], sz[1]) <= 1.0 and sz[2] >= 1.5 * max(sz[0], sz[1]):
            out.append(i)
    return out

def trunk_xy_r(o):

    ts = M.trunk_solids(o)
    return [(s[1][:2], max(s[3][0], s[3][1]) / 2, s[1][2] - s[3][2] / 2, s[1][2] + s[3][2] / 2) for s in ts]

def moved(o, d):
    t = copy.deepcopy(o); d3 = np.array([d[0], d[1], 0.0])
    for p in t.get("parts") or []:
        p["center"] = (np.asarray(p["center"], float) + d3).tolist()
    for b in t.get("boxes") or []:
        b["center"] = (np.asarray(b["center"], float) + d3).tolist()
    return t

def _corners(c, R, sz):
    return np.asarray(c, float) + (np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)]) * np.asarray(sz, float)) @ np.asarray(R, float).T

def scaled(o, s):
    t = copy.deepcopy(o); parts = t.get("parts") or []
    if not parts:
        b = t["boxes"][0]; c = np.asarray(b["center"], float); sz = np.asarray(b["size"], float)
        base = c - np.asarray(b["R"], float)[:, 2] * sz[2] / 2
        b["center"] = (base + s * (c - base)).tolist(); b["size"] = (sz * s).tolist()
        return t
    ti = trunk_idx(t)
    if not ti:
        return None
    base = np.mean([np.asarray(parts[i]["center"], float) - np.array([0, 0, parts[i]["size"][2] / 2]) for i in ti], 0)
    for i, p in enumerate(parts):
        if i in ti:
            continue
        c = np.asarray(p["center"], float); p["center"] = (base + s * (c - base)).tolist(); p["size"] = (np.asarray(p["size"], float) * s).tolist()
    crown = [p for i, p in enumerate(parts) if i not in ti]
    if crown:
        top = max(_corners(p["center"], p["R"], p["size"])[:, 2].max() for p in crown)
        for i in ti:
            p = parts[i]; z0 = p["center"][2] - p["size"][2] / 2
            if z0 + p["size"][2] > top:
                h = max(top - z0, 0.5); p["size"][2] = h; p["center"][2] = z0 + h / 2
    for b in t.get("boxes") or []:
        R = np.asarray(b["R"], float); C = np.vstack([_corners(p["center"], p["R"], p["size"]) for p in parts]) @ R
        lo, hi = C.min(0), C.max(0); b["center"] = (R @ ((lo + hi) / 2)).tolist(); b["size"] = (hi - lo).tolist()
    return t

def near(bbA, bbB, pad=0.0):
    return np.all(bbA[0] - pad <= bbB[1]) and np.all(bbB[0] - pad <= bbA[1])

def blocking(rows, strict):
    return any(r["flags"] for r in rows) if strict else any(f in ("trunk_inside", "crown_cap") for r in rows for f in r["flags"])

def bld_eval(T, gT, blds, key):

    rows = []; tr = M.trunk_solids(T)
    for bid, gB in blds:
        if not near(gT[5], gB[5]):
            continue
        seed(key + bid); ov = M.pair_ov(gT, gB)
        if ov <= 0:
            continue
        sh = M.share_inside(tr, gB) if tr else 0.0; enc = ov / max(gT[1], 1e-6)
        fl = [f for f, c in (("trunk_inside", sh > TRUNK_T), ("crown_cap", enc > CAP_ENC and ov > CAP_V), ("ov10", enc > OV10_ENC and ov > OV10_V)) if c]
        rows.append(dict(building=bid, ov_m3=round(ov, 3), enc=round(enc, 3), trunk_share=round(sh, 3), flags=fl))
    return rows

def humans_hits(T, gT, H):
    if H is None:
        return 0
    lo, hi = gT[5]; m = np.all((H[:, :3] >= lo - 1.0) & (H[:, :3] <= hi + 1.0), 1)
    if not m.any():
        return 0
    Hc = H[m]; n = int(M._in(gT[2], Hc[:, :3]).sum())
    for xy, r, z0, z1 in trunk_xy_r(T):
        d = np.hypot(Hc[:, 0] - xy[0], Hc[:, 1] - xy[1]); hz0 = Hc[:, 2] - Hc[:, 4] / 2; hz1 = Hc[:, 2] + Hc[:, 4] / 2
        n += int(((d < r + Hc[:, 3] + 0.05) & (hz1 > z0) & (hz0 < z1)).sum())
    return n

def in_drive(T, D):
    return any(M._pip(V, np.array([xy]))[0] for xy, r, z0, z1 in trunk_xy_r(T) for V in D if np.all(V.min(0) <= xy) and np.all(xy <= V.max(0)))

def others_state(T, gT, oth, key):
    st = {}; tr = M.trunk_solids(T)
    for oid, (X, gX) in oth.items():
        if not near(gT[5], gX[5], 0.0):
            continue
        seed(key + oid); ov = M.pair_ov(gT, gX)
        if ov <= 0:
            continue
        sh = M.share_inside(tr, gX) if tr else 0.0
        txs = M.trunk_solids(X) if M.is_tree(X) else []
        shx = M.share_inside(txs, gT) if txs else 0.0
        st[oid] = (ov, sh, shx)
    return st

def ok_vs_others(T, gT, oth, st0, key):
    st = others_state(T, gT, oth, key)
    for oid, (ov, sh, shx) in st.items():
        X, gX = oth[oid]; o0 = st0.get(oid, (0.0, 0.0, 0.0))
        if sh - o0[1] > TRUNK_T or shx - o0[2] > TRUNK_T:
            return False, f"trunk_into:{oid}"
        if not M.is_tree(X) and ov - o0[0] > max(0.05, 0.05 * min(gT[1], gX[1])):
            return False, f"overlap_growth:{oid}:{ov - o0[0]:.2f}"
    return True, ""

def merge_rule(T, gT, X, gX, base_i, gbase, key):

    seed(key + "m" + X["id"]); ov = M.pair_ov(gT, gX); vmin = max(min(gT[1], gX[1]), 1e-6); ob = 0.0
    measured = T["id"] in base_i and X["id"] in base_i and M.static(base_i[T["id"]]) and M.static(base_i[X["id"]])
    if measured:
        for o in (base_i[T["id"]], base_i[X["id"]]):
            if o["id"] not in gbase:
                gbase[o["id"]] = M.geom(o)
        ob = M.pair_ov(gbase[T["id"]], gbase[X["id"]])
    if ov - ob <= max(0.05, 0.05 * vmin):
        return []
    bad = []; tr = M.trunk_solids(T); sh = M.share_inside(tr, gX) if tr else 0.0
    shb = M.share_inside(M.trunk_solids(base_i[T["id"]]), gbase[X["id"]]) if (measured and M.trunk_solids(base_i[T["id"]])) else 0.0
    enc = ov / max(gT[1], 1e-6)
    if tr and sh - shb > 0.2:
        bad.append("trunk_inside")
    if enc > 0.5 and ov - ob > 0.5:
        bad.append("crown_cap")
    return bad

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="", help="merge_report.json (for the base path of the merge-rule check); default: next to --in")
    a = ap.parse_args(); t0 = time.time()
    if os.path.exists(f"{a.out}/scene.json") or os.path.exists(f"{a.out}/tree_yield_log.json"):
        print("refuse: output exists", a.out); sys.exit(3)
    S = json.load(open(a.inp)); key = os.path.basename(os.path.dirname(os.path.abspath(a.inp)))
    rp = a.report or os.path.join(os.path.dirname(a.inp), "merge_report.json")
    base_i = {}
    if os.path.exists(rp):
        bp = json.load(open(rp)).get("base")
        if bp and os.path.exists(bp):
            base_i = {o["id"]: o for o in json.load(open(bp))["objects"]}
    objs = S["objects"]
    trees = [i for i, o in enumerate(objs) if M.is_tree(o) and (o.get("parts") or o.get("boxes")) and M.static(o)]
    blds, skipped_bld = [], []
    for o in objs:
        if is_bld(o):
            if has_solid(o):
                seed(o["id"]); blds.append((o["id"], M.geom(o)))
            else:
                skipped_bld.append(o["id"])
    oth = {}
    for o in objs:
        if is_bld(o) or not M.static(o) or "poly" in o or not M.solids(o):
            continue
        seed(o["id"]); oth[o["id"]] = (o, M.geom(o))
    D = [np.asarray(o["poly"], float)[:, :2] for o in objs if "poly" in o and str(o.get("category", "")).lower() in DRIVE]
    hb = [np.r_[b["center"], np.abs(np.asarray(b["size"], float)[:2]).max() / 2, b["size"][2]] for o in objs
          if (o.get("kind") == "human" or str(o.get("category", "")).lower() in PERSON) for b in (o.get("boxes") or [])]
    H = np.array(hb) if hb else None
    gbase = {}; log = dict(input=a.inp, key=key, rule=__doc__, n_trees=len(trees), n_buildings=len(blds), buildings_without_solid=skipped_bld, trees=[])
    out = copy.deepcopy(S)
    for ti in trees:
        T = objs[ti]; gT = oth[T["id"]][1]; kk = key + T["id"]
        rows = bld_eval(T, gT, blds, kk)
        if not any(r["flags"] for r in rows):
            continue
        ent = dict(id=T["id"], category=T.get("category"), parts=len(T.get("parts") or []), before=rows)
        st0 = others_state(T, gT, {k: v for k, v in oth.items() if k != T["id"]}, kk)
        oth_x = {k: v for k, v in oth.items() if k != T["id"]}
        drive0 = in_drive(T, D); hum0 = humans_hits(T, gT, H)

        bad_ids = {r["building"] for r in rows if r["flags"]}; X = gT[0]; m = np.zeros(len(X), bool)
        for bid, gB in blds:
            if bid in bad_ids:
                m |= M._in(gB[2], X)
        cT = X[:, :2].mean(0) if len(X) else gT[3][:2]
        v = cT - X[m, :2].mean(0) if m.sum() >= 5 else np.zeros(2)
        if np.linalg.norm(v) < 0.05:
            v = cT - np.mean([(g[5][0][:2] + g[5][1][:2]) / 2 for b, g in blds if b in bad_ids], 0)
        v = v / max(np.linalg.norm(v), 1e-9) if np.linalg.norm(v) > 1e-6 else np.array([1.0, 0.0])
        ent["away_dir"] = [round(float(x), 3) for x in v]
        res = None
        for strict in (True, False):
            if res:
                break
            pass_ = strict; why = {}
            for k in range(1, int(round(MAXD / STEP)) + 1):
                for ang in ANG:
                    c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang)); dv = np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]]) * k * STEP
                    T2 = moved(T, dv); seed(kk + "g"); g2 = M.geom(T2)
                    r2 = bld_eval(T2, g2, blds, kk)
                    if blocking(r2, strict):
                        why["building"] = why.get("building", 0) + 1; continue
                    if not drive0 and in_drive(T2, D):
                        why["drivable"] = why.get("drivable", 0) + 1; continue
                    if humans_hits(T2, g2, H) > hum0:
                        why["human"] = why.get("human", 0) + 1; continue
                    okk, wr = ok_vs_others(T2, g2, oth_x, st0, kk)
                    if not okk:
                        why[wr.split(":")[0]] = why.get(wr.split(":")[0], 0) + 1; continue
                    res = ("move", T2, r2, dict(dxy=[round(float(dv[0]), 3), round(float(dv[1]), 3)], dist=round(k * STEP, 2), angle_deg=ang)); break
                if res:
                    break
            ent["move_rejects"] = why
            if not res:
                why2 = {}
                for k in range(1, int(round((1 - SMIN) / SSTEP)) + 1):
                    s = round(1 - k * SSTEP, 2); T2 = scaled(T, s)
                    if T2 is None:
                        why2["no_trunk"] = 1; break
                    seed(kk + "g"); g2 = M.geom(T2); r2 = bld_eval(T2, g2, blds, kk)
                    if blocking(r2, strict):
                        why2["building"] = why2.get("building", 0) + 1; continue
                    if humans_hits(T2, g2, H) > hum0:
                        why2["human"] = why2.get("human", 0) + 1; continue
                    okk, wr = ok_vs_others(T2, g2, oth_x, st0, kk)
                    if not okk:
                        why2[wr.split(":")[0]] = why2.get(wr.split(":")[0], 0) + 1; continue
                    res = ("scale", T2, r2, dict(scale=s)); break
                ent["scale_rejects"] = why2
        if res:
            res[3]["pass"] = "strict" if pass_ else "relaxed (ov10 may remain)"
        flags0 = sorted({f for r in rows for f in r["flags"]})
        if res:
            act, T2, r2, info = res
            assert T2["id"] == T["id"] and T2.get("category") == T.get("category") and len(T2.get("parts") or []) == len(T.get("parts") or [])
            reason = "tree vs building " + ",".join(sorted(bad_ids)) + ": " + "/".join(flags0)
            T2["tree_yield"] = dict(action=act, **({"dxy": info["dxy"]} if act == "move" else {"scale": info["scale"]}), inferred=True, reason=reason)
            out["objects"][ti] = T2; ent.update(action=act, after=r2, **info)
        else:
            ent.update(action="building_should_yield", reason="no move <= 1.5 m nor crown scale >= 0.6 clears " + "/".join(flags0))
        log["trees"].append(ent)

    oi = {o["id"]: o for o in out["objects"]}; bobj = {o["id"]: o for o in objs if is_bld(o)}
    chk = dict(before=dict(trunk_inside=0, crown_cap=0, ov10=0, trees_flagged=0, merge_trunk_inside=0, merge_crown_cap=0),
               after=dict(trunk_inside=0, crown_cap=0, ov10=0, trees_flagged=0, merge_trunk_inside=0, merge_crown_cap=0), new_other_conflicts=[])
    changed = {e["id"] for e in log["trees"] if e["action"] in ("move", "scale")}
    for ti in trees:
        tid = objs[ti]["id"]
        for tag, T in (("before", objs[ti]), ("after", oi[tid])):
            if tag == "after" and tid not in changed:
                gT = oth[tid][1]
            else:
                seed(key + tid + "g"); gT = M.geom(T) if (tag == "after") else oth[tid][1]
            rows = bld_eval(T, gT, blds, key + tid + "chk")
            fl = [f for r in rows for f in r["flags"]]
            for f in ("trunk_inside", "crown_cap", "ov10"):
                chk[tag][f] += sum(1 for x in fl if x == f)
            chk[tag]["trees_flagged"] += bool(fl)
            for r in rows:
                if r["ov_m3"] > 0:
                    for b in merge_rule(T, gT, bobj[r["building"]], dict(blds)[r["building"]], base_i, gbase, key):
                        chk[tag]["merge_" + b] += 1
            if tag == "after" and tid in changed:
                st0 = others_state(objs[ti], oth[tid][1], {k: v for k, v in oth.items() if k != tid}, key + tid)
                okk, wr = ok_vs_others(T, gT, {k: v for k, v in oth.items() if k != tid}, st0, key + tid)
                if not okk:
                    chk["new_other_conflicts"].append(dict(tree=tid, why=wr))
    log["check"] = chk
    acts = [e["action"] for e in log["trees"]]
    log["summary"] = dict(conflict_trees=len(acts), moved=acts.count("move"), scaled=acts.count("scale"), yield_=acts.count("building_should_yield"),
                          max_move_m=max([e["dist"] for e in log["trees"] if e["action"] == "move"], default=0.0),
                          min_scale=min([e["scale"] for e in log["trees"] if e["action"] == "scale"], default=1.0), secs=round(time.time() - t0, 1))
    out.setdefault("converted_from", {})
    if isinstance(out["converted_from"], dict):
        out["converted_from"]["tree_yield_post"] = dict(input=a.inp, summary=log["summary"])
    os.makedirs(a.out, exist_ok=True)
    json.dump(log, open(f"{a.out}/tree_yield_log.json", "w"), indent=1, default=float)
    json.dump(out, open(f"{a.out}/scene.json.tmp", "w")); os.replace(f"{a.out}/scene.json.tmp", f"{a.out}/scene.json")
    print(key, json.dumps(log["summary"]), "check", json.dumps(chk["before"]), "->", json.dumps(chk["after"]), "new_other", len(chk["new_other_conflicts"]), flush=True)

if __name__ == "__main__":
    main()

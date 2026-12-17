#!/usr/bin/env python
"""veg_tmpl_gate.py (ds_loop v11, R11): "every vegetation object goes through the template tool" gate.

Harness-side (ds_agent_r8b with LC_VEG_TMPL_GATE=1); also runnable by hand:  python veg_tmpl_gate.py WORK [SCENE]
Uses ONLY what the DS session sees / makes: its scene.json, its own `tmpl obj` reports (work/tmpl/obj/...), the outputs of its own
`tmpl merge` runs, and the sensor laser of the clip (veg_rows of v8b/r8b_gate.py: points.npz of the sensor pack).  No gold, no reference
scene, no scene ids, no default sizes.

Vegetation object = a non-polygon, non-stuff object whose category has a vegetation word (tree / palm / vegetation / shrub / hedge / bush /
plant / foliage), unless it is a child (parent / parent_id) of another vegetation object.  It PASSES when
  (T) it carries the template mark `obj_tmpl` (or `tmpl`) AND its geometry (parts: shape, size, colour, xy, relative z; a pure z shift =
      re-seating on the ground is allowed) is the one a harness-run `tmpl merge` wrote, or
  (K) the latest harness-run `tmpl obj` that saw this object (same geometry, z shift allowed) kept it by a TOOL rule that means "already
      template form / reference keep rule": how in ACCEPT_HOW (one-ellipsoid crown / one hedge box = the shrub / hedge template; palm =
      reference keeps palms, built with the PALM snippet).
and, for low vegetation (shrub / hedge / bush, or templated as tree.shrub / tree.hedge), its top is within LOW_TOL m of the top of its own
LiDAR points (p99 inside its box, >= 15 points) - "a low template that sits on the laser height".  Everything else is listed with the
reason: never seen by `tmpl obj` (e.g. category the tool does not read -> rename), undetermined (decide from the crops: --set), kept by you
(--keep is not a template: --set the subtype the photo shows), refused / conflict (pick a subtype consistent with the laser), edited after
the template pass (re-run begin -> obj -> gnd -> merge on the current scene)."""
import hashlib, json, os, re, sys, time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "v8b"))
VEG_WORDS = {"tree", "trees", "palm", "palms", "vegetation", "shrub", "shrubs", "hedge", "hedges", "bush", "bushes", "plant", "plants", "foliage"}
LOW_WORDS = {"shrub", "shrubs", "hedge", "hedges", "bush", "bushes"}
TOOL_CATS = {"tree", "palm tree", "palm", "vegetation", "shrub", "hedge", "bush"}   # = r8b_gate.TREE (what object_tmpl/items.py reads)
ACCEPT_HOW = ("already_template", "subtype_kept_pending(tree.palm)")
LOW_TOL = float(os.environ.get("LC_VEG_LOW_TOL", "0.5"))
GATE_MAX = int(os.environ.get("LC_VEG_TMPL_GATE_MAX", "2"))
ST = dict(rejects=0)


def _n(c):
    return re.sub(r"[_\-]+", " ", str(c or "")).strip().lower()


def is_veg(o):
    if "poly" in o or o.get("kind") in ("stuff", "human", "dynamic") or not (o.get("boxes") or o.get("parts")):
        return False
    return bool(set(_n(o.get("category")).split()) & VEG_WORDS)


def gfp(o):
    """geometry fingerprint, invariant to a pure z shift (re-seat): parts (shape, size, rgb, xy, z - min z) or the box."""
    ps = o.get("parts") or []
    if ps:
        z0 = min(float(p["center"][2]) for p in ps)
        key = sorted([str(p.get("shape")), [round(float(v), 2) for v in p.get("size", [])], [round(float(v), 3) for v in (p.get("rgb") or [])],
                      round(float(p["center"][0]), 2), round(float(p["center"][1]), 2), round(float(p["center"][2]) - z0, 2)] for p in ps)
    else:
        b = (o.get("boxes") or [{}])[0]
        key = [[round(float(v), 2) for v in b.get("size", [])], [round(float(v), 2) for v in b.get("center", [0, 0])[:2]]]
    return hashlib.md5(json.dumps(key, default=str).encode()).hexdigest()[:12]


def _hdir(work):
    d = Path(work) / "tmpl" / "_harness"; d.mkdir(parents=True, exist_ok=True); return d


def _jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d


def record_obj(work):
    """after a harness-run `tmpl obj`: per vegetation object of the base it saw -> how / action / subtype / geometry fp."""
    rep = _jl(Path(work) / "tmpl" / "obj" / "out" / "object_report.json"); base = _jl(Path(work) / "tmpl" / "base.json")
    if not rep or not base:
        return 0
    bo = {str(o.get("id")): o for o in base.get("objects", [])}
    P = _hdir(work) / "veg_obj.json"; R = _jl(P, {}) or {}
    per = {}
    for r in rep.get("items", []):
        if r.get("family") != "tree":
            continue
        per.setdefault(str(r["id"]), []).append(dict(how=r.get("how"), action=r.get("action"), sub=r.get("subtype")))
    for i, items in per.items():
        if i in bo:
            R[i] = dict(items=items, fp=gfp(bo[i]))
    P.write_text(json.dumps(R)); return len(per)


def record_merge(work, merged):
    """after a harness-run TMPL_MERGE OK: geometry fp of every templated vegetation object of the merge output."""
    S = _jl(merged)
    if not S:
        return 0
    P = _hdir(work) / "veg_merge.json"; R = _jl(P, {}) or {}; n = 0
    for o in S.get("objects", []):
        if is_veg(o) and ("obj_tmpl" in o or "tmpl" in o):
            R[str(o.get("id"))] = gfp(o); n += 1
    P.write_text(json.dumps(R)); return n


def _key(work):
    return (_jl(Path(work) / "newlabels" / "SCENE_INFO.json", {}) or {}).get("key")


def check(work, scene="scene.json"):
    """-> (rows of failing objects [(id, reason)], info)"""
    S = _jl(Path(work) / scene, {}) or {}; objs = S.get("objects", [])
    V = [o for o in objs if is_veg(o)]; vid = {str(o.get("id")) for o in V}
    V = [o for o in V if not any(str(o.get(k)) in vid for k in ("parent", "parent_id") if o.get(k) is not None)]
    RO = _jl(_hdir(work) / "veg_obj.json", {}) or {}; RM = _jl(_hdir(work) / "veg_merge.json", {}) or {}
    bad, ok_t, ok_k, low = [], 0, 0, []
    for o in V:
        i = str(o.get("id")); fp = gfp(o); c = _n(o.get("category"))
        if "obj_tmpl" in o or "tmpl" in o:
            if RM.get(i) == fp:
                ok_t += 1; low.append(o); continue
            bad.append((i, "templated, but its geometry changed after the template pass (or the mark did not come from a harness `tmpl merge`) "
                           "- set the size on the box, then re-run the template pass")); continue
        r = RO.get(i)
        if not r:
            why = "never handled by `tmpl obj`"
            if c not in TOOL_CATS:
                why += f" (category '{o.get('category')}' is invisible to the tool: rename it to tree / palm tree / shrub / hedge / bush as the photo shows)"
            bad.append((i, why)); continue
        if r.get("fp") != fp:
            bad.append((i, "changed after the last `tmpl obj` run that saw it - run `tmpl begin` + `tmpl obj` on the current scene")); continue
        hows = [x.get("how") or "" for x in r["items"]]; acts = [x.get("action") or "" for x in r["items"]]
        if all(h in ACCEPT_HOW for h in hows):
            ok_k += 1; low.append(o); continue
        if any(a == "kept_by_ds" for a in acts):
            bad.append((i, "you kept it (`--keep` is not a template): `tmpl obj --set ID=broadleaf|conifer|palm|bare|shrub|hedge` from its crops")); continue
        if any(h.startswith("undetermined") for h in hows):
            bad.append((i, "undetermined - look at its crops (tmpl/obj/crops/) and `tmpl obj --set ID=SUBTYPE`")); continue
        if any(h.startswith("conflict") for h in hows):
            bad.append((i, f"your subtype conflicts with its laser / size ({', '.join(h for h in hows if h.startswith('conflict'))}) - choose the subtype "
                           "the photo AND the laser support")); continue
        if any(a == "replaced" for a in acts):
            bad.append((i, "the tool replaced it but the merged template was not adopted (merge OK -> cp scene_tmpl.json scene.json)")); continue
        bad.append((i, f"not templated ({', '.join(sorted(set(hows)))})"))
    # low vegetation on the laser height
    key = _key(work); nlow = 0
    if key and low:
        try:
            import r8b_gate as RG
            rows, err = RG.veg_rows(Path(work) / scene, key); rb = {r["id"]: r for r in (rows or [])}
            for o in low:
                i = str(o.get("id")); c = set(_n(o.get("category")).split())
                tm = [x.get("template", "") for x in ((o.get("obj_tmpl") or {}).get("items") or [])] if isinstance(o.get("obj_tmpl"), dict) else []
                is_low = bool(c & LOW_WORDS) or any(t in ("tree.shrub", "tree.hedge") for t in tm)
                r = rb.get(i)
                if not is_low or not r or r.get("no_laser") or "xz" not in r:
                    continue
                nlow += 1
                if abs(r["xz"]) > LOW_TOL:
                    bad.append((i, f"low vegetation top {r['top']} m above ground vs its own laser top {r['ltop']} m ({r['n']} pts): set the box height to "
                                   "the laser height, then re-run the template pass (low template on the laser height)"))
        except Exception as e:
            nlow = f"err {e}"[:120]
    info = dict(veg=len(V), ok_template=ok_t, ok_tool_keep=ok_k, low_checked=nlow, bad=len(bad), rejects=ST["rejects"])
    return bad, info


def text(bad, n=25):
    return "\n".join(f"  {i}: {w}" for i, w in bad[:n]) + (f"\n  ... {len(bad) - n} more" if len(bad) > n else "")


RECIPE = ("`tmpl begin` -> `tmpl obj` (view the crops tmpl/obj/crops/, then `--set ID=SUBTYPE` per tree / shrub / hedge) -> `tmpl gnd` (the "
          "old ground layer is stale after begin) -> `tmpl merge` -> `cp scene_tmpl.json scene.json` -> ./blk metrics + ./blk ad + 2-4 views")


AUTO_LOW_H = 2.5        # = the object tool's own low rule (replace_objects.py: H <= 2.5 m, or <= 3.5 m for shrub / hedge classes)
AUTO_ELONG = 2.5        # = the object tool's own hedge rule (max / min footprint side >= 2.5)


def _subtype_for(o, items, row):
    """subtype for the harness template pass, from evidence only: (1) the tool's own decision for the item (photo vote / LiDAR profile /
    size rule), (2) the template the object already had, (3) the tool's low-vegetation rule on the laser height (shrub / hedge by
    footprint elongation), (4) LiDAR-profile-like palm -> palm, (5) a tree with its own laser points (>= 15) -> broadleaf (the tool's
    LiDAR-profile template). No evidence -> None (the object is removed: an instance without laser or photo evidence is not delivered)."""
    subs = [x.get("sub") for x in items if x.get("sub")]
    if subs:
        return subs[0], "tool_decision"
    ot = o.get("obj_tmpl") if isinstance(o.get("obj_tmpl"), dict) else {}
    tm = [str(x.get("template", "")) for x in (ot.get("items") or []) if str(x.get("template", "")).startswith("tree.")]
    if tm:
        return tm[0].split(".", 1)[1], "previous_template"
    if any(str(x.get("how", "")).startswith("undetermined_lidar_palm") for x in items):
        return "palm", "lidar_palm_profile"
    if row and not row.get("no_laser") and row.get("n", 0) >= 15:
        b = (o.get("boxes") or [{}])[0]; sz = b.get("size") or [0, 0, 0]
        low = row.get("ltop", 99) <= (3.5 if set(_n(o.get("category")).split()) & LOW_WORDS else AUTO_LOW_H)
        if low:
            el = max(sz[0], sz[1]) / max(min(sz[0], sz[1]), 0.1) >= AUTO_ELONG
            return ("hedge" if el else "shrub"), "laser_low"
        return "broadleaf", "laser_profile"
    return None, "no_evidence"


def auto_tmpl(work, tmpl_call, bad):
    """harness template pass on the vegetation objects still failing after the last allowed reject (same `tmpl` tools as the DS)."""
    W = Path(work); sp = W / "scene.json"; S = _jl(sp); rec = dict(start_bad=len(bad), ids=[i for i, _ in bad][:200])
    shutil_copy(sp, _hdir(work) / f"scene_before_auto_tmpl.json")
    key = _key(work); rows = {}
    try:
        import r8b_gate as RG
        rr, _ = RG.veg_rows(sp, key) if key else ([], "")
        rows = {r["id"]: r for r in (rr or [])}
    except Exception as e:
        rec["veg_rows_err"] = str(e)[:200]
    ids = {i for i, _ in bad}; prep = []
    for o in S.get("objects", []):
        i = str(o.get("id"))
        if i not in ids:
            continue
        c = _n(o.get("category"))
        if c not in TOOL_CATS:   # make the object visible to the tool (class word kept: shrub / hedge / bush stay low classes)
            w = set(c.split()); o["category_in_auto"] = o.get("category")
            cm = {"shrub": "shrub", "shrubs": "shrub", "hedge": "hedge", "hedges": "hedge", "bush": "bush", "bushes": "bush", "palm": "palm tree", "palms": "palm tree"}
            o["category"] = next((cm[x] for x in sorted(w) if x in cm), "tree")
            prep.append((i, "renamed"))
        r = rows.get(i)
        if r and "xz" in r and abs(r["xz"]) > LOW_TOL and (set(c.split()) & LOW_WORDS or r.get("ltop", 99) <= AUTO_LOW_H):
            b = o["boxes"][0]; top = b["center"][2] + b["size"][2] / 2; bot = top - b["size"][2]; nt = top - r["xz"]
            if nt - bot > 0.2:   # box height = its own laser height; parts dropped so the tool redraws the low template
                b["size"][2] = nt - bot; b["center"][2] = (nt + bot) / 2; o.pop("parts", None); o.pop("obj_tmpl", None); prep.append((i, "laser_height"))
    json.dump(S, open(sp, "w")); rec["prep"] = prep
    out = [tmpl_call(str(W), "begin"), tmpl_call(str(W), "obj")]
    rep = _jl(W / "tmpl" / "obj" / "out" / "object_report.json", {}) or {}
    per = {}
    for r in rep.get("items", []):
        if r.get("family") == "tree":
            per.setdefault(str(r["id"]), []).append(dict(how=r.get("how"), action=r.get("action"), sub=r.get("subtype")))
    ob = {str(o.get("id")): o for o in (_jl(sp) or {}).get("objects", [])}
    sets, why, nosub = {}, {}, []
    for i in ids:
        if i not in ob:
            continue
        sub, w = _subtype_for(ob[i], per.get(i, []), rows.get(i))
        if sub and i in per:
            sets[i] = sub; why[i] = w
        elif sub is None:
            nosub.append(i)
    if sets:
        out.append(tmpl_call(str(W), "obj --set " + ",".join(f"{k}={v}" for k, v in sorted(sets.items()))))
    out.append(tmpl_call(str(W), "gnd")); m = tmpl_call(str(W), "merge"); out.append(m)
    ok = "TMPL_MERGE OK" in m and "TMPL_MERGE FAIL" not in m
    if not ok:   # retry with the object layer only (a fresh ground layer may fail the merge / ground self-check)
        g = W / "tmpl" / "gnd"
        if g.exists():
            os.makedirs(W / "tmpl" / "_old", exist_ok=True); os.replace(g, W / "tmpl" / "_old" / f"gnd_auto_{int(time.time())}")
        m = tmpl_call(str(W), "merge"); out.append(m); ok = "TMPL_MERGE OK" in m and "TMPL_MERGE FAIL" not in m
    if ok:
        mm = re.findall(r"TMPL_MERGE OK .*-> (\S+)", m); mp = W / (mm[-1] if mm else "scene_tmpl.json")
        shutil_copy(mp, sp)
    rec.update(set=sets, set_why=why, merge_ok=ok)
    bad2, _ = check(work)
    if bad2:   # still not a template object (no evidence / tool refused / merge failed) -> not delivered
        rm = {i for i, _ in bad2}; S2 = _jl(sp); S2["objects"] = [o for o in S2["objects"] if str(o.get("id")) not in rm]; json.dump(S2, open(sp, "w"))
        rec["removed"] = sorted(rm); rec["removed_why"] = {i: w[:120] for i, w in bad2}
    rec["n_templated"] = len(sets) - len(rec.get("removed", [])) if sets else 0; rec["n_removed"] = len(rec.get("removed", []))
    rec["end_bad"] = len(check(work)[0]); rec["tmpl_tail"] = [x.strip().splitlines()[-1][:160] for x in out if x and x.strip()]
    (_hdir(work) / "auto_tmpl.json").write_text(json.dumps(rec, indent=1))
    return rec


def shutil_copy(a, b):
    import shutil
    shutil.copyfile(a, b)


def gate(work, maxrej=None, tmpl_call=None):
    """-> (reject text or None, info). After `maxrej` rejects the harness templates the rest itself (auto_tmpl, needs tmpl_call)."""
    maxrej = GATE_MAX if maxrej is None else maxrej
    bad, info = check(work)
    if not bad:
        return None, info
    if ST["rejects"] >= maxrej:
        if tmpl_call is not None:
            info["auto_tmpl"] = auto_tmpl(work, tmpl_call, bad)
        else:
            info["passed_after_max"] = True
        return None, info
    ST["rejects"] += 1; info["reject"] = ST["rejects"]; info["ids"] = [i for i, _ in bad][:40]
    return (f"FINISH REJECTED (vegetation template gate {ST['rejects']}/{maxrej}): {len(bad)} of {info['veg']} vegetation objects did not go "
            f"through the template tool (every tree / shrub / hedge must be a template object; crown size from the photo AND the laser, low "
            f"vegetation on its laser height):\n{text(bad)}\nNext: {RECIPE}; then re-run the final ./blk metrics + ./blk ad on the delivered "
            f"file, update NOTES.md and call finish again." + (" After the last reject the harness templates the remaining objects itself "
            "(the tool's own decision / the laser; an object without evidence is removed)." if ST["rejects"] >= maxrej else "")), info


if __name__ == "__main__":
    w = sys.argv[1]; sc = sys.argv[2] if len(sys.argv) > 2 else "scene.json"
    b, i = check(w, sc); print(text(b, 40)); print(json.dumps(i)); print(f"VEG_TMPL_FAIL {len(b)}")

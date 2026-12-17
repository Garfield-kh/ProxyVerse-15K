#!/usr/bin/env python
"""m_lamp_mast (gold merge line, D75): vertical members of light / sign assemblies that stand ON the carriageway or right UNDER an
overhead arm (e.g. 14018 frame 80 -- signal heads hung under a mast arm across the road got one grounded pole each, standing in
the middle of the road; old gold had none).
Root cause (lightfix_v24 fix_lights.fix_head): the arm list is built once per pass, so a head whose sibling got its mast arm in the same
pass cannot see that arm (step 1 "hang on arm") and, with no pole <= 6 m (step 2), falls to step 3 "new grounded pole under the head"
-- which never checked the carriageway.  m_lamp_attach C/D posts have the same risk for D (mast through a cabinet).
detect (any scene, any generation): for every support entity (lights / signals / lamps / poles / signs, lightlib.is_support) and every
  vertical member of its own geometry (parts, else its box; lightlib.member_geom t == pole):
    ROAD      the member's foot (axis xy) lies inside the drivable surface (road / crosswalk / marking / parking / lane polygons of the
              scene, eroded by EDGE m = pole radius + polygon error, so poles on the kerb line are not counted)
    UNDER_ARM a horizontal arm member (any support entity) passes over the member axis (<= max(0.5, arm half width + pole radius) m)
              with its underside 0.05 .. 3 m above the member's top (the member stops just under an arm instead of carrying it).
fix (only members ADDED by the pipelines: lightfix new_pole_for_head / new_pole_for_arm, m_lamp_attach mast / post; measured
  geometry is never removed):  the member is removed; the floating heads it carried are re-hung, nearest-first, re-reading the arms
  after every head (so a head can use the arm extension made for its sibling):
    1 arm: an arm whose axis line passes <= HANG m from the head, underside 0 .. 2.5 m above the head top (fix_lights step-1 band):
        head inside the span -> hanger; beyond the FREE end (end away from the arm's grounded member) -> the arm is extended along its
        own axis with its own cross-section, as long as the whole arm stays <= MAX_ARM (longest mast arms in use), then hanger.
    2 pole: the nearest grounded vertical member whose foot is OFF the carriageway, <= MAX_ARM: arm from its axis to the head top
        (+ riser), as fix_lights step 2 but with mast-arm reach and the off-road condition.
    3 nothing to hang on -> the added member is kept and the case is listed UNFIXED (landing on the road is never created here; a
        new off-road landing needs photo evidence of a pole, which is not available to this module).
  Every change is re-checked with the lightlib analysis: the entity must not become floating; otherwise the entity is restored.
CLI: python m_lamp_mast.py --in IN/scene.json --out OUTDIR --key K [--detect-only] [--frozen]
"""
import argparse, copy, json, math, os, sys, time
import numpy as np
LF = (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/object_tmpl/lightfix_v24')
sys.path.insert(0, LF)
import lightlib as L
import fix_lights as FL

NAME = "m_lamp_mast"
DRIVE = {"road", "crosswalk", "marking", "roadmarking", "parking", "carpark", "lane", "drivable_area", "ped_crossing"}
EDGE = 0.3           # m: pole radius + polygon error at the kerb line
ARM_GAP = (0.05, 3.0)
HANG = 1.0           # m: head centre to arm axis (fix_lights step 1)
MAX_ARM = 18.0       # m: longest single mast arm (physical limit used for both extension and new arm)
ADDED = ("new_pole_for_head", "new_pole_for_arm", "mast (m_lamp_attach)", "post (m_lamp_attach)")


class Drive:
    """drivable surface = union of the scene's road-class polygons, eroded by EDGE (point and 8 points on the EDGE circle all inside)."""
    def __init__(self, polys):
        self.P = polys; self.bb = np.array([[V[:, 0].min(), V[:, 1].min(), V[:, 0].max(), V[:, 1].max()] for V in polys]) if polys else np.zeros((0, 4))

    def _in(self, x, y):
        m = np.nonzero((self.bb[:, 0] <= x) & (self.bb[:, 2] >= x) & (self.bb[:, 1] <= y) & (self.bb[:, 3] >= y))[0]
        return any(L._pip(self.P[i], x, y) for i in m)

    def contains(self, x, y):
        if not len(self.P) or not self._in(x, y):
            return False
        return all(self._in(x + EDGE * math.cos(t), y + EDGE * math.sin(t)) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False))


def drivable(S):
    g = []
    for o in S["objects"]:
        if "poly" in o and not o.get("height") and str(o.get("category", "")).lower() in DRIVE:
            V = np.asarray(o["poly"], float)
            if len(V) >= 3:
                g.append(V[:, :2])
    return Drive(g)


def members(S):
    """[(oid, k, mg, part)] for every own member of every support entity"""
    out = []
    for o in S["objects"]:
        if not L.is_support(o):
            continue
        for k, p in enumerate(L.box_members(o)):
            out.append((o["id"], k, L.member_geom(p), p))
    return out


def arm_ends(mg):
    return mg["C"][:2] - mg["ax"][:2] * mg["L"] / 2, mg["C"][:2] + mg["ax"][:2] * mg["L"] / 2


def detect(S, D=None):
    D = drivable(S) if D is None else D
    mem = members(S); arms = [(oid, k, mg) for oid, k, mg, p in mem if mg["t"] == "arm"]
    hits = []
    for oid, k, mg, p in mem:
        if mg["t"] != "pole":
            continue
        xy = mg["C"][:2]; r = 0.5 * min(mg["S"][0], mg["S"][1]) if len(mg["S"]) > 1 else 0.1
        kinds = []
        if D.contains(float(xy[0]), float(xy[1])):
            kinds.append("ROAD")
        for aid, ak, am in arms:
            if aid == oid and ak == k:
                continue
            gap = am["zl"] - mg["zh"]
            if not (ARM_GAP[0] < gap <= ARM_GAP[1]):
                continue
            e0, e1 = arm_ends(am)
            if FL.Fixer.seg_dist(xy, e0, e1)[0] <= max(0.5, am["W"] / 2 + r):
                kinds.append("UNDER_ARM"); break
        if kinds:
            hits.append(dict(id=oid, k=k, kinds=kinds, role=p.get("role"), added=p.get("role") in ADDED,
                             xy=[round(float(xy[0]), 2), round(float(xy[1]), 2)], z=[round(mg["zl"], 2), round(mg["zh"], 2)]))
    return hits


def floating_ids(S):
    a = FL.analyze_s(S)
    return {v["id"] for v in a["viol"] if v["kind"].startswith("floating")}, a


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True); ap.add_argument("--frozen", action="store_true"); ap.add_argument("--detect-only", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    S = json.load(open(a.inp)); D = drivable(S); h0 = detect(S, D)
    nr = sum("ROAD" in h["kinds"] for h in h0); nu = sum("UNDER_ARM" in h["kinds"] for h in h0)
    if a.detect_only:
        print(json.dumps(dict(key=a.key, module=NAME, LAMP_POLE=len(h0), LAMP_POLE_ROAD=nr, LAMP_POLE_UNDER_ARM=nu,
                              added=sum(h["added"] for h in h0), hits=h0[:200]))); return
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(f"{a.out}/scene.json"):
        raise SystemExit(f"refuse: {a.out}/scene.json exists")
    om = {o["id"]: o for o in S["objects"]}
    fl0, an = floating_ids(S)
    log = dict(module=NAME, key=a.key, inp=a.inp, before=dict(LAMP_POLE=len(h0), ROAD=nr, UNDER_ARM=nu), fixes=[], unfixed=[])
    todo = [h for h in h0 if h["added"]]
    # order: per entity, heads nearest to an existing arm first is handled inside (arms re-read after every fix)
    todo.sort(key=lambda h: (h["id"], h["k"]))
    done_ids = set()
    while todo:
        # pick the hit whose entity's head is nearest to any arm (so arm chains extend outward step by step)
        mem = members(S); arms = [(oid, k, mg, p) for oid, k, mg, p in mem if mg["t"] == "arm"]
        def nearest_arm(h):
            o = om[h["id"]]; hd = [L.member_geom(p) for i, p in enumerate(L.box_members(o)) if i != h["k"]]
            if not hd:
                return 1e9
            c = np.mean([m["C"][:2] for m in hd], axis=0)
            return min([float(np.linalg.norm(c - np.mean(arm_ends(am), axis=0))) for _, _, am, _ in arms] or [1e9])
        todo.sort(key=nearest_arm); h = todo.pop(0)
        o = om[h["id"]]; bak = copy.deepcopy(o)
        FL.to_parts(o); parts = o["parts"]
        if h["k"] >= len(parts) or parts[h["k"]].get("role") != h["role"]:
            log["unfixed"].append(dict(h, why="member index changed")); continue
        pole = parts.pop(h["k"])
        mem = members(S); arms = [(oid, k, mg, p) for oid, k, mg, p in mem if mg["t"] == "arm"]
        vert = [pm for pid, pk, pm, pp in mem if pm["t"] == "pole"]
        rest = [L.member_geom(p) for p in parts]
        if not rest:
            o.clear(); o.update(bak); log["unfixed"].append(dict(h, why="entity is only the added pole")); continue
        zl = min(m["zl"] for m in rest); zh = max(m["zh"] for m in rest)
        heads = [m for m in rest if m["t"] != "pole"] or rest
        c = np.mean([m["C"][:2] for m in heads], axis=0)
        # also drop the riser / bracket roles that belonged to that pole only (none for new_pole_for_head)
        best = None
        for aid, ak, am, ap_ in arms:
            if aid == h["id"]:
                continue
            if not (am["zl"] >= zh - 0.6 and am["zl"] - zh <= 2.5):
                continue
            e0, e1 = arm_ends(am); d = e1 - e0; Ld = float(np.linalg.norm(d))
            if Ld < 1e-6:
                continue
            u = d / Ld; t = float((c - e0) @ u); perp = float(abs((c - e0) @ np.array([-u[1], u[0]])))
            if perp > HANG:
                continue
            if 0 <= t <= Ld:
                best_c = (perp, aid, am, e0 + u * t, None)
            else:
                # free end = the end away from the arm's support; support = grounded vertical member nearest an end
                endi = 0 if t < 0 else 1; ext = -t if t < 0 else t - Ld
                vs = [pm["C"][:2] for pm in vert if pm["zh"] >= am["zl"] - 1.0]
                sup = [min([float(np.linalg.norm(q - e)) for q in vs] or [1e9]) for e in (e0, e1)]
                if sup[endi] < sup[1 - endi] and sup[endi] < 1.5:
                    continue                       # the head is beyond the SUPPORTED end: do not grow the arm through its mast
                if Ld + ext > MAX_ARM:
                    continue
                best_c = (perp + ext, aid, am, e0 + u * t, (e1 if endi else e0, e0 + u * t))
            if best is None or best_c[0] < best[0]:
                best = best_c
        new = []
        if best is not None:
            _, aid, am, foot, extn = best; th = max(0.08, am["zh"] - am["zl"]); wd = max(0.08, am["W"]); za = (am["zl"] + am["zh"]) / 2
            if extn is not None:
                new.append(FL.hbar(extn[0], extn[1], za, wd, th, "arm_extension_along_mast (m_lamp_mast)"))
            if float(np.linalg.norm(foot - c)) > 0.05:
                new.append(FL.hbar(c, foot, zh - 0.06, 0.08, 0.08, "bracket_to_arm (m_lamp_mast)"))
            new.append(FL.vbar(foot[0], foot[1], zh - 0.1, am["zl"] + 0.02, 0.08, "hanger_to_arm (m_lamp_mast)"))
            why = f"removed {h['role']} ({'+'.join(h['kinds'])}); head hung on arm of {aid}" + (f", arm extended {np.linalg.norm(extn[1]-extn[0]):.2f} m along its axis" if extn is not None else "")
        else:
            G = an["ground"]; cand = None
            for pid, pk, pm, pp in mem:
                if pm["t"] != "pole" or pid == h["id"] or pp.get("role") in ADDED:
                    continue
                if pm["zh"] < zl - 1.0:
                    continue
                q = pm["C"][:2]; dd = float(np.linalg.norm(q - c))
                if dd > MAX_ARM or D.contains(float(q[0]), float(q[1])):
                    continue
                gz, _ = G.z(float(q[0]), float(q[1]))
                if gz is None or pm["zl"] - gz > L.GTOL:
                    continue
                if cand is None or dd < cand[0]:
                    cand = (dd, pid, pm)
            if cand is not None:
                dd, pid, pm = cand; za = zh + 0.04; r = 0.5 * min(pm["S"][0], pm["S"][1])
                new.append(FL.hbar(pm["C"][:2], c, za, 0.12, 0.12, "arm_pole_to_head (m_lamp_mast)"))
                if pm["zh"] < za + 0.06:
                    new.append(FL.cyl(pm["C"][0], pm["C"][1], pm["zh"] - 0.05, za + 0.06, max(0.06, r), "riser_to_arm (m_lamp_mast)"))
                new.append(FL.vbar(c[0], c[1], zh - 0.05, za, 0.08, "head_mount (m_lamp_mast)"))
                why = f"removed {h['role']} ({'+'.join(h['kinds'])}); arm {dd:.2f} m from off-road pole {pid}"
        if not new:
            o.clear(); o.update(bak); log["unfixed"].append(dict(h, why="no arm / off-road pole in reach (landing on the carriageway not allowed; kept)")); continue
        parts += new; o["boxes"] = [FL.envelope(parts)]; o.setdefault(NAME, []).append(why)
        fl1, an1 = floating_ids(S)
        if h["id"] in fl1 and h["id"] not in fl0:
            o.clear(); o.update(bak); log["unfixed"].append(dict(h, why="re-hang left the entity floating; restored")); continue
        an = an1; log["fixes"].append(dict(id=h["id"], why=why, xy=h["xy"])); done_ids.add(h["id"])
    h1 = detect(S, drivable(S))
    log["after"] = dict(LAMP_POLE=len(h1), ROAD=sum("ROAD" in h["kinds"] for h in h1), UNDER_ARM=sum("UNDER_ARM" in h["kinds"] for h in h1))
    log["secs"] = round(time.time() - t0, 1)
    cf = dict(S.get("converted_from") or {}); cf[NAME] = f"{NAME} on {a.inp}"; S["converted_from"] = cf
    json.dump(S, open(f"{a.out}/scene.json.tmp", "w")); os.replace(f"{a.out}/scene.json.tmp", f"{a.out}/scene.json")
    json.dump(log, open(f"{a.out}/{NAME}_log.json", "w"), indent=1)
    print(json.dumps(dict(module=NAME, key=a.key, before=log["before"], after=log["after"], fixed=len(log["fixes"]), unfixed=len(log["unfixed"]), secs=log["secs"])))


if __name__ == "__main__":
    main()

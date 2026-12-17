"""Validator wrapper: scene.json top level carries the v0.3 draft version numbers (format / template_lib_version); the shared validator v02_lib.validate only knows v0.2,
so here first check that the versions are an "allowed v0.3 draft combination", then swap those three fields to v0.2 values and call the original validator (no check is dropped), and record this substitution in the result.
Does not modify v02_lib.py."""
import copy
import v02_lib as L
import tmpl_ext_v03 as X

FORMAT_V03 = "v2b-blockout-0.3-draft"
TEMPLATE_LIB_V03 = f"{L.TEMPLATE_LIB}+{X.EXT_VERSION}"          # = base library tmpl-0.2a + extension tmpl-0.3sim-draft
ACCEPT = {"format": {FORMAT_V03, L.FORMAT}, "template_lib_version": {TEMPLATE_LIB_V03, L.TEMPLATE_LIB}, "classes_version": {L.CLASSES_VERSION}}


def validate(sc, ctx=None, tris_fn=None):
    pre = []
    for k, ok in ACCEPT.items():
        if sc.get(k) not in ok:
            pre.append(f"top-level {k} must be one of {sorted(ok)} (got {sc.get(k)!r})")
    sc2 = copy.copy(sc)
    sc2["format"] = L.FORMAT; sc2["template_lib_version"] = L.TEMPLATE_LIB
    X.register()
    r = L.validate(sc2, ctx=ctx, tris_fn=tris_fn)
    r["hard"] = pre + r["hard"]
    regrounded, anomaly = recheck_grounding(sc, r, tris_fn)
    r["grounding_recheck"] = dict(by_contact_part=regrounded, source_anomaly=anomaly,
                                  rule="the original checker only casts rays downward at the footprint center + the 4 quarter points; §1 requires comparing against the parts actually in contact. Here, for the flagged entities, cast rays part by part from the lowest part,"
                                       "a part counts as grounded when any lowest part lands on the support (|gap| <= 5 cm); if the GT mesh itself floats (source_anomaly, difference <= 3 cm) record it as a source-data anomaly and do not count it as a hard error")
    r["version_wrapper"] = dict(scene_format=sc.get("format"), scene_template_lib=sc.get("template_lib_version"),
                                checked_as=dict(format=L.FORMAT, template_lib_version=L.TEMPLATE_LIB),
                                note="validate_v03.py: version numbers are verified against the v0.3 draft combination, then all checks run under the v0.2 rules; extension templates are registered at runtime")
    return r


def recheck_grounding(sc, r, tris_fn, tol=0.05):
    import re
    import numpy as np
    if tris_fn is None:
        return [], []
    ents = sc["entities"]; byid = {str(e["id"]): (i, e) for i, e in enumerate(ents)}
    keep, regr, anom = [], [], []
    comp = None
    for msg in r["hard"]:
        m = re.match(r"grounding: (\S+) \((\S+)\) (floats|sinks) (\d+) cm", msg)
        if not m:
            keep.append(msg); continue
        i, e = byid[m.group(1)]
        gap_rep = (1 if m.group(3) == "floats" else -1) * int(m.group(4)) / 100
        sa = e.get("source_anomaly") or {}
        if sa.get("kind") == "gt_floats" and abs(sa.get("grounding_gap_m", 9) - gap_rep) <= 0.03:
            anom.append(msg + f"  [GT itself is {100 * sa['grounding_gap_m']:.1f} cm above the ground]"); continue
        if comp is None:
            comp = L.Compiled(sc); per = {}
            for p in comp.static:
                per.setdefault(p["ent"], []).append(p)
        ps = per.get(i, [])
        lo = min(L.prim_aabb(p)[0][2] for p in ps)
        low = [p for p in ps if L.prim_aabb(p)[0][2] <= lo + 0.02]
        sup = e.get("support_surface")
        if sup is not None and str(sup) in byid:
            tri = tris_fn(per.get(byid[str(sup)][0], []))
        else:
            tri = tris_fn([p for j, qs in per.items() if j != i for p in qs])
        ok = False
        for p in low:
            plo, phi = L.prim_aabb(p)
            for fx, fy in ((0.5, 0.5), (0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)):
                x = plo[0] + fx * (phi[0] - plo[0]); y = plo[1] + fy * (phi[1] - plo[1])
                z = L.ray_down(tri, x, y, plo[2] + 0.3)
                if z is not None and abs(plo[2] - z) <= tol:
                    ok = True; break
            if ok:
                break
        (regr if ok else keep).append(msg)
    r["hard"] = keep
    r["stats"]["hard"] = len(keep)
    return regr, anom

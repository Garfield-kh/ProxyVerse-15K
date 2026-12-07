

import copy
import v02_lib as L
import tmpl_ext_v03 as X

FORMAT_V03 = "v2b-blockout-0.3-draft"
TEMPLATE_LIB_V03 = f"{L.TEMPLATE_LIB}+{X.EXT_VERSION}"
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
                                  rule="原校验器只在足迹中心 + 4 个四分点向下打射线；§1 要求“和实际接触的部件比较”。这里对报错实体再按最低部件逐个打射线，"
                                       "任一最低部件落在支撑上（|gap| ≤ 5 cm）即视为落地；GT 网格本身就悬空（source_anomaly，差值 ≤ 3 cm）的改记源数据异常，不计硬错误")
    r["version_wrapper"] = dict(scene_format=sc.get("format"), scene_template_lib=sc.get("template_lib_version"),
                                checked_as=dict(format=L.FORMAT, template_lib_version=L.TEMPLATE_LIB),
                                note="validate_v03.py：版本号按 v0.3 草案组合核对后，按 v0.2 规则跑全部检查；扩展模板运行时注册")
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
            anom.append(msg + f"  [GT 本身离地 {100 * sa['grounding_gap_m']:.1f} cm]"); continue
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

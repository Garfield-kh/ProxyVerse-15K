#!/usr/bin/env python
"""sv_vehtmpl (FINAL121_SV fix SV-T1) -- DETECTOR + GENERIC FIX: vehicles drawn with the generic box template.
#4 / #23 / #30 recurrence: every Waymo vehicle without a photo vote went to replace_vehicles_v4 'undetermined_generic' = template
'vehicle' (_generic: flat-top body + cabin block, wheels hidden inside the body) -> checkers see flat wheel-less boxes / two stacked
boxes (14964 front car, 1887, 2105, 9175, 1988987 side cameras).
Detector VEH_GENERIC: a vehicle entity whose vehicle_tmpl.template is the generic 'vehicle' / 'box' / missing, or that has no parts.
Fix: the v4 decision chain's own next step for an undetermined vehicle, replace_vehicles_v4.size_fallback (dataset candidates, size_ok
feasibility, nearest template window; no photo votes), on the vehicle's GT box size (vehicle_tmpl.size_ref / lparts_size); parts from
vehicle_templates_v4.vehicle_parts (head = template default), static -> world parts at the tight GT box, dynamic -> lparts at the same
reference size (renderer scales per frame); Waymo category = CAT_OF[template] (as v4).  size_fallback returning the generic again ->
left unchanged (counted).  Riders / two-wheelers are not touched.  No scene ids, no default sizes.
CLI:  python sv_vehtmpl.py --key K --in scene.json --out OUT.json [--detect_only]
Import: detect(S) -> list ; fix(S, key) -> (S_new, log)"""
import argparse, collections, copy, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_common as C
import sv_addcars as A
import sv_vehfix as VF

CODE_VERSION = "sv_vehtmpl_v25a"
GENERIC = {"vehicle", "box", None}


def is_generic(o):
    if not C.is_vehicle_obj(o) or not o.get("boxes"):
        return False
    vt = o.get("vehicle_tmpl") or {}
    if vt.get("template") in ("motorcycle", "bicycle"):
        return False
    return vt.get("template") in GENERIC or not (o.get("parts") or o.get("lparts"))


def detect(S):
    return [dict(id=o["id"], category=C.cat(o), template=(o.get("vehicle_tmpl") or {}).get("template"), added=bool(o.get("sv_add")),
                 static=C.is_static_box(o)) for o in S["objects"] if is_generic(o)]


def ref_box(o):
    """(center, R, size) of the vehicle's GT box: static -> tight box of its parts (= GT box by construction) or its box; dynamic -> None"""
    if C.is_static_box(o):
        if o.get("parts"):
            return VF.tight_box(o["parts"])
        b = o["boxes"][0]; return np.asarray(b["center"], float), C.yaw_R(b["R"]), np.abs(np.asarray(b["size"], float))
    return None


# SV-T1b (regress): policy "no_wide_trailer".  Bug: for a Waymo 'vehicle' (no class) size_fallback ranks the 10 FOUR templates by
# win_dist, normalised by each window's half-width; the trailer window (L 1.5-18.5, W 1.0-3.7, H 0.5-4.9) is so wide that it is the
# nearest for almost every box, and any car-sized box just outside the car windows (Smart 2.8 m, low 1.1 m sedans) is feasible only as
# trailer -> 100 Waymo cars became utility trailers (open tray + tongue = 'open purple box' / 'flat plates on the ground').
# Fix: Waymo 'vehicle' -> rank non-trailer templates only: strict window -> v4's own WAYMO_TOL widened window -> trailer only when no
# self-propelled template fits even with the tolerance.  nuScenes / classed sources unchanged.  Default policy 'v4' = old behaviour.
def pick(RV, ds, src_cls, size, policy="v4"):
    if policy != "no_wide_trailer" or ds != "waymo" or src_cls != "vehicle":
        return RV.size_fallback(ds, src_cls, size, None, None)
    cand = [t for t in RV.FOUR if t != "trailer"]
    for how, ok in (("size_nearest_notrailer", lambda t: RV.size_ok(t, size)),
                    ("size_nearest_tol_notrailer", lambda t: RV.size_ok_tol(t, size, RV.WAYMO_TOL))):
        feas = [t for t in cand if ok(t)]
        if feas:
            return min(feas, key=lambda x: RV.win_dist(x, size)), how, dict(fb_feasible=feas, policy=policy)
    if RV.size_ok("trailer", size):
        return "trailer", "size_trailer_only", dict(policy=policy)
    return "vehicle", "size_generic", dict(policy=policy)


def wide_trailer(o, policy="no_wide_trailer"):
    """detector VEH_T1_WIDE_TRAILER: a T1-retemplated Waymo vehicle that is a trailer although a self-propelled template fits"""
    vt = o.get("vehicle_tmpl") or {}
    if not vt.get("sv_vehtmpl") or vt.get("template") != "trailer" or (vt.get("src_cls") or "vehicle") != "vehicle":
        return False
    RV, _, _ = A._mods()
    return pick(RV, "waymo", "vehicle", [float(x) for x in vt["size_ref"]], policy)[0] != "trailer"


def fix(S, key, policy="v4"):
    RV, VT, _ = A._mods(); ds = key.split("_")[0]; t0 = time.time()
    S1 = copy.deepcopy(S); log = []; cnt = collections.Counter()
    for o in S1["objects"]:
        if not is_generic(o):
            continue
        vt = o.get("vehicle_tmpl") or {}
        rb = ref_box(o)
        size = np.asarray(vt.get("size_ref") or o.get("lparts_size") or (rb[2] if rb is not None else o["boxes"][0]["size"]), float)
        src_cls = vt.get("src_cls") or ("vehicle" if ds == "waymo" else C.cat(o))
        t, how, det = pick(RV, ds, src_cls, [float(x) for x in size], policy)
        if t in GENERIC:
            cnt["still_generic"] += 1; log.append(dict(id=o["id"], result="still_generic", how=how)); continue
        head = VT.HEADS.get(t)
        parts = VT.vehicle_parts(t, float(size[0]), float(size[1]), float(size[2]), o["id"], bendy=bool(vt.get("bendy")), head=head)
        info = dict(vt, template=t, how=f"{how}(sv_vehtmpl: was {vt.get('template')}/{vt.get('how')})", size_ref=[float(x) for x in size],
                    version="vehicle_tmpl_v4_v23c", sv_vehtmpl=CODE_VERSION)
        if head:
            info.update(head=head, head_src="template_default(no_head_vote)")
        if C.is_static_box(o):
            c, R, s = rb
            o["parts"] = RV.to_world(parts, c, R); o.pop("lparts", None); o.pop("lparts_size", None)
            o["boxes"][0] = dict(o["boxes"][0], center=c.tolist(), size=[float(x) for x in s], R=R.tolist())
        else:
            o.pop("parts", None); o["lparts"] = parts; o["lparts_size"] = [float(x) for x in size]
        if ds == "waymo" and C.cat(o) in ("vehicle", "car", "truck", "bus") and RV.CAT_OF.get(t) and RV.CAT_OF[t] != C.cat(o):
            info.setdefault("category_before", o["category"]); o["category"] = RV.CAT_OF[t]
        o["vehicle_tmpl"] = info
        cnt[t] += 1; log.append(dict(id=o["id"], result="retemplated", template=t, how=how, added=bool(o.get("sv_add"))))
    S1.setdefault("converted_from", {})
    if isinstance(S1["converted_from"], dict) and log:
        S1["converted_from"]["sv_vehtmpl"] = dict(version=CODE_VERSION, n=sum(1 for x in log if x["result"] == "retemplated"))
    n0 = len(detect(S)); n1 = len(detect(S1))
    return S1, dict(summary=dict(key=key, code=CODE_VERSION, before=n0, after=n1, by_template=dict(cnt),
                                 changed=any(x["result"] == "retemplated" for x in log), secs=round(time.time() - t0, 1)), log=log)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default=""); ap.add_argument("--detect_only", action="store_true"); a = ap.parse_args()
    S = json.load(open(a.inp))
    if a.detect_only:
        d = detect(S); print(a.key, len(d), json.dumps(collections.Counter(x["template"] for x in d))); return
    S2, lg = fix(S, a.key)
    json.dump(S2, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
    C.jdump(lg, os.path.splitext(a.out)[0] + "_vehtmpl.json"); print(a.key, json.dumps(lg["summary"]))


if __name__ == "__main__":
    main()

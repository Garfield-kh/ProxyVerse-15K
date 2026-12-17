"""Object -> template entity: reuse fit_object from code_sim/sim2blockout/build_sim.py (candidate template fitting + three-view silhouette/chamfer gate -> fall back to obb on failure).
Input: world-frame mesh (Vw, F) + object local frame T (4x4, z up) + mapping entry mp{class, subtype, fitter}."""
import sys, numpy as np
from tcommon import P
sys.path.insert(0, f"{P}/code_sim/sim2blockout")
import build_sim as BS
BS.X.register()
# gold-style fitters (p1_tmpl.py): 'fit_display' = panel / stand / base, 'fit_small_bc' = fit_small with box / cyl bands only
import p1_tmpl as _PT
_cand0 = BS.candidates
def _cand(c, fz, legacy):
    if fz == "fit_display":
        f, why = _PT.fit_display(c); return [("display", f, "fit_display(p1)", why)]
    if fz == "fit_bench":       # f round: gold bench (seat + shelf + leg panels) next to the v03 seat fitter
        f, why = _PT.fit_bench(c); return _cand0(c, "fit_seat_v03", legacy) + [("seat", f, "fit_bench(p1)", why)]
    if fz == "fit_sofa_p1":     # g round: sofa / armchair = seat + back + arms + legs (gold), tried before the v03 seat fitter
        f, why = _PT.fit_sofa_p1(c); return [("seat", f, "fit_sofa_p1", why)] + _cand0(c, "fit_seat_v03", legacy)
    if fz == "fit_table_v03":   # g round: gold table (top + legs / panels) next to the v03 table fitter
        f, why = _PT.fit_table_p1(c); return _cand0(c, "fit_table_v03", legacy) + [("table", f, "fit_table_p1", why)]
    if fz == "fit_small_bc":
        return _PT.small_restricted(c, ("box", "cyl"))
    return _cand0(c, fz, legacy)
BS.candidates = _cand

# 71-category mapping: (class, subtype, fitter); fitter names match build_sim.candidates; "obb" = direct single envelope
def mp(cls, sub=None, fitter="fit_small"):
    return dict(**{"class": cls}, subtype=sub, fitter=fitter)


def fit_entity(eid, Vw, F, T, m, src_cls, prov_src):
    Rm = T[:3, :3]; t = T[:3, 3]
    Vl = (Vw - t) @ Rm
    lo, hi = Vl.min(0), Vl.max(0)
    o = dict(V_local=Vl, F=F)
    if m["fitter"] == "obb":
        c = BS.FT.Ctx(Vl, F); fo, _ = BS.FT.fit_envelope(c, "body")
        mo = BS.Q.metrics(BS.ent_local("obb", fo, m["class"]), Vl, F)
        status, tpl, f, row, mm, tried, why = "degraded", "obb", None, BS.mrow("obb", "obb", fo, mo, BS.Q.passes(mo)), mo, [], "mapping table gives obb directly (no dedicated fitter)"
    else:
        status, tpl, f, row, mm, tried, why = BS.fit_object(o, m, False)
        OPEN = {"fit_bench": ("fit_bench(p1)", _PT.fit_bench, "seat"), "fit_table_v03": ("fit_table_p1", _PT.fit_table_p1, "table")}
        if m["fitter"] in OPEN and tpl == "obb":     # f/g round: open-underside bench / table; the envelope wins only on silhouette (it fills the open space)
            fn, ff, tp = OPEN[m["fitter"]]
            tb = next((t for t in tried if t.get("fitter") == fn and "chamfer_rel" in t), None); to = next((t for t in tried if t.get("fitter") == "obb"), None)
            if tb and to and tb["chamfer_rel"] <= 0.8 * to["chamfer_rel"] and tb["viou"] > to["viou"]:
                f, _ = ff(BS.FT.Ctx(Vl, F)); status, tpl, row, mm = "gate_marginal", tp, tb, tb
                why = f"{fn}: chamfer {tb['chamfer_rel']:.4f} < 0.8 x envelope {to['chamfer_rel']:.4f}, volume IoU higher (envelope fills the open underside)"
    e = dict(id=eid, layer="object", **{"class": m["class"]}, subtype=m.get("subtype"), src_cls=src_cls, motion="S",
             pose=dict(center=np.round(Rm @ ((lo + hi) / 2) + t, 5).tolist(), R=np.round(Rm, 8).tolist()),
             size_xyz=np.round(hi - lo, 5).tolist(), presence="present", template=tpl)
    pv = {"class": prov_src + ":class", "pose": prov_src + ":pose", "size_xyz": prov_src + ":mesh"}
    if f is not None:
        e["parts"] = {r: [BS.to_world(p, T) for p in ps] for r, ps in f["parts"].items()}
        if f.get("variant"):
            e["variant"] = f["variant"]
        if tpl == "cabinet_open":
            e["state"] = "open"
        for r in e["parts"]:
            pv[f"parts.{r}"] = "fit:template"
    else:
        e["parts"] = {"body": [dict(shape="box", center=e["pose"]["center"], size_xyz=e["size_xyz"], R=e["pose"]["R"])]}
        pv["parts.body"] = "fit:template"
    e["provenance"] = pv
    e["notes"] = dict(gate=status, sil_iou=round(float(mm.get("sil_iou", 0) or 0), 3), chamfer_rel=round(float(mm["chamfer_rel"]), 4),
                      fitter=row.get("fitter"), why=why)
    return e

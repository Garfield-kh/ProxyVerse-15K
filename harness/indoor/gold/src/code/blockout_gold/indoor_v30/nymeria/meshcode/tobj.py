

import sys, numpy as np
from tcommon import P
sys.path.insert(0, f"{P}/code_sim/sim2blockout")
import build_sim as BS
BS.X.register()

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
        status, tpl, f, row, mm, tried, why = "degraded", "obb", None, BS.mrow("obb", "obb", fo, mo, BS.Q.passes(mo)), mo, [], "映射表直接给 obb（无专用拟合器）"
    else:
        status, tpl, f, row, mm, tried, why = BS.fit_object(o, m, False)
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

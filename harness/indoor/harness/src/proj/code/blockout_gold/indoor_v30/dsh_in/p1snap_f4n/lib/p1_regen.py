"""p1_regen.py SID ITEMS.json OUT.json  (rgbd env; called by the W225 fix in p1_l6.py)
Regenerates flagged estimated objects FROM THE BASE (no edit of the old boxes): the L1 voxels of the object and of every piece L7 merged into it
-> top-view footprint split (PCA frame by default) with a stricter fill (0.85: every leg of an L / U run and every seat of a row
becomes its own rectangle) -> height-profile split (10 cm columns, tops within 25 cm and touching = one piece: counter vs tall column) -> per piece the instance's own mesh triangles -> the same L3 template fitter (objects_video.work, class from the L3
decision word) -> v0.2 -> blk via conv_v03_old (as p1_l7) -> L7 hygiene (envelope < 12 cm not built).
ITEMS: [{"id": "p1_sofa_117", "iids": [117, 12, ...]}]; OUT: {"objects": {old_id: [new blk objects]}}"""
import sys, os, re, json, numpy as np
from tcommon import *
from objects_video import work
from p1_l1 import footprint_split, mar_frame
from p1_l3 import CH
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v02"); sys.path.insert(0, f"{P}/code_sim/sim2blockout"); sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
sys.path.insert(0, f"{P}/archive/workspace_v14/harness_gt_v33"); sys.path.insert(0, f"{P}/code/common/scripts")
import v02_lib as L
import tmpl_ext_v03 as X
X.register()
import conv_v03_old as C
import validate_v03 as VV

sid, fin, fout = sys.argv[1:4]; items = jload(fin)
_pm = f"{sd(sid)}/points_inst_m.npz"; _route = str(jload(f"{od(sid)}/l3_objects.json").get("route", ""))
z = np.load(_pm if _route.startswith("mesh") and os.path.exists(_pm) else f"{sd(sid)}/points_inst.npz"); inst = z["inst"]; xyz = z["xyz"]; tri = z["tri"]; tvox = z["tvox"]; V, F = load_mesh(sid)
if _route.startswith("mesh"):   # W300: the mesh route indexes scan + HoloLens cube triangles (p1_l3m); estfill is never used there
    import p1_holo as HOLO; V, F = load_mesh(sid, aug=False); V, F, _ = HOLO.augment(sid, V, F)
from p1_split import top_split, split_pieces, fit_job


fits = []; owner = {}
for it in items:
    m = re.match(r"p1_(.+?)_(\d+)(?:_r\d+)*$", it["id"]); dec = m.group(1) if m else "obj"; dec = "other" if dec == "obj" else dec.replace("_", " ")
    mp = CH.get(dec, ("other_object", dec.replace(" ", "_"), "obb"))
    vs = np.nonzero(np.isin(inst, it["iids"]))[0]
    if it.get("parts"):         # only the instance voxels inside this object's own parts (+5 cm): a piece already split off (…_r1) keeps its share
        X_ = xyz[vs].astype(float); keep_ = np.zeros(len(vs), bool)
        for p in it["parts"]:
            Rp = np.asarray(p.get("R", np.eye(3)), float); q = (X_ - np.asarray(p["center"], float)) @ Rp
            keep_ |= np.all(np.abs(q) <= np.asarray(p["size"], float) / 2 + 0.05, 1)
        vs = vs[keep_]
    if len(vs) < 8: continue
    pcs = None
    if it.get("cut"):        # W235 (f round): cut at the top support level; pieces standing inside its footprint = own objects (other_object, class for L5)
        X_ = xyz[vs].astype(float); fp = {tuple(c) for c in np.floor(np.asarray(it["cut"]["fp"], float) / 0.03).astype(int).tolist()}
        up_ = (X_[:, 2] > it["cut"]["level"] + 0.075) & np.array([tuple(c) in fp for c in np.floor(X_[:, :2] / 0.03).astype(int).tolist()])
        from scipy import ndimage as _nd
        k3 = np.floor(X_[up_] / 0.03).astype(int); top = []
        if len(k3):
            g3 = np.zeros(k3.max(0) - k3.min(0) + 1, bool); g3[tuple((k3 - k3.min(0)).T)] = True; lb3, n3 = _nd.label(g3, np.ones((3, 3, 3)))
            q3 = lb3[tuple((k3 - k3.min(0)).T)]; top = [vs[up_][q3 == t] for t in range(1, n3 + 1) if (q3 == t).sum() >= 8]
        pcs = [(p, mp, dec) for p in split_pieces(vs[~up_], xyz)] + [(p, CH.get("other", ("other_object", "on_support", "obb")), "other") for p in top]
    for k, (pv, mp_, dec_) in enumerate(pcs if pcs is not None else [(p, mp, dec) for p in split_pieces(vs, xyz)]):
        mp, dec = mp_, dec_
        eid = f"{it['id']}_r{k}"; j = fit_job(eid, pv, V, F, tri, tvox, mp, dec)
        if j: owner[eid] = it["id"]; fits.append(j)
ents = []
for a in fits:
    eid, e, why = work(a)
    if e:
        e["provenance"] = {k: v.replace("sam3v:", "gtmesh:") for k, v in e["provenance"].items()}; e["provenance"]["class"] = "vlm2:class"
        e.setdefault("notes", {})["regen"] = "W225 regenerated from L1 voxels (min-area-rect footprint split)"; ents.append(e)
out = {it["id"]: [] for it in items}
if ents:
    sc = {"format": VV.FORMAT_V03, "template_lib_version": VV.TEMPLATE_LIB_V03, "template_lib_base": L.TEMPLATE_LIB, "template_lib_ext": X.EXT_VERSION,
          "classes_version": L.CLASSES_VERSION, "scene_id": sid, "dataset": ds_of(sid), "source_type": "real", "scale_mode": "metric", "outdoor": False, "entities": ents}
    cv, _ = C.convert(sc, jload(f"{pkg(sid)}/referee/frames.json"), f"{GOLD}/_staging/{sid}/materials/frames_all", 0)
    G8 = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)])
    for x in cv["objects"]:
        if x.get("kind") == "stuff" or x["id"] not in owner: continue
        P_ = np.concatenate([np.asarray(p["center"]) + (G8 * np.asarray(p["size"])) @ np.asarray(p.get("R", np.eye(3))).T for p in (x.get("parts") or x["boxes"])])
        if np.ptp(P_, 0).max() < 0.12: continue
        x["regen_of"] = owner[x["id"]]; out[owner[x["id"]]].append(x)
jdump(dict(objects=out, n_fit=len(fits), n_ent=len(ents)), fout)
print(sid, "regen", {k: len(v) for k, v in out.items()})

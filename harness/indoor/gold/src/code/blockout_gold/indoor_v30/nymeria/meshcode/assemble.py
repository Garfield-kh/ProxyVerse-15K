

import sys, time, hashlib, json, numpy as np
from tcommon import *
import tobj
from collections import Counter
BS = tobj.BS; VV = BS.VV; L = BS.L; X = BS.X
sid = sys.argv[1]; t0 = time.time(); S = jload(f"{sd(sid)}/seg.json")
st = jload(f"{sd(sid)}/structure.json"); ob = jload(f"{sd(sid)}/objects.json")
ents = st["entities"] + ob["entities"]
for e in ents:
    if e.get("notes", {}).get("why") is None and "notes" in e:
        e["notes"].pop("why", None)

def aabb(e):
    P_ = []
    for ps in e.get("parts", {}).values():
        for p in ps:
            R = np.array(p.get("R", np.eye(3)), float); c = np.array(p["center"], float); h = np.array(p["size_xyz"], float) / 2
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        P_.append(c + R @ (h * [sx, sy, sz]))
    P_ = np.array(P_); return P_.min(0), P_.max(0)
fz = st["info"]["floor_z"]; cz = st["info"]["ceil_z"]
walls = [e for e in st["entities"] if e["class"] == "wall"]
fl_id = next((e["id"] for e in st["entities"] if e["class"] == "floor"), None); ce_id = next((e["id"] for e in st["entities"] if e["class"] == "ceiling"), None)
bb = {e["id"]: aabb(e) for e in ob["entities"]}
sup = Counter()
for e in ob["entities"]:
    lo_, hi_ = bb[e["id"]]
    if fl_id and abs(lo_[2] - fz) <= 0.05:
        e["support_surface"] = fl_id; e["provenance"]["support_surface"] = "contact"; sup["floor"] += 1; continue
    best = None
    for o in ob["entities"]:
        if o is e: continue
        l2, h2 = bb[o["id"]]
        if abs(h2[2] - lo_[2]) <= 0.05 and min(hi_[0], h2[0]) - max(lo_[0], l2[0]) > 0 and min(hi_[1], h2[1]) - max(lo_[1], l2[1]) > 0 and l2[2] < lo_[2] - 0.02:
            best = o["id"]; break
    if best:
        e["support_surface"] = best; e["provenance"]["support_surface"] = "contact"; sup["object"] += 1; continue
    if ce_id and cz is not None and abs(hi_[2] - cz) <= 0.05:
        e["mounted_on"] = ce_id; e["provenance"]["mounted_on"] = "contact"; sup["ceiling"] += 1; continue
    c_ = (lo_ + hi_) / 2; hit = None
    for w in walls:
        g = w["geom"]; a = np.array(g["a"]); b = np.array(g["b"]); u = (b - a) / np.linalg.norm(b - a); n = np.array([-u[1], u[0], 0])
        t = (c_ - a) @ u; dn = min(abs((lo_ - a) @ n), abs((hi_ - a) @ n), abs((c_ - a) @ n))
        if -0.1 <= t <= np.linalg.norm(b - a) + 0.1 and dn <= 0.06:
            hit = w["id"]; break
    if hit:
        e["mounted_on"] = hit; e["provenance"]["mounted_on"] = "contact"; sup["wall"] += 1; continue
    sup["none"] += 1
cm = cams(sid); pos = np.array([np.array(f["c2w"])[:3, 3] for f in cm["frames"]])
src_kind = "annotation" if S["ds"] == "adt" else "fitted"
sources = {
    "rule:geom_class": dict(kind="inferred", ref="结构面按法向 + 高度判类（地 nz>0.9 / 天花 nz<-0.9 / 墙 |nz|<0.15 且到顶）"),
    "fit:mesh_struct": dict(kind="fitted", ref="structure_mesh.py：Nymeria 融合网格（MoGe-2 深度按 MPS 半稠密真值点逐帧定尺度 + MPS 真值位姿 TSDF 融合，估计）5 cm 栅格平面拟合"),
    "prior:slab": dict(kind="prior", ref="地 / 天花渲染厚度 5 cm"), "prior:wall_thk": dict(kind="prior", ref="单面墙渲染厚度 10 cm"),
    "contact": dict(kind="fitted", ref="白模部件包围盒接触：底面贴地 / 贴下方物体顶面 ≤5 cm、贴天花 ≤5 cm、贴墙 ≤6 cm（assemble.py）"),
    "fit:template": dict(kind="fitted", ref="code_sim/sim2blockout build_sim.fit_object（局部实心体素拟合 + 三视图闸门，不过退 obb）"),
}
if S["ds"] == "adt":
    sources.update({"adt:class": dict(kind="annotation", ref="ADT instances.json category -> 71 类（objects_adt.MAP）"),
                    "adt:pose": dict(kind="annotation", ref="ADT scene_objects.csv 6DoF（静态 = -1 时刻；动态取段中间时刻）"),
                    "adt:mesh": dict(kind="annotation", ref="ADT DTC 物体 glb 局部包围盒")})
else:
    sources.update({"sam3v:class": dict(kind="observed", ref="Mask2Former COCO 全景选提示词 -> SAM3 视频跟踪（labelpack/weak/inst_weak.py 原函数）-> 71 类（objects_video.VMAP）"),
                    "sam3v:pose": dict(kind="fitted", ref="轨迹投到融合网格深度 -> 切出子网格 -> 俯视 PCA 主轴"),
                    "arkit:pose": dict(kind="observed", ref="mesh 与视频不一致的物体：拍摄当天 ARKit 深度点 2–98 分位包络（objects_video.py，changed_frac>0.3）"),
                    "sam3v:mesh": dict(kind="fitted", ref="切出的融合子网格局部包围盒")})
for k_, v_ in sources.items():
    v_.setdefault("inputs", [S.get("mesh_src", "")] if k_.startswith(("fit:mesh", "rule")) else [f"data/indoor_v30/nymeria_work/segs/{sid}"])
sc = {"format": VV.FORMAT_V03, "template_lib_version": VV.TEMPLATE_LIB_V03, "template_lib_base": L.TEMPLATE_LIB, "template_lib_ext": X.EXT_VERSION,
      "classes_version": L.CLASSES_VERSION, "spec": "BLOCKOUT_SPEC_v0.3_draft r3", "scene_id": sid, "dataset": S["ds"], "source_type": "real",
      "cameras": f"data/indoor_v30/nymeria_work/segs/{sid}/cameras.json", "scale_mode": "metric", "source_to_scene": (A_ADT.tolist() if S["ds"] == "adt" else np.eye(4).tolist()), "outdoor": False, "sources": sources, "entities": ents,
      "notes": dict(pipeline="mesh_v2b_trial：mesh 出结构 + 视频出物体（小样本试验）", seg=S)}
try:
    val = VV.validate(sc, ctx=dict(dataset=S["ds"], outdoor=False, cams=pos, n_frames=len(cm["frames"])), tris_fn=BS.VR.prims_to_tris)
except Exception as ex:
    val = dict(hard=[f"validator crashed: {type(ex).__name__}: {ex}"], warn=[], stats={})
objs = [e for e in ents if e["layer"] == "object"]
small = sum(1 for e in objs if max(e["size_xyz"]) < 0.3)
rep = dict(n_entities=len(ents), n_structure=len(st["entities"]), n_object=len(objs),
           structure=Counter(e["class"] for e in st["entities"]), templates=Counter(e["template"] for e in objs),
           gate=Counter(e["notes"]["gate"] for e in objs), classes=Counter(e["class"] for e in objs),
           small_lt_0p3m=small, support=sup, hard=len(val.get("hard", [])), warn=len(val.get("warn", [])),
           hard_kinds=Counter(str(h)[:22] for h in val.get("hard", [])).most_common(12), hard_examples=[str(h)[:160] for h in val.get("hard", [])][:6], wall_s=round(time.time() - t0, 1))
sc["validation"] = dict(hard=[str(h) for h in val.get("hard", [])][:200], warn=[str(w) for w in val.get("warn", [])][:200])
json.dump(sc, open(f"{sd(sid)}/scene.json", "w"), ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
jdump(rep, f"{sd(sid)}/assemble_report.json")
print(sid, json.dumps(rep, ensure_ascii=False, default=str)[:1500], flush=True)

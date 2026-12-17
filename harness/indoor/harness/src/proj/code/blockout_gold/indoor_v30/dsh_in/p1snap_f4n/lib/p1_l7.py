"""L7 assembly (local_p1): shell (L2 BEST) + objects (L3, v0.2 -> blk via conv_v03_old like conv_auto.py) + people (L4) -> scene.json (gold blk format).
Object hygiene (= fragment rule of the blk server, regression_check_og2.r03): static objects with envelope max side < 0.12 m are not built
(the renderer cannot draw them anyway); otherwise shortest side < 5 cm -> thickened to 5 cm (thin axis vertical: bottom kept), then scaled to 1 L.
Small same-class piece (< 30 % volume) touching (<= 5 cm) a bigger same-class object with the same L3 decision word -> merged into it (one physical item split by the scan).
usage: python p1_l7.py SID SHELL.json OUT.json"""
import sys, os, re, json, copy, numpy as np
from tcommon import *
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v02"); sys.path.insert(0, f"{P}/code_sim/sim2blockout"); sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
sys.path.insert(0, f"{P}/archive/workspace_v14/harness_gt_v33"); sys.path.insert(0, f"{P}/code/common/scripts")
import v02_lib as L
import tmpl_ext_v03 as X
X.register()
if "arch_p1" not in L.TEMPLATES:     # i round (W244): arch between two piers = voussoir boxes along the fitted intrados (runtime only, shared lib untouched)
    L.TEMPLATES["arch_p1"] = L._t(["other_structure"], roles={"voussoir": (L.B, None, True)}, note="local_p1 W244 arch: voussoirs along the scanned intrados")
import conv_v03_old as C
import schema as SCH
sid, shell, dst = sys.argv[1:4]; o = od(sid)
ents = jload(f"{o}/l3_objects.json")["entities"]
# W244 layer rule (i round; j round: grow first): shell wall pieces that are pier faces -> the column grows to cover them, then they are dropped.
# Done on the v0.2 entities before conversion so the grown column is what gets converted.  P1_COLDROP: 0 off, 1 = i-round drop only
# (footprint + 10 cm, >= 80 %), 2 (default) = grow (p1_column.grow_columns_by_walls) + the i-round drop on the grown footprints.
import p1_column as PC
_cents = [e for e in ents if e.get("layer") == "structure" and e.get("subtype") == "column"]
_cd = os.environ.get("P1_COLDROP", "2"); _sh0 = jload(shell)["objects"]; _glog = []
_gone = set()
if _cd in ("1", "2"): _gone |= set(PC.drop_walls_in_columns(_sh0, _cents))       # i-round drop on the ORIGINAL footprints (no extra drops from grown ones)
if _cd == "2": _g, _glog = PC.grow_columns_by_walls([x for x in _sh0 if x["id"] not in _gone] if os.environ.get("P1_GROWALL") == "0" else _sh0, _cents, max_grow=float(os.environ.get("P1_GROW_MAX", "0.2"))); _gone |= set(_g)
import validate_v03 as VV
sc = {"format": VV.FORMAT_V03, "template_lib_version": VV.TEMPLATE_LIB_V03, "template_lib_base": L.TEMPLATE_LIB, "template_lib_ext": X.EXT_VERSION,
      "classes_version": L.CLASSES_VERSION, "scene_id": sid, "dataset": ds_of(sid), "source_type": "real", "scale_mode": "metric", "outdoor": False, "entities": ents}
Fr = jload(f"{pkg(sid)}/referee/frames.json")
out, stats = C.convert(sc, Fr, f"{GOLD}/_staging/{sid}/materials/frames_all", 0)
objs = [x for x in out["objects"] if x.get("kind") not in ("stuff",)]
struct3 = [x for x in out["objects"] if x.get("kind") == "stuff"]     # i round: L3 structure-layer entities (W244 columns / arches) join the shell


def corners(p):
    c = np.asarray(p["center"], float); R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float) / 2
    g = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float); return c + (g * s) @ R.T


def env(x):
    ps = x.get("parts") or x.get("boxes"); Pt = np.concatenate([corners(p) for p in ps]); return Pt.min(0), Pt.max(0)


keep = []; log = dict(dropped=[], thick=[], merged=[], colres_dropped=[])
_fz = jload(f"{sd(sid)}/structure.json").get("info", {}).get("floor_z", 0.0) if os.path.exists(f"{sd(sid)}/structure.json") else 0.0
_RS = [float(v) for v in os.environ.get("P1_COLRES_KEEP", "99,0").split(",")]
for x in objs:
    lo, hi = env(x); e = hi - lo
    # W246 (j round): optional filter on residual column seeds (L3m '_cr'), P1_COLRES_KEEP="max bottom above floor,min envelope m3".
    # Default keeps all (hygiene above still applies): floor-standing + >= 0.05 m3 only -> lamar_0613 0.132 / 0118 0.103, >= 0.05 m3 only ->
    # 0.129 / 0.103, all -> 0.123 / 0.101 (the small pilaster / moulding pieces carry real surface).
    if re.search(r"_cr(_|$)", x["id"]) and (lo[2] - _fz > _RS[0] or np.prod(e) < _RS[1]):
        log["colres_dropped"].append(x["id"]); continue
    if e.max() < 0.12:
        log["dropped"].append(x["id"]); continue
    if e.min() < 0.05 or np.prod(e) < 0.001:
        for p in (x.get("parts") or []) + x.get("boxes", []):
            s = np.array(p["size"], float); R = np.array(p.get("R", np.eye(3)), float); k = int(np.argmin(s))
            if s[k] < 0.05:
                d = 0.05 - s[k]; s[k] = 0.05
                if abs(R[2, k]) > 0.9:
                    p["center"] = (np.array(p["center"]) + R[:, k] * np.sign(R[2, k]) * d / 2).tolist()
            p["size"] = s.tolist()
        lo, hi = env(x); v = np.prod(hi - lo)
        if v < 0.001:
            f = (0.001 / v) ** (1 / 3)
            for p in (x.get("parts") or []) + x.get("boxes", []):
                p["size"] = (np.array(p["size"]) * f).tolist()
        log["thick"].append(x["id"])
    keep.append(x)
# merge small same-class touching pieces; v2: same L3 decision word only (p1_<dec>_<iid>): a chair next to a sofa is a separate
# object (outdoor base lesson: separate instances are not merged; nym_Loc32 sofa had absorbed 2 chairs -> recall loss)
import re
def dec(x):
    m = re.match(r"p1_(.+)_\d+$", x["id"]); return m.group(1) if m else x["id"]
vol = {x["id"]: np.prod(np.subtract(*env(x)[::-1])) for x in keep}
gone = set()
for x in sorted(keep, key=lambda x: vol[x["id"]]):
    if x["category"] in ("seat", "chair") and ds_of(sid) == "adt":
        continue
    lo, hi = env(x)
    for y in keep:
        if y is x or y["id"] in gone or x["id"] in gone or y["category"] != x["category"] or vol[x["id"]] > 0.3 * vol[y["id"]] or (dec(x) != dec(y) and os.environ.get("P1_L7MERGE") != "old"):
            continue
        # k7 (W304 groundwork): a seat / table / tripod piece whose top-view side is >= 0.5 m is a whole item, not a scan fragment (ego_foodlab:
        # a 0.8 m round table top was glued onto the long table next to it -> one 1.9 m bag of boxes)
        if x["category"] in ("seat", "chair", "table", "other_object") and max(hi[:2] - lo[:2]) >= float(os.environ.get("P1_L7MERGE_KEEP", "0.5")):
            continue
        l2, h2 = env(y)
        if np.all(np.minimum(hi, h2) - np.maximum(lo, l2) > -0.05) and ds_of(sid) != "adt":
            y.setdefault("parts", []).extend(x.get("parts") or x["boxes"])
            y["merged"] = y.get("merged", []) + [x["id"]]; gone.add(x["id"]); log["merged"].append([x["id"], y["id"]]); break
keep = [x for x in keep if x["id"] not in gone]
for x in keep:
    if x.get("merged"):
        lo, hi = env(dict(parts=x["parts"])); b = x["boxes"][0]; b["center"] = ((lo + hi) / 2).tolist(); b["size"] = (hi - lo).tolist(); b["R"] = np.eye(3).tolist()
sh = jload(shell)["objects"]; hum = jload(f"{o}/l4_humans.json")["objects"]
if os.path.exists(f"{o}/l4_hands.json"): hum = hum + jload(f"{o}/l4_hands.json")["objects"]   # g: wearer hands (p1_hands.py)
# W229 layer rule: one floor / ceiling polygon per touching coplanar group, as the golds build it (st_fit gives one slab per room; the
# renderer shades every slab boundary as a step -> lamar_1501 "layers of tan plates"); groups enclosing a hole (stair well) stay separate
import p1_w229 as W229
_sh = {"objects": sh}; _g = W229.groups(_sh, "floor", 1)[0] + W229.groups(_sh, "ceiling", 1)[0]
log["slab_union"] = dict(groups=len(_g), merged=W229.fix(_sh, _g), skipped=[g.get("skipped") for g in _g if g.get("skipped")]); sh = _sh["objects"]
# W244: the pier-face walls found above (_gone) are replaced by the (grown) columns
sh = [x for x in sh if x["id"] not in _gone] + struct3
log["column_layer"] = dict(columns=len(_cents), arches=sum(e.get("layer") == "structure" and e.get("template") == "arch_p1" for e in ents), walls_replaced=sorted(_gone),
                           mode=_cd, grown=_glog)
out["objects"] = sh + keep + hum
out["dataset"] = ds_of(sid); out["seq"] = sid; out["units"] = "m"; out["scale_mode"] = "metric"; out["scale_ref"] = {"metres_per_unit": 1.0}
out["converted_from"] = dict(file="local_p1 L7", stats=stats)
bad = SCH.validate(out)
jdump(out, dst)
log.update(n_shell=len(sh), n_obj=len(keep), n_hum=len(hum), schema_problems=bad[:10])
jdump(log, f"{o}/l7_report.json")
print(sid, "L7", {k: (len(v) if isinstance(v, list) else v) for k, v in log.items()})

"""W227 OBJ_OVERSIZE_FOR_CLASS / W228 OBJ_SHAPE_NOT_IN_GOLD (local_p1, lamar_CAB_0120_1501: a 10 x 9 m pink ellipsoid
'curtain' floating in the room; monitors built as grey half-domes).
Both thresholds come from the 20 development golds (python p1_w227.py --cal -> _goldfp/w227_caps.json); a category is mapped to a GROUP of
synonymous gold categories (GROUPS below, P1 71-class names and the free-form gold names in the same table), so the gold false-positive count
is 0 by construction (cap = max over the gold objects of the group).
  W227: estimated static object whose top-view long side / short side / height exceeds the gold maximum of its group (other_object and unknown
        names: the maximum over every non-structural gold object).  GT objects are reported only.
        fix (p1_l6.f227): regenerate the object from its L1 voxels (p1_regen: footprint + height split, L3 template fitter); a regenerated
        piece that is STILL over the cap is not built (no evidence for one object of that size).
  W228: part shape the golds never use for that group at that size: an ellipsoid part whose largest side exceeds the gold maximum ellipsoid
        side of the group (groups without gold ellipsoids: any ellipsoid part >= 0.15 m).
        fix (p1_l6.f228): rebuild the object with the gold-style template of its group (p1_tmpl.py: display = screen + stem + base,
        curtain = full sheet, board / picture = thin panel), from the object's own envelope; groups without a template -> envelope box.
usage: python p1_w227.py --cal   |   import: detect227(scene, is_gt), detect228(scene, is_gt)"""
import sys, os, json, numpy as np
from tcommon import *

STRUCT = {"window", "door", "arch", "column", "window_frame", "railing", "stairs", "duct", "pipe", "partition", "structural_frame", "wall_cladding",
          "glass_partition", "glass_railing", "door frame", "wall", "floor", "ceiling", "beam", "ramp", "opening", "glass", "rug", "mat",
          "other_structure", "ceiling_duct"}   # h round g5: scan pieces routed to the structure group
GROUPS = {
    "seat": ["seat", "chair", "stool", "bench", "sofa", "bar_stool", "bar stool", "dining chair", "armchair", "office_chair", "couch"],
    "table": ["table", "desk", "coffee table", "side table", "coffee_table", "reception_desk", "counter", "countertop", "workbench"],
    "counter": ["counter", "countertop", "table", "reception_desk", "sink"],
    "cabinet": ["cabinet", "wall_cabinet", "display_cabinet", "drawer", "part of a cabinet/wardrobe", "cabinets and shelves", "shoe rack", "wine rack"],
    "shelf": ["shelf", "bookcase", "display_cabinet", "cabinet", "cabinets and shelves", "shoe rack", "wine rack", "coat_rack"],
    "display": ["display", "monitor", "screen", "television", "tv"],
    "appliance": ["appliance", "refrigerator", "oven", "microwave", "coffee_machine", "coffee machine", "laptop", "computer", "vending_machine",
                  "printer", "cooktop", "speaker", "record player", "computer keyboard"],
    "textile": ["textile", "curtain", "towel", "coat", "cushion", "pillow", "mattress"],
    "decor": ["decor", "picture", "wall artwork", "whiteboard", "pinboard", "notice_board", "clock", "sign", "relief", "calibration_board",
              "calibration board", "mirror", "vase"],
    "lamp": ["lamp", "ceiling_lamp", "light", "ceiling_fan", "fan", "fixture"],
    "fixture": ["fixture", "radiator", "toilet", "sink", "faucet", "fire_extinguisher", "fire_alarm", "dispenser", "safety_box", "bathtub", "fireplace"],
    "potted_plant": ["potted_plant", "plant"],
    "container": ["container", "box", "bin", "trash can", "trash_can", "cart"],
    "bed": ["bed", "bed frame", "mattress"],
    "cushion": ["cushion", "pillow"],
    "bag": ["bag", "backpack", "coat"],
}
SYN = {}
for g, names in GROUPS.items():
    for n in names: SYN.setdefault(n, []).append(g)
CAPF = f"{OUT}/_goldfp/w227_caps.json"
G8 = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)])


def norm(c): return str(c or "").strip().lower()
def groups_of(cat): return SYN.get(norm(cat)) or SYN.get(norm(cat).replace("_", " ")) or SYN.get(norm(cat).replace(" ", "_")) or ["other"]
def parts(x): return x.get("parts") or x.get("boxes") or []
def psize(p): return np.asarray(p.get("size", p.get("size_xyz")), float)
def envelope(x):
    """(long, short, height) of the object's world envelope, measured in the frame of its largest part (top-view yaw), not world axes"""
    ps = parts(x)
    if not ps: return None
    big = max(ps, key=lambda p: float(np.prod(psize(p))))
    Rb = np.asarray(big.get("R", np.eye(3)), float); ax = Rb[:2, 0] if np.linalg.norm(Rb[:2, 0]) > 0.3 else Rb[:2, 1]
    ax = ax / (np.linalg.norm(ax) + 1e-9); yaw = np.arctan2(ax[1], ax[0]); c, s_ = np.cos(yaw), np.sin(yaw); Rz = np.array([[c, s_, 0], [-s_, c, 0], [0, 0, 1]])
    P = np.concatenate([np.asarray(p["center"], float) + (G8 * psize(p)) @ np.asarray(p.get("R", np.eye(3)), float).T for p in ps]) @ Rz.T
    e = P.max(0) - P.min(0); return float(max(e[0], e[1])), float(min(e[0], e[1])), float(e[2])
def ell_max(x): return max([float(psize(p).max()) for p in parts(x) if p.get("shape") == "ell"] or [0.0])


def calibrate():
    keys = [l.strip() for l in open(f"{OUT}/_dev20.txt") if l.strip()]
    cap = {}; ell = {}; src = {}
    for k in keys:
        for x in jload(gold_scene(k))["objects"]:
            if x.get("kind") != "static" or norm(x.get("category")) in STRUCT or not parts(x): continue
            e = envelope(x); em = ell_max(x)
            for g in groups_of(x.get("category")) + ["other"]:
                c0 = cap.get(g, [0, 0, 0]); cap[g] = [max(a, b) for a, b in zip(c0, e)]
                if em > ell.get(g, 0): ell[g] = em
                if e[0] >= c0[0]: src[g] = f"{k}:{x['id']}:{x.get('category')}"
    for g in GROUPS:          # a group with no gold object at all falls back to the global (other) cap
        cap.setdefault(g, cap["other"]); ell.setdefault(g, ell.get("other", 0))
    up = lambda v: float(np.ceil(v * 1000 - 1e-9) / 1000)      # round UP so the gold maximum itself never trips the cap
    out = dict(cap={g: [up(v) for v in c] for g, c in cap.items()}, ell={g: up(v) for g, v in ell.items()}, longest_from=src,
               note="max over the 20 dev golds (envelope long/short/height in the largest part frame); W228 groups with ell=0 flag any ellipsoid part >= 0.15 m")
    jdump(out, CAPF); return out


_C = None
def caps():
    global _C
    if _C is None: _C = jload(CAPF) if os.path.exists(CAPF) else calibrate()
    return _C


def cap_of(cat):
    C = caps()["cap"]; gs = groups_of(cat)
    return [max(C.get(g, C["other"])[i] for g in gs) for i in range(3)], gs


def detect227(s, is_gt=lambda x: False):
    out = []
    for x in s["objects"]:
        if x.get("kind") != "static" or norm(x.get("category")) in STRUCT or not parts(x): continue
        e = envelope(x); cp, gs = cap_of(x.get("category"))
        over = [n for n, a, b in zip(("long", "short", "height"), e, cp) if a > b + 1e-6]
        if over: out.append(dict(id=x["id"], gt=bool(is_gt(x)), category=x.get("category"), groups=gs, env=[round(v, 2) for v in e], cap=cp, over=over))
    return out


def detect228(s, is_gt=lambda x: False, min_ell=0.15):
    E = caps()["ell"]; out = []
    for x in s["objects"]:
        if x.get("kind") != "static" or not parts(x): continue
        em = ell_max(x)
        if em <= 0: continue
        gs = groups_of(x.get("category")); lim = max(E.get(g, 0) for g in gs)
        if em > max(lim, min_ell if lim <= 0 else lim) + 1e-6:
            out.append(dict(id=x["id"], gt=bool(is_gt(x)), category=x.get("category"), groups=gs, ell_max=round(em, 2), gold_ell_max=lim))
    return out



def v02_as_obj(e):
    """v0.2 L3 entity -> blk-like object for the same cap test (L3 applies W227 at the source)"""
    ps = [dict(center=p["center"], size=p["size_xyz"], R=p.get("R", np.eye(3).tolist()), shape=p.get("shape", "box")) for pl in e["parts"].values() for p in pl]
    return dict(id=e["id"], category=e["class"], kind="static", parts=ps)
def over_v02(e): return detect227({"objects": [v02_as_obj(e)]})


if __name__ == "__main__":
    if "--cal" in sys.argv:
        r = calibrate(); print(json.dumps(r["cap"])); print(json.dumps(r["ell"]))
    else:                       # scan: python p1_w227.py SCENE.json [...]
        for f in sys.argv[1:]:
            s = jload(f); a = detect227(s); b = detect228(s)
            print(f, "W227", len(a), "W228", len(b)); [print("  227", i) for i in a]; [print("  228", i) for i in b]

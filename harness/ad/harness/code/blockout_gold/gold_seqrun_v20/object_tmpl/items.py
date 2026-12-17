"""object_tmpl: which objects of a blockout scene are handled, and the focus boxes (world) the photo crops / measurements use.
Shared by collect_ot.py (crops + LiDAR measures, written once per scene variant) and replace_objects.py (geometry).

Families (static objects only, except furniture which may be a moving-box track: nuScenes cones / barriers):
  tree      : tree, palm tree, vegetation, shrub, hedge, bush  -- objects with 0 parts (renderer template) or the plain
              trunk + crown / single-crown representation (<= 2 parts); hand-built multi-part trees are left alone
  sign      : sign, traffic_sign, sign board, board, signboard -- panels = GT label box (Waymo sign), else the thin box parts,
              else the renderer's own sign glyph layout (0 parts); objects with > 3 parts are left alone
  light     : traffic light / signal head / housing ... -- heads = head objects, head-like box parts, or the renderer glyph head
  furniture : traffic_cone, cone, barrier, bollard, fire hydrant, bin, bench, bus shelter (<= 2 parts or 0) and tall poles
              (utility-pole crossarm check)
Item = (item_id, obj_id, family, focus box {center, R, size}, extra).  item_id = obj id, or obj id + '#p<i>' / '#h<i>' for
panels / heads that are parts of an object."""
import hashlib, json, math, os
import numpy as np

P_ = os.environ["V2B_PROJ"]; ST = f"{P_}/blockout/gold_seqrun_v20/v2far/_staging"
TREE_CATS = {"tree", "palm tree", "palm", "vegetation", "shrub", "hedge", "bush"}
SIGN_CATS = {"sign", "traffic_sign", "traffic sign", "sign board", "board", "signboard"}
LIGHT_CATS = {"traffic light", "traffic_light"}
HEAD_CATS = {"signal head", "housing", "signal housing", "traffic signal head"}
FURN = {"traffic_cone": "cone", "cone": "cone", "barrier": "barrier", "bollard": "bollard", "fire hydrant": "hydrant", "hydrant": "hydrant",
        "bin": "bin", "trash can": "bin", "bench": "bench", "bus shelter": "shelter", "shelter": "shelter"}
POLE_CATS = {"pole"}


def waymo_uid(pid):
    return "gt_" + hashlib.sha256(pid.encode()).hexdigest()[:14]


def load_labels(key):
    fn = f"{ST}/{key}/materials/labels/objects_merged.json"
    out = {}
    for o in json.load(open(fn))["objects"]:
        if o["box_src"] != "gt":
            continue
        out[o["phys_id"]] = o; out[waymo_uid(o["phys_id"])] = o
    return out


def yaw_of(R):
    R = np.asarray(R, float); return math.atan2(R[1, 0], R[0, 0])


def Rz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def is_static(o):
    return len(o["boxes"]) == 1 and o["boxes"][0]["frame"] == -1


def canon(R, size):
    """= gpu_render.canon: (M 3x3 columns fw, left, up), L, W, H"""
    R = np.array(R, float); cols = [R[:, i] for i in range(3)]
    up = max(range(3), key=lambda i: abs(cols[i][2])); hz = [i for i in range(3) if i != up]
    f = max(hz, key=lambda i: size[i]); side = [i for i in range(3) if i not in (f, up)][0]
    u = cols[up] * (1 if cols[up][2] >= 0 else -1); fw = cols[f]; l = np.cross(u, fw)
    return np.stack([fw, l, u], 1), size[f], size[side], size[up]


def part_axes(p):
    """(R, size) of a part with the size expressed along R's columns (cyl axis handled: size already per local axis)"""
    return np.array(p["R"], float), np.array(p["size"], float)


def is_vert_cyl(p):
    if p.get("shape", "box") != "cyl":
        return False
    R, s = part_axes(p); a = int(p.get("axis", 2)); ax = R[:, a]
    return abs(ax[2]) > 0.9 and s[a] > 1.5 * max(s[(a + 1) % 3], s[(a + 2) % 3])


def panel_like(p):
    if p.get("shape", "box") != "box":
        return False
    s = np.sort(np.array(p["size"], float)); return s[0] <= 0.35 * s[1] and s[2] <= 4.0


def head_like(p):
    if p.get("shape", "box") != "box":
        return False
    s = np.sort(np.array(p["size"], float)); return s[0] >= 0.12 and s[0] > 0.25 * s[1] and s[2] <= 1.9 and s[2] >= 0.3


def label_box(lab):
    tr = lab["track"]; c = np.median([t["center"] for t in tr], 0); s = np.median([t["size"] for t in tr], 0)
    i = int(np.argmin([np.linalg.norm(np.array(t["center"]) - c) for t in tr]))
    return dict(center=c.tolist(), size=s.tolist(), R=np.array(tr[i]["R"], float).tolist())


def items_of(sc, key):
    ds = key.split("_")[0]; labels = load_labels(key); out = []
    for oi, o in enumerate(sc["objects"]):
        c = str(o.get("category", "")).lower(); k = o.get("kind")
        if k in ("stuff", "human") or "poly" in o or not o.get("boxes"):
            continue
        ps = o.get("parts") or []; st = is_static(o); b = o["boxes"][0]
        if c in TREE_CATS and st and len(ps) <= 2 and not o.get("lparts"):
            out.append(dict(item=o["id"], obj=o["id"], idx=oi, fam="tree", box=dict(center=b["center"], size=b["size"], R=b["R"])))
        elif c in SIGN_CATS and st and len(ps) <= 3 and not o.get("lparts"):
            lab = labels.get(o["id"])
            if lab is not None and lab["src_cls"] in ("sign",):
                out.append(dict(item=o["id"] + "#p0", obj=o["id"], idx=oi, fam="sign", box=label_box(lab), src="label", part=None))
                continue
            pans = [i for i, p in enumerate(ps) if panel_like(p)]
            if pans:
                for j, i in enumerate(pans):
                    p = ps[i]; out.append(dict(item=f"{o['id']}#p{j}", obj=o["id"], idx=oi, fam="sign",
                                               box=dict(center=p["center"], size=p["size"], R=p["R"]), src="part", part=i))
            elif not ps:
                M, L, W, H = canon(b["R"], b["size"])
                if c == "board" or H < 1.3:                      # the box is the panel itself
                    out.append(dict(item=o["id"] + "#p0", obj=o["id"], idx=oi, fam="sign", box=dict(center=b["center"], size=b["size"], R=b["R"]),
                                    src="box", part=None))
                else:                                            # renderer sign glyph: post + board on top (gpu_render template 'sign')
                    head = min(H * 0.35, 1.0); cz = np.array(b["center"], float) + M[:, 2] * (H / 2 - head / 2)
                    out.append(dict(item=o["id"] + "#p0", obj=o["id"], idx=oi, fam="sign", src="glyph", part=None,
                                    box=dict(center=cz.tolist(), size=[max(0.08, L * 0.3), max(0.5, W), head], R=M.tolist()),
                                    glyph=dict(H=H, head=head)))
        elif (c in LIGHT_CATS or c in HEAD_CATS) and st and not o.get("lparts"):
            if c in HEAD_CATS and not ps:
                out.append(dict(item=o["id"] + "#h0", obj=o["id"], idx=oi, fam="light", box=dict(center=b["center"], size=b["size"], R=b["R"]),
                                src="box", part=None))
            elif ps:
                hs = [i for i, p in enumerate(ps) if head_like(p)]
                for j, i in enumerate(hs):
                    p = ps[i]; out.append(dict(item=f"{o['id']}#h{j}", obj=o["id"], idx=oi, fam="light",
                                               box=dict(center=p["center"], size=p["size"], R=p["R"]), src="part", part=i))
            elif c in LIGHT_CATS:
                M, L, W, H = canon(b["R"], b["size"]); head = min(H * 0.35, 1.0)
                cz = np.array(b["center"], float) + M[:, 2] * (H / 2 - head / 2)
                out.append(dict(item=o["id"] + "#h0", obj=o["id"], idx=oi, fam="light", src="glyph", part=None,
                                box=dict(center=cz.tolist(), size=[max(0.08, L * 0.3), max(0.5, W), head], R=M.tolist()),
                                glyph=dict(H=H, head=head)))
        elif c in FURN and len(ps) <= 2 and not o.get("lparts"):
            if st:
                bb = dict(center=b["center"], size=b["size"], R=b["R"])
            else:
                bb = dict(center=np.median([x["center"] for x in o["boxes"]], 0).tolist(), size=np.median([x["size"] for x in o["boxes"]], 0).tolist(),
                          R=o["boxes"][len(o["boxes"]) // 2]["R"])
            out.append(dict(item=o["id"], obj=o["id"], idx=oi, fam="furniture", kindf=FURN[c], box=bb, static=st))
        elif c in POLE_CATS and st and len(ps) <= 1 and not o.get("lparts") and float(b["size"][2]) >= 7.0:
            out.append(dict(item=o["id"], obj=o["id"], idx=oi, fam="furniture", kindf="pole", box=dict(center=b["center"], size=b["size"], R=b["R"]), static=True))
    return out


def corners(box):
    c = np.array(box["center"], float); s = np.array(box["size"], float) / 2; R = np.array(box["R"], float)
    C = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
    return C @ R.T + c

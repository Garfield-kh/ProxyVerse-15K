#!/usr/bin/env python
"""object_tmpl: deterministic post-process -- trees, sign panels, traffic-light heads and street furniture of a blockout scene
are redrawn with the parametric template of their subtype (obj_templates.py), sized by the object's own box / parts / LiDAR measures
and oriented by the box or the photos.  Works on any scene variant (gold pick_scene, DS result) after collect_ot.py + vlm_ot.py.

Subtype rules (decide_*; undetermined -> the object is kept exactly as it was, no default subtype):
  tree      photo vote (majority of the non-'unclear' views, ties void) among broadleaf / conifer / palm / bare / shrub / hedge, checked
            against LiDAR + size: conifer (cone crown) only with a photo vote and not a top-heavy LiDAR profile; shrub / hedge only
            when low (<= 2.5 m, or <= 3.5 m for objects already classed shrub / hedge) -- a tall object voted shrub is a conflict -> kept;
            without a photo vote: class 'palm tree' -> palm (bare only ever from the photo: 'trees without leaves in the photo');
            0-part low vegetation without a LiDAR trunk gap -> shrub / hedge (the renderer otherwise draws a tree with a trunk);
            a LiDAR trunk gap with a round profile -> broadleaf; otherwise kept.
            Objects already drawn as one crown ellipsoid / one hedge box (= the shrub / hedge template) are left as they are.
  sign      shape vote (circle / triangle / triangle_down / octagon / diamond / rectangle / pentagon) + colour vote; panel >= 2 m wide
            and >= 4 m above the ground -> gantry board.  Facing: the panel's thin box axis (Waymo GT sign label / panel part),
            sign of the normal and (for glyph signs without a box axis) the direction itself from the cameras of the views that saw
            the front.  Post: kept if the object has one; a renderer-glyph sign (0 parts) keeps its post (box bottom -> panel).
  light     lamp arrangement vote (vertical3/4/5, horizontal3/4/5, rail2, single) on views that saw the front (>= 2 agreeing votes,
            or 1 vote on a >= 30 px head with no 'back' view); facing = the head box face nearest the direction to those cameras.  Supports (poles, mast arms) are kept as they are; only the head boxes are replaced.
  furniture class templates (cone, bollard, hydrant, bin, bench, shelter) from the category; barrier subtype by photo
            (jersey / water / fence / sawhorse); tall poles -> utility pole + crossarm only with a 'utility' photo vote AND a LiDAR
            crossarm (points near the top spread >= 1 m).
Geometry: static -> world parts; moving furniture tracks -> lparts in the box frame (renderer scales per frame).
Guards: every object that is not replaced is byte-identical; frames of every box unchanged; moving boxes unchanged.
  python replace_objects.py --key K --scene IN.json --tag gold|ds --out DIR  ->  DIR/scene.json, DIR/object_report.json, DIR/subtypes.json"""
import argparse, collections, copy, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import items as IT
import obj_templates as OT

W = f"{IT.P_}/blockout/gold_seqrun_v20/object_tmpl"
VERSION = "object_tmpl_v23d"
sys.path.insert(0, f"{IT.P_}/code/blockout_gold/gold_seqrun_v20/v2far/hd")
import tree_check as TCK                                         # ground of the scene's own polygons (as the R10 tree check)
GROUND = None
BARE_KEEP = set()                                               # ids of leafless trees kept as they were (OT_BARE_KEEP json {key: [ids]})
# subtypes whose replaced pixels got slightly worse stay as they were (OT_KEEP_SUBS="light.v3,furniture.barrier_water,...")
KEEP_SUBS = set(x.strip() for x in os.environ.get("OT_KEEP_SUBS", "").split(",") if x.strip())
MIN_VOTE_PX = {"sign": 22, "light": 18}                         # min projected panel / head height (px, full-res) for a view to vote


def vote(views, drop=("unclear", "back", "other")):
    labs = [v["label"] for v in views or [] if v["label"] not in drop]
    n = len(views or [])
    if not labs:
        return None, 0, n, []
    c = collections.Counter(labs).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None, c[0][1], n, []
    fr = [v["frame"] for v in views if v["label"] == c[0][0]]
    return c[0][0], c[0][1], n, fr


def conf_of(how, nv, n):
    if how.startswith("photo"):
        return round(nv / max(n, 1), 2), ("high" if nv >= 2 else "medium")
    if how.startswith("class"):
        return 1.0, "medium"
    if how.startswith("lidar") or how.startswith("size"):
        return 0.5, "low"
    return 0.0, "none"


def world(parts, c, R):
    out = []
    for p in parts:
        q = dict(p); q["center"] = (np.asarray(c, float) + R @ np.asarray(p["center"], float)).tolist()
        q["R"] = (R @ np.asarray(p["R"], float)).tolist(); out.append(q)
    return out


def hdir(v):
    v = np.array([v[0], v[1], 0.0]); n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


def frame_from_normal(nrm):
    x = hdir(nrm); z = np.array([0, 0, 1.0]); y = np.cross(z, x); return np.stack([x, y, z], 1)


def front_dir(item, frames, center):
    """mean horizontal direction from the object to the cameras of the given frames"""
    vs = [hdir(np.array(v["cam"]) - np.asarray(center, float)) for v in item.get("views", []) if v["frame"] in frames]
    vs = [v for v in vs if v is not None]
    if not vs:
        return None
    return hdir(np.mean(vs, 0))


# ------------------------------------------------------------------ trees
def decide_tree(o, it, vv):
    cat = str(o.get("category", "")).lower(); m = it.get("measure", {}); ps = o.get("parts") or []
    b = it["box"]; c = np.array(b["center"], float); s = np.array(b["size"], float)
    ex = m.get("existing", {}); trunk = ex.get("trunk"); crown = ex.get("crown")
    if len(ps) == 1 and (ps[0].get("shape") == "ell" or (cat == "hedge" and ps[0].get("shape", "box") == "box")):
        return None, "already_template", {}
    top = c[2] + s[2] / 2; bb = c[2] - s[2] / 2
    # foot (ground under the trunk): existing trunk bottom > scene ground polygons (= tree_check) > LiDAR ground > box bottom
    g = m.get("ground"); gs = GROUND.z(*(m.get("trunk_xy") or c[:2])) if GROUND is not None else None
    if gs is not None:                                     # same ground as tree_check / R10 wherever a ground polygon covers the trunk
        g = gs
    if trunk is not None:
        foot = trunk["center"][2] - trunk["size"][2] / 2; fsrc = "existing_trunk"
    elif g is not None and (gs is not None or bb - 4.0 <= g <= bb + 0.5):
        foot = max(min(g, bb), g - 0.3) if not ps else g; fsrc = "lidar_ground"   # v_v23b: a sunk box bottom sinks the trunk 0.3 m at most
    else:
        foot = bb; fsrc = "box_bottom"
    H = top - foot
    # crown extent
    if crown is not None:
        cc = np.array(crown["center"], float); cs = np.array(crown["size"], float); L, Wd = cs[0], cs[1]; cbase = cc[2] - cs[2] / 2 - foot
        top = cc[2] + cs[2] / 2; H = top - foot
        zb_src = "existing_crown"
    else:
        cc = c.copy(); L, Wd = s[0], s[1]; cbase = None; zb_src = None
    zl = m.get("zb_lidar")
    if cbase is None:                                       # 0-part glyph tree: start from what the renderer draws ...
        if s[2] < 4:
            cbase = max(bb - foot, 0.0); zb_src = "glyph_box_is_crown"     # small box = the crown (glyph puts the trunk under it)
        else:
            cbase = 0.3 * H; zb_src = "glyph_ratio"                        # tall box: crown 0.3 H .. H
        vz = m.get("veg_z5")                                # ... and lower the crown base only where Waymo foliage points reach lower
        if vz is not None and vz < cbase - 0.3:
            cbase = max(vz, 0.0); zb_src = "lidar_veg"
    if trunk is not None:
        txy = np.array(trunk["center"][:2], float); d = float(trunk["size"][0])
    else:
        txy = np.array(m.get("trunk_xy") or cc[:2], float)
        d = float(m.get("trunk_d_seg") or 2 * max(0.12, 0.05 * min(L, Wd)))   # no stem measurement: the glyph's own trunk (radius rule)
    off = cc[:2] - txy
    if crown is None:                                       # glyph tree: trunk where LiDAR saw it, but inside the inner crown
        off = np.clip(off, -np.array([L, Wd]) / 3, np.array([L, Wd]) / 3); txy = cc[:2] - off
    yaw = IT.yaw_of(b["R"]); R = IT.Rz(yaw)
    off_l = (R.T @ np.array([off[0], off[1], 0.0]))[:2]
    geo = dict(H=float(H), zb=float(np.clip(cbase, 0.0, H - 0.3)), L=float(L), W=float(Wd), d=float(d), off=off_l.tolist(),
               foot=[float(txy[0]), float(txy[1]), float(foot)], yaw=yaw, foot_src=fsrc, zb_src=zb_src)
    v, nv, n, fr = vote(vv)
    low = H <= 2.5 or (cat in ("shrub", "hedge") and H <= 3.5)
    gap = (geo["zb"] >= 0.8 and zb_src == "existing_crown") or (m.get("veg_z5") or 0) >= 0.8
    shp = m.get("shape") or {}
    det = dict(vote=v, votes=nv, views=n, frames=fr, low=low, trunk_gap=gap, conical=m.get("conical"), shape=shp,
               crown_trunk_share=m.get("crown_trunk_share"), geo=geo)
    elong = max(L, Wd) / max(min(L, Wd), 0.1) >= 2.5
    if v is not None:
        if v == "palm" and H >= 3:
            if zb_src == "existing_crown":                  # a measured crown is never shrunk: the palm keeps it
                geo["keep_crown"] = True
            else:
                if m.get("veg_z5") is not None:             # palm head = where the Waymo foliage points start
                    geo["zb"] = float(min(max(m["veg_z5"], 0.4 * H), H - 0.8)); geo["zb_src"] = "lidar_veg_palm"
                else:                                       # no foliage measurement: palm head as tall as the crown is wide (frond spread)
                    geo["zb"] = float(max(geo["zb"], H - max(2.5, 0.8 * min(L, Wd)))); geo["zb_src"] = "palm_head_prior"
            return "palm", "photo", det
        if v == "conifer":
            if shp.get("fmax") is not None and shp["fmax"] > 0.6 and not m.get("conical"):
                return None, "conflict_photo_conifer_lidar_topheavy", det
            return "conifer", "photo", det
        if v == "bare":
            if os.environ.get("OT_BARE", "envelope") == "keep":
                return None, "bare_kept_pending", det
            if o.get("id") in BARE_KEEP:                   # per-tree fallback: envelope measured worse than the original
                return None, "bare_kept_worse_than_original", det
            # v_v23c: the branch-mass envelope is sized by measurements, not a default ratio: plan extent / top = the
            # object's own LiDAR-fitted box or crown (as every tree); crown base = the LiDAR profile crown base (zb_lidar: lowest 0.5 m
            # slab whose p90 radius reaches the crown width), replacing the glyph ratio when measured.  (A radial-profile extent was tried
            # and rejected: an off-centre trunk_xy doubles the radius.)
            gz = m.get("ground")
            if gz is not None and m.get("zb_lidar") is not None:
                f0 = geo["foot"][2]; geo["zb"] = float(np.clip(gz + m["zb_lidar"] - f0, 0.0, geo["H"] - 0.3)); geo["bare_src"] = "lidar_zb"
            return "bare", "photo", det
        if v == "broadleaf":
            if low and not gap and not ps:
                return ("hedge" if elong else "shrub"), "photo_tree_but_low_no_trunk(size)", det
            return "broadleaf", "photo", det
        if v in ("shrub", "hedge"):
            if low:
                return ("hedge" if (v == "hedge" or elong) else "shrub"), "photo+size", det
            return None, "conflict_photo_shrub_tall", det
    if cat in ("palm tree", "palm"):
        return "palm", "class", det
    if low and not ps and not gap:
        return ("hedge" if elong else "shrub"), "size_low_no_trunk", det
    if gap and m.get("conical") is False and not low:
        if shp.get("crown_frac") is not None and shp["crown_frac"] < 0.4 and H >= 6:
            return None, "undetermined_lidar_palm_like", det     # high crown on a long stem: could be a palm, needs a photo
        return "broadleaf", "lidar_profile", det
    return None, "undetermined", det


def build_tree(sub, o, det):
    geo = det["geo"]; m = dict(geo)
    m["d"] = float(min(m["d"], 1.0 if sub == "palm" else 0.8))   # tree_check counts a cylinder > 1 m wide as a crown, not a trunk
    if sub in ("shrub", "hedge"):
        m["off"] = (0, 0)
    m["bare_mode"] = os.environ.get("OT_BARE", "envelope")
    P = OT.tree_parts(sub, m, o["id"]); R = IT.Rz(geo["yaw"])
    foot = np.array(geo["foot"], float)
    if sub in ("shrub", "hedge"):                  # no trunk: the body sits on the crown centre
        b = o["boxes"][0]; foot = np.array([b["center"][0], b["center"][1], geo["foot"][2]])
    return world(P, foot, R)


# ------------------------------------------------------------------ signs
SHAPE_T = {"circle": "circle", "triangle": "triangle", "triangle_down": "triangle_down", "octagon": "octagon", "diamond": "diamond",
           "rectangle": "rect", "pentagon": "pentagon", "crossbuck": "crossbuck"}


def decide_sign(o, it, vv):
    v, nv, n, fr = vote(vv)
    b = it["box"]; c = np.array(b["center"], float); s = np.array(b["size"], float); R = np.array(b["R"], float)
    hz = [i for i in range(3) if abs(R[2, i]) < 0.7]; up = [i for i in range(3) if i not in hz][0] if len(hz) == 2 else 2
    hz = hz if len(hz) == 2 else [0, 1]
    ti = min(hz, key=lambda i: s[i]); wi = max(hz, key=lambda i: s[i])
    t, w, h = s[ti], s[wi], s[up]
    axis_known = it.get("src") in ("label", "part", "box") and t <= 0.5 * w
    nrm = hdir(R[:, ti]) if axis_known else None
    g = (it.get("measure") or {}).get("ground")
    gantry = w >= 2.0 and g is not None and (c[2] - h / 2 - g) >= 4.0
    cols = [x.get("color") for x in vv or [] if x["label"] == v and x.get("color")]
    col = collections.Counter(cols).most_common(1)[0][0] if cols else "white"
    det = dict(vote=v, votes=nv, views=n, frames=fr, color=col, panel=dict(w=float(w), h=float(h), t=float(t)), axis_known=bool(axis_known),
               gantry=bool(gantry))
    if v is None and not gantry:
        return None, "undetermined", det
    sub = "gantry" if gantry else SHAPE_T[v]
    if sub == "triangle" and col == "yellow":                # yellow + pointed top = the US school-crossing pentagon (no yellow triangles)
        sub = "pentagon"; det["shape_colour_rule"] = "triangle+yellow->pentagon"
    fd = front_dir(it, fr, c) if fr else None
    if nrm is not None:
        if fd is not None and float(nrm @ fd) < 0:
            nrm = -nrm
        fsrc = "box_axis" + ("+photo_side" if fd is not None else "")
    elif fd is not None:
        nrm = fd; fsrc = "photo_cameras"
    else:
        return None, "no_facing", det
    det.update(normal=nrm.tolist(), facing_src=fsrc)
    return sub, ("photo" if v is not None else "size_gantry") + ("+size" if gantry else ""), det


# ------------------------------------------------------------------ lights
def decide_light(o, it, vv):
    v, nv, n, fr = vote(vv)
    b = it["box"]; c = np.array(b["center"], float); s = np.array(b["size"], float); R = np.array(b["R"], float)
    det = dict(vote=v, votes=nv, views=n, frames=fr)
    if v is None:
        return None, "undetermined", det
    hv = {x["frame"]: x["bbox"][3] - x["bbox"][1] for x in it.get("views", [])}
    if nv < 2 and (any(x["label"] == "back" for x in vv) or max([hv.get(f, 0) for f in fr] or [0]) < 30):
        return None, "weak_photo_single_vote", det          # spot check: one small / mixed front vote is right only half the time
    arr, k = ("v", 1) if v == "single" else ("h", 2) if v == "rail2" else (v[0], int(v[-1]))
    fd = front_dir(it, fr, c)
    if fd is None:
        return None, "no_facing", det
    vi = max(range(3), key=lambda i: abs(R[2, i])); h = float(s[vi]); hi = [i for i in range(3) if i != vi]
    # facing = the horizontal face normal of the head box closest to the photo direction; the template fills the original box
    fi = max(hi, key=lambda i: abs(float(hdir(R[:, i]) @ fd)) if hdir(R[:, i]) is not None else -1)
    wi = [i for i in hi if i != fi][0]; nrm = hdir(R[:, fi]); nrm = nrm if float(nrm @ fd) >= 0 else -nrm
    D, w = float(s[fi]), float(s[wi])
    if arr == "v" and h < w:                     # a vertical-lamp head must be taller than wide: vote contradicts the box
        return None, "conflict_vote_box_shape", det
    if arr == "h" and w < h and v != "rail2":
        return None, "conflict_vote_box_shape", det
    det.update(arr=arr, n=k, D=D, w=w, h=h, normal=nrm.tolist(), photo_dir=fd.tolist())
    return {"single": "single", "rail2": "h2"}.get(v, f"{arr}{k}"), "photo", det


# ------------------------------------------------------------------ furniture
def decide_furn(o, it, vv):
    kf = it["kindf"]; v, nv, n, fr = vote(vv)
    b = it["box"]; s = np.array(b["size"], float)
    det = dict(vote=v, votes=nv, views=n, frames=fr, kind=kf)
    MINS = {"bench": (0.8, 0.3, 0.6), "shelter": (2.0, 1.0, 2.0), "bin": (0.3, 0.3, 0.5), "hydrant": (0.2, 0.2, 0.4), "bollard": (0.1, 0.1, 0.4),
            "cone": (0.15, 0.15, 0.3)}
    if kf in MINS:
        L, Wd, H = max(s[0], s[1]), min(s[0], s[1]), s[2]; mL, mW, mH = MINS[kf]
        if L < mL or Wd < mW or H < mH:
            return None, "class_box_too_small_for_template", det      # a component box (e.g. a bench seat of an assembly)
        return kf, "class", det
    if kf == "barrier":
        if v in ("jersey", "water", "fence", "sawhorse"):
            return "barrier_" + v, "photo", det
        return None, "undetermined" if v is None else f"photo_{v}_no_template", det
    if kf == "pole":
        m = it.get("measure") or {}; det["lidar"] = m
        if v == "utility" and (m.get("span") or 0) >= 1.0 and (m.get("r95") or 0) >= 0.5:
            return "utility_pole", "photo+lidar", det
        return None, "undetermined" if v != "utility" else "photo_utility_no_lidar_crossarm", det
    return None, "undetermined", det


def furn_frame(o, it):
    """(yaw, L, W, H) with L along the longest horizontal axis"""
    b = it["box"]; s = np.array(b["size"], float); R = np.array(b["R"], float); yaw = IT.yaw_of(R)
    ps = o.get("parts") or []
    if np.allclose(R, np.eye(3), atol=1e-6) and ps:
        big = max(ps, key=lambda p: float(np.prod(p["size"]))); yaw = IT.yaw_of(big["R"])
        Rb = np.array(big["R"], float); s = np.abs(Rb.T @ (np.array([s[0], s[1], 0])))  # approx extents in the part frame
        s = np.array([max(s[0], big["size"][0]), max(s[1], big["size"][1]), b["size"][2]])
    L, Wd, H = s
    if Wd > L:
        yaw += math.pi / 2; L, Wd = Wd, L
    return yaw, float(L), float(Wd), float(H)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True)
    ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="diagnostics: comma list of families to apply")
    ap.add_argument("--vlm", default=os.environ.get("OT_VLMDIR", "vlm"), help="vote dir under $W (vlm = Qwen3-VL-4B, vlm_30b = 30B-A3B)"); a = ap.parse_args()
    global GROUND, BARE_KEEP
    if os.environ.get("OT_BARE_KEEP") and os.path.exists(os.environ["OT_BARE_KEEP"]):
        BARE_KEEP = set(json.load(open(os.environ["OT_BARE_KEEP"])).get(a.key, []))
    t0 = time.time(); sc = json.load(open(a.scene)); orig = copy.deepcopy(sc)
    GROUND = TCK._Ground(sc)
    ix = json.load(open(f"{W}/crops/{a.key}/{a.tag}/index.json"))["items"]
    vf = f"{W}/{a.vlm}/{a.key}/{a.tag}.json"; vlm = json.load(open(vf)) if os.path.exists(vf) else {}
    its = IT.items_of(sc, a.key)
    assert [i["item"] for i in its] == list(ix.keys()), "items changed since collect_ot.py (scene differs?)"
    by_obj = collections.defaultdict(list)
    for i in its:
        i.update({k: ix[i["item"]][k] for k in ("measure", "views") if k in ix[i["item"]]}); by_obj[i["idx"]].append(i)
    rows = []; subtypes = []; only = set(a.only.split(",")) if a.only else None
    for oi, lst in by_obj.items():
        o = sc["objects"][oi]; fam = lst[0]["fam"]
        if only and fam not in only:
            continue
        new_parts = None; drop_idx = set(); add = []; changed = False; infos = []
        for it in lst:
            vv = vlm.get(it["item"], [])
            if fam in MIN_VOTE_PX:                          # far / tiny views do not vote (spot check: the VLM answers 'rectangle' on them)
                hv = {v["frame"]: v["bbox"][3] - v["bbox"][1] for v in it.get("views", [])}
                vv = [x for x in vv if hv.get(x["frame"], 0) >= MIN_VOTE_PX[fam]]
            if fam == "tree":
                sub, how, det = decide_tree(o, it, vv)
            elif fam == "sign":
                sub, how, det = decide_sign(o, it, vv)
            elif fam == "light":
                sub, how, det = decide_light(o, it, vv)
            else:
                sub, how, det = decide_furn(o, it, vv)
            if sub is not None and f"{fam}.{sub}" in KEEP_SUBS:
                det["pending_subtype"] = sub; how = f"subtype_kept_pending({fam}.{sub})"; sub = None
            cnum, clev = conf_of(how, det.get("votes", 0), det.get("views", 0)) if sub else (0.0, "none")
            row = dict(item=it["item"], id=o["id"], category=o.get("category"), family=fam, subtype=sub, how=how, confidence=cnum, conf_level=clev,
                       votes=[(x["frame"], x["label"], x.get("color")) for x in vv], n_views=len(it.get("views", [])),
                       evidence={k: v for k, v in det.items() if k not in ("geo",)}, src=it.get("src"))
            if sub is None:
                row["action"] = "kept"; rows.append(row); subtypes.append(row); continue
            # ---- geometry
            if fam == "tree":
                P = build_tree(sub, o, det); new_parts = P; changed = True
            elif fam == "sign":
                pn = det["panel"]; nrm = np.array(det["normal"]); Rw = frame_from_normal(nrm); c = np.array(it["box"]["center"], float)
                pole = None
                if it.get("src") == "glyph":
                    gl = it["glyph"]; bb = o["boxes"][0]["center"][2] - o["boxes"][0]["size"][2] / 2
                    pole = dict(down=float(c[2] - bb), d=0.1, up=0.0)
                elif it.get("src") == "label" and not (o.get("parts") or []):
                    bb = o["boxes"][0]["center"][2] - o["boxes"][0]["size"][2] / 2
                    if c[2] - pn["h"] / 2 - bb > 0.3:
                        pole = dict(down=float(c[2] - bb), d=0.08, up=0.0)
                tt = float(np.clip(pn["t"], OT.MIN_T, 0.15))
                P = world(OT.sign_parts("rect" if sub == "gantry" else sub, pn["w"], pn["h"], tt, det["color"], pole=pole, gantry=(sub == "gantry")), c, Rw)
                add += P; changed = True
                if it.get("part") is not None:
                    drop_idx.add(it["part"])
                elif it.get("src") == "label":
                    ps = o.get("parts") or []
                    cand = [i for i, p in enumerate(ps) if IT.panel_like(p)]
                    if cand:
                        drop_idx.add(min(cand, key=lambda i: np.linalg.norm(np.array(ps[i]["center"]) - c)))
            elif fam == "light":
                Rw = frame_from_normal(np.array(det["normal"])); c = np.array(it["box"]["center"], float)
                P = world(OT.light_head_parts(det["arr"], det["n"], det["D"], det["w"], det["h"]), c, Rw)
                if it.get("src") == "glyph":
                    bb = o["boxes"][0]["center"][2] - o["boxes"][0]["size"][2] / 2; top = c[2] - det["h"] / 2
                    P += world([dict(shape="cyl", axis=2, center=[0, 0, (top - bb) / 2 - (c[2] - bb)], size=[0.1, 0.1, top - bb], R=np.eye(3).tolist(),
                                     rgb=list(OT.POLE), role="pole")], c, np.eye(3))
                add += P; changed = True
                if it.get("part") is not None:
                    drop_idx.add(it["part"])
            else:
                yaw, L, Wd, H = furn_frame(o, it); R = IT.Rz(yaw); b = it["box"]; c = np.array(b["center"], float)
                if sub == "utility_pole":
                    m = it["measure"]; yaw = m["axis_yaw"] + math.pi / 2; R = IT.Rz(yaw); L = Wd = float(min(b["size"][0], b["size"][1]))
                    P = OT.furniture_parts(sub, L, m["span"], H, o["id"])
                    P = [dict(p, size=[p["size"][0], m["span"], p["size"][2]]) if p["role"] == "crossarm" else p for p in P]
                else:
                    P = OT.furniture_parts(sub, L, Wd, H, o["id"])
                if it.get("static", True):
                    new_parts = world(P, c - np.array([0, 0, H / 2]), R)
                else:
                    loc = [dict(p, center=[p["center"][0], p["center"][1], p["center"][2] - H / 2]) for p in P]
                    # lparts frame = the box frame; the template's +x is the box's long axis
                    if b["size"][1] > b["size"][0]:
                        Rl = IT.Rz(math.pi / 2); loc = world(loc, np.zeros(3), Rl)
                    o.pop("parts", None); o["lparts"] = loc; o["lparts_size"] = [float(x) for x in b["size"]]
                    new_parts = None
                changed = True
            th, vol, nroles = OT.check_parts(P)
            if vol < 2.0 or th < OT.MIN_T - 1e-6:
                # v_v23c guard: a template part under 2 L / 5.5 cm would be a fragment (e.g. a 26 cm bridge rail read as a fence) -> keep
                row.update(action="kept_template_too_small", min_thick=round(th, 3), min_vol_L=round(vol, 2), how=how + "|too_small")
                rows.append(row); subtypes.append(row)
                if fam in ("sign", "light"):
                    add = [p for p in add if not any(p is q for q in P)]
                continue
            row.update(action="replaced", min_thick=round(th, 3), min_vol_L=round(vol, 2), n_parts=len(P), n_roles=nroles)
            infos.append(dict(item=it["item"], template=f"{fam}.{sub}", how=how, confidence=cnum, frames=det.get("frames", [])))
            rows.append(row); subtypes.append(row)
        if not changed or not infos:                        # v_v23c: every item of the object kept (e.g. template too small) -> restore
            sc["objects"][oi] = copy.deepcopy(orig["objects"][oi]); continue
        if fam in ("tree", "furniture") and new_parts is not None:
            o["parts"] = new_parts
        elif fam in ("sign", "light"):
            ps = list(o.get("parts") or []); keep = [p for i, p in enumerate(ps) if i not in drop_idx]
            o["parts"] = keep + add
        if o.get("parts") and len(o["boxes"]) == 1 and o["boxes"][0]["frame"] == -1:
            b = o["boxes"][0]; C = np.vstack([OT.part_corners(p) for p in o["parts"]])
            bR = np.array(b["R"], float); bc = np.array(b["center"], float); hs = np.array(b["size"], float) / 2
            loc = (C - bc) @ bR
            if np.any(np.abs(loc) > hs + 0.03):
                lo = np.minimum(loc.min(0), -hs); hi = np.maximum(loc.max(0), hs)
                o["boxes"][0] = dict(b, center=(bc + bR @ ((lo + hi) / 2)).tolist(), size=(hi - lo).tolist())
                for r in rows[-len(infos):]:
                    r["box_widened"] = True
        o["obj_tmpl"] = dict(version=VERSION, family=fam, items=infos)
        if fam == "tree" and len(infos) == 1 and infos[0]["template"] in ("tree.shrub", "tree.hedge"):
            # v_v23b: the template decided it is a shrub / hedge (spec vegetation classes) -> category follows; original kept
            nc = infos[0]["template"].split(".")[1]
            if str(o.get("category", "")).lower() != nc:
                o["obj_tmpl"]["category_in"] = o.get("category"); o["category"] = nc
    # guards
    for o0, o1 in zip(orig["objects"], sc["objects"]):
        if "obj_tmpl" not in o1:
            assert o0 == o1, o0.get("id")
        else:
            assert [b["frame"] for b in o0["boxes"]] == [b["frame"] for b in o1["boxes"]]
            if not (len(o0["boxes"]) == 1 and o0["boxes"][0]["frame"] == -1):
                assert o0["boxes"] == o1["boxes"]
    assert len(orig["objects"]) == len(sc["objects"])
    sc.setdefault("converted_from", {})["object_tmpl"] = f"{VERSION} (replace_objects.py; templates obj_templates.py; base {a.scene})"
    os.makedirs(a.out, exist_ok=True)
    json.dump(sc, open(f"{a.out}/scene.json.tmp", "w")); os.replace(f"{a.out}/scene.json.tmp", f"{a.out}/scene.json")
    summ = dict(items=len(rows), replaced=sum(r["action"] == "replaced" for r in rows),
                by_family={f: dict(items=sum(r["family"] == f for r in rows), replaced=sum(r["family"] == f and r["action"] == "replaced" for r in rows),
                                   by_subtype=dict(collections.Counter(r["subtype"] for r in rows if r["family"] == f and r["subtype"])),
                                   by_how=dict(collections.Counter(r["how"] for r in rows if r["family"] == f)))
                            for f in ("tree", "sign", "light", "furniture")},
                min_thick=min([r["min_thick"] for r in rows if "min_thick" in r], default=None),
                max_roles=max([r["n_roles"] for r in rows if "n_roles" in r], default=None), secs=round(time.time() - t0, 2))
    json.dump(dict(key=a.key, tag=a.tag, scene_in=a.scene, rule=__doc__, summary=summ, items=rows), open(f"{a.out}/object_report.json", "w"), indent=1, default=float)
    json.dump(dict(key=a.key, tag=a.tag, scene_in=a.scene, version=VERSION, votes_from=a.vlm,
                   format="one row per item (object, or panel / head of an object): id, item, category, family, subtype (null = undetermined, "
                          "object kept), how (rule that decided), confidence (photo: share of views agreeing; class 1.0; lidar/size 0.5), "
                          "conf_level (high = >= 2 agreeing photo views, medium = 1 view or class, low = lidar/size only, none), "
                          "votes [(frame, label, colour)], evidence (LiDAR / size features, facing), action replaced|kept",
                   items=[{k: r[k] for k in ("id", "item", "category", "family", "subtype", "how", "confidence", "conf_level", "votes", "evidence", "action")}
                          for r in subtypes]), open(f"{a.out}/subtypes.json", "w"), indent=1, default=float)
    print(a.key, a.tag, json.dumps(summ["by_family"]), "secs", summ["secs"], flush=True)


if __name__ == "__main__":
    main()

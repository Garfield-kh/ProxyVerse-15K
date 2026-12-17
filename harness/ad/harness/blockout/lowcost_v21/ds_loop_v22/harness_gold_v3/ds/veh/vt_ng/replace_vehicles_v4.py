#!/usr/bin/env python
"""vehicle_tmpl v4 (rollout121_v4; v1 / v2 / v3 files unchanged).  v4 = v3 (incl. the sibling fix) + four shape rules,
all decided by photo shape votes on the existing crops (vlm_v4.py, Qwen3-VL-30B-A3B; majority of the non-'unclear' answers, tie -> no change):
  1. straight truck: a v3 'semi_tractor' whose 'rear' vote is cargo_body (a box / tank / deck on the same chassis behind the cab) becomes
     'straight_truck' (long-nose rigid truck, its own template), or 'box_truck' (cabover head) when the head vote says cabover; needs the
     box_truck size window (Waymo: +WAYMO_TOL).  bare_frame / trailer / unclear / tie -> stays semi_tractor.
  2. crew-cab pickup: a 'pickup' whose 'doors' vote is four_door becomes 'pickup_crew' (cab 0.45 L, bed rails 0.68 H).  Otherwise unchanged.
  3. nuScenes vehicle.car pickups: a vehicle.car whose type photo vote ($W/vlm) is 'pickup' and whose box is inside the pickup size window
     becomes 'pickup' (then rule 2).  A vehicle.car with no photo vote at all becomes 'pickup' only if the box is inside the pickup window
     and outside every car-class window (sedan / hatchback / suv / mpv / van).  Otherwise unchanged.
  4. construction machines: a construction vehicle (nuScenes vehicle.construction -> 'class_generic', Waymo photo 'construction') whose
     'cons' vote is excavator / crane / loader gets that simple template (GT-box scaled, <= 8 roles, < 1500 triangles); other / unclear /
     tie -> the v3 generic wheeled 'vehicle'.  Hand-built models (0471 excavator, 0886 truck) are not touched (as v3).
(v3 doc follows)
vehicle_tmpl v3 (rollout121_v3; v1 / v2 files unchanged).  v3 = v2 with two changes (+ two more below):
  * templates vehicle_templates_v3 (SUV greenhouse = v1 shape; mpv as v2)
  * Waymo vehicle without a usable subtype (v2 fallback_box / photo_construction_box) -> the v1 generic wheeled 'vehicle' template
    (undetermined_generic / photo_construction_generic, as in v1), no solid full box.  mpv rule and Waymo subtype rules as v2.
  (v3 final):
  * size fallback: a vehicle still 'undetermined' (no photo crop -- truncated at the image border / too small; tied or unusable vote) is
    no longer kept with its old car / truck glyph.  Candidates = the class candidates (nuScenes class list; Waymo: the SegFormer group
    car / truck / bus of the gold, else all 4-wheel templates) that pass the strict size window SIZE_WIN; if the photo vote was a tie,
    the tied labels among them are preferred.  Among those, the template whose size window centre is nearest to the box
    (sum over L / W / H of ((x - centre) / half-width)^2) is used (how = size_nearest[...]).  No candidate passes -> the v1 generic
    wheeled 'vehicle' template (how = size_generic).  coarse_size_rule() (two_wheeler / car / mid / heavy) is recorded in the report.
    Basis: on the 1567 vehicles whose subtype the photo vote decided, nearest-window-centre matches the photo subtype 60 % (nuScenes) /
    52 % (Waymo) vs 44 % / 41 % for a constant 'sedan' (diag); no new threshold, windows unchanged.
  * nuScenes scenes in the raw format (category 'vehicle.car' etc., id = bare sample token -- nuScenes 0103) are matched to the GT
    labels too ('nuscenes:' + id); before they were skipped and the scene reported as having no vehicle.
  * convertible: a car whose template is sedan / hatchback / suv / mpv becomes 'convertible' (sedan lower body + low windshield, no roof)
    only when the photo votes are unanimous: >= 2 crops, every crop 'open_top' (vlm_conv.py, Qwen3-VL-30B-A3B) and every crop
    'roof_down' (vlm_conv_confirm.py, same model, roof-specific question), and the box fits the sedan size window (Waymo: with WAYMO_TOL).
    Otherwise unchanged (soft top up / any doubt -> stays a sedan etc.).
v2 doc (rollout121_v2,; v1 = replace_vehicles.py, unchanged).  Changes vs v1:
  * templates vehicle_templates_v2 (mpv template; SUV greenhouse to the tail; 'box' fallback = one solid GT box)
  * mpv: a 'van' photo vote becomes 'mpv' when the minivan / box-van photo vote (vlm_mpv.py) says minivan (majority, tie -> no)
  * Waymo (no dataset class): a photo vote is accepted when the GT box is inside that template's size window widened by WAYMO_TOL
    (Waymo boxes run wider / longer than nuScenes); a tied vote is decided by the size gate when exactly one tied label fits;
    no usable vote -> the SegFormer class already in the gold (car / truck / bus) + exactly one strictly size-feasible template of
    that class; otherwise the 'box' fallback (a Waymo 'vehicle' that is already a plain box is left untouched).  The generic
    wheeled-body 'vehicle' template is no longer used for Waymo (only nuScenes construction keeps it).
v1 doc:
vehicle_tmpl: deterministic post-process -- every vehicle (static + dynamic) of a blockout scene is redrawn with the
parametric template of its subtype, sized by its GT box and oriented along it (like ad_smpl for people: GT boxes stay, only the
vehicle's parts change).  Works on any scene that keeps the GT vehicle ids (gold pick_scene, DS results after the same post).

Subtype (classify()):
  1. candidates from the dataset class: nuScenes fine classes (car -> sedan/hatchback/suv/van; truck -> pickup/van/box_truck/
     semi_tractor; bus.* -> bus; trailer -> trailer; motorcycle; bicycle; construction -> generic 'vehicle'; police / ambulance by
     type); Waymo TYPE_VEHICLE -> every 4-wheel template + motorcycle (Waymo labels motorcycles as vehicles).
  2. size gate: a template is possible only if the GT box (median over the track) is inside its size window (SIZE_WIN, from the
     nuScenes GT class percentiles, widened).
  3. photo vote (Qwen3-VL-4B on up to 3 instance crops, vlm_cls.py): majority label among the non-'unclear' views; used only if it is
     a candidate AND passes the size gate.
  4. otherwise, if exactly one candidate passes the size gate -> that one (size rule).
  5. otherwise undetermined: nuScenes car / truck keep their existing (generic) car / truck glyph unchanged; a Waymo 'vehicle' box
     (no subtype at all so far) gets the generic 'vehicle' template (body + upper body + wheels, no glass: not drawn as a car).
  Head shape (rollout121): box_truck / semi_tractor get head 'cabover' or 'longnose' from a second photo vote (vlm_head.py,
  majority of the longnose / cabover answers, tie -> none); without a head vote the pilot template's head is kept (box_truck cabover,
  semi_tractor longnose; vehicle_templates.HEADS).
  Riders (rider_vehicle: joint person+bike box) are not touched.
Geometry: dynamic -> lparts in the box frame at the median box size (renderer scales per frame, gpu_render.local_parts); static ->
world parts on the GT box (label track by id; else the oriented scene box; else the frame of the largest existing part).  Static
boxes[0] is kept unless the new parts stick out of it (then it becomes the tight GT box; rollout121 -- the pilot used the union AABB for
axis-aligned boxes), dynamic boxes untouched.
  python replace_vehicles.py --key K --scene IN.json --out DIR [--vlm DIR] [--vlm_head DIR] -> DIR/scene.json + DIR/vehicle_report.json"""
import argparse, collections, copy, hashlib, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vehicle_templates_v4 as VT

P = os.environ["V2B_PROJ"]; G = f"{P}/blockout/gold_seqrun_v20"
ST = f"{G}/v2far/_staging"; W = __import__("os").environ.get("VT_W") or f"{G}/vehicle_tmpl"
VEH_CATS = {"car", "vehicle", "truck", "bus", "trailer", "motorcycle", "bicycle", "van", "construction_vehicle", "other_vehicle"}
FOUR = ["sedan", "hatchback", "suv", "mpv", "van", "pickup", "box_truck", "semi_tractor", "bus", "trailer"]
# size windows (L, W, H) min / max in metres -- nuScenes GT 5-95 % per class widened ~10-20 %
SIZE_WIN = {
    "sedan": ((3.3, 5.6), (1.5, 2.45), (1.15, 1.75)),
    "convertible": ((3.3, 5.6), (1.5, 2.45), (1.15, 1.75)),   # v3: = sedan window (open-top cars are sedan-sized)
    "hatchback": ((2.9, 4.6), (1.35, 2.2), (1.2, 1.8)),
    "suv": ((3.4, 5.6), (1.6, 2.5), (1.5, 2.25)),
    "mpv": ((4.2, 5.6), (1.65, 2.3), (1.5, 2.1)),       # v2: minivans (Odyssey / Sienna / Pacifica ~5.1-5.2 x 2.0 x 1.75), widened
    "van": ((3.8, 7.6), (1.6, 2.6), (1.75, 3.2)),
    "pickup": ((4.6, 6.9), (1.7, 2.7), (1.6, 2.6)),
    "box_truck": ((5.0, 12.5), (1.9, 3.5), (2.3, 4.5)),
    "semi_tractor": ((4.5, 8.5), (2.0, 3.5), (2.5, 4.7)),
    "bus": ((7.0, 19.5), (2.2, 3.8), (2.6, 5.0)),
    "trailer": ((1.5, 18.5), (1.0, 3.7), (0.5, 4.9)),
    "motorcycle": ((1.3, 2.9), (0.4, 1.3), (0.8, 2.0)),
    "bicycle": ((1.1, 2.2), (0.25, 0.95), (0.7, 2.0)),
}
SIZE_WIN["pickup_crew"] = SIZE_WIN["pickup"]          # v4
SIZE_WIN["straight_truck"] = SIZE_WIN["box_truck"]    # v4
NUS_CAND = {"vehicle.car": ["sedan", "hatchback", "suv", "mpv", "van"], "vehicle.truck": ["pickup", "van", "box_truck", "semi_tractor"],
            "vehicle.bus.rigid": ["bus"], "vehicle.bus.bendy": ["bus"], "vehicle.trailer": ["trailer"],
            "vehicle.motorcycle": ["motorcycle"], "vehicle.bicycle": ["bicycle"], "vehicle.construction": [],
            "vehicle.emergency.police": ["sedan", "hatchback", "suv", "mpv", "van"], "vehicle.emergency.ambulance": ["van", "box_truck"]}
CAT_OF = {"pickup_crew": "truck", "straight_truck": "truck", "excavator": "vehicle", "crane": "vehicle", "loader": "vehicle", "sedan": "car", "convertible": "car", "hatchback": "car", "suv": "car", "mpv": "car", "box": "vehicle", "van": "car", "pickup": "truck", "box_truck": "truck",
          "semi_tractor": "truck", "bus": "bus", "trailer": "trailer", "motorcycle": "motorcycle", "bicycle": "bicycle", "vehicle": "vehicle"}


WAYMO_TOL = 0.15
SEG_GROUP = {"car": ["sedan", "hatchback", "suv", "mpv"], "truck": ["pickup", "box_truck", "semi_tractor"], "bus": ["bus"]}


def size_ok_tol(t, s, tol):
    if t not in SIZE_WIN:
        return False
    return all(lo * (1 - tol) <= float(x) <= hi * (1 + tol) for x, (lo, hi) in zip(s, SIZE_WIN[t]))


def tied_labels(views):
    labs = [v["label"] for v in views or [] if v["label"] not in ("unclear", "other")]
    if not labs:
        return []
    c = collections.Counter(labs).most_common(); top = c[0][1]
    return [l for l, n in c if n == top]


def mpv_vote(views):
    labs = [v["label"] for v in views or [] if v["label"] in ("minivan", "box_van")]
    if not labs:
        return None
    c = collections.Counter(labs).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None
    return c[0][0]


def conv_vote(views, confirm=None):
    """v3: clear open-top vote = >= 2 crops, every crop 'open_top' in vlm_conv AND every crop 'roof_down' in
    vlm_conv_confirm (unanimous in both questions: on the contact sheet the single question also said open_top for soft tops that were up)"""
    a = [v["label"] for v in views or []]; b = [v["label"] for v in confirm or []]
    return len(a) >= 2 and all(x == "open_top" for x in a) and len(b) == len(a) and all(x == "roof_down" for x in b)


def win_dist(t, s):
    """normalised squared distance of the box size to the centre of template t's size window"""
    return sum(((float(x) - (lo + hi) / 2) / ((hi - lo) / 2)) ** 2 for x, (lo, hi) in zip(s, SIZE_WIN[t]))


def size_fallback(ds, src_cls, size, views, seg_cat):
    """v3: template for a still undetermined vehicle -> (template, how, detail)"""
    if ds == "nuscenes":
        cand = NUS_CAND.get(src_cls) or []
    else:
        cand = SEG_GROUP.get(seg_cat, FOUR)
    feas = [t for t in cand if size_ok(t, size)]
    tied = [t for t in tied_labels(views) if t in feas]
    pool = tied or feas
    det = dict(coarse=coarse_size_rule(size), fb_cand=cand, fb_feasible=feas, fb_tied=tied)
    if not pool:
        return "vehicle", "size_generic", det
    t = min(pool, key=lambda x: win_dist(x, size))
    return t, "size_nearest" + ("(tie)" if tied else ""), det


def size_ok(t, s):
    if t not in SIZE_WIN:
        return False
    return all(lo <= float(x) <= hi for x, (lo, hi) in zip(s, SIZE_WIN[t]))


def vlm_vote(views):
    labs = [v["label"] for v in views or [] if v["label"] not in ("unclear", "other")]
    if not labs:
        return None, 0, len(views or [])
    c = collections.Counter(labs).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None, c[0][1], len(views)          # tie -> no vote
    return c[0][0], c[0][1], len(views)


def candidates(ds, src_cls):
    if ds == "nuscenes":
        return NUS_CAND.get(src_cls, None)
    if src_cls == "vehicle":
        return FOUR + ["motorcycle"]
    return None


# Waymo has no class to narrow the candidates, so the size gate alone may only decide where the box cannot be anything else
# (two-wheeler sized boxes); trailer / bus / truck / car subtypes need the photo vote.
WAYMO_SIZE_ONLY = {"motorcycle"}


def coarse_size_rule(s):
    """size-only coarse class (for the report: how far the GT box alone gets on Waymo-like data)"""
    L, Wd, H = [float(x) for x in s]
    if Wd < 1.2 and L < 3.0:
        return "two_wheeler"
    if L < 5.6 and H < 2.15 and Wd < 2.45:
        return "car"
    if L >= 7.0 or H >= 2.8:
        return "heavy"
    return "mid"


def classify(ds, src_cls, size, views, mviews=None, seg_cat=None):
    """-> (template or None, source, detail)"""
    cand = candidates(ds, src_cls)
    if cand is None:
        return None, "not_a_vehicle_class", {}
    if not cand:                                  # e.g. construction: class known, no template of its own
        return "vehicle", "class_generic", {}
    way = (ds != "nuscenes")
    ok = (lambda t: size_ok_tol(t, size, WAYMO_TOL)) if way else (lambda t: size_ok(t, size))
    feas = [t for t in cand if size_ok(t, size)]
    v, nv, nviews = vlm_vote(views); mv = mpv_vote(mviews)
    if v is None and way:                         # tie: decided by the size gate if exactly one tied label fits
        tl = [t for t in tied_labels(views) if t in cand and ok(t)]
        if len(tl) == 1:
            v = tl[0]; nv = -1
    vv = v
    if v == "van" and mv == "minivan" and "mpv" in cand:
        vv = "mpv"
    if vv == "semi_tractor" and float(size[0]) > SIZE_WIN["semi_tractor"][0][1] and "trailer" in cand:
        vv = "trailer"                            # crop shows the articulated truck, the box is too long for the tractor: trailer part
    det = dict(cand=cand, size_feasible=feas, vlm=v, vlm_n=nv, views=nviews, mpv_vote=mv)
    if v == "construction" and way:
        return "vehicle", "photo_construction_generic", det      # v3: v1 generic wheeled template (v2: solid box)
    if vv is not None and vv in cand and (vv in feas or ok(vv)):
        return vv, ("photo+size" if len(feas) > 1 else "photo+size(unique)") + ("(tol)" if vv not in feas else "") + ("(tie_by_size)" if nv == -1 else ""), det
    if len(feas) == 1 and (not way or feas[0] in WAYMO_SIZE_ONLY):
        return feas[0], "size_unique", det
    if len(cand) == 1:                            # class fixes the template even if the box is outside the window
        return cand[0], "class_unique", det
    if way and seg_cat in SEG_GROUP:              # SegFormer class of the gold + exactly one strictly size-feasible template of it
        g = [t for t in SEG_GROUP[seg_cat] if size_ok(t, size)]
        if len(g) == 1:
            return g[0], "segformer+size_unique", det
    return None, "undetermined", det


def waymo_uid(pid):
    return "gt_" + hashlib.sha256(pid.encode()).hexdigest()[:14]


def load_labels(key):
    objs = json.load(open(f"{ST}/{key}/materials/labels/objects_merged.json"))["objects"]
    out = {}
    for o in objs:
        if o["box_src"] != "gt":
            continue
        out[o["phys_id"]] = o
        out[waymo_uid(o["phys_id"])] = o
    return out


def load_vlm(key, vlm_dir):
    fn = f"{vlm_dir}/{key}.json"; idx = f"{W}/crops/{key}/index.json"
    if not os.path.exists(fn):
        return {}
    d = json.load(open(fn)); ix = json.load(open(idx)) if os.path.exists(idx) else {}
    return {ix[u]["phys_id"] if u in ix else u: v for u, v in d.items()}


def maj_vote(views, labels):
    """v4: majority label among the answers in labels (unclear excluded); tie / none -> None"""
    labs = [v["label"] for v in views or [] if v["label"] in labels]
    if not labs:
        return None
    c = collections.Counter(labs).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None
    return c[0][0]


def head_vote(views):
    labs = [v["label"] for v in views or [] if v["label"] in ("longnose", "cabover")]
    if not labs:
        return None, 0
    c = collections.Counter(labs).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None, c[0][1]
    return c[0][0], c[0][1]


def yaw_R(R):
    R = np.array(R, float); a = np.arctan2(R[1, 0], R[0, 0]); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def static_frame(o, lab):
    """(center, R, size, src) of the static vehicle's GT box"""
    b = o["boxes"][0]; bc = np.array(b["center"], float)
    if lab is not None:
        tr = lab["track"]; c = np.median([t["center"] for t in tr], 0); s = np.median([t["size"] for t in tr], 0)
        if np.linalg.norm(c[:2] - bc[:2]) < 0.6:
            Rm = np.array(tr[int(np.argmin([np.linalg.norm(np.array(t["center"]) - c) for t in tr]))]["R"], float)
            return c, Rm, s, "label_track"
    if not np.allclose(b["R"], np.eye(3), atol=1e-6) and not o.get("parts"):
        return bc, np.array(b["R"], float), np.array(b["size"], float), "scene_box"
    ps = [p for p in o.get("parts") or [] if p.get("shape", "box") == "box"]
    if ps:
        big = max(ps, key=lambda p: float(np.prod(p["size"]))); R = yaw_R(big["R"])
        C = np.vstack([VT.part_corners(p) for p in o["parts"]]); loc = (C - bc) @ R
        lo, hi = loc.min(0), loc.max(0); zb = bc[2] - b["size"][2] / 2
        s = hi - lo; c = bc + R @ ((lo + hi) / 2)
        s[2] = (c[2] + s[2] / 2) - zb; c[2] = zb + s[2] / 2
        return c, R, s, "parts_frame"
    return bc, np.array(b["R"], float), np.array(b["size"], float), "scene_box_axis"


def to_world(parts, c, R):
    out = []
    for p in parts:
        q = dict(p); q["center"] = (np.array(c) + R @ np.array(p["center"])).tolist(); q["R"] = (R @ np.array(p["R"])).tolist(); out.append(q)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--vlm", default=f"{W}/vlm")
    ap.add_argument("--vlm_head", default=f"{W}/vlm_head")
    ap.add_argument("--vlm_mpv", default=f"{W}/vlm_mpv")
    ap.add_argument("--vlm_conv", default=f"{W}/vlm_conv")
    ap.add_argument("--vlm_conv_confirm", default=f"{W}/vlm_conv_confirm")
    ap.add_argument("--vlm_v4", default=f"{W}/vlm_v4")
    ap.add_argument("--only", default="", help="diagnostics: comma list of templates to apply (others kept)"); a = ap.parse_args()
    t0 = time.time(); ds = a.key.split("_")[0]
    sc = json.load(open(a.scene)); orig = copy.deepcopy(sc)
    labels = load_labels(a.key); vlm = load_vlm(a.key, a.vlm); vhead = load_vlm(a.key, a.vlm_head); vmpv = load_vlm(a.key, a.vlm_mpv)
    vconv = load_vlm(a.key, a.vlm_conv); vconf = load_vlm(a.key, a.vlm_conv_confirm)
    v4rear = load_vlm(a.key, f"{a.vlm_v4}/rear"); v4doors = load_vlm(a.key, f"{a.vlm_v4}/doors"); v4cons = load_vlm(a.key, f"{a.vlm_v4}/cons")
    rep = dict(key=a.key, scene_in=a.scene, rule=__doc__.split("\n")[0], objects=[])
    # sibling objects "<vehicle id>:<suffix>" of the same GT vehicle (found by the object_tmpl conflict check):
    #   only ":cabin"  = the old two-block glyph (body box + cabin box, nuScenes 0221) -> the cabin object is dropped when the body is replaced
    #   other suffixes = a hand-built multi-object model (nuScenes 0886 truck: cab / hood / chassis / wheels) -> kept unchanged, like 0471
    _ids = {x["id"] for x in sc["objects"]}; SIBS = collections.defaultdict(list)
    for x in sc["objects"]:
        pre = str(x["id"]).rsplit(":", 1)[0]
        if pre != x["id"] and pre in _ids:
            SIBS[pre].append(x["id"])
    for o in sc["objects"]:
        nus_raw = (ds == "nuscenes" and str(o.get("category", "")).startswith("vehicle."))   # v3: scenes kept in the raw
        # nuScenes format (category 'vehicle.car', id = bare token; nuScenes 0103, base fix_all_v2) were skipped as 'no vehicle'
        if (o.get("category") not in VEH_CATS and not nus_raw) or o.get("kind") in ("stuff", "human"):
            continue
        _sib = SIBS.get(o["id"], [])
        if _sib and any(not x.endswith(":cabin") for x in _sib):
            rep["objects"].append(dict(id=o["id"], category=o["category"], kind=o["kind"], template=None, how="hand_model_kept",
                                       action="kept", siblings=sorted(_sib)))
            continue
        lab = labels.get(o["id"]) or (labels.get("nuscenes:" + o["id"]) if nus_raw else None); src_cls = lab["src_cls"] if lab else None
        dyn = not (len(o["boxes"]) == 1 and o["boxes"][0]["frame"] == -1)
        if dyn:
            size = np.median([b["size"] for b in o["boxes"]], 0)
        else:
            c, R, size, fsrc = static_frame(o, lab)
        views = vlm.get(lab["phys_id"]) if lab else None
        seg = None
        if src_cls is None:
            t, how, det = None, "no_label_match", {}
        else:
            seg = o.get("vehicle_tmpl", {}).get("category_before", o["category"])
            t, how, det = classify(ds, src_cls, size, views, vmpv.get(lab["phys_id"]), seg)
        row = dict(id=o["id"], category=o["category"], kind=o["kind"], src_cls=src_cls, size=[round(float(x), 3) for x in size],
                   template=t, how=how, **det)
        if t is None and ds == "waymo" and how == "undetermined" and (o["category"] == "vehicle" or
                                                                       not any(size_ok(x, size) for x in ("sedan", "hatchback", "suv", "mpv"))):
            # (v2 drew one solid GT box here -- fallback_box)
            # v3: back to the v1 generic wheeled vehicle template (body + upper body + wheels, no glass) in every case
            t, how = "vehicle", "undetermined_generic"; row.update(template=t, how=how)
        if t is None and how == "undetermined":
            # v3: size fallback instead of keeping the old car / truck glyph
            t, how, fdet = size_fallback(ds, src_cls, size, views, seg); row.update(template=t, how=how, **fdet)
        if t in ("sedan", "hatchback", "suv", "mpv") and lab is not None:
            cv = vconv.get(lab["phys_id"]); cc = vconf.get(lab["phys_id"])
            row["conv_votes"] = [v["label"] for v in cv or []]
            if cc:
                row["conv_confirm_votes"] = [v["label"] for v in cc]
            fits = size_ok_tol("convertible", size, WAYMO_TOL) if ds != "nuscenes" else size_ok("convertible", size)
            if conv_vote(cv, cc) and fits:
                row["template_before_conv"] = t; t = "convertible"; how = how + "+photo_convertible"; row.update(template=t, how=how)
        # ---- v4 shape rules (photo votes) ----
        OFF = set(os.environ.get("VT4_OFF", "crane,doors").split(","))   # default crane,doors: the crane template and the crew-cab rule are withdrawn (err_c worse, REPORT_v4); ablation: carpk, rear, doors, cons, excavator, loader
        if lab is not None:
            pid = lab["phys_id"]
            if ds == "nuscenes" and src_cls == "vehicle.car" and t != "convertible" and "carpk" not in OFF:
                vv, _, _ = vlm_vote(views)
                if vv == "pickup" and size_ok("pickup", size):
                    row["v4_from"] = t; t = "pickup"; how = how + "+v4_car_pickup(photo)"
                elif not views and size_ok("pickup", size) and not any(size_ok(x, size) for x in ("sedan", "hatchback", "suv", "mpv", "van")):
                    row["v4_from"] = t; t = "pickup"; how = how + "+v4_car_pickup(size_only)"
            if t == "semi_tractor" and "rear" not in OFF:
                rv = maj_vote(v4rear.get(pid), ("cargo_body", "bare_frame", "trailer")); row["v4_rear"] = [v["label"] for v in v4rear.get(pid) or []]
                fits = size_ok_tol("box_truck", size, WAYMO_TOL) if ds != "nuscenes" else size_ok("box_truck", size)
                hv, _ = head_vote(vhead.get(pid))
                if rv == "cargo_body" and fits and hv != "cabover":   # rule 1 is the long-nose straight truck only (a cabover rigid truck stays as v3)
                    row["v4_from"] = t; t = "straight_truck"; how = how + "+v4_rear_cargo"
            if t == "pickup" and "doors" not in OFF:
                dv = maj_vote(v4doors.get(pid), ("four_door", "two_door")); row["v4_doors"] = [v["label"] for v in v4doors.get(pid) or []]
                if dv == "four_door":
                    row.setdefault("v4_from", t); t = "pickup_crew"; how = how + "+v4_crew_cab"
            if t == "vehicle" and "cons" not in OFF and (how.startswith("class_generic") or how.startswith("photo_construction")):
                cv = maj_vote(v4cons.get(pid), ("excavator", "crane", "loader", "other")); row["v4_cons"] = [v["label"] for v in v4cons.get(pid) or []]
                if cv in ("excavator", "crane", "loader") and cv not in OFF:
                    row["v4_from"] = t; t = cv; how = how + "+v4_cons_" + cv
            row.update(template=t, how=how)
        if t is None or (a.only and t not in a.only.split(",")):
            row["action"] = "kept"; rep["objects"].append(row); continue
        bendy = (src_cls == "vehicle.bus.bendy"); head = None
        if t in VT.HEADS:
            hv, hn = head_vote(vhead.get(lab["phys_id"]) if lab else None)
            head, hsrc = (hv, "photo") if hv else (VT.HEADS[t], "template_default(no_head_vote)")
            row.update(head=head, head_src=hsrc, head_votes=[v["label"] for v in (vhead.get(lab["phys_id"]) or [])] if lab else [])
        parts = VT.vehicle_parts(t, float(size[0]), float(size[1]), float(size[2]), o["id"], bendy=bendy, head=head)
        inside, th, vol, nroles = VT.check_parts(parts, *[float(x) for x in size])
        row.update(inside=inside, min_thick=round(th, 3), min_vol_L=round(vol, 2), n_parts=len(parts), n_roles=nroles)
        info = dict(template=t, how=how, src_cls=src_cls, size_ref=[float(x) for x in size], bendy=bendy, version="vehicle_tmpl_v4_v23c")
        if head:
            info.update(head=head, head_src=row["head_src"])
        if dyn:
            o.pop("parts", None)
            o["lparts"] = parts; o["lparts_size"] = [float(x) for x in size]
        else:
            wp = to_world(parts, c, R); o["parts"] = wp; o.pop("lparts", None); o.pop("lparts_size", None)
            row["frame_src"] = fsrc
            b = o["boxes"][0]; C = np.vstack([VT.part_corners(p) for p in wp])
            bR = np.array(b["R"], float); bc = np.array(b["center"], float); hs = np.array(b["size"], float) / 2
            loc = (C - bc) @ bR
            if np.any(np.abs(loc) > hs + 0.03):
                # rollout121: the static box becomes the tight GT box (the parts are inside it by construction); the pilot's
                # axis-aligned union box was fatter than the vehicle and made people next to it count as inside (R02, nuScenes 0362)
                o["boxes"][0] = dict(b, center=c.tolist(), size=[float(x) for x in size], R=R.tolist())
                row["box_to_gt"] = True
        if ds == "waymo" and o["category"] in ("vehicle", "car", "truck", "bus") and CAT_OF[t] != o["category"]:
            info["category_before"] = o["category"]; o["category"] = CAT_OF[t]
        o["vehicle_tmpl"] = info; row["action"] = "replaced"; rep["objects"].append(row)
    # guard: nothing but vehicles changed
    for o0, o1 in zip(orig["objects"], sc["objects"]):
        if "vehicle_tmpl" not in o1:
            assert o0 == o1, o0["id"]
        else:
            assert [b["frame"] for b in o0["boxes"]] == [b["frame"] for b in o1["boxes"]]
            if len(o0["boxes"]) > 1 or o0["boxes"][0]["frame"] != -1:
                assert o0["boxes"] == o1["boxes"]
    _drop = {}
    for r in rep["objects"]:
        if r["action"] == "replaced" and SIBS.get(r["id"]):
            r["dropped_siblings"] = sorted(SIBS[r["id"]])
            for x in SIBS[r["id"]]:
                _drop[x] = r["id"]
    if _drop:
        sc["objects"] = [x for x in sc["objects"] if x["id"] not in _drop]
    sc.setdefault("converted_from", {})["vehicle_tmpl"] = "vehicle_tmpl_v4_v23c (replace_vehicles_v4.py: v3 + straight truck / crew-cab pickup / nuScenes car pickups / construction machines by photo shape votes; v3 = mpv, SUV as v1, Waymo vote tolerance / SegFormer+size / generic wheeled fallback, size-nearest fallback for undetermined, photo convertible; templates vehicle_templates_v4.py; base %s)" % a.scene
    os.makedirs(a.out, exist_ok=True)
    json.dump(sc, open(f"{a.out}/scene.json.tmp", "w")); os.replace(f"{a.out}/scene.json.tmp", f"{a.out}/scene.json")
    rows = rep["objects"]
    rep["summary"] = dict(vehicles=len(rows), replaced=sum(r["action"] == "replaced" for r in rows),
                          by_template=dict(collections.Counter(r["template"] for r in rows)), by_how=dict(collections.Counter(r["how"] for r in rows)),
                          by_head=dict(collections.Counter("%s:%s:%s" % (r["template"], r["head"], r["head_src"].split("(")[0]) for r in rows if r.get("head"))),
                          not_inside=sum(1 for r in rows if r.get("inside") is False), min_thick=min([r["min_thick"] for r in rows if "min_thick" in r], default=None),
                          secs=round(time.time() - t0, 2))
    json.dump(rep, open(f"{a.out}/vehicle_report.json", "w"), indent=1, default=float)
    print(a.key, json.dumps(rep["summary"]), flush=True)


if __name__ == "__main__":
    main()

"""v8b/r8b_gate.py (R8B): template-stage enforcement for the DeepSeek driver ds_agent_r12c.py (LC_TMPL=1). Generic: no scene ids / parameters.
Object-class entities = the categories the `tmpl obj` tool handles (object_tmpl/items.py families tree / sign / light / furniture
+ poles); a fingerprint per entity = md5 of (category, boxes, parts, lparts) rounded to 1e-4.
  note(cmd, rc, out, work)   called after every `tmpl` call: counts TMPL_OBJ items, stores the fingerprints of the TMPL_MERGE OK output
  gate(work, maxrej)         finish gate: (A) the delivered scene.json has no object-class entity added / changed after the last
                             TMPL_MERGE OK (and that merge output was adopted), (B) when the scene has object-class entities, at least
                             one `tmpl obj` handled > 0 items. Rejects at most maxrej times (then passes).
  second_pass(work, call)    after a bash / write_file call: the first time scene.json holds object-class entities that the last
                             merge did not have, the harness runs `tmpl begin` + `tmpl obj` itself and returns a message + the item table.
"""
import hashlib, json, re
from pathlib import Path

TREE = {"tree", "palm tree", "palm", "vegetation", "shrub", "hedge", "bush"}
SIGN = {"sign", "traffic_sign", "traffic sign", "sign board", "board", "signboard"}
LIGHT = {"traffic light", "traffic_light", "signal head", "housing", "signal housing", "traffic signal head"}
FURN = {"traffic_cone", "cone", "barrier", "bollard", "fire hydrant", "hydrant", "bin", "trash can", "bench", "bus shelter", "shelter", "pole"}
OBJ_CATS = TREE | SIGN | LIGHT | FURN
CATS_TXT = ("tree / palm tree / vegetation / shrub / hedge / bush; sign / traffic_sign / board / signboard; traffic light / signal head / "
            "housing; traffic_cone / cone / barrier / bollard / hydrant / bin / bench / bus shelter; pole (tall poles >= 7 m)")
ST = {"calls": 0, "merge_ok": 0, "merge_fp": None, "merge_call": None, "obj_runs": 0, "obj_items_max": 0, "rejects": 0,
      "auto_done": False}
_OBJ_RE = re.compile(r"TMPL_OBJ \w+ items (\d+)")
_MERGE_RE = re.compile(r"TMPL_MERGE OK .*-> (\S+)")
RECIPE = ("`tmpl begin` -> `tmpl veh` (same --set / --keep as before) -> `tmpl obj` (look at the item crops, then --set / --keep) -> "
          "`tmpl gnd` -> `tmpl merge` (FAIL: --keep / re-run the named tool, merge again) -> `cp scene_tmpl.json scene.json` -> "
          "./blk metrics + ./blk ad + view 2-4 frames")


def _r(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, (list, tuple)):
        return [_r(v) for v in x]
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    return x


def objfp(path):
    try:
        S = json.load(open(path))
    except Exception:
        return None
    fp = {}
    for o in S.get("objects", []):
        c = str(o.get("category", "")).lower()
        if c not in OBJ_CATS or o.get("kind") in ("stuff", "human") or "poly" in o or not o.get("boxes"):
            continue
        if c == "pole":   # the obj tool handles tall poles only (items.py: >= 7 m, <= 1 part)
            try:
                if float(o["boxes"][0]["size"][2]) < 7.0 or len(o.get("parts") or []) > 1:
                    continue
            except Exception:
                continue
        fp[str(o.get("id"))] = hashlib.md5(json.dumps(_r([c, o.get("boxes"), o.get("parts"), o.get("lparts")]), sort_keys=True,
                                                      default=str).encode()).hexdigest()[:12]
    return fp


def note(cmd, rc, out, work):
    ST["calls"] += 1; out = out or ""
    if cmd == "obj":
        m = _OBJ_RE.findall(out)
        if m:
            ST["obj_runs"] += 1; ST["obj_items_max"] = max(ST["obj_items_max"], int(m[-1]))
    if cmd == "merge" and rc == 0 and "TMPL_MERGE OK" in out:
        m = _MERGE_RE.findall(out); p = Path(work) / (m[-1] if m else "scene_tmpl.json")
        fp = objfp(p)
        ST["merge_ok"] += 1; ST["merge_fp"] = fp if fp is not None else {}; ST["merge_call"] = ST["calls"]


def diff(work):
    cur = objfp(Path(work) / "scene.json") or {}
    M = ST["merge_fp"] or {}
    new = [i for i in cur if i not in M]; chg = [i for i in cur if i in M and M[i] != cur[i]]
    return cur, new, chg


def gate(work, maxrej=2):
    """-> (reject text or None, info)"""
    cur, new, chg = diff(work)
    info = dict(merge_ok=ST["merge_ok"], obj_items_max=ST["obj_items_max"], obj_runs=ST["obj_runs"], n_objclass=len(cur),
                new=len(new), changed=len(chg), rejects=ST["rejects"])
    why, todo = [], []
    if not ST["merge_ok"]:
        why.append("no `tmpl merge` ended with TMPL_MERGE OK in this session (TEMPLATE STAGE, METHOD 0.T, is mandatory)")
    elif new or chg:
        ex = ", ".join((new + chg)[:10])
        why.append(f"{len(new)} tree / sign / light / pole / furniture objects were ADDED and {len(chg)} CHANGED after your last TMPL_MERGE OK, "
                   f"or the merged scene was not adopted (e.g. {ex})")
    if cur and ST["obj_items_max"] <= 0:
        why.append(f"scene.json has {len(cur)} tree / sign / light / pole / furniture objects but no `tmpl obj` run handled any item "
                   f"({ST['obj_runs']} obj runs, items 0 each time or never run). The tool sees only these categories: {CATS_TXT}; objects "
                   "named otherwise (e.g. 'street lamp', 'vegetation_box') are invisible to it - rename them to the category the photo shows")
    if not why:
        return None, info
    if ST["rejects"] >= maxrej:
        info["passed_after_max"] = True
        return None, info
    ST["rejects"] += 1; info["reject"] = ST["rejects"]
    return (f"FINISH REJECTED (template gate {ST['rejects']}/{maxrej}): " + "; ".join(why) + ".\nNext step: run the template pass on the CURRENT "
            f"scene.json, as the last edit of these objects: {RECIPE}. Hand fixes of crowns / palms belong BEFORE this pass (the tool keeps "
            "palms and hand-built multi-part trees as they are). Keep the merged scene unless it is clearly worse (then write the evidence - "
            "frames + numbers - in NOTES.md). Then re-run the final ./blk metrics + ./blk ad on the delivered file, update NOTES.md and call "
            "finish again."), info


def second_pass(work, tmpl_call):
    """-> text appended to the tool result ('' when nothing to do). Fires once."""
    if ST["auto_done"]:
        return "", None
    cur, new, chg = diff(work)
    if not new:
        return "", None
    ST["auto_done"] = True
    ob = tmpl_call(work, "begin"); oo = tmpl_call(work, "obj")
    first = not ST["merge_ok"]
    head = ("[HARNESS - TEMPLATE STAGE NOW] scene.json has %d tree / sign / light / pole / furniture objects and you have not run the "
            "template stage yet." % len(cur)) if first else \
           ("[HARNESS - SECOND TEMPLATE PASS] you wrote %d new tree / sign / light / pole / furniture objects after your last TMPL_MERGE OK "
            "(e.g. %s)." % (len(new), ", ".join(new[:8])))
    msg = (f"\n\n{head} The harness ran `tmpl begin` + `tmpl obj` on the current scene.json for you (output below). Finish the object "
           f"batch you are on (and crown / palm hand fixes), then do the pass: {RECIPE} (run `tmpl begin` again first if you changed "
           f"scene.json after this). Decide each item from its crops (tmpl/obj/crops/, view_images): `tmpl obj --set ID=SUBTYPE[:COLOUR]` / "
           f"`--keep ID`. Finish is rejected while these objects were changed after the last TMPL_MERGE OK. Categories the tool sees: {CATS_TXT}.\n"
           f"$ tmpl begin\n{ob[-600:]}\n$ tmpl obj\n{oo[-5000:]}")
    return msg, dict(n_objclass=len(cur), new=len(new), first=first)


# ======================================================================================================================
# r9 (R9A / R9B): vegetation discipline feedback (A) + tall-pole classification gate (B). Generic: no scene ids.
# Both OFF unless the harness calls them (ds_agent_r12c.py: LC_VEG_CHECK=1 / LC_POLE_GATE=1).
#   veg_check(work)            per tree instance: crown xy extent / top vs the LiDAR points inside its own box (the laser envelope).
#                              -> rows of instances whose crown exceeds the envelope by more than VEG_XW_M (width, either axis) or
#                              VEG_XZ_M (top), and instances with < VEG_MINPTS points (no laser evidence).
#   note_obj_args(args, out)   records `tmpl obj --set / --keep` ids the tool accepted (REFUSED ids are not recorded)
#   pole_gate(work, maxrej)    finish gate: bare poles >= POLE_MIN_H tall (same object test as object_tmpl/items.py: category pole,
#                              static, <= 1 part, no lparts; height threshold 5 m instead of 7 m) with no child entity (parent /
#                              parent_id = the pole: lamp arm / head, signal arm, board, palm crown), role != tree_trunk, and not
#                              --set / --keep by the DS -> reject once, listing the ids.
import math, os
VEG_XW_M = float(os.environ.get("LC_VEG_XW", "2.0"))     # calibrated on earlier final scenes (no gold)
VEG_XZ_M = float(os.environ.get("LC_VEG_XZ", "2.5"))
VEG_MINPTS = 15
POLE_MIN_H = float(os.environ.get("LC_POLE_MIN_H", "5.0"))
POLE_GATE_MAX = int(os.environ.get("LC_POLE_GATE_MAX", "1"))
POLE_DECL = os.environ.get("LC_POLE_DECL", "")   # r11: no `tmpl` tool -> utility / plain pole decisions from this work-dir json file
#   {POLE_ID: {"class": "utility"|"plain", "frames": [..], "evidence": ".."}}; unset (default) = the r9 behaviour, unchanged
ST.update(pole_set=[], pole_keep=[], pole_rejects=0)
def _st_staging():   # per-clip sensor packs (<key>/materials/points.npz); $V2B_PROJ is read on first use
    return os.environ["V2B_PROJ"] + "/blockout/gold_seqrun_v20/v2far/_staging"


_PTS = {}


def _key(work):
    try:
        return json.load(open(Path(work) / "newlabels" / "SCENE_INFO.json")).get("key")
    except Exception:
        return None


def _points(key):
    if key in _PTS:
        return _PTS[key]
    import numpy as np
    from scipy.spatial import cKDTree
    d = np.load(f"{_st_staging()}/{key}/materials/points.npz"); P = d["P"][:, :3].astype(np.float64)
    seg = d["lidar_seg"] if "lidar_seg" in d.files else None
    if seg is not None and (seg >= 0).sum() == 0:
        seg = None
    _PTS[key] = (P, seg, cKDTree(P[:, :2])); return _PTS[key]


def _crown_box(o):
    """(center, size, R) of the crown: the crown part (ell / cone / role crown) if the tree has parts, else the object box."""
    b = o["boxes"][0]
    for p in o.get("parts") or []:
        if p.get("shape") in ("ell", "cone") or "crown" in str(p.get("role", "")):
            return p["center"], p["size"], p.get("R") or b["R"]
    return b["center"], b["size"], b["R"]


def veg_rows(scene_path, key):
    import numpy as np
    try:
        S = json.load(open(scene_path)); P, seg, T = _points(key)
    except Exception as e:
        return None, f"veg check skipped: {e}"
    rows = []
    for o in S.get("objects", []):
        c = str(o.get("category", "")).lower()
        if c not in TREE or o.get("kind") in ("stuff", "human") or "poly" in o or not o.get("boxes") or len(o["boxes"]) != 1:
            continue
        b = o["boxes"][0]; bc = np.array(b["center"], float); bs = np.array(b["size"], float)
        cc, cs, cR = _crown_box(o); cc = np.array(cc, float); cs = np.array(cs, float); R = np.array(cR, float)
        top = bc[2] + bs[2] / 2 if not o.get("parts") else max(bc[2] + bs[2] / 2, cc[2] + cs[2] / 2)
        idx = np.asarray(T.query_ball_point(bc[:2], 3.0), int)
        gz = float(np.percentile(P[idx, 2], 3)) if len(idx) >= 5 else bc[2] - bs[2] / 2
        r = math.hypot(cs[0], cs[1]) / 2 + 0.5; idx = np.asarray(T.query_ball_point(cc[:2], r), int)
        if len(idx):
            loc = (P[idx] - cc) @ R
            m = (np.abs(loc[:, 0]) <= cs[0] / 2 + 0.5) & (np.abs(loc[:, 1]) <= cs[1] / 2 + 0.5) & (P[idx, 2] > gz + 1.0) & (P[idx, 2] < top + 1.0)
            idx = idx[m]
        if seg is not None and len(idx) and np.isin(seg[idx], [15, 16]).sum() >= VEG_MINPTS:
            idx = idx[np.isin(seg[idx], [15, 16])]
        n = int(len(idx))
        row = dict(id=str(o.get("id")), cat=c, n=n, w=[round(float(cs[0]), 1), round(float(cs[1]), 1)], top=round(float(top - gz), 1))
        if n < VEG_MINPTS:
            row["no_laser"] = True; rows.append(row); continue
        loc = (P[idx] - cc) @ R
        lw = [float(np.percentile(loc[:, i], 97) - np.percentile(loc[:, i], 3)) for i in (0, 1)]
        ltop = float(np.percentile(P[idx, 2], 99) - gz)
        row.update(lw=[round(lw[0], 1), round(lw[1], 1)], ltop=round(ltop, 1),
                   xw=round(max(cs[0] - lw[0], cs[1] - lw[1]), 2), xz=round(top - gz - ltop, 2))
        rows.append(row)
    return rows, ""


def veg_check(work, scene="scene.json", nshow=12):
    """-> (text or '', info). Feedback only (no reject)."""
    key = _key(work)
    if not key:
        return "", None
    rows, err = veg_rows(Path(work) / scene, key)
    if rows is None:
        return "", dict(err=err)
    over = [r for r in rows if not r.get("no_laser") and (r["xw"] > VEG_XW_M or r["xz"] > VEG_XZ_M)]
    nol = [r for r in rows if r.get("no_laser")]
    info = dict(trees=len(rows), over=len(over), no_laser=len(nol))
    if not over and not nol:
        return "", info
    over.sort(key=lambda r: -max(r["xw"], r["xz"]))
    L = [f"\n[HARNESS - VEGETATION vs LASER] {len(rows)} tree / shrub / palm instances; {len(over)} crowns exceed THEIR OWN LiDAR envelope "
         f"(points inside the crown box, 3-97 % extent, top = p99) by > {VEG_XW_M:g} m in width or > {VEG_XZ_M:g} m in height; "
         f"{len(nol)} have < {VEG_MINPTS} LiDAR points (no laser evidence). METHOD_R9 1.4.5: crown width / height / trunk height are bounded "
         "by the laser envelope - shrink to it (do not widen, merge or add crowns to fill coverage); an instance with no laser evidence is "
         "removed unless the photo AND a trunk show it (then write the frames in NOTES.md). Palms: tall trunk + compact crown (PALM snippet)."]
    for r in over[:nshow]:
        L.append(f"  {r['id']} ({r['cat']}): crown {r['w'][0]}x{r['w'][1]} m top {r['top']} m  vs laser {r['lw'][0]}x{r['lw'][1]} m top {r['ltop']} m "
                 f"({r['n']} pts) -> over by {r['xw']} m wide / {r['xz']} m high")
    if nol:
        L.append("  no laser evidence: " + ", ".join(r["id"] for r in nol[:20]) + (" ..." if len(nol) > 20 else ""))
    return "\n".join(L) + "\n", info


# ---------------------------------------------------------------- B: tall poles
_ID_SPLIT = re.compile(r"[,\s]+")


def note_obj_args(args, out):
    """record --set / --keep ids of a `tmpl obj` call; ids the tool REFUSED are not recorded."""
    import shlex
    try:
        toks = shlex.split(args or "")
    except ValueError:
        return
    refused = set(m.split(":")[0].split("#")[0].strip() for m in re.findall(r"(?m)^REFUSED (\S+?):", out or ""))
    i = 0
    while i < len(toks):
        t = toks[i]; v = None
        if t in ("--set", "--keep") and i + 1 < len(toks):
            v = toks[i + 1]; i += 1
        elif t.startswith("--set=") or t.startswith("--keep="):
            t, v = t.split("=", 1)
        if v:
            for x in _ID_SPLIT.split(v):
                if not x:
                    continue
                oid = x.split("=")[0].split("#")[0]
                if oid in refused and t.startswith("--set"):
                    continue
                (ST["pole_set"] if t.startswith("--set") else ST["pole_keep"]).append(oid)
        i += 1


def tall_poles(scene_path):
    """bare poles >= POLE_MIN_H (items.py pole test with a 5 m threshold) that have no child entity and are not palm trunks."""
    try:
        S = json.load(open(scene_path))
    except Exception:
        return []
    objs = S.get("objects", [])
    parents = set()
    for o in objs:
        for k in ("parent", "parent_id"):
            if o.get(k) is not None:
                parents.add(str(o[k]))
    out = []
    for o in objs:
        c = str(o.get("category", "")).lower()
        if c != "pole" or o.get("kind") in ("stuff", "human") or "poly" in o or not o.get("boxes") or o.get("lparts"):
            continue
        b = o["boxes"][0]
        if len(o["boxes"]) != 1 or b.get("frame") != -1 or len(o.get("parts") or []) > 1:
            continue
        try:
            h = float(b["size"][2])
        except Exception:
            continue
        if h < POLE_MIN_H or "trunk" in (str(o.get("role", "")) + str(o.get("id", ""))).lower() or str(o.get("id")) in parents:
            continue
        out.append((str(o.get("id")), round(h, 1)))
    return out


def pole_gate(work, maxrej=None):
    maxrej = POLE_GATE_MAX if maxrej is None else maxrej
    P = tall_poles(Path(work) / "scene.json"); dec = set(ST["pole_set"]) | set(ST["pole_keep"])
    if POLE_DECL:   # r11: decisions recorded in a json file (no tmpl tool)
        return _pole_gate_decl(work, P, maxrej)
    und = [(i, h) for i, h in P if i not in dec]
    info = dict(tall=len(P), undetermined=len(und), ds_set=len(set(ST["pole_set"])), ds_keep=len(set(ST["pole_keep"])), rejects=ST["pole_rejects"])
    if not und:
        return None, info
    if ST["pole_rejects"] >= maxrej:
        info["passed_after_max"] = True; return None, info
    ST["pole_rejects"] += 1; info["reject"] = ST["pole_rejects"]; info["ids"] = [i for i, _ in und][:40]
    ex = ", ".join(f"{i} ({h} m)" for i, h in und[:30]) + (" ..." if len(und) > 30 else "")
    return (f"FINISH REJECTED (tall-pole gate {ST['pole_rejects']}/{maxrej}): {len(und)} bare poles >= {POLE_MIN_H:g} m are still undetermined "
            f"(no arm / head / board / signal arm attached, no `tmpl obj --set` / `--keep`): {ex}.\nFor EACH: look at its crops "
            "(tmpl/obj/crops/, view_images; poles under 7 m have no crop -> ./blk view a key frame where it is close) and decide (METHOD_R9 1.4.6): "
            "street lamp -> pole + `beam` arm + `fixture` head with parent_id = the pole (template / Astra code in METHOD 1.8 A), then "
            "`tmpl obj --keep ID`; traffic signal -> mast pole + `signal arm` + `traffic light` heads, `tmpl obj --set HEAD=vertical3..`, "
            "`--keep MAST`; sign -> board on the post, `tmpl obj --set ID=rectangle..`; utility / plain pole -> `tmpl obj --set ID=utility` "
            "(>= 7 m) or `tmpl obj --keep ID`. Then merge, re-run the final ./blk metrics + ./blk ad, update NOTES.md and finish."), info


def _pole_gate_decl(work, P, maxrej):
    """r11 (LC_POLE_DECL=<file>): same tall-pole test; a lamp / signal / sign is decided by its child entities (parent_id = the pole, already
    excluded by tall_poles); a utility / plain pole by an entry {"class": "utility"|"plain", "frames": [..]} in <work>/<file>."""
    try:
        D = json.load(open(Path(work) / POLE_DECL))
        D = D if isinstance(D, dict) else {}
    except Exception:
        D = {}
    ok = {str(k) for k, v in D.items() if isinstance(v, dict) and str(v.get("class", "")).lower() in ("utility", "plain") and v.get("frames")}
    und = [(i, h) for i, h in P if i not in ok]
    info = dict(tall=len(P), undetermined=len(und), decl=len(ok), rejects=ST["pole_rejects"], mode="decl")
    if not und:
        return None, info
    if ST["pole_rejects"] >= maxrej:
        info["passed_after_max"] = True; return None, info
    ST["pole_rejects"] += 1; info["reject"] = ST["pole_rejects"]; info["ids"] = [i for i, _ in und][:40]
    ex = ", ".join(f"{i} ({h} m)" for i, h in und[:30]) + (" ..." if len(und) > 30 else "")
    return (f"FINISH REJECTED (tall-pole gate {ST['pole_rejects']}/{maxrej}): {len(und)} bare poles >= {POLE_MIN_H:g} m are still undetermined "
            f"(no arm / head / board / signal arm with parent_id = the pole, no entry in {POLE_DECL}): {ex}.\nFor EACH: `./blk view` the key "
            "frame where it is closest (and the photo) and decide its class (METHOD 1.4 item 7): street lamp -> pole + `beam` arm + `fixture` "
            "head, both with parent_id = the pole (1.8 A / SNIPPETS SH2); traffic signal -> mast pole + `signal arm` + `traffic light` heads "
            "with parent_id = the mast (1.4 item 4b / SH6); sign -> the board as a `sign` entity with parent_id = the post; utility pole / "
            f'plain pole -> keep the pole as it is and record it in {POLE_DECL} as {{"ID": {{"class": "utility" or "plain", '
            '"frames": [the frames you looked at], "evidence": "what the photo shows"}}. Do not delete poles to pass (ADD-ONLY). Then re-run '
            "the final ./blk metrics + ./blk ad, update NOTES.md and finish."), info

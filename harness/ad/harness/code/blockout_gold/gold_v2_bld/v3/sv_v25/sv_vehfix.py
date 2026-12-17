#!/usr/bin/env python
"""sv_vehfix (FINAL121_SV fix SV-V1) -- DETECTOR + GENERIC FIX for vehicle-vehicle interpenetration.

Detector (VEH_VEH_GEOM): what is drawn, not the bookkeeping box.  Geometry of a vehicle at frame f = its template parts as the renderer
places them (gpu_render.object_instances): static with world 'parts' -> those parts; 'lparts' -> parts in the per-frame box, scaled by
box.size / lparts_size; otherwise the box.  Each part = its oriented box.  A pair violates at frame f when the sampled overlap volume
> max(0.05 m3, 2 % of the smaller vehicle) (traj_replay_check threshold).  Static boxes exist in every frame.
sv_vehcheck (box level) is kept as the legacy count; it also reports pairs whose static box is a fat axis-aligned envelope.

Cause of every violating pair (reference = the dataset GT tracks the gold vehicles came from: traj_replay_check.load_tracks):
  ENVELOPE        box-level violation only (geometry clear): the static box is the axis-aligned union of rotated parts.  Fix: the box
                  becomes the tight box of the parts in the main body part's yaw (= replace_vehicles_v4 rollout121 'box_to_gt' rule).
  STATIC_LIFETIME a static (frame -1) vehicle collides in frames where its GT track does not put it there (GT moving, or the frame is
                  outside the GT lifetime).  Fix: the vehicle becomes a track over its GT lifetime only: per frame the GT box (yaw only)
                  if the GT moves, else the tight static box; template parts move to lparts in that box; E-step landing per frame.
  GT_OVERLAP      the GT boxes themselves overlap in the violating frames.  (1) frames where the overlap is >= 30 % of the smaller
                  box (sv_addcars DUP_SHARE, its duplicate rule): the same physical object -> the smaller (dynamic) vehicle is hidden
                  in those frames (not when one of them is a trailer: tractor + trailer are two objects) (dedupe; dropped only if hidden in all its frames).  (2) remaining frames: per vehicle a single
                  whole-face retreat of its box (traj_clip.retreat, 0.25 m steps, >= 2 m left) that clears the other's GT box in every
                  violating frame; the cheaper of the two is trimmed (tractor + trailer: the non-trailer), one constant cut per track; the template follows the box
                  (lparts scale).  Neither possible -> logged as unresolved.
  SCENE_OFFSET    GT boxes clear but the scene boxes overlap (scene pose drifted from GT): the scene box takes the GT xy / yaw in the
                  violating frames (z kept).
Guard: after the fix every changed vehicle is rechecked; a vehicle whose fix adds any new vehicle-vehicle (geometry) or vehicle-building
(sv_vehcheck) violation is restored.  No scene ids, no default sizes.
CLI:  python sv_vehfix.py --key K --in scene.json --out OUT.json [--log LOG.json] [--detect_only]
Import: detect(S, key) -> dict ; fix(S, key) -> (S_new, log)"""
import argparse, collections, copy, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_common as C
import sv_addcars as A
import traj_replay_check as TR
import traj_clip as TC

CODE_VERSION = "sv_vehfix_v25a"
DUP_SHARE = A.DUP_SHARE
_G = None


def grid():
    global _G
    if _G is None:
        ax = [(np.arange(k) + 0.5) / k - 0.5 for k in (8, 6, 6)]
        _G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return _G


def is_veh(o):
    return (C.is_vehicle_obj(o) or C.is_rider_obj(o)) and bool(o.get("boxes"))


def body_R(parts):
    bp = [p for p in parts if "center" in p and p.get("role", "body") == "body"] or [p for p in parts if "center" in p]
    p = max(bp, key=lambda q: float(np.prod(np.abs(q["size"]))))
    return C.yaw_R(p["R"])


def part_corners(p):
    c = np.asarray(p["center"], float); R = np.asarray(p["R"], float); s = np.abs(np.asarray(p["size"], float))
    return c + (C.CORN * s) @ R.T


def tight_box(parts):
    R = body_R(parts); X = np.vstack([part_corners(p) for p in parts if "center" in p]); L = X @ R
    lo, hi = L.min(0), L.max(0)
    return (R @ ((lo + hi) / 2)), R, (hi - lo)


def geom(o, f):
    """[(c, R, s)] world part boxes of o at frame f; None if hidden"""
    bx = o["boxes"]; static = C.is_static_box(o)
    if static and o.get("parts"):
        return [(np.asarray(p["center"], float), np.asarray(p["R"], float), np.abs(np.asarray(p["size"], float))) for p in o["parts"] if "center" in p]
    if static:
        b = bx[0]
    else:
        b = next((x for x in bx if int(x.get("frame", -1)) == f), None)
        if b is None:
            return None
    c, R, s = np.asarray(b["center"], float), np.asarray(b["R"], float), np.abs(np.asarray(b["size"], float))
    if o.get("lparts"):
        ref = np.asarray(o.get("lparts_size") or bx[0]["size"], float); k = s / np.maximum(np.abs(ref), 1e-6); out = []
        for p in o["lparts"]:
            if "center" not in p:
                continue
            Rp = np.asarray(p["R"], float); sp = np.abs(np.asarray(p["size"], float))
            out.append((c + R @ (np.asarray(p["center"], float) * k), R @ Rp, sp * (np.abs(Rp).T @ k)))
        return out
    return [(c, R, s)]


def gvol(G):
    return float(sum(np.prod(s) for _, _, s in G))


def gaabb(G):
    L = [C.box_aabb(*g) for g in G]
    return np.min([l[0] for l in L], 0), np.max([l[1] for l in L], 0)


def g_overlap(Ga, Gb):
    la, ha = gaabb(Ga); lb, hb = gaabb(Gb)
    if np.any(la > hb) or np.any(lb > ha):
        return 0.0
    ov = 0.0
    for (c, R, s) in Ga:
        l, h = C.box_aabb(c, R, s)
        if np.any(l > hb) or np.any(lb > h):
            continue
        X = c + (grid() * s) @ R.T; m = np.zeros(len(X), bool)
        for q in Gb:
            ql, qh = C.box_aabb(*q)
            if np.any(ql > h) or np.any(l > qh):
                continue
            m |= C.in_box(X, *q)
        ov += float(np.prod(s)) * float(m.mean())
    return ov


def frames_of(o):
    return None if C.is_static_box(o) else sorted(int(b.get("frame", -1)) for b in o["boxes"])


def pair_frames(a, b, nF):
    fa, fb = frames_of(a), frames_of(b)
    if fa is None and fb is None:
        return [-1]
    if fa is None:
        return fb
    if fb is None:
        return fa
    return sorted(set(fa) & set(fb))


def track_aabb_geom(o):
    fs = frames_of(o) or [-1]; lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for f in fs:
        G = geom(o, f)
        if G:
            l, h = gaabb(G); lo = np.minimum(lo, l); hi = np.maximum(hi, h)
    return lo, hi


def detect_pairs(S, only=None):
    V = [o for o in S["objects"] if is_veh(o)]
    AB = {o["id"]: track_aabb_geom(o) for o in V}; out = []
    for i, a in enumerate(V):
        for b in V[i + 1:]:
            if only is not None and a["id"] not in only and b["id"] not in only:
                continue
            la, ha = AB[a["id"]]; lb, hb = AB[b["id"]]
            if np.any(la > hb) or np.any(lb > ha):
                continue
            vf = []; mx = 0.0; ms = 0.0
            for f in pair_frames(a, b, None):
                Ga, Gb = geom(a, f), geom(b, f)
                if not Ga or not Gb:
                    continue
                ov = g_overlap(Ga, Gb) if gvol(Ga) <= gvol(Gb) else g_overlap(Gb, Ga)
                if ov <= 0:
                    continue
                vm = min(gvol(Ga), gvol(Gb)); mx = max(mx, ov); ms = max(ms, ov / max(vm, 1e-6))
                if C.viol(ov, vm):
                    vf.append(f)
            if vf:
                out.append(dict(a=a["id"], b=b["id"], a_cat=C.cat(a), b_cat=C.cat(b), frames=vf, n_frames=len(vf) if vf != [-1] else 1,
                                max_ov_m3=round(mx, 3), max_share=round(ms, 3)))
    return out


# ------------------------------------------------------------------ GT reference
def gt_index(key):
    boxes, nF, _ = TR.load_tracks(key)
    T = collections.defaultdict(dict); mv = {}
    for (f, tid, cat, cls, moving, c, R, sz) in boxes:
        if tid == "ego":
            continue
        T[tid][f] = (c, C.yaw_R(R), sz); mv[tid] = moving
    al = {}
    for tid in T:
        for a in C.id_aliases(tid):
            al[a] = tid
    return T, mv, al, nF


def gt_box(G, oid, f):
    T, mv, al, _ = G; t = al.get(str(oid))
    return None if t is None else T[t].get(f)


def classify(S, key, pr, G):
    O = {o["id"]: o for o in S["objects"]}; a, b = O[pr["a"]], O[pr["b"]]
    T, mv, al, nF = G
    fr = pr["frames"] if pr["frames"] != [-1] else list(range(nF))
    for x in (a, b):
        if C.is_static_box(x):
            t = al.get(str(x["id"]))
            if t is None:
                continue
            life = T[t]
            if mv.get(t) or any(f not in life for f in fr):
                # the static box is used in frames where the GT has the vehicle moving / absent
                other = b if x is a else a
                return "STATIC_LIFETIME", x["id"]
    gov = []
    for f in fr:
        ga, gb = gt_box(G, a["id"], f), gt_box(G, b["id"], f)
        if ga is None or gb is None:
            continue
        ov = C.box_box_overlap(ga, gb); v = min(np.prod(ga[2]), np.prod(gb[2]))
        gov.append(C.viol(ov, v))
    if gov and sum(gov) >= max(1, len(gov) // 2):
        return "GT_OVERLAP", None
    if gov:
        return "SCENE_OFFSET", None
    return "NO_GT", None


# ------------------------------------------------------------------ fixes
def to_lparts(o):
    """static vehicle with world parts -> lparts in its tight box (renderer: local_parts); returns the tight box"""
    c, R, s = tight_box(o["parts"]); lp = []
    for p in o["parts"]:
        q = copy.deepcopy(p)
        if "center" in p:
            q["center"] = (R.T @ (np.asarray(p["center"], float) - c)).tolist(); q["R"] = (R.T @ np.asarray(p["R"], float)).tolist()
        lp.append(q)
    o.pop("parts", None); o["lparts"] = lp; o["lparts_size"] = [float(x) for x in s]
    return c, R, s


def fix_envelope(o, log):
    if not (C.is_static_box(o) and o.get("parts")):
        return False
    c, R, s = tight_box(o["parts"]); b = o["boxes"][0]
    if np.prod(s) >= 0.98 * np.prod(np.abs(b["size"])):
        return False
    log.append(dict(id=o["id"], fix="ENVELOPE", box_before=dict(size=b["size"]), box_after=dict(size=s.tolist())))
    o["boxes"][0] = dict(b, center=c.tolist(), size=[float(x) for x in s], R=R.tolist())
    o["sv_vehfix"] = dict(version=CODE_VERSION, fix="ENVELOPE")
    return True


def fix_static_lifetime(o, key, G, S, log):
    T, mv, al, nF = G; t = al.get(str(o["id"]))
    if t is None:
        return False
    if o.get("parts"):
        c, R, s = to_lparts(o)
    else:
        b = o["boxes"][0]; c, R, s = np.asarray(b["center"], float), np.asarray(b["R"], float), np.abs(np.asarray(b["size"], float))
        if o.get("lparts") is None:
            pass
    life = T[t]; boxes = []
    for f in sorted(life):
        if mv.get(t):
            gc, gR, gs = life[f]; boxes.append(dict(frame=int(f), center=gc.tolist(), size=[float(x) for x in gs], R=gR.tolist()))
        else:
            boxes.append(dict(frame=int(f), center=c.tolist(), size=[float(x) for x in s], R=R.tolist()))
    if not o.get("lparts"):
        o["lparts_size"] = [float(x) for x in s]
    o["boxes"] = boxes; o["kind"] = "dynamic"
    _, _, FG = A._mods(); lnd = A.land(o, FG.Support(S), FG.LidarGround(key))
    o["sv_vehfix"] = dict(version=CODE_VERSION, fix="STATIC_LIFETIME", gt_moving=bool(mv.get(t)), frames=[boxes[0]["frame"], boxes[-1]["frame"]])
    log.append(dict(id=o["id"], fix="STATIC_LIFETIME", gt_moving=bool(mv.get(t)), n_frames=len(boxes), land=lnd))
    return True


def _retreat_plan(o, other, frames, G):
    """one constant whole-face retreat of o's box clearing the other's GT box (fallback: scene box) in every frame -> (cost, ax, sg, d) or None"""
    Us = []; s_ref = None
    for f in frames:
        bo = box_now(o, f); bq = gt_box(G, other["id"], f) or box_now(other, f)
        if bo is None or bq is None:
            continue
        X = C.box_samples(*bq); u = (X - bo[0]) @ bo[1] / np.maximum(bo[2], 1e-6)
        m = np.all(np.abs(u) <= 0.5, 1)
        if m.any():
            Us.append(u[m]); s_ref = bo[2] if s_ref is None else s_ref
    if not Us:
        return None
    U = np.concatenate(Us) * s_ref                     # normalized -> metres at the reference size
    p = dict(center=[0, 0, 0], R=np.eye(3).tolist(), size=s_ref.tolist())
    p2, a = TC.retreat(p, U, s_ref)
    if p2 is None:
        return None
    return (a["d"] * s_ref[1 - a["axis"]] * s_ref[2], a["axis"], a["side"], a["d"] / s_ref[a["axis"]])


def box_now(o, f):
    fb = C.frame_boxes(o)
    return C.box_at(fb, f)


def apply_retreat(o, ax, sg, frac):
    if C.is_static_box(o) and o.get("parts"):
        c, R, s = to_lparts(o); o["boxes"][0] = dict(o["boxes"][0], center=c.tolist(), size=[float(x) for x in s], R=R.tolist())
    elif not o.get("lparts"):
        o["lparts_size"] = list(np.abs(np.asarray(o["boxes"][0]["size"], float)))
    for b in o["boxes"]:
        R = np.asarray(b["R"], float); s = list(np.abs(np.asarray(b["size"], float))); d = frac * s[ax]
        b["center"] = (np.asarray(b["center"], float) - sg * R[:, ax] * d / 2).tolist(); s[ax] -= d; b["size"] = s


def fix_gt_overlap(a, b, frames, G, log):
    """frames where the overlap is >= DUP_SHARE of the smaller box: the same physical object (sv_addcars duplicate rule) -> the smaller
    (dynamic) one is hidden there; remaining frames: one constant whole-face retreat of the cheaper vehicle."""
    out = []; fr = list(frames)
    sm = min((a, b), key=lambda o: float(np.prod(np.abs(o["boxes"][0]["size"])))); big = b if sm is a else a
    artic = any("trailer" in C.cat(o) or "trailer" in str((o.get("vehicle_tmpl") or {}).get("src_cls", "")) for o in (a, b))
    if not C.is_static_box(sm) and not artic:     # a trailer is a separate object hitched to its tractor: never a duplicate
        hide = []
        for f in fr:
            p, q = box_now(sm, f), box_now(big, f)
            if p is None or q is None:
                continue
            if C.box_box_overlap(p, q) / max(1e-6, float(np.prod(p[2]))) >= DUP_SHARE:
                hide.append(f)
        if hide:
            hs = set(hide)
            sm["boxes"] = [x for x in sm["boxes"] if int(x.get("frame", -1)) not in hs]
            sm["sv_vehfix"] = dict(version=CODE_VERSION, fix="GT_OVERLAP_dedupe", hidden_frames=len(hide), other=big["id"])
            log.append(dict(id=sm["id"], other=big["id"], fix="GT_OVERLAP_dedupe", hidden_frames=len(hide), frames_left=len(sm["boxes"])))
            if not sm["boxes"]:
                return ["_drop_" + sm["id"]]
            out.append(sm); fr = [f for f in fr if f not in hs]
            if not fr:
                return out
    plans = []
    def is_tr(o):
        return "trailer" in C.cat(o) or "trailer" in str((o.get("vehicle_tmpl") or {}).get("src_cls", ""))
    order = ((a, b), (b, a))
    if artic and is_tr(a) != is_tr(b):
        # tractor + trailer: the trailer nose sits over the tractor's rear, so the tractor's template body (cargo box) is what must
        # give way -> trim the non-trailer; fall back to both only if that is impossible
        order = tuple(p for p in order if not is_tr(p[0]))
    for x, y in order:
        pl = _retreat_plan(x, y, fr, G)
        if pl:
            plans.append((pl[0], x, pl))
    if not plans and len(order) == 1:
        for x, y in ((a, b), (b, a)):
            pl = _retreat_plan(x, y, fr, G)
            if pl:
                plans.append((pl[0], x, pl))
    if plans:
        _, x, (cost, ax, sg, frac) = min(plans, key=lambda t: t[0])
        apply_retreat(x, ax, sg, frac)
        x["sv_vehfix"] = dict(version=CODE_VERSION, fix="GT_OVERLAP_trim", axis=ax, side=sg, frac=round(frac, 3), other=(b if x is a else a)["id"])
        log.append(dict(id=x["id"], other=(b if x is a else a)["id"], fix="GT_OVERLAP_trim", axis=ax, side=sg, frac=round(frac, 3)))
        return out + [x]
    log.append(dict(id=sm["id"], other=big["id"], fix="GT_OVERLAP_unresolved", why="no 2 m retreat, share < DUP_SHARE"))
    return out


def fix_scene_offset(a, b, frames, G, log):
    ch = []
    for o in (a, b):
        n = 0
        for x in o["boxes"]:
            f = int(x.get("frame", -1))
            if f == -1 or f not in frames:
                continue
            g = gt_box(G, o["id"], f)
            if g is None:
                continue
            x["center"] = [float(g[0][0]), float(g[0][1]), x["center"][2]]; x["R"] = g[1].tolist(); n += 1
        if n:
            o["sv_vehfix"] = dict(version=CODE_VERSION, fix="SCENE_OFFSET", frames=n); ch.append(o)
            log.append(dict(id=o["id"], fix="SCENE_OFFSET", frames=n))
    return ch


def detect(S, key=None, G=None):
    import sv_vehcheck as VC
    pr = detect_pairs(S)
    vc = VC.check(S)
    geo = {(p["a"], p["b"]) for p in pr} | {(p["b"], p["a"]) for p in pr}
    env = [x for x in vc["veh_veh"] if (x["a"], x["b"]) not in geo]
    if key:
        G = G or gt_index(key)
        for p in pr:
            p["cause"], p["cause_obj"] = classify(S, key, p, G)
    return dict(counts=dict(VEH_VEH_GEOM_pairs=len(pr), VEH_VEH_GEOM_frames=sum(p["n_frames"] for p in pr),
                            VEH_VEH_box_pairs=vc["counts"]["VEH_VEH_pairs"], VEH_BLD_box_pairs=vc["counts"]["VEH_BLD_pairs"],
                            ENVELOPE_only_pairs=len(env),
                            by_cause=dict(collections.Counter(p.get("cause") for p in pr)) if key else None),
                geom_pairs=pr, envelope_pairs=[dict(a=x["a"], b=x["b"]) for x in env], veh_bld=vc["veh_bld"])


def fix(S, key):
    import sv_vehcheck as VC
    t0 = time.time(); G = gt_index(key); log = []
    d0 = detect(S, key, G)
    S1 = copy.deepcopy(S); O = {o["id"]: o for o in S1["objects"]}
    changed = {}
    # ENVELOPE: static boxes of every vehicle in a box-level pair (geometry-clear or not) or a box-level VEH_BLD hit
    env_ids = {x["a"] for x in d0["envelope_pairs"]} | {x["b"] for x in d0["envelope_pairs"]} | {x["veh"] for x in d0["veh_bld"]}
    for p in d0["geom_pairs"]:
        env_ids |= {p["a"], p["b"]}
    for vid in sorted(env_ids):
        o = O.get(vid)
        if o is not None and fix_envelope(o, log):
            changed[vid] = "ENVELOPE"
    done_pairs = set()
    for rnd in range(3):
        dr = d0 if rnd == 0 else detect(S1, key, G)
        n_ch = len(log)
        for p in dr["geom_pairs"]:
            a, b = O.get(p["a"]), O.get(p["b"])
            if a is None or b is None:
                continue
            cause = p["cause"]
            if cause == "STATIC_LIFETIME":
                x = O[p["cause_obj"]]
                if fix_static_lifetime(x, key, G, S1, log):
                    changed[x["id"]] = cause
            elif cause == "GT_OVERLAP":
                pk = tuple(sorted((p["a"], p["b"])))
                if pk in done_pairs:          # one fix per pair: never trim the partner back after the first cut
                    continue
                done_pairs.add(pk)
                fr = p["frames"] if p["frames"] != [-1] else [f for f in range(G[3])]
                for x in fix_gt_overlap(a, b, fr, G, log):
                    if isinstance(x, str):
                        S1["objects"] = [o for o in S1["objects"] if o["id"] != x[6:]]; changed[x[6:]] = "GT_OVERLAP_dedupe_all"
                    else:
                        changed[x["id"]] = cause
            elif cause == "SCENE_OFFSET":
                for x in fix_scene_offset(a, b, set(p["frames"]), G, log):
                    changed[x["id"]] = cause
            elif rnd == 0:
                log.append(dict(pair=[p["a"], p["b"]], fix="none", cause=cause))
        O = {o["id"]: o for o in S1["objects"]}
        if len(log) == n_ch:
            break
    # guard: per changed vehicle, no new geometry pair / building hit
    O0 = {o["id"]: o for o in S["objects"]}
    def bad_new(Sx):
        pr = {(q["a"], q["b"]) for q in detect_pairs(Sx, only=set(changed))}
        old = {(q["a"], q["b"]) for q in d0["geom_pairs"]}
        vb = {(x["veh"], x["bld"]) for x in VC.check(Sx)["veh_bld"]}; vb0 = {(x["veh"], x["bld"]) for x in d0["veh_bld"]}
        return pr - old, vb - vb0
    restored = []
    for _ in range(3):
        nv, nb = bad_new(S1)
        culprits = {x for pr in nv for x in pr if x in changed} | {v for v, _ in nb if v in changed}
        if not culprits:
            break
        for vid in culprits:
            S1["objects"] = [copy.deepcopy(O0[vid]) if o["id"] == vid else o for o in S1["objects"]]
            restored.append(dict(id=vid, fix=changed.pop(vid), why="new violation"))
    d1 = detect(S1, key, G)
    S1.setdefault("converted_from", {})
    if isinstance(S1["converted_from"], dict) and changed:
        S1["converted_from"]["sv_vehfix"] = dict(version=CODE_VERSION, changed=len(changed))
    summ = dict(key=key, code=CODE_VERSION, before=d0["counts"], after=d1["counts"], changed=changed, restored=restored,
                secs=round(time.time() - t0, 1))
    return S1, dict(summary=summ, log=log, pairs_before=d0["geom_pairs"], pairs_after=d1["geom_pairs"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default=""); ap.add_argument("--log", default=""); ap.add_argument("--detect_only", action="store_true")
    a = ap.parse_args()
    S = json.load(open(a.inp))
    if a.detect_only:
        d = detect(S, a.key); C.jdump(d, a.log or a.out); print(a.key, json.dumps(d["counts"]), flush=True); return
    S2, lg = fix(S, a.key)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(S2, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
    C.jdump(lg, a.log or os.path.splitext(a.out)[0] + "_vehfix.json")
    print(a.key, json.dumps(lg["summary"], default=str), flush=True)


if __name__ == "__main__":
    main()

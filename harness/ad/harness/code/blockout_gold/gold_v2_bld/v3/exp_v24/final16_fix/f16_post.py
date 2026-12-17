#!/usr/bin/env python
"""final16_fix post (exp_v24/final16_fix).  Runs AFTER tree_yield_post (one.sh: gn_merge -> tree_yield_post -> THIS).
Generic rules only (no scene ids).  Input ty/scene.json, output OUT/scene.json + OUT/f16_log.json.  Env: geomchk python.

  python f16_post.py --in ROUND/KEY/ty/scene.json --out ROUND/KEY/f16 [--key KEY] [--report ROUND/KEY/merge*/merge_report.json]

Step A  vegetation templates + LiDAR crown limit (USER_DEFECTS #12)
  A1  'tree.bare' envelope (trunk + one bark-coloured solid ellipsoid = the "big brown ellipsoid"):
        bare vote from >= 2 photo views (and confidence >= 0.5) -> tree.bare skeleton (Weber-Penn trunk + branches, obj_templates bare_mode
        skeleton), same measured envelope;  bare vote from a single view (the others 'unclear') = not enough evidence for leafless ->
        tree.broadleaf (same measured trunk + crown ellipsoid, crown green).  Geometry of the envelope is unchanged in both cases.
  A2  vegetation drawn without a vegetation template (shrub / bush / hedge / plant box-only -> renderer draws a grey box) -> shrub / hedge
        template from its own box (hedge if elongated >= 2.5).  Box-only trees keep the renderer tree template (trunk + green crown).
  A3  crown top <= LiDAR: vegetation points (points_static_sem, sem == vegetation) inside the crown's plan ellipse; with >= 30 such points
        and the sensor demonstrably seeing higher than the crown top around it (p99.5 of all points within crown radius + 10 m >= crown top),
        a crown top more than 1.0 m above the vegetation top (p99) is cut to vegetation top + 0.5 m (crown bottom kept, trunk clipped
        under the new top).  Without that evidence nothing changes (photo-sized crowns stay).
Step B  trees yield to buildings (#20 #24), after tree_yield_post: every tree still flagged vs a building (trunk_inside / crown_cap / ov10,
        tree_yield_post's absolute flags) gets a combined search: crown scale s = 1.0 .. 0.6 (step 0.05) x horizontal move 0 .. 1.5 m
        (0.1 m, 5 directions) -- moves first at each scale, same constraints as tree_yield_post (drivable, humans, other entities).
        strict (no flag) first, then relaxed (ov10 may remain).  A tree whose trunk is still inside a building or whose crown is still
        capped (> 50 % inside) after all allowed moves / scales is removed (the tree yields completely); residual ov10 is logged.
Step C  floating / off-ground entities: ground = flat slabs (gclib.Raster 0.5 m).  For every static solid
        part, rays straight down from its bottom samples: supported if the ground top is >= bottom - 0.5 m there, or another solid
        (any entity) occupies [bottom - 0.5, bottom + 0.05].  Parts of one entity that touch (5 cm) form components; a component is
        supported if one of its parts is.  Unsupported components:
          measured (entity provenance fitted / measured, or an observed part)            -> unchanged, logged
          non-measured (inferred entity, or a component made only of inferred parts) in scope (building / house / wall / canopy /
          billboard / column, or provenance inferred):
             ground under >= 20 % of its footprint -> lands: upright boxes / prisms extend their bottom down to the lowest ground under
                                                     them (top kept); other shapes translate down onto the highest ground under them
             else (outside the ground extent)     -> removed
        repeated until stable (an entity resting only on a removed one is re-tested).
Step D  re-check of merge_gold3's interpenetration pairs (merge_report.json) on the result -> status ok / preview
"""
import argparse, copy, json, math, os, sys, time, zlib
import numpy as np

P = os.environ["V2B_PROJ"]
OTD = f"{P}/code/blockout_gold/gold_seqrun_v20/object_tmpl"
GCD = f"{P}/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks"
STG = f"{P}/blockout/gold_seqrun_v20/v2far/_staging"
sys.path.insert(0, OTD); sys.path.insert(0, GCD)
import merge_gold3 as M          # noqa: E402
import tree_yield_post as TY     # noqa: E402
import obj_templates as OT       # noqa: E402
import gclib as G                # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f16_ground as FG          # noqa: E402  (t2: steps E, F)

VEG = {"tree", "palm tree", "palm", "vegetation", "shrub", "bush", "hedge", "plant"}
SHRUBLIKE = {"shrub", "bush", "hedge", "plant"}
SCOPE = {"building", "house", "wall", "canopy", "billboard", "column", "facade"}
TWIGS = tuple(OT.TWIGS)
VEG_SEM = "vegetation"


def cat(o):
    return str(o.get("category", "")).lower()


def static(o):
    return str(o.get("kind", "")).lower() not in ("dynamic", "human")


def Rz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def world(parts, c, R):
    out = []
    for p in parts:
        q = dict(p); q["center"] = (np.asarray(c, float) + R @ np.asarray(p["center"], float)).tolist()
        q["R"] = (R @ np.asarray(p["R"], float)).tolist(); out.append(q)
    return out


def is_twigs(p):
    return p.get("rgb") is not None and all(abs(a - b) < 1e-3 for a, b in zip(p["rgb"], TWIGS))


# ============================================================ A: vegetation
def load_pts(key):
    f = f"{STG}/{key}/materials/points_static_sem.npz"
    if not os.path.exists(f):
        return None
    d = np.load(f); cls = [str(x) for x in d["seg_classes"]]
    vi = cls.index(VEG_SEM) if VEG_SEM in cls else -1
    X = d["xyz"].astype(np.float64)
    from scipy.spatial import cKDTree
    return dict(X=X, veg=(d["sem"] == vi) if vi >= 0 else np.zeros(len(X), bool), kd=cKDTree(X[:, :2]))


def crown_cap(o, pts, log):
    """A3: cut a crown (parts role crown / ell / cone of a vegetation entity, or the box of a box-only tree) to the LiDAR vegetation top."""
    if pts is None:
        return
    parts = o.get("parts") or []
    crowns = [p for p in parts if p.get("role") == "crown" or (p.get("shape") in ("ell", "cone") and p.get("role") != "trunk")]
    if parts and not crowns:
        return
    if crowns:
        cp = max(crowns, key=lambda p: float(np.prod(p["size"])))
        c = np.asarray(cp["center"], float); s = np.asarray(cp["size"], float); R = np.asarray(cp["R"], float)
        top = c[2] + s[2] / 2; bot = c[2] - s[2] / 2
    else:
        b = (o.get("boxes") or [None])[0]
        if b is None:
            return
        c = np.asarray(b["center"], float); s = np.abs(np.asarray(b["size"], float)); R = np.asarray(b["R"], float)
        top = c[2] + s[2] / 2; bot = c[2] - s[2] / 2
    a, bb = max(s[0] / 2, 0.3), max(s[1] / 2, 0.3)
    idx = pts["kd"].query_ball_point(c[:2], max(a, bb))
    if not idx:
        return
    idx = np.asarray(idx); L = (pts["X"][idx, :2] - c[:2]) @ R[:2, :2]
    inell = (L[:, 0] / a) ** 2 + (L[:, 1] / bb) ** 2 <= 1.0
    vz = pts["X"][idx[inell & pts["veg"][idx]], 2]
    # t2 (seen on segment 0351): a "tree" whose crown column is well observed (>= 300 LiDAR points) but < 3 % vegetation is not a tree
    zz = pts["X"][idx, 2]; zin = inell & (zz >= bot) & (zz <= top)          # points inside the crown volume's column and z range
    n_all = int(zin.sum()); n_vin = int((zin & pts["veg"][idx]).sum())
    if crowns and n_all >= 300 and n_vin < 0.03 * n_all and "fitted" not in json.dumps(o.get("provenance", "")).lower():
        o["_f16_not_tree"] = True
        log.append(dict(id=o["id"], action="not_vegetation_removed", lidar_pts=n_all, veg_pts=n_vin)); return
    if len(vz) < 30:
        return
    # t2 (seen on segment 13619 / 14018 / 0916): crown plan size <= LiDAR vegetation extent (p98 + 0.5 m) when the crown column is well observed
    if crowns and n_all >= 200:
        Lv = L[inell & pts["veg"][idx]]
        a2 = float(np.percentile(np.abs(Lv[:, 0]), 98)) + 0.5; b2 = float(np.percentile(np.abs(Lv[:, 1]), 98)) + 0.5
        fa, fb = min(1.0, max(a2, 1.0) / a), min(1.0, max(b2, 1.0) / bb)
        if fa < 0.75 or fb < 0.75:
            for p in crowns:
                ps_ = np.asarray(p["size"], float); Rp = np.asarray(p["R"], float); pc = np.asarray(p["center"], float)
                # scale in the crown frame of the main crown part: project the part axes on the crown axes
                M = np.abs(R[:2, :2].T @ Rp[:2, :2])
                ps_[0] *= fa * M[0, 0] + fb * M[1, 0]; ps_[1] *= fa * M[0, 1] + fb * M[1, 1]
                off = R[:2, :2].T @ (pc[:2] - c[:2]); off *= [fa, fb]; pc[:2] = c[:2] + R[:2, :2] @ off
                p["size"] = ps_.tolist(); p["center"] = pc.tolist()
            log.append(dict(id=o["id"], action="crown_plan_to_lidar", scale=[round(fa, 2), round(fb, 2)], veg_pts=int(len(vz)), lidar_pts=n_all))
    vtop = float(np.percentile(vz, 99))
    if top <= vtop + 1.0:
        return
    near = pts["kd"].query_ball_point(c[:2], max(a, bb) + 10.0)
    seen = float(np.percentile(pts["X"][near, 2], 99.5)) if len(near) else -1e9
    if seen < top:
        log.append(dict(id=o["id"], action="crown_kept_no_lidar_evidence", crown_top=round(top, 2), veg_top=round(vtop, 2), seen_top=round(seen, 2)))
        return
    nt = vtop + 0.5; nb = min(bot, nt - 1.0)
    rec = dict(id=o["id"], action="crown_top_to_lidar", crown_top=round(top, 2), new_top=round(nt, 2), veg_top=round(vtop, 2), n_veg=int(len(vz)),
               seen_top=round(seen, 2))
    if crowns:
        for p in crowns:                       # every crown part: clip its top, keep its bottom
            pc = np.asarray(p["center"], float); ps = np.asarray(p["size"], float)
            pt, pb = pc[2] + ps[2] / 2, pc[2] - ps[2] / 2
            if pt > nt:
                pb2 = min(pb, nt - 0.5); ps[2] = nt - pb2; pc[2] = (nt + pb2) / 2
                p["center"] = pc.tolist(); p["size"] = ps.tolist()
        for p in parts:                        # trunk / branches must stay under the new top
            if p in crowns:
                continue
            pc = np.asarray(p["center"], float); ps = np.asarray(p["size"], float)
            if p.get("role") == "trunk" and pc[2] + ps[2] / 2 > nt:
                z0 = pc[2] - ps[2] / 2; h = max(nt - z0, 0.5); ps[2] = h; pc[2] = z0 + h / 2
                p["center"] = pc.tolist(); p["size"] = ps.tolist()
        for b in o.get("boxes") or []:
            Rb = np.asarray(b["R"], float)
            C = np.vstack([TY._corners(p["center"], p["R"], p["size"]) for p in parts]) @ Rb
            lo, hi = C.min(0), C.max(0); b["center"] = (Rb @ ((lo + hi) / 2)).tolist(); b["size"] = (hi - lo).tolist()
    else:
        b = o["boxes"][0]; b["size"] = list(s[:2]) + [nt - bot]; b["center"] = [c[0], c[1], (nt + bot) / 2]
    o["f16_crown_cap"] = rec
    log.append(rec)


def bare_fix(o, log):
    parts = o.get("parts") or []
    tw = [p for p in parts if is_twigs(p)]
    if not tw:
        return
    items = (o.get("obj_tmpl") or {}).get("items") or []
    it = items[0] if items else {}
    nview = len(it.get("frames") or []); conf = float(it.get("confidence") or 0.0)
    trunk = [p for p in parts if p.get("role") == "trunk"]
    if nview >= 2 and conf >= 0.5 and trunk:
        t = trunk[0]; tc = np.asarray(t["center"], float); ts = np.asarray(t["size"], float)
        foot = tc - np.array([0, 0, ts[2] / 2])
        cp = max(tw, key=lambda p: float(np.prod(p["size"])))
        c = np.asarray(cp["center"], float); s = np.asarray(cp["size"], float); Rc = np.asarray(cp["R"], float)
        yaw = math.atan2(Rc[1, 0], Rc[0, 0])
        off = (Rz(-yaw) @ np.r_[c[:2] - foot[:2], 0.0])[:2]
        m = dict(H=c[2] + s[2] / 2 - foot[2], zb=max(c[2] - s[2] / 2 - foot[2], 0.0), L=s[0], W=s[1], d=float(ts[0]), off=tuple(off), bare_mode="skeleton")
        new = world(OT.tree_parts("bare", m, o["id"]), foot, Rz(yaw))
        o["parts"] = new
        act = "bare_envelope_to_skeleton"
    else:
        g = list(OT.crown_rgb(o["id"]))
        for p in tw:
            p["rgb"] = g
        for x in items:
            if x.get("template") == "tree.bare":
                x["template"] = "tree.broadleaf"; x["f16_from"] = "tree.bare (single-view vote)"
        act = "bare_single_view_to_broadleaf"
    rec = dict(id=o["id"], action=act, views=nview, confidence=conf)
    o["f16_veg"] = rec; log.append(rec)


def shrub_fix(o, log):
    if o.get("parts") or o.get("lparts") or cat(o) not in SHRUBLIKE or not o.get("boxes"):
        return
    b = o["boxes"][0]
    if b.get("frame", -1) != -1:
        return
    c = np.asarray(b["center"], float); s = np.abs(np.asarray(b["size"], float)); R = np.asarray(b["R"], float)
    yaw = math.atan2(R[1, 0], R[0, 0]); L, W, H = float(s[0]), float(s[1]), float(s[2])
    sub = "hedge" if max(L, W) / max(min(L, W), 0.1) >= 2.5 else "shrub"
    foot = c - np.array([0, 0, H / 2])
    o["parts"] = world(OT.tree_parts(sub, dict(H=H, zb=0.0, L=L, W=W, d=0.1), o["id"]), foot, Rz(yaw))
    rec = dict(id=o["id"], action=f"box_to_{sub}_template"); o["f16_veg"] = rec; log.append(rec)


# ============================================================ B: trees yield (combined move x scale)
def tree_yield(S, key, log):
    objs = S["objects"]
    trees = [i for i, o in enumerate(objs) if M.is_tree(o) and (o.get("parts") or o.get("boxes")) and M.static(o)]
    blds = []
    for o in objs:
        if TY.is_bld(o) and TY.has_solid(o):
            TY.seed(o["id"]); blds.append((o["id"], M.geom(o)))
    oth = {}
    for o in objs:
        if TY.is_bld(o) or not M.static(o) or "poly" in o or not M.solids(o):
            continue
        TY.seed(o["id"]); oth[o["id"]] = (o, M.geom(o))
    D = [np.asarray(o["poly"], float)[:, :2] for o in objs if "poly" in o and cat(o) in TY.DRIVE]
    hb = [np.r_[b["center"], np.abs(np.asarray(b["size"], float)[:2]).max() / 2, b["size"][2]] for o in objs
          if (o.get("kind") == "human" or cat(o) in TY.PERSON) for b in (o.get("boxes") or [])]
    H = np.array(hb) if hb else None
    remove = set()
    for ti in trees:
        T = objs[ti]
        if T["id"] not in oth:
            continue
        gT = oth[T["id"]][1]; kk = key + T["id"]
        rows = TY.bld_eval(T, gT, blds, kk)
        if not any(r["flags"] for r in rows):
            continue
        ent = dict(id=T["id"], before=rows)
        oth_x = {k: v for k, v in oth.items() if k != T["id"]}
        st0 = TY.others_state(T, gT, oth_x, kk); drive0 = TY.in_drive(T, D); hum0 = TY.humans_hits(T, gT, H)
        bad_ids = {r["building"] for r in rows if r["flags"]}; X = gT[0]; m = np.zeros(len(X), bool)
        for bid, gB in blds:
            if bid in bad_ids:
                m |= M._in(gB[2], X)
        cT = X[:, :2].mean(0) if len(X) else gT[3][:2]
        v = cT - X[m, :2].mean(0) if m.sum() >= 5 else np.zeros(2)
        if np.linalg.norm(v) < 0.05:
            v = cT - np.mean([(g[5][0][:2] + g[5][1][:2]) / 2 for b, g in blds if b in bad_ids], 0)
        v = v / max(np.linalg.norm(v), 1e-9) if np.linalg.norm(v) > 1e-6 else np.array([1.0, 0.0])
        res = None; why = {}
        for strict in (True, False):
            for si in range(0, int(round((1 - TY.SMIN) / TY.SSTEP)) + 1):
                s = round(1 - si * TY.SSTEP, 2)
                T1 = T if si == 0 else TY.scaled(T, s)
                if T1 is None:
                    break
                for k in range(0, int(round(TY.MAXD / TY.STEP)) + 1):
                    for ang in (TY.ANG if k else (0,)):
                        if si == 0 and k == 0:
                            continue
                        c_, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                        dv = np.array([c_ * v[0] - s_ * v[1], s_ * v[0] + c_ * v[1]]) * k * TY.STEP
                        T2 = TY.moved(T1, dv) if k else T1
                        TY.seed(kk + "g"); g2 = M.geom(T2); r2 = TY.bld_eval(T2, g2, blds, kk)
                        if TY.blocking(r2, strict):
                            why["building"] = why.get("building", 0) + 1; continue
                        if not drive0 and TY.in_drive(T2, D):
                            why["drivable"] = why.get("drivable", 0) + 1; continue
                        if TY.humans_hits(T2, g2, H) > hum0:
                            why["human"] = why.get("human", 0) + 1; continue
                        okk, wr = TY.ok_vs_others(T2, g2, oth_x, st0, kk)
                        if not okk:
                            why[wr.split(":")[0]] = why.get(wr.split(":")[0], 0) + 1; continue
                        res = (T2, r2, g2, dict(scale=s, dxy=[round(float(dv[0]), 3), round(float(dv[1]), 3)], dist=round(k * TY.STEP, 2), angle_deg=ang,
                                                pass_="strict" if strict else "relaxed"))
                        break
                    if res:
                        break
                if res:
                    break
            if res:
                break
        ent["rejects"] = why
        if res:
            T2, r2, g2, info = res
            T2["f16_tree_yield"] = dict(info, reason="tree vs building " + ",".join(sorted(bad_ids)))
            objs[ti] = T2; oth[T2["id"]] = (T2, g2); ent.update(action="move_scale", after=r2, **info)
        else:
            hard = any(f in ("trunk_inside", "crown_cap") for r in rows for f in r["flags"])
            if hard:
                remove.add(T["id"]); ent.update(action="removed", reason="trunk inside / crown capped by a building after every move <= 1.5 m x scale >= 0.6")
            else:
                ent.update(action="kept_ov10", reason="no move <= 1.5 m x scale >= 0.6 clears ov10")
        log.append(ent)
    if remove:
        S["objects"] = [o for o in objs if o["id"] not in remove]
    return remove


# ============================================================ C: floating / off-ground
def measured_entity(o):
    pv = o.get("provenance")
    if isinstance(pv, str):
        return pv.lower() in ("fitted", "measured", "observed", "gt", "lidar")
    if isinstance(pv, dict):
        g = str(pv.get("geometry", "")).lower()
        mem = ((pv.get("merge_v3") or {}).get("member_records")) or []
        if mem:
            gs = [str((r.get("provenance") or {}).get("geometry", "")).lower() if isinstance(r.get("provenance"), dict) else str(r.get("provenance", "")).lower()
                  for r in mem]
            return any(x in ("fitted", "measured") for x in gs)
        return g in ("fitted", "measured", "gt")
    return False


def part_inferred(p, ent_measured):
    pv = p.get("prov")
    if pv is None:
        return not ent_measured
    return "infer" in str(pv).lower()


def in_scope(o):
    """t2: building-like categories only; every other entity is landed by step E (f16_ground.land_all)"""
    c = cat(o)
    return c in SCOPE or any(w in c for w in ("building", "facade", "billboard", "house", "wall"))


def bottom_samples(p):
    V = G.prim_vertices(p)
    z0 = V[:, 2].min(); h = V[:, 2].max() - z0
    B = V[V[:, 2] <= z0 + max(0.05, 0.02 * h)]
    if p["shape"] == "ell":
        B = V[V[:, 2] <= z0 + 0.15 * h]
    c = B.mean(0)
    S = np.vstack([c, c + 0.9 * (B - c)])
    if p["shape"] == "prism":
        S[:, 2] = z0
    return S, z0


def float_fix(S, log, iters=4):
    removed_ent, removed_parts, landed = set(), [], []
    for it in range(iters):
        R = G.Raster(S, res=0.5)
        ents = []
        for oi, o in enumerate(S["objects"]):
            if not static(o) or G.is_flat_poly(o):
                continue
            ps = G.prims_of(o)
            if ps:
                ents.append((oi, o, ps))
        allp = [(ei, k, p) for ei, (_, _, ps) in enumerate(ents) for k, p in enumerate(ps)]
        lo = np.array([G.prim_vertices(p).min(0) for _, _, p in allp]); hi = np.array([G.prim_vertices(p).max(0) for _, _, p in allp])
        changed = False
        for ei, (oi, o, ps) in enumerate(ents):
            if o.get("_f16_done"):
                continue
            meas = measured_entity(o)
            sup = []
            for k, p in enumerate(ps):
                Sm, z0 = bottom_samples(p)
                gz = R.ground_z(Sm[:, :2])
                hit = np.isfinite(gz) & (gz >= z0 - 0.5)
                if not hit.all():
                    q = np.where((lo[:, 0] <= Sm[:, 0].max()) & (hi[:, 0] >= Sm[:, 0].min()) & (lo[:, 1] <= Sm[:, 1].max()) & (hi[:, 1] >= Sm[:, 1].min())
                                 & (lo[:, 2] <= z0 + 0.05) & (hi[:, 2] >= z0 - 0.5))[0]
                    for qi in q:
                        e2, k2, p2 = allp[qi]
                        if e2 == ei and k2 == k:
                            continue
                        for dz in (0.02, 0.25, 0.5):
                            X = Sm.copy(); X[:, 2] = z0 - dz
                            hit |= G.inside(p2, X, 0.0)
                        if hit.all():
                            break
                sup.append(bool(hit.any()))
            # components (touching parts)
            n = len(ps); par = list(range(n))

            def f(i):
                while par[i] != i:
                    par[i] = par[par[i]]; i = par[i]
                return i
            if n > 1:
                for i in range(n):
                    for j in range(i + 1, n):
                        if f(i) != f(j) and G.contact(ps[i], ps[j], 0.05):
                            par[f(i)] = f(j)
            comps = {}
            for i in range(n):
                comps.setdefault(f(i), []).append(i)
            mount_ok = None
            for comp in comps.values():
                if any(sup[i] for i in comp):
                    continue
                if FG.mounted(o):          # canopy / billboard / sign: hangs on a facade or post -> touching another solid entity = supported
                    if mount_ok is None:
                        mount_ok = False
                        for i in comp:
                            Vi = G.prim_vertices(ps[i]); li, hi_ = Vi.min(0) - 0.05, Vi.max(0) + 0.05
                            for qi in np.where(np.all((lo <= hi_) & (hi >= li), axis=1))[0]:
                                e2, k2, p2 = allp[qi]
                                if e2 != ei and G.contact(ps[i], p2, 0.05):
                                    mount_ok = True; break
                            if mount_ok:
                                break
                    if mount_ok:
                        continue
                inf_only = all(part_inferred(ps[i], meas) for i in comp)
                fix = (not meas and in_scope(o)) or (meas and inf_only and len(comp) < n and in_scope(o))
                # footprint + ground under it
                fp = None
                for i in comp:
                    g = G.footprint(ps[i]); fp = g if fp is None else fp.union(g)
                mk = R.rasterize_poly(fp) if fp is not None and fp.area > 0 else None
                ncell = int(mk.sum()) if mk is not None else 0
                gzs = R.z[mk] if ncell else np.array([])
                gzs = gzs[np.isfinite(gzs)]
                fin = len(gzs) / max(ncell, 1)
                z0c = min(bottom_samples(ps[i])[1] for i in comp)
                rec = dict(id=o["id"], category=cat(o), parts=[ps[i].get("name") for i in comp], n_parts_entity=n, measured=meas, inferred_only=inf_only,
                           ground_share=round(fin, 2), bottom_z=round(float(z0c), 2), ground_z=[round(float(gzs.min()), 2), round(float(gzs.max()), 2)] if len(gzs) else None,
                           xy=[round(fp.centroid.x, 1), round(fp.centroid.y, 1)] if fp is not None else None, iter=it)
                if not fix:
                    rec["action"] = "logged_measured" if meas else "logged_out_of_scope"
                    if it == 0:
                        log.append(rec)
                    continue
                pm = part_map(o)
                ocomp = [pm[i] for i in comp] if pm is not None else comp      # indices into o["parts"] (prims_of skips parts without centre/size)
                if fin >= 0.2:
                    gmin, gmax = float(gzs.min()), float(gzs.max())
                    rec["action"] = "landed"; landed.append(o["id"]); o["_f16_done"] = True
                    land_comp(o, ocomp, ps, gmin, gmax, rec)
                else:
                    if len(comp) == n:
                        # t2: whole entity outside the ground extent -> kept; hovering > 0.5 m above the nearest ground (median of the 200
                        # nearest ground cells) -> its bottom is extended down to that height (top kept).  Never deleted for lacking ground.
                        gz_near = nearest_ground(R, fp)
                        rec["nearest_ground_z"] = None if gz_near is None else round(gz_near, 2)
                        o["_f16_done"] = True
                        if gz_near is not None and z0c > gz_near + 0.5:
                            rec["action"] = "landed_nearest_ground"; landed.append(o["id"])
                            land_comp(o, ocomp, ps, gz_near, gz_near, rec)
                        else:
                            rec["action"] = "kept_no_ground"
                            log.append(rec)
                            continue
                    else:
                        rec["action"] = "removed_parts"; removed_parts.append((o["id"], [ps[i].get("name") for i in comp]))
                        o.setdefault("_f16_drop", []).extend(ocomp)
                log.append(rec); changed = True
            if o.get("_f16_drop"):
                drop_parts(o, sorted(set(o.pop("_f16_drop"))))
        S["objects"] = [o for o in S["objects"] if not o.pop("_f16_rm", False)]
        if not changed:
            break
    for o in S["objects"]:
        o.pop("_f16_done", None)
    return removed_ent, removed_parts, landed


_NG = {}


def nearest_ground(R, fp, k=200):
    if id(R) not in _NG:
        from scipy.spatial import cKDTree
        I, J = np.where(np.isfinite(R.z))
        if not len(I):
            _NG[id(R)] = None
        else:
            xy = np.c_[R.x0 + (J + 0.5) * R.res, R.y0 + (I + 0.5) * R.res]
            _NG[id(R)] = (cKDTree(xy), R.z[I, J].astype(float))
    t = _NG[id(R)]
    if t is None or fp is None:
        return None
    d, i = t[0].query([fp.centroid.x, fp.centroid.y], k=min(k, len(t[1])))
    return float(np.median(t[1][np.atleast_1d(i)]))


def part_map(o):
    """index of each gclib.prims_of primitive in o["parts"] (None when the primitives are not parts)"""
    if "poly" in o or not o.get("parts"):
        return None
    return [i for i, p in enumerate(o["parts"]) if "center" in p and "size" in p]


def _zaxis(R):
    return int(np.argmax(np.abs(np.asarray(R, float)[2, :])))


def land_comp(o, comp, ps, gmin, gmax, rec):
    """extend upright boxes / prisms down to gmin (top kept); other shapes translate down onto gmax"""
    if "poly" in o:
        P = np.asarray(o["poly"], float); z = float(P[:, 2].min()); up = float(o.get("height") or 0.0)
        P[:, 2] = gmin; o["poly"] = P.tolist(); o["height"] = up + (z - gmin); rec["how"] = f"prism bottom {z:.2f} -> {gmin:.2f}"
        return
    parts = o.get("parts")
    tgt = [parts[i] for i in comp] if parts else (o.get("boxes") or [])[:1]
    how = []
    for p in tgt:
        R = np.asarray(p.get("R", np.eye(3)), float); c = np.asarray(p["center"], float); s = np.abs(np.asarray(p["size"], float))
        za = _zaxis(R)
        V = G.prim_vertices(dict(shape=p.get("shape", "box"), c=c, s=s, R=R))
        z0, z1 = float(V[:, 2].min()), float(V[:, 2].max())
        if p.get("shape", "box") == "box" and abs(R[2, za]) >= 0.98:
            s[za] = z1 - gmin; c[2] = (z1 + gmin) / 2; how.append(f"extend {z0:.2f}->{gmin:.2f}")
        else:
            c[2] -= (z0 - gmax); how.append(f"drop {z0:.2f}->{gmax:.2f}")
        p["center"] = c.tolist(); p["size"] = s.tolist()
    if parts:
        for b in o.get("boxes") or []:
            if b.get("frame", -1) != -1:
                continue
            Rb = np.asarray(b["R"], float)
            C = np.vstack([TY._corners(p["center"], p.get("R", np.eye(3)), p["size"]) for p in parts]) @ Rb
            l, h = C.min(0), C.max(0); b["center"] = (Rb @ ((l + h) / 2)).tolist(); b["size"] = (h - l).tolist()
    rec["how"] = how


def drop_parts(o, comp):
    parts = o.get("parts") or []
    keep = [p for i, p in enumerate(parts) if i not in set(comp)]
    o["parts"] = keep
    o.setdefault("f16_removed_parts", []).extend([parts[i].get("name") or i for i in comp])
    for b in o.get("boxes") or []:
        if b.get("frame", -1) != -1 or not keep:
            continue
        Rb = np.asarray(b["R"], float)
        C = np.vstack([TY._corners(p["center"], p.get("R", np.eye(3)), p["size"]) for p in keep]) @ Rb
        l, h = C.min(0), C.max(0); b["center"] = (Rb @ ((l + h) / 2)).tolist(); b["size"] = (h - l).tolist()


# ============================================================ D: re-check merge interpenetration pairs
def recheck(S, report_path):
    if not report_path or not os.path.exists(report_path):
        return None
    rp = json.load(open(report_path))
    base = {o["id"]: o for o in json.load(open(rp["base"]))["objects"]} if rp.get("base") and os.path.exists(rp["base"]) else {}
    oi = {o["id"]: o for o in S["objects"]}
    out = []
    for r in rp.get("interpenetration", []):
        a, b = r["a"], r["b"]
        if a not in oi or b not in oi:
            out.append(dict(a=a, b=b, before=r.get("rule"), now="resolved (entity removed)")); continue
        o1, o2 = oi[a], oi[b]
        M.RNG = np.random.default_rng(zlib.crc32((a + b).encode()))
        A, B = M.geom(o1), M.geom(o2); vmin = max(min(A[1], B[1]), 1e-6); ov = M.pair_ov(A, B); ob = 0.0
        meas = a in base and b in base and M.static(base[a]) and M.static(base[b])
        gb = {}
        if meas:
            gb = {a: M.geom(base[a]), b: M.geom(base[b])}; ob = M.pair_ov(gb[a], gb[b])
        bad = []
        if ov - ob > max(0.05, 0.05 * vmin):
            if M.is_tree(o1) or M.is_tree(o2):
                for T, X, gT, gX, idT, idX in ((o1, o2, A, B, a, b), (o2, o1, B, A, b, a)):
                    if not M.is_tree(T):
                        continue
                    tr = M.trunk_solids(T); sh = M.share_inside(tr, gX) if tr else 0.0
                    shb = M.share_inside(M.trunk_solids(base[idT]), gb[idX]) if (meas and M.trunk_solids(base[idT])) else 0.0
                    enc = M.pair_ov(gT, gX) / max(gT[1], 1e-6)
                    encb = (M.pair_ov(gb[idT], gb[idX]) / max(gb[idT][1], 1e-6)) if meas else 0.0
                    if tr and sh - shb > 0.2:
                        bad.append(f"trunk_inside {idT} {sh:.2f}")
                    if enc > 0.9 and encb <= 0.9:
                        bad.append(f"tree_enclosed {idT} {enc:.2f}")
                    elif not M.is_tree(X) and enc > 0.5 and ov - ob > 0.5:
                        bad.append(f"crown_cap {idT} {enc:.2f}")
            elif ov - ob > 0.5:
                bad.append(f"hard {ov - ob:.2f} m3")
        out.append(dict(a=a, b=b, before=r.get("rule"), now="; ".join(bad) if bad else "resolved", overlap_m3=round(ov, 3), base_m3=round(ob, 3)))
    other_fail = bool(rp.get("conflicts") or rp.get("dup_ids") or rp.get("duplicates"))
    return dict(pairs=out, unresolved=sum(1 for x in out if not x["now"].startswith("resolved")), other_fail=other_fail)


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--key", default=""); ap.add_argument("--report", default="")
    ap.add_argument("--skip", default="", help="comma list of steps to skip: A,B,T,R,K,C,F,E,H,G,D")
    a = ap.parse_args(); t0 = time.time()
    if os.path.exists(f"{a.out}/scene.json"):
        print("refuse: output exists", a.out); sys.exit(3)
    key = a.key or os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(a.inp))))
    S = json.load(open(a.inp)); skip = set(a.skip.split(",")) if a.skip else set()
    L = dict(input=a.inp, key=key, rule=__doc__, veg=[], tree_yield=[], float=[], recheck=None)
    if "A" not in skip:
        pts = load_pts(key)
        for o in S["objects"]:
            if not static(o) or cat(o) not in VEG:
                continue
            bare_fix(o, L["veg"]); shrub_fix(o, L["veg"]); crown_cap(o, pts, L["veg"])
        S["objects"] = [o for o in S["objects"] if not o.pop("_f16_not_tree", False)]
    rm_t = tree_yield(S, key, L["tree_yield"]) if "B" not in skip else set()
    # t2 optional steps (modules next to this file): T = f16_traj.traj_fix (GT tracks vs inferred building parts / non-building prisms),
    # R = f16_road.road_fix (ground extension).  Missing module or an exception -> logged, scene unchanged by that step.
    L["opt_steps"] = {}
    for st, mod, fn in (("T", "f16_traj", "traj_fix"), ("R", "f16_road", "road_fix")):
        if st in skip:
            L["opt_steps"][st] = "skipped"; continue
        L[mod] = []
        try:
            m = __import__(mod)
            S2 = copy.deepcopy(S)
            getattr(m, fn)(S2, key, L[mod]); S.clear(); S.update(S2); L["opt_steps"][st] = "ok"
        except ImportError as e:
            L["opt_steps"][st] = f"not available ({e})"
        except Exception as e:
            import traceback
            L["opt_steps"][st] = "error, step not applied: " + traceback.format_exc()[-600:]
    L["thin"] = []
    n_thin = FG.thin_sheets(S, L["thin"]) if "K" not in skip else 0      # K: inferred paper-sheet buildings (skip for scenes whose buildings are left as is)
    rm_e, rm_p, landed = float_fix(S, L["float"]) if "C" not in skip else (set(), [], [])
    L["cyclist"] = []; L["land"] = []
    n_cyc = 0
    if "F" not in skip:      # F: riders. f16_more.rider_fix (ac8ae: GT label box restored + bicycle / motorcycle + SEATED rider glyph) first,
        try:                 # then f16_ground.cyclists for any rider still drawn as a standing glyph
            import f16_more
            n_cyc = f16_more.rider_fix(S, key, L["cyclist"])
        except Exception:
            import traceback
            L["cyclist"].append(dict(action="rider_fix_error", tb=traceback.format_exc()[-600:]))
        n_cyc += FG.cyclists(S, key, L["cyclist"])
    n_land = FG.land_all(S, L["land"], key) if "E" not in skip else {}
    L["ground_patch"] = []
    n_gp = 0
    n_ap = 0
    if "H" not in skip:                               # H: ground apron up to the far entities / holes (before E so they rest on it)
        try:
            n_ap = FG.ground_apron(S, L["ground_patch"], key)
            if n_ap and "E" not in skip:
                L["land0"] = L["land"]; L["land"] = []; n_land = dict(before_apron=n_land, after_apron=FG.land_all(S, L["land"], key))
        except Exception:
            import traceback
            L["ground_patch"].append(dict(action="apron_error", tb=traceback.format_exc()[-600:]))
    if "G" not in skip and "E" not in skip:          # G: LiDAR ground patches under entities standing on measured ground, then E again
        try:
            n_gp = FG.ground_patch(S, key, L["land"], L["ground_patch"])
            if n_gp:
                L["land2"] = []; n_land = dict(first=n_land, after_patch=FG.land_all(S, L["land2"], key))
        except Exception:
            import traceback
            L["ground_patch"].append(dict(action="error", tb=traceback.format_exc()[-600:]))
    if "D" not in skip:
        rp = a.report
        if not rp:
            for d in ("merge", "merge_preview"):
                f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(a.inp))), d, "merge_report.json")
                if os.path.exists(f):
                    rp = f
                    if d == "merge_preview":
                        break
        L["recheck"] = recheck(S, rp); L["report"] = rp
    va = L["veg"]; ty = L["tree_yield"]; fl = L["float"]
    summ = dict(opt_steps={k: (v if len(v) < 40 else v[:40]) for k, v in L.get("opt_steps", {}).items()}, bare_skeleton=sum(1 for x in va if x["action"] == "bare_envelope_to_skeleton"), bare_broadleaf=sum(1 for x in va if x["action"] == "bare_single_view_to_broadleaf"),
                shrub_tmpl=sum(1 for x in va if x["action"].startswith("box_to_")), not_veg_removed=sum(1 for x in va if x["action"] == "not_vegetation_removed"),
                crown_plan_cut=sum(1 for x in va if x["action"] == "crown_plan_to_lidar"), crown_cut=sum(1 for x in va if x["action"] == "crown_top_to_lidar"),
                trees_flagged=len(ty), trees_fixed=sum(1 for x in ty if x["action"] == "move_scale" and x.get("pass_") == "strict"),
                trees_relaxed=sum(1 for x in ty if x["action"] == "move_scale" and x.get("pass_") != "strict"), trees_removed=len(rm_t),
                trees_kept_ov10=sum(1 for x in ty if x["action"] == "kept_ov10"),
                float_landed=len(set(landed)), float_removed_entities=len(rm_e), float_removed_parts=sum(len(p) for _, p in rm_p),
                float_logged_measured=sum(1 for x in fl if x["action"] == "logged_measured"), float_logged_out_of_scope=sum(1 for x in fl if x["action"] == "logged_out_of_scope"),
                float_kept_no_ground=sum(1 for x in fl if x["action"] == "kept_no_ground"),
                float_landed_nearest=sum(1 for x in fl if x["action"] == "landed_nearest_ground"),
                cyclist_bicycle=n_cyc, land=n_land, ground_patch_cells=n_gp, apron_cells=n_ap, thin_fixed=n_thin,
                recheck_unresolved=None if L["recheck"] is None else L["recheck"]["unresolved"],
                status=None if L["recheck"] is None else ("ok" if (L["recheck"]["unresolved"] == 0 and not L["recheck"]["other_fail"]) else "preview"),
                secs=round(time.time() - t0, 1))
    L["summary"] = summ
    S.setdefault("converted_from", {})
    if isinstance(S["converted_from"], dict):
        S["converted_from"]["final16_fix_post"] = dict(input=a.inp, summary=summ)
    os.makedirs(a.out, exist_ok=True)
    json.dump(L, open(f"{a.out}/f16_log.json", "w"), indent=1, default=float)
    json.dump(S, open(f"{a.out}/scene.json.tmp", "w")); os.replace(f"{a.out}/scene.json.tmp", f"{a.out}/scene.json")
    print(key, json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()

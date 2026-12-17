

import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w2lib as W
import w7lib as L7
from w2lib import G

MIN_GAIN = 0.5
_LC = {}

def lidar(key):
    if key not in _LC:
        _LC[key] = W.Lidar(key)
    return _LC[key]

def detect(S, ctx):
    out = []
    for i, o in enumerate(S["objects"]):
        if W.cat(o) not in G.BLD_CATS:
            continue
        cs, _ = L7.components(o)
        for c in cs:
            k = L7.gate_kind(c)
            if k:
                out.append(dict(code="THIN_BLD", reg="D65", gate=k, id=str(o.get("id")), i=i, W_in=round(c["W_in"], 2), H=round(c["H"], 1),
                                area=round(c["C"].area, 1), measured=W.measured_entity(o),
                                xy=[round(c["C"].centroid.x, 1), round(c["C"].centroid.y, 1)]))
    return out

def _part_map(o):

    parts = o.get("parts") or []
    if "poly" in o or not parts:
        return None
    idx = [j for j, p in enumerate(parts) if "center" in p and "size" in p]
    allp = [dict(sub=parts[j].get("sub"), role=parts[j].get("role", "body")) for j in idx]
    body = [j for j, q in zip(idx, allp) if q["sub"] != "window_panel" and q["role"] == "body"]
    return body or idx

def _extend_poly(o, C, ext, forb=None):
    from shapely.ops import unary_union
    Pp = np.asarray(o["poly"], float)
    U = unary_union([C, ext]).buffer(0.01, join_style=2).buffer(-0.01, join_style=2).simplify(0.1)
    if forb is not None and not forb.is_empty:
        U = U.difference(forb.difference(C))
    if U.geom_type != "Polygon":
        U = max(getattr(U, "geoms", [U]), key=lambda g: g.area)
    xy = np.asarray(U.exterior.coords)[:-1]
    if U.exterior.is_ccw is False:
        pass
    z = np.array([Pp[int(np.argmin(np.hypot(*(Pp[:, :2] - p).T))), 2] if Pp.shape[1] > 2 else 0.0 for p in xy])
    o["poly"] = np.c_[xy, z].tolist()
    return True

def _extend_parts(o, pm, comp_idx, n, nlo, nhi, forb=None):

    parts = o["parts"]; done = 0
    for bi in comp_idx:
        j = pm[bi]; p = parts[j]
        if p.get("shape", "box") != "box":
            continue
        Rm = np.asarray(p.get("R", np.eye(3)), float); s = np.abs(np.asarray(p["size"], float)); c = np.asarray(p["center"], float)
        if abs(Rm[2, 2]) < 0.98:
            continue
        ax = None
        for a in (0, 1):
            if abs(Rm[:2, a] @ n) > math.cos(math.radians(10)):
                ax = a
        if ax is None:
            continue
        cn = c[:2] @ n; lo, hi = cn - s[ax] / 2, cn + s[ax] / 2
        others = [G.footprint(dict(shape="box", c=np.asarray(q["center"], float), s=np.abs(np.asarray(q["size"], float)), R=np.asarray(q.get("R", np.eye(3)), float))).buffer(0)
                  for jj, q in enumerate(parts) if jj != j and "center" in q and "size" in q]
        def mk(f):
            a_, b_ = lo - f * max(0.0, lo - nlo), hi + f * max(0.0, nhi - hi)
            cc = c.copy(); ss = s.copy(); cc[:2] = cc[:2] + n * (0.5 * (a_ + b_) - cn); ss[ax] = b_ - a_
            return cc, ss
        def ov(cc, ss):
            fpn = G.footprint(dict(shape="box", c=cc, s=ss, R=Rm)).buffer(0)
            a_ = sum(fpn.intersection(g).area for g in others)
            if forb is not None and not forb.is_empty:
                a_ += fpn.intersection(forb).area
            return a_
        ov0 = ov(c, s); f_lo, f_hi = 0.0, 1.0
        if ov(*mk(1.0)) > ov0 + 0.05:
            for _ in range(12):
                fm = 0.5 * (f_lo + f_hi)
                if ov(*mk(fm)) > ov0 + 0.05:
                    f_hi = fm
                else:
                    f_lo = fm
            f = f_lo
        else:
            f = 1.0
        cc, ss = mk(f)
        if ss[ax] <= s[ax] + 0.25:
            continue
        p["center"] = cc.tolist(); p["size"] = ss.tolist(); done += 1
    if done and len(parts) == 1 and o.get("boxes"):
        bx = [b for b in o["boxes"] if b.get("frame", -1) == -1]
        if len(bx) == 1:
            bx[0].update(center=list(parts[0]["center"]), size=list(parts[0]["size"]), R=parts[0].get("R", np.eye(3).tolist()))
    return done

TEETH_GATE = 6

def _teeth_n(o):

    from shapely.ops import unary_union
    body = L7.body_prims(o)
    if not body:
        return 0
    F = unary_union([G.footprint(p).buffer(0) for p in body]).buffer(0)
    if F.is_empty:
        return 0
    op = F.buffer(-0.5, join_style=2).buffer(0.5, join_style=2); cl = F.buffer(0.5, join_style=2).buffer(-0.5, join_style=2)
    nc = lambda g: [x for x in (getattr(g, "geoms", [g]) if not g.is_empty else []) if x.area >= 0.25]
    return len(nc(F.difference(op))) + len(nc(cl.difference(F)))

def fix(S, ctx):
    S = json.loads(json.dumps(S)); log = dict(thickened=0, removed_entities=0, removed_parts=0, kept=0, logged_frozen=0,
                                             by_src={}, items=[])
    hits = detect(S, ctx)
    if ctx.get("frozen"):
        log["logged_frozen"] = len(hits); log["items"] = [dict(h, action="logged_frozen") for h in hits]
        return S, log

    pf = os.path.join(os.environ.get("PATCH_DIR", (__import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/patches")), f"{ctx['key']}.json")
    pids = set()
    if os.path.exists(pf):
        try:
            pids = {str(x.get("entity_id")) for x in json.load(open(pf)) if x.get("entity_id")}
        except Exception:
            pids = set()
    if pids:
        sk = [h for h in hits if str(S["objects"][h["i"]].get("id")) in pids]
        hits = [h for h in hits if str(S["objects"][h["i"]].get("id")) not in pids]
        log["skipped_patch_ids"] = len(sk); log["items"] += [dict(h, action="skipped_in_patch") for h in sk]
    if not hits:
        return S, log
    SC = L7.Scene(S, ctx["key"]); Ld = lidar(ctx["key"])
    rm_ent, rm_parts = set(), {}
    log["osm"] = None
    done_ent = set()
    for h in hits:
        i = h["i"]; o = S["objects"][i]
        if i in done_ent:
            pass
        cs, body = L7.components(o)
        c = next((c for c in cs if L7.gate_kind(c) and abs(c["C"].centroid.x - h["xy"][0]) < 0.6 and abs(c["C"].centroid.y - h["xy"][1]) < 0.6), None)
        if c is None:
            continue
        C = c["C"]; u, n, ur, nr = L7.axes(C); Win = nr[1] - nr[0]
        forb = SC.forbidden(C, i, inferred=not W.measured_entity(o))
        others = None
        if SC._tree is not None:
            from shapely.ops import unary_union
            others = unary_union([g for j, g in SC.ent_fp.items() if j != i and g.distance(C) < 62])
        rec = dict(h); rec["W_obb"] = round(Win, 2)
        cands = sorted(L7.ev_osm(SC, C, u, n, ur, nr, Win), key=lambda x: -x["d"]) + sorted(L7.ev_lidar(Ld, C, u, n, ur, nr, c["zb"], c["zt"], Win, others), key=lambda x: -x["d"])
        nb = L7.ev_neighbours(SC, i, C, u)
        if nb and nb["d"] > Win + MIN_GAIN:
            nb["side"] = L7.away_side(SC, C, n); cands.append(nb)
        if log["osm"] is None and SC.osm_info is not None:
            log["osm"] = SC.osm_info
        applied = None; tried = []; o_bak = json.dumps(o); t0 = _teeth_n(o)
        import m_slab_thin as _MS
        gd = _MS._ground_density(Ld, C)
        for cd in cands:
            dc, why = L7.free_space_depth(Ld, C, u, n, ur, nr, cd["side"], cd["d"], Win, gd)
            if dc < cd["d"]:
                cd = dict(cd, d_raw=cd["d"], d=dc, carved=why)
            if dc < Win + MIN_GAIN:
                tried.append(dict(src=cd["src"], side=cd["side"], d=round(cd.get("d_raw", dc), 2), fit=None, rejected="lidar_free_space")); continue
            if "poly" in o:
                dfit, ext = L7.clip_ext(C, u, n, ur, nr, cd["side"], cd["d"], forb, cd.get("shape"))
            else:
                dfit, ext = L7.fit_depth(C, u, n, ur, nr, cd["side"], cd["d"], forb, Win)
            tried.append(dict(src=cd["src"], side=cd["side"], d=round(cd["d"], 2), fit=None if dfit is None else round(dfit, 2)))
            if dfit is None:
                tried[-1]["blocked_by"] = L7.blockers(SC, C, u, n, ur, nr, cd["side"], Win, i)[:4]
            if dfit is None or dfit < Win + MIN_GAIN:
                continue
            nlo, nhi = ((nr[0], nr[0] + dfit) if cd["side"] > 0 else (nr[1] - dfit, nr[1]))
            ok = False
            if "poly" in o:
                ok = _extend_poly(o, C, ext, forb)
            else:
                pm = _part_map(o)
                if pm is not None and len(pm) == len(body):
                    ok = _extend_parts(o, pm, c["idx"], n, nlo, nhi, forb) > 0
            if ok and h["gate"] == "THIN":
                cs2, _ = L7.components(o)
                c2 = [x for x in cs2 if x["C"].buffer(0.05).intersects(C)]
                if any(L7.gate_kind(x) == "THIN" for x in c2):
                    S["objects"][i] = o = json.loads(o_bak); ok = False; tried[-1]["rejected"] = "still_thin"
            if ok and _teeth_n(o) >= TEETH_GATE and _teeth_n(o) > t0:
                S["objects"][i] = o = json.loads(o_bak); ok = False; tried[-1]["rejected"] = "new_teeth"
            if ok:
                applied = dict(cd, d_fit=round(dfit, 2)); applied.pop("shape", None); break
            S["objects"][i] = o = json.loads(o_bak)
        rec["tried"] = tried
        if applied:
            rec.update(action="thickened", src=applied["src"], conf=applied["conf"], d_evidence=round(applied["d"], 2), d_new=applied["d_fit"],
                       evidence=applied.get("detail"), carved_from=applied.get("d_raw"))
            o.setdefault("w7_fix", []).append(f"m_thin_bld D65: depth {Win:.2f} -> {applied['d_fit']:.2f} m from {applied['src']} ({applied['conf']})")
            log["thickened"] += 1; log["by_src"][applied["src"]] = log["by_src"].get(applied["src"], 0) + 1; done_ent.add(i)
        elif h["gate"] == "THIN" and not h["measured"]:
            whole = len(c["idx"]) == len(body)
            if whole or "poly" in o:
                rm_ent.add(i); log["removed_entities"] += 1; rec["action"] = "removed_entity"
            else:
                pm = _part_map(o)
                if pm is not None and len(pm) == len(body):
                    rm_parts.setdefault(i, set()).update(pm[b] for b in c["idx"]); log["removed_parts"] += len(c["idx"]); rec["action"] = "removed_parts"
                else:
                    rec["action"] = "kept_unmapped"; log["kept"] += 1
            rec["why"] = "no_room" if any(t["fit"] is not None or t["d"] for t in tried) else "no_evidence"
            log["by_src"]["removed"] = log["by_src"].get("removed", 0) + 1
        else:
            rec["action"] = "kept_measured" if h["measured"] else "kept_slabwall_no_evidence"; log["kept"] += 1
        log["items"].append(rec)
    for i, js in rm_parts.items():
        o = S["objects"][i]
        o["parts"] = [p for j, p in enumerate(o["parts"]) if j not in js]
        if not [p for p in o["parts"] if "center" in p]:
            rm_ent.add(i)
    S["objects"] = [o for i, o in enumerate(S["objects"]) if i not in rm_ent]
    return S, log

if __name__ == "__main__":
    W.cli("m_thin_bld", detect, fix)

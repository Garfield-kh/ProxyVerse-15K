

import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w2lib as W
import w7lib as L7
from w2lib import G

TW = 1.0; R_OC = 0.5; N_GATE = 6; ROW_MIN = 3; ROW_GAP = 1.0; ROW_ANG = 5.0; FIN_IN = 0.7; BODY_X = 4.0; SPLIT_MAX = 0.05

def _teeth(F):
    op = F.buffer(-R_OC, join_style=2).buffer(R_OC, join_style=2)
    cl = F.buffer(R_OC, join_style=2).buffer(-R_OC, join_style=2)
    def nc(g):
        return [x for x in (getattr(g, "geoms", [g]) if not g.is_empty else []) if x.area >= 0.25]
    return nc(F.difference(op)), nc(cl.difference(F)), op, cl

def _F(o):
    from shapely.ops import unary_union
    body = L7.body_prims(o)
    if not body:
        return None, body
    F = unary_union([G.footprint(p).buffer(0) for p in body]).buffer(0)
    return (None if F.is_empty else F), body

def detect(S, ctx):
    out = []
    for i, o in enumerate(S["objects"]):
        if W.cat(o) not in G.BLD_CATS:
            continue
        F, _ = _F(o)
        if F is None:
            continue
        try:
            nf, nn, _, _ = _teeth(F)
        except Exception:
            continue
        if len(nf) + len(nn) >= N_GATE:
            out.append(dict(code="COMB_TEETH", reg="D67", id=str(o.get("id")), i=i, fins=len(nf), notches=len(nn), fmt="poly" if "poly" in o else "parts",
                            measured=W.measured_entity(o), xy=[round(F.centroid.x, 1), round(F.centroid.y, 1)]))
    return out

def _box_info(p):
    Rm = np.asarray(p.get("R", np.eye(3)), float); s = np.abs(np.asarray(p["size"], float)); c = np.asarray(p["center"], float)
    return Rm, s, c

def fix(S, ctx):
    from shapely.ops import unary_union
    S = json.loads(json.dumps(S)); log = dict(poly_fixed=0, poly_skipped=0, rows_merged=0, slats_merged=0, fins_dropped=0, logged_frozen=0, items=[])
    hits = detect(S, ctx)
    if ctx.get("frozen"):
        log["logged_frozen"] = len(hits); log["items"] = [dict(h, action="logged_frozen") for h in hits]
        return S, log
    if not hits:
        return S, log
    SC = L7.Scene(S, ctx["key"])
    for h in hits:
        i = h["i"]; o = S["objects"][i]; F, body = _F(o); rec = dict(h)
        nf, nn, op, cl = _teeth(F)
        forb = SC.forbidden(F, i)
        if "poly" in o:
            Fn = cl if h["measured"] else cl.buffer(-R_OC, join_style=2).buffer(R_OC, join_style=2)
            if forb is not None and not forb.is_empty:
                Fn = Fn.difference(forb.difference(F.buffer(0.02)))
            gs = sorted([g for g in getattr(Fn, "geoms", [Fn]) if not g.is_empty], key=lambda g: -g.area)
            if not gs or sum(g.area for g in gs[1:]) > SPLIT_MAX * F.area:
                rec["action"] = "skipped_split"; log["poly_skipped"] += 1; log["items"].append(rec); continue
            U = gs[0].simplify(0.05); Pp = np.asarray(o["poly"], float); xy = np.asarray(U.exterior.coords)[:-1]
            z = np.array([Pp[int(np.argmin(np.hypot(*(Pp[:, :2] - q).T))), 2] if Pp.shape[1] > 2 else 0.0 for q in xy])
            o["poly"] = np.c_[xy, z].tolist(); log["poly_fixed"] += 1
            rec.update(action="poly_open_close", area0=round(F.area, 1), area1=round(U.area, 1))
            o.setdefault("w7_fix", []).append("m_comb D67: footprint opening/closing 0.5 m (fins/notches < 1 m)")
            log["items"].append(rec); continue
        parts = o.get("parts") or []
        idx = [j for j, p in enumerate(parts) if "center" in p and "size" in p and p.get("shape", "box") == "box" and p.get("role", "body") == "body"
               and p.get("sub") != "window_panel" and abs(np.asarray(p.get("R", np.eye(3)), float)[2, 2]) > 0.98]
        thin = []
        for j in idx:
            Rm, s, c = _box_info(parts[j])
            if min(s[0], s[1]) < TW:
                ax = 0 if s[0] >= s[1] else 1
                ang = math.degrees(math.atan2(Rm[1, ax], Rm[0, ax])) % 180
                thin.append((j, ang, G.footprint(dict(shape="box", c=c, s=s, R=Rm)).buffer(0)))

        rows, seen = [], set()
        for a in range(len(thin)):
            if a in seen:
                continue
            grp = [a]; seen.add(a); q = [a]
            while q:
                x = q.pop()
                for b in range(len(thin)):
                    if b in seen:
                        continue
                    da = abs(thin[x][1] - thin[b][1]); da = min(da, 180 - da)
                    if da <= ROW_ANG and thin[x][2].distance(thin[b][2]) <= ROW_GAP:
                        seen.add(b); grp.append(b); q.append(b)
            if len(grp) >= ROW_MIN:
                rows.append(grp)
        drop = set(); new_parts = []
        for grp in rows:
            js = [thin[g][0] for g in grp]
            Rm0, _, _ = _box_info(parts[js[0]])
            ex, ey = Rm0[:2, 0], Rm0[:2, 1]
            pts = np.vstack([np.asarray(thin[g][2].exterior.coords) for g in grp])
            px, py = pts @ ex, pts @ ey
            zb = min(G.prim_zrange(dict(shape="box", c=np.asarray(parts[j]["center"], float), s=np.abs(np.asarray(parts[j]["size"], float)), R=np.asarray(parts[j].get("R", np.eye(3)), float)))[0] for j in js)
            tops = []; wts = []
            for j in js:
                Rm, s, c = _box_info(parts[j]); tops.append(c[2] + s[2] / 2); wts.append(max(s[0], s[1]))
            o_ = np.argsort(tops); cw = np.cumsum(np.asarray(wts)[o_]); zt = float(np.asarray(tops)[o_][np.searchsorted(cw, 0.5 * cw[-1])])
            cx, cy = 0.5 * (px.min() + px.max()), 0.5 * (py.min() + py.max())
            cxy = ex * cx + ey * cy
            M = dict(parts[js[0]]); M.update(center=[float(cxy[0]), float(cxy[1]), 0.5 * (zb + zt)], size=[float(px.max() - px.min()), float(py.max() - py.min()), float(zt - zb)],
                                            name=str(parts[js[0]].get("name", "part")) + "_comb_merged", w7_merged_from=[parts[j].get("name") for j in js])
            wmax = max(min(np.abs(np.asarray(parts[j]["size"], float))[:2]) for j in js)
            if min(M["size"][0], M["size"][1]) < 2.0 * wmax:
                log["items"].append(dict(rec, action="row_collinear_kept", n=len(js))); continue

            mf = G.footprint(dict(shape="box", c=np.asarray(M["center"]), s=np.asarray(M["size"]), R=np.asarray(M.get("R", np.eye(3)), float))).buffer(0)
            if forb is not None and not forb.is_empty and mf.difference(F.buffer(0.02)).intersection(forb).area > 0.1:
                log["items"].append(dict(rec, action="row_kept_forbidden", n=len(js))); continue
            drop.update(js); new_parts.append(M); log["rows_merged"] += 1; log["slats_merged"] += len(js)
            log["items"].append(dict(rec, action="row_merged", n=len(js), size=[round(v, 2) for v in M["size"]]))

        finreg = F.difference(op)
        tot = F.area
        for j, ang, fp in thin:
            if h["measured"]:
                break
            if j in drop or fp.area <= 0:
                continue
            if fp.intersection(finreg).area >= FIN_IN * fp.area and (tot - fp.area) >= BODY_X * fp.area and not str(parts[j].get("provenance", "")).lower() in ("observed", "measured", "fitted"):
                drop.add(j); log["fins_dropped"] += 1; log["items"].append(dict(rec, action="fin_dropped", part=parts[j].get("name")))
        if drop or new_parts:
            o["parts"] = [p for j, p in enumerate(parts) if j not in drop] + new_parts
            o.setdefault("w7_fix", []).append("m_comb D67: slat rows merged / fins dropped")
            if len(o["parts"]) == 1 and o.get("boxes"):
                bx = [b for b in o["boxes"] if b.get("frame", -1) == -1]
                if len(bx) == 1:
                    bx[0].update(center=list(o["parts"][0]["center"]), size=list(o["parts"][0]["size"]), R=o["parts"][0].get("R", np.eye(3).tolist()))
        else:
            log["items"].append(dict(rec, action="parts_no_slat_row"))
    return S, log

if __name__ == "__main__":
    W.cli("m_comb", detect, fix)

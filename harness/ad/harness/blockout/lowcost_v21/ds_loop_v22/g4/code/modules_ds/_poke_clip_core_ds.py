"""Accepted poke clipping algorithm; only local pure-code dependencies."""
import math
import numpy as np
import _poke_geom_ds as W
import _poke_detect_ds as EP
def _polys(g):
    if g.is_empty:
        return []
    return [g] if g.geom_type == 'Polygon' else [q for q in getattr(g, 'geoms', []) if q.geom_type == 'Polygon']

def simple(g, x0, y0, size, depth=0):
    from shapely.geometry import box
    out = []
    for p in _polys(g):
        if not len(p.interiors):
            out.append(p)
            continue
        if depth >= 3:
            continue
        h = size / 2
        for dx in (0, h):
            for dy in (0, h):
                out += simple(p.intersection(box(x0 + dx, y0 + dy, x0 + dx + h, y0 + dy + h)), x0 + dx, y0 + dy, h, depth + 1)
    return out
def clip(S, only=None):
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    from shapely import STRtree
    objs = S['objects']
    ids = {}
    for k, o in enumerate(objs):
        ids.setdefault(o.get('id'), []).append(k)
    st = [k for k, o in enumerate(objs) if o.get('kind') == 'stuff' and 'poly' in o and (not o.get('height')) and (str(o.get('category', '')).lower() in EP.STREET)]
    sg = []
    for k in st:
        g = Polygon(W.poly3(objs[k])[:, :2])
        sg.append(g if g.is_valid else g.buffer(0))
    tr = STRtree(sg)
    poke_ids = sorted(set((h['a'] for h in EP.detect(S, keep=None)['hits'])))
    if only is not None:
        poke_ids = [p for p in poke_ids if str(p) in only]
    out_add = []
    drop = set()
    nclip = npc = 0
    for pid in poke_ids:
        for k in ids.get(pid, []):
            o = objs[k]
            P = W.poly3(o)
            q = Polygon(P[:, :2])
            q = q if q.is_valid else q.buffer(0)
            near = [sg[i] for i in tr.query(q, predicate='intersects')]
            if not near:
                continue
            try:
                U = unary_union(near)
            except Exception:
                import shapely
                U = unary_union([shapely.set_precision(g, 0.001) for g in near])
            rest = q.difference(U)
            tris, _ = W.earclip(P[:, :2])
            drop.add(k)
            nclip += 1
            x0, y0, x1, y1 = q.bounds
            cell = 2.0
            if rest.geom_type == 'Polygon' and (not len(rest.interiors)):
                pieces = [rest]
            else:
                pieces = []
                for gx in np.arange(math.floor(x0 / cell) * cell, x1, cell):
                    for gy in np.arange(math.floor(y0 / cell) * cell, y1, cell):
                        pieces += simple(rest.intersection(box(gx, gy, gx + cell, gy + cell)), gx, gy, cell)
            for j, pp in enumerate(pieces):
                if pp.area < 0.01:
                    continue
                xy = np.asarray(W.ring_xy(pp), float)
                z = EP.tri_z(P, tris, xy)
                if np.isnan(z).any():
                    nn = np.argmin(((xy[:, None, :] - P[None, :, :2]) ** 2).sum(-1), axis=1)
                    z = np.where(np.isnan(z), P[nn, 2], z)
                pl = W.valid_ring(xy, z)
                if not __import__('_poke_rings_ds').ring_ok(pl, pp):
                    import _poke_rings_ds as GRG

                    def zf(xy_):
                        z_ = EP.tri_z(P, tris, xy_)
                        if np.isnan(z_).any():
                            nn_ = np.argmin(((xy_[:, None, :] - P[None, :, :2]) ** 2).sum(-1), axis=1)
                            z_ = np.where(np.isnan(z_), P[nn_, 2], z_)
                        return z_
                    pls, _nt = GRG.cover_rings(pp, zf)
                    for r_, pl_ in enumerate(pls):
                        p2 = dict(o)
                        p2['id'] = f"{o['id']}_pc{j}g{r_}"
                        p2['poly'] = pl_
                        pv = p2.get('provenance')
                        pv = dict(pv) if isinstance(pv, dict) else {'orig': pv}
                        pv['gm_poke_clip'] = 'cut to the part not under street slabs (D73)'
                        p2['provenance'] = pv
                        out_add.append(p2)
                        npc += 1
                    continue
                p2 = dict(o)
                p2['id'] = f"{o['id']}_pc{j}"
                p2['poly'] = pl
                pv = p2.get('provenance')
                pv = dict(pv) if isinstance(pv, dict) else {'orig': pv}
                pv['gm_poke_clip'] = 'cut to the part not under street slabs (D73)'
                p2['provenance'] = pv
                out_add.append(p2)
                npc += 1
    S['objects'] = [o for k, o in enumerate(objs) if k not in drop] + out_add
    return (nclip, npc)

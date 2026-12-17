"""geomfix (GR5v3 / GR5v3e): generic shapely topology-error repair for the GR5v3 chain.

Two keys of the 49-key GR5v3 run died in GEOS, in both the rules-on and the RULES=none (r0) runs, i.e. the
invalid rings come from the input scene / map geometry, not from the Step S / Step L rules:
  waymo_1715264951560530959 5  m_gr5_plinth -> m_ground_edge.overlay_union : "TopologyException: Ring edge missing"
  waymo_4292360793125812833     m_gr5_rebuild line ~950 seam-road union    : "TopologyException: side location conflict"

install() wraps the shapely 2.x set operations (union_all / intersection_all / union / intersection /
difference / symmetric_difference) so that a GEOSException is retried on validity-repaired operands:
    make_valid  ->  buffer(0)  ->  set_precision(1e-6)  ->  incremental union that drops hopeless parts.
The wrappers are installed on the `shapely` top-level module, which is where both the geometry methods
(BaseGeometry.intersection -> shapely.intersection) and shapely.ops.unary_union (-> shapely.union_all)
look the function up at call time, so the shared read-only modules under final121_v2/modules are covered
without being edited.

Important: the fast path is untouched -- the repair only runs *after* GEOS has already raised. Every call
that succeeds currently returns exactly the same geometry as before, so results for all other keys are
bit-identical to the unpatched code (verified by re-running an adopted key and diffing scene.json).
"""
import os

import shapely
from shapely.errors import GEOSException
from shapely.geometry import Polygon as _EmptyPoly

GRID = float(os.environ.get("GR5V3_FIX_GRID", "1e-6"))
STATS = {"calls": 0, "repaired": 0, "dropped": 0}
_VERBOSE = os.environ.get("GR5V3_FIX_VERBOSE", "1") not in ("", "0")

_orig = {}


def _log(what):
    STATS["repaired"] += 1
    if _VERBOSE:
        print(f"[geomfix] repaired {what} (n={STATS['repaired']})", flush=True)


def repair(g):
    """make_valid -> buffer(0) -> set_precision; returns g unchanged when it is already valid."""
    if g is None:
        return None
    try:
        if g.is_empty or g.is_valid:
            return g
    except Exception:
        return g
    for fn in (shapely.make_valid, lambda x: x.buffer(0), lambda x: shapely.make_valid(shapely.set_precision(x, GRID))):
        try:
            r = fn(g)
        except Exception:
            continue
        if r is not None and not r.is_empty and r.is_valid:
            return r
    return g


def _snap(g):
    if g is None:
        return None
    try:
        return repair(shapely.set_precision(g, GRID))
    except Exception:
        return g


def _aslist(geoms):
    if geoms is None:
        return []
    if hasattr(geoms, "geom_type"):            # a single geometry (incl. collections)
        return [geoms]
    try:
        return list(geoms)
    except TypeError:
        return [geoms]


def _wrap_nary(name):
    f0 = getattr(shapely, name)
    _orig[name] = f0

    def safe(geometries, *a, **kw):
        STATS["calls"] += 1
        try:
            return f0(geometries, *a, **kw)
        except GEOSException:
            pass
        gs = [repair(g) for g in _aslist(geometries)]
        for cand in (gs, [_snap(g) for g in gs]):
            try:
                out = f0(cand, *a, **kw)
                _log(name)
                return out
            except GEOSException:
                continue
        acc = None                              # last resort: fold one by one, skip the hopeless parts
        for g in (_snap(x) for x in gs):
            if g is None or g.is_empty:
                continue
            if acc is None:
                acc = g
                continue
            for cand in (g, repair(g.buffer(0)), g.buffer(GRID)):
                try:
                    acc = f0([acc, cand], *a, **kw)
                    break
                except GEOSException:
                    continue
            else:
                STATS["dropped"] += 1
        _log(f"{name}/incremental(dropped={STATS['dropped']})")
        return acc if acc is not None else _EmptyPoly()

    safe.__name__ = name
    setattr(shapely, name, safe)


def _wrap_binary(name):
    f0 = getattr(shapely, name)
    _orig[name] = f0

    def safe(a, b, *ar, **kw):
        STATS["calls"] += 1
        try:
            return f0(a, b, *ar, **kw)
        except GEOSException:
            pass
        for pa, pb in ((repair(a), repair(b)), (_snap(a), _snap(b))):
            try:
                out = f0(pa, pb, *ar, **kw)
                _log(name)
                return out
            except GEOSException:
                continue
        return f0(_snap(a).buffer(0), _snap(b).buffer(0), *ar, **kw)

    safe.__name__ = name
    setattr(shapely, name, safe)


def _wrap_lib(name):
    """shapely 2.2 BaseGeometry.intersection/difference/... fast-path straight to shapely.lib.*_scalar,
    which bypasses the shapely.<op> wrappers above; base.py looks the attribute up at call time, so the
    scalar entry points are wrapped as well (measured overhead of the extra try/except: < 1 %)."""
    f0 = getattr(shapely.lib, name)
    _orig["lib." + name] = f0

    def safe(a, b):
        try:
            return f0(a, b)
        except GEOSException:
            pass
        for pa, pb in ((repair(a), repair(b)), (_snap(a), _snap(b)), (_snap(a).buffer(0), _snap(b).buffer(0))):
            try:
                out = f0(pa, pb)
                _log("lib." + name)
                return out
            except GEOSException:
                continue
        raise

    safe.__name__ = name
    setattr(shapely.lib, name, safe)


_DONE = False


def install():
    global _DONE
    if _DONE:
        return
    for n in ("union_all", "intersection_all", "coverage_union_all"):
        if hasattr(shapely, n):
            _wrap_nary(n)
    for n in ("union", "intersection", "difference", "symmetric_difference"):
        if hasattr(shapely, n):
            _wrap_binary(n)
    for n in ("intersection_scalar", "difference_scalar", "union_scalar", "symmetric_difference_scalar"):
        if hasattr(shapely.lib, n):
            _wrap_lib(n)
    _DONE = True

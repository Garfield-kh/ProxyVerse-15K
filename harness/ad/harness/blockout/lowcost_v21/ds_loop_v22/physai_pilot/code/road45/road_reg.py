"""road_reg (physai A9): regularize the road polygon in along-road coordinates (s, d).
v4 road = union of camera voting grid, lateral growth strip, and moving-vehicle footprints: grid edges are jagged; the opposite lane has only per-vehicle footprints with gaps between vehicles.
On (s, d) grid (0.5 m x 0.25 m) unfolded from reference line (ego trajectory Gaussian-smoothed 15 m, same as m_road45):
  1. Along s, closing operation CLOSE_S (= lane-direction fill gaps between vehicles);
  2. Opening along d 1 m and along s 2 m (remove small lateral teeth/thin strips);
  3. Along s, median MED_S (straighten curb; same 15 m median as grow_strip2); fill holes;
  4. Back to world coordinates (grid outline mapped by xy = ref(s) + d*n(s), 0.3 m simplification); compared with original road, applies only within |d| <= D_MAX; outside remains unchanged.
CLOSE_S takes physai gold lane vehicle spacing: use --calib to check IoU before/after regularization on gold; gold road should remain mostly unchanged (IoU >= 0.95)."""
import numpy as np, cv2
from scipy.ndimage import binary_closing, binary_opening, median_filter, binary_fill_holes
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely import contains_xy
DS, DD, D_MAX = 0.5, 0.25, 40.0

def regularize(R, ref, close_s=20.0, med_s=15.0):
    if R is None or R.is_empty: return R, {}
    xy, nrm = ref["xy"], ref["nrm"]; dd = np.arange(-D_MAX, D_MAX + 1e-6, DD)
    P = xy[:, None, :] + dd[None, :, None] * nrm[:, None, :]
    I = contains_xy(R, P[..., 0], P[..., 1])
    I0 = I.copy()
    I = binary_closing(I, structure=np.ones((int(close_s / DS) + 1, 1), bool), border_value=0)
    I = binary_opening(I, structure=np.ones((1, int(1.0 / DD) + 1), bool)); I = binary_opening(I, structure=np.ones((int(2.0 / DS) + 1, 1), bool))
    I = median_filter(I.astype(np.uint8), size=(int(med_s / DS) | 1, 1), mode="nearest").astype(bool)
    I = binary_fill_holes(I)
    cs, _ = cv2.findContours(I.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in cs:
        c = c[:, 0, :]                         # (col=d index, row=s index)
        if len(c) < 4: continue
        r = np.clip(c[:, 1], 0, len(xy) - 1); d = dd[np.clip(c[:, 0], 0, len(dd) - 1)]
        W = xy[r] + d[:, None] * nrm[r]
        g = Polygon(W).buffer(0)
        if not g.is_empty and g.area > 1.0: polys.append(g)
    reg = unary_union(polys).simplify(0.3).buffer(0) if polys else R
    # side roads / junction mouths removed by the along-s median are put back if they are wider than 3 m (opening r 1.5 m) and >= 20 m2;
    # what stays removed are the narrow teeth
    ex = R.difference(reg).buffer(-1.5, join_style="mitre").buffer(1.5, join_style="mitre")
    ex = [g for g in getattr(ex, "geoms", [ex]) if g.geom_type == "Polygon" and g.area >= 20.0]
    if ex: reg = unary_union([reg] + ex).buffer(0.3, join_style="mitre").buffer(-0.3, join_style="mitre").simplify(0.3).buffer(0)
    # outside the (s, d) band the original road is kept as is
    band = unary_union([Polygon(np.r_[xy + D_MAX * nrm, (xy - D_MAX * nrm)[::-1]]).buffer(0)])
    out = unary_union([reg.intersection(band), R.difference(band)]).buffer(0)
    info = dict(cells_before=int(I0.sum()), cells_after=int(I.sum()), m2_before=round(R.area, 1), m2_after=round(out.area, 1),
                iou=round(R.intersection(out).area / max(R.union(out).area, 1e-6), 3))
    return out, info

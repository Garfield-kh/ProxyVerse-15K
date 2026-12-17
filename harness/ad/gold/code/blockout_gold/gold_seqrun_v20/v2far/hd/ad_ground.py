"""(ground + tree rules): AD items (g) ground quality and (t) trees added to ad_check2.ADCheck in-process, the
same way ad_flat.py adds (f) (ad_check2.py itself unchanged). blk ad / blk metrics AD line / ad_eval. Measure only.
  (g) ground_quality.py (far_slope draft) on the scene with the checker's LiDAR ground G:
      g1 far road (> 30 m from the camera path): road area deviating from the extrapolated near-road plane by more than
         max(1 m, 3 % of the distance) where no LiDAR ground supports it (Waymo semantic ground) / anywhere (nuScenes proxy) <= 100 m^2
      g2 sidewalk flatness, all distances: area > 3 cm off its 2 m local plane <= 5 %, 10 m tiles failing that (> 30 % bad) <= 2
      g3 outline raggedness (perimeter / Douglas-Peucker 0.25 m perimeter) of sidewalk and curb polys <= 1.05 each
      N/A (not FAIL): g1 when the scene has no road map reference (no official map lines and at most one road reference polygon);
      g2 / g3 when it has no sidewalk reference (no sidewalk reference polygon, or Waymo LiDAR shows no sidewalk) or builds no
      sidewalk / curb; and all of (g) for the scenes the checker named on (no map and no sidewalk reference): NA_KEYS.
  (t) tree_check.py: one trunk + one ell / cone crown per tree object, no floating, crown over the trunk (see that file).
  (a) sidewalk part, new rule (fix_all_v21): the reference sidewalk is the structure layer's rasterised map walkway /
      LiDAR-seg sidewalk whose outer edge waves by 1-3 m, so the plain IoU punished straight, correctly placed sidewalks. Now a 1 m error
      band: tolerant IoU = TP / (TP + FP + FN), a built sidewalk cell is TP if a reference sidewalk cell lies within 1 m, a reference cell
      is missed (FN) only if no built sidewalk cell lies within 1 m (same roi, same 0.25 m raster, same threshold 0.75). The old plain IoU
      is kept as sidewalk_iou (reference column, pass_a_old). Calibration: blockout/gold_seqrun_v20/fix_all_v21/PROGRESS.md.
  import ad_check2 as A; import ad_flat, ad_ground; ad_flat.install(A); ad_ground.install(A)"""
import os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ground_quality as GQ
import tree_check as TC

NA_KEYS = ("waymo_1988987616835805847_3500_000_3520_000", "waymo_17344036177686610008_7852_160_7872_160",
           "waymo_17642771458376274038_2080_000_2100_000", "waymo_1306458236359471795_2524_330_2544_330")
SIDE_TOL_M = 1.0
TH = dict(far_unsup_m2=100.0, side_bump=0.05, side_bad_tiles=2, ragged=1.05)
P = os.environ["V2B_PROJ"]


def _side_seg_pts(key):
    if not key or not key.startswith("waymo"):
        return None
    try:
        z = np.load(f"{P}/blockout/gold_seqrun_v20/v2far/_staging/{key}/materials/points.npz")["lidar_seg"]
        return int((z == 22).sum())
    except Exception:
        return None


def ground_items(ref, G, sc, side_pts=None):
    key = ref.get("key", ""); surf = ref.get("surfaces") or []
    n_side_ref = sum(1 for s in surf if s.get("cls") == "sidewalk"); n_road_ref = sum(1 for s in surf if s.get("cls") == "road")
    seg = "lidar_seg" in str(ref.get("ground_source", ""))
    out = dict(na_reason=None)
    if key in NA_KEYS:
        out.update(g1=None, g2=None, g3=None, na_reason="no map / sidewalk reference"); return out, "N/A", None
    q = GQ.check(sc, G, seg_ground=seg)
    if q.get("err"):
        out.update(g1=None, g2=None, g3=None, na_reason=q["err"]); return out, "N/A", q
    # g1 far road
    if len(ref.get("map_lines") or []) == 0 and n_road_ref <= 1:
        out["g1"] = None; out["g1_na"] = "no road map reference"
    else:
        m2 = sum((q["road"].get(b) or {}).get(k, 0) or 0 for b in ("30-80", "80-inf") for k in ("gross_unsup_up_m2", "gross_unsup_dn_m2"))
        out["far_unsup_m2"] = m2; out["g1"] = m2 <= TH["far_unsup_m2"]
    # g2 / g3 sidewalk
    no_side = n_side_ref == 0 or (side_pts is not None and side_pts == 0)
    S = q.get("side") or {}
    area = sum((v.get("area") or 0) for v in S.values() if v.get("s_bump") is not None)
    if no_side or area <= 0:
        out["g2"] = None; out["g2_na"] = "no sidewalk reference" if no_side else "no sidewalk built"
    else:
        bump = sum(v["s_bump"] * v["area"] for v in S.values() if v.get("s_bump") is not None) / area
        bad = sum(v.get("bad_tiles", 0) for v in S.values())
        out.update(side_bump=round(bump, 4), side_bad_tiles=int(bad), g2=bool(bump <= TH["side_bump"] and bad <= TH["side_bad_tiles"]))
    rs, rc = q["side_outline"].get("ragged"), q["curb_outline"].get("ragged")
    if no_side or (rs is None and rc is None):
        out["g3"] = None; out["g3_na"] = "no sidewalk reference" if no_side else "no sidewalk / curb polys"
    else:
        out.update(ragged_side=rs, ragged_curb=rc, g3=bool(all(r is None or r <= TH["ragged"] for r in (rs, rc))))
    vals = [out[k] for k in ("g1", "g2", "g3") if out[k] is not None]
    return out, ("N/A" if not vals else ("PASS" if all(vals) else "FAIL")), q


def side_tol_iou(ad, cl, w=None):
    """tolerant sidewalk IoU with a w m error band (see doc); None when there is no reference sidewalk in the roi"""
    w = SIDE_TOL_M if w is None else w; RES = 0.25
    B = (ad.rcls == 2); Am = (cl == 2); roi = ad.roi
    if not (B & roi).any():
        return None
    dB = cv2.distanceTransform((~B).astype(np.uint8), cv2.DIST_L2, 5) * RES
    dA = cv2.distanceTransform((~Am).astype(np.uint8), cv2.DIST_L2, 5) * RES
    tp = int((Am & (dB <= w) & roi).sum()); fp = int((Am & (dB > w) & roi).sum()); fn = int((B & (dA > w) & roi).sum())
    return float(tp / max(tp + fp + fn, 1))


def install(A):
    C = A.ADCheck
    if getattr(C, "_ground_patch", False):
        return
    c0, t0, l0, r0 = C.check, C.text, C.line, C.raster

    def raster(self, sc):
        out = r0(self, sc); self._last_cl = out[1]; return out

    def check(self, sc, n_init_poles=None, image=False):
        r, img = c0(self, sc, n_init_poles, image)
        # (a) sidewalk with the 1 m error band (old plain IoU kept as sidewalk_iou / pass_a_old)
        TH0 = self.th
        r["pass_a_old"] = bool(r["road_iou"] >= TH0["road_iou"] and r["sidewalk_iou"] >= TH0["sidewalk_iou"])
        try:
            r["sidewalk_iou_tol"] = side_tol_iou(self, self._last_cl)
        except Exception as e:
            r["sidewalk_iou_tol"] = None; r["sidewalk_tol_err"] = f"{type(e).__name__}: {str(e)[:150]}"
        st_ = r["sidewalk_iou_tol"] if r["sidewalk_iou_tol"] is not None else r["sidewalk_iou"]
        r["pass"]["a"] = bool(r["road_iou"] >= TH0["road_iou"] and st_ >= TH0["sidewalk_iou"])
        try:
            if not hasattr(self, "_side_pts"):
                self._side_pts = _side_seg_pts(self.ref.get("key", ""))
            g, st, _ = ground_items(self.ref, self.G, sc, self._side_pts)
        except Exception as e:
            g, st = dict(err=f"{type(e).__name__}: {str(e)[:150]}"), "FAIL"
        r["gq"] = g; r["gq_status"] = st
        # no sidewalk reference (or a user-named N/A scene): the sidewalk parts of (a) sidewalk IoU and (c) sidewalk median are N/A
        surf = self.ref.get("surfaces") or []; key = self.ref.get("key", "")
        if key in NA_KEYS or not any(s_.get("cls") == "sidewalk" for s_ in surf) or self._side_pts == 0:
            TH0 = self.th
            r["na_side"] = "no map / sidewalk reference" if key in NA_KEYS else "no sidewalk reference"
            r["pass"]["a"] = bool(r["road_iou"] >= TH0["road_iou"])
            r["pass"]["c"] = bool(r["gnd_p50"] <= TH0["gnd_p50"] and r["gnd_p90"] <= TH0["gnd_p90"])
        try:
            t = TC.check(sc, self.G)
        except Exception as e:
            t = dict(pass_=False, line=f"t trees check failed ({type(e).__name__}: {str(e)[:150]})")
        r["tree"] = t
        if st != "N/A":
            r["pass"]["g"] = st == "PASS"
        r["pass"]["t"] = bool(t["pass_"]); r["all_pass"] = all(r["pass"].values())
        return r, img

    def text(self, r):
        t = t0(self, r).splitlines(); g = r.get("gq") or {}
        if r.get("sidewalk_iou_tol") is not None:      # (a) line: the judged value is the 1 m band IoU, the plain IoU is shown for reference
            import re as _re
            t = [_re.sub(r"sidewalk IoU [0-9.]+ \(>= ([0-9.]+)\)", lambda m_: f"sidewalk IoU (1 m band) {r['sidewalk_iou_tol']:.3f} (>= {m_.group(1)}) [plain IoU {r['sidewalk_iou']:.3f}, old rule {'PASS' if r.get('pass_a_old') else 'FAIL'}]", l_)
                 if l_.startswith("AD (a) surfaces") else l_ for l_ in t]

        def f(k):
            if g.get(k) is None:
                return "N/A (" + str(g.get(k + "_na") or g.get("na_reason")) + ")"
            return "PASS" if g[k] else "FAIL"
        sb = f"{100 * g['side_bump']:.1f} %" if g.get("side_bump") is not None else "n/a"
        ln = (f"AD (g) ground quality (all distances): far road deviating from the extended near-road plane without LiDAR support "
              f"{g.get('far_unsup_m2', 'n/a')} m^2 (<= {TH['far_unsup_m2']:.0f}) {f('g1')}; sidewalk area > 3 cm off its 2 m plane {sb} (<= 5 %), "
              f"bad 10 m tiles {g.get('side_bad_tiles', 'n/a')} (<= 2) {f('g2')}; outline raggedness sidewalk {g.get('ragged_side', 'n/a')} "
              f"curb {g.get('ragged_curb', 'n/a')} (<= {TH['ragged']}) {f('g3')}  -> {r.get('gq_status', 'n/a')}" + (f"  [{g['err']}]" if g.get("err") else ""))
        if r.get("sidewalk_iou_tol") is not None:
            ln += (f"\nAD (a) sidewalk judged with a {SIDE_TOL_M:.0f} m error band: tolerant IoU {r['sidewalk_iou_tol']:.2f} (>= {self.th['sidewalk_iou']}); "
                   f"plain IoU {r['sidewalk_iou']:.2f} = old rule, reference only (old (a) {'PASS' if r.get('pass_a_old') else 'FAIL'})")
        if r.get("na_side"):
            ln += f"\nAD (a) / (c) sidewalk parts (sidewalk IoU, sidewalk-area median): N/A ({r['na_side']}); (a) and (c) judged on the road IoU / p50 / p90 only"
        lt = "AD (t) trees: " + (r.get("tree") or {}).get("line", "n/a")
        i = next((k for k, l in enumerate(t) if l.startswith("AD all:")), len(t))
        t[i:i] = ln.split("\n") + [lt]
        t[-1] = f"AD all: {'PASS' if r['all_pass'] else 'FAIL'}"
        return "\n".join(t)

    def line(self, r):
        s_ = l0(self, r)
        if r.get("sidewalk_iou_tol") is not None:
            s_ = s_.replace("sideIoU ", f"sideIoU(1m) {r['sidewalk_iou_tol']:.2f} plain ", 1)
        return s_

    C.check, C.text, C.line, C.raster, C._ground_patch = check, text, line, raster, True

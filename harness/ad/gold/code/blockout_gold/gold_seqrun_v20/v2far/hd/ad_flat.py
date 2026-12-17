"""batch30_v20: AD item (f) carriageway flatness (road_flat.py) added to ad_check2.ADCheck in-process (v2far tool server + batch30 evals
only; ad_check2.py itself unchanged). check() gets flat_* fields + pass["f"] (all_pass includes it), text() one more line, line() the
f:PASS/FAIL token. LiDAR ground = the checker's own G (the AD reference ground.npz), camera path = the scene's frames.
  import ad_check2 as A; import ad_flat; ad_flat.install(A)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import road_flat as RF


def install(A):
    C = A.ADCheck
    if getattr(C, "_flat_patch", False):
        return
    c0, t0 = C.check, C.text

    def check(self, sc, n_init_poles=None, image=False):
        r, img = c0(self, sc, n_init_poles, image)
        try:
            f = RF.check(None, sc, ground=getattr(self, "G", None), tri_jumps=False)
        except Exception as e:
            f = dict(pass_=False, line=f"f road surface flatness check failed ({type(e).__name__}: {str(e)[:150]})")
        r.update(flat_bump_frac=f.get("bump_frac"), flat_bump_p95_cm=f.get("bump_p95_cm"), flat_nrm_frac=f.get("nrm_frac_flat"),
                 flat_nrm_p95_deg=f.get("nrm_p95_deg"), flat_lidar_p95_cm=f.get("lidar_bump_p95_cm"), flat_road_m2=f.get("road_area_m2"))
        r["pass"]["f"] = bool(f["pass_"]); r["all_pass"] = all(r["pass"].values())
        return r, img

    def text(self, r):
        t = t0(self, r).splitlines()
        g = lambda x, s=1: "n/a" if x is None else f"{x * s:.1f}"
        ln = (f"AD (f) road flatness  carriageway within 30 m of the camera path ({r.get('flat_road_m2')} m^2): area more than 3 cm off the local "
              f"5 m plane {g(r.get('flat_bump_frac'), 100)} % (<= 5 %, p95 {g(r.get('flat_bump_p95_cm'))} cm); where the LiDAR ground shows no slope "
              f"change, 5 m steps whose normal turns > 2 deg {g(r.get('flat_nrm_frac'), 100)} % (<= 5 %)  [LiDAR ground itself: p95 "
              f"{g(r.get('flat_lidar_p95_cm'))} cm = sensor noise, do not follow it]  -> {'PASS' if r['pass'].get('f') else 'FAIL'}")
        i = next((k for k, l in enumerate(t) if l.startswith("AD all:")), len(t))
        t.insert(i, ln)
        if i < len(t) - 1:
            t[-1] = f"AD all: {'PASS' if r['all_pass'] else 'FAIL'}"
        return "\n".join(t)

    C.check, C.text, C._flat_patch = check, text, True

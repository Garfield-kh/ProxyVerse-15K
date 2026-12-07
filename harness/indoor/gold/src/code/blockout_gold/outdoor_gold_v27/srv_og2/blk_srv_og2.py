

import os, sys, json, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
FV = HERE
_spec = importlib.util.spec_from_file_location("regression_check_v16", f"{FV}/regression_check_og2.py")
RC16 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(RC16)
import o6_check as OC
OC.RC = RC16
for _k, _v in {"R03b": "facade-entity parts: fragments + facade minimum sizes", "R11b": "facade-entity parts without a role",
               "R19": "facade relief coverage (report)"}.items():
    OC.SHORT[_k] = _v
FACADE_DS = ("spatialvid", "dl3dv", "oxspires")

class FV4Check(OC.O6Check):
    def __init__(self, staging, ds):
        super().__init__(staging, ds)
        if ds in FACADE_DS:
            self.hard = list(self.hard) + ["R03b", "R11b"]
        self.th = dict(RC16.TH, hard=self.hard, warn=OC.WARN + ["R19"])

    def _run(self, sc):
        res = super()._run(sc); self._last = res; return res

    def check(self, sc, image=False):
        r, img = super().check(sc, image)
        c19 = (self._last.get("checks") or {}).get("R19") or {}
        if "R19" in r["items"]:
            r["items"]["R19"]["walls"] = c19.get("walls"); r["items"]["R19"]["unsupported"] = c19.get("unsupported")
        for k in ("R03b", "R11b"):
            if k in r["items"]:
                r["items"][k]["violators"] = ((self._last["checks"].get(k) or {}).get("violators") or [])[:20]
        return r, img

    def text(self, r):
        t = super().text(r)
        v = r["items"].get("R19") or {}
        L = [f"R19 [info] facade relief coverage (report only, rule 6i): {(v.get('status') or 'na').upper()}  value {json.dumps(v.get('value'), ensure_ascii=False)}"]
        if v.get("note"):
            L.append(f"      ({v['note']})")
        ws = [w for w in (v.get("walls") or []) if w.get("relief_m2", 0) > 0][:10]
        for w in ws:
            L.append(f"   wall of {w['id']} edge {w['edge']} a={w['a_scene']} b={w['b_scene']} (scene units) len {w['length_m']} m pts {w['n_pts']}: "
                     f"relief {w['relief_m2']} m2, built {w['built_m2']} m2, coverage {w['coverage']}{'' if w['judged'] else ' (< 2 m2, not judged)'}")
            for q in w.get("unbuilt") or []:
                L.append(f"      unbuilt {q['kind']} depth {q['depth_m']} m area {q['area_m2']} m2 along-wall {q['u_m']} m height {q['z_m']} m centre {q['center_scene']}")
        for u in (v.get("unsupported") or [])[:10]:
            L.append(f"   no depth support: {u.get('id')} part {u.get('part')} role {u.get('role')} check {u.get('check')} relief {u.get('relief_m')} m pts {u.get('n_pts')}")
        L.append("   (凸出 = bump in front of the wall's main plane, 凹进 = recess behind it; candidates only: confirm in the photos before building)")
        return t + "\n" + "\n".join(L)

OC.O6Check = FV4Check
import blk_srv_initx as X
S = X.S

if __name__ == "__main__":
    S.main()

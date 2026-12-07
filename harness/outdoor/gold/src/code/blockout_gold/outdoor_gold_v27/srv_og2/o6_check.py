

import json, os, sys, tempfile, time
import numpy as np, cv2

P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/blockout_gold/regression_v22")
try:
    import regression_check as RC
except ImportError:
    RC = None

HARD = {"dronescapes": ["R03", "R05", "R06", "R07", "R08", "R10", "R11", "R14", "R15", "R16"],
        "spatialvid": ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "R10", "R11", "R14", "R15", "R16"],
        "dl3dv": ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "R10", "R11", "R14", "R15", "R16"]}
WARN = ["R17", "R13"]
SHORT = {"R01": "people float/sink (per frame)", "R02": "people inside solids", "R03": "fragments", "R04": "far ground lifted",
         "R05": "elevated / stacked ground pieces", "R06": "paved ground / floor flatness (5 m)", "R07": "sidewalk flatness (2 m)",
         "R08": "ground boundary staircase / zigzag", "R10": "tree shape (6h)", "R11": "anonymous solid fill", "R13": "pose-jump frames",
         "R14": "default orientation (axis-aligned share)", "R15": "facade strips / floating plates", "R16": "unattached overhead plates",
         "R17": "building envelope fills courtyards (warn)"}

class O6Check:
    def __init__(self, staging, ds):
        self.st = staging; self.ds = ds; self.hard = HARD[ds]; self.th = dict(RC.TH, hard=self.hard, warn=WARN); self.r0 = None; self.secs0 = None

    def set_init(self, sc0):
        t = time.time(); self.r0 = self.check(sc0)[0]; self.secs0 = time.time() - t

    def _run(self, sc):
        fd, p = tempfile.mkstemp(suffix=".json", prefix="o6chk_", dir="/tmp"); os.close(fd)
        try:
            json.dump(sc, open(p, "w"))
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                res = RC.run_one(p, pack=self.st, dataset=self.ds)
        finally:
            os.remove(p)
        return res

    def check(self, sc, image=False):
        res = self._run(sc); ch = res["checks"]; p = {}
        for k in self.hard:
            st = ch.get(k, {}).get("status", "na")
            p[k] = st in ("pass", "na", "warn")
        r = dict(pass_=None, pass_items=p, all_pass=all(p.values()),
                 items={k: dict(status=v.get("status"), value=v.get("value"), threshold=v.get("threshold"), n_viol=v.get("n_viol"),
                                violators=(v.get("violators") or [])[:12], note=v.get("note")) for k, v in ch.items()},
                 n_objects=res.get("n_objects"), secs=res.get("secs"))
        r["pass"] = p; r.pop("pass_", None)
        img = self.topview(sc, r) if image else None
        return r, img

    def topview(self, sc, r):

        S = RC.Scene.__new__(RC.Scene)
        fd, pth = tempfile.mkstemp(suffix=".json", dir="/tmp"); os.close(fd); json.dump(sc, open(pth, "w"))
        try:
            S.__init__(pth, self.ds)
        finally:
            os.remove(pth)
        XY = []
        for o in S.objects:
            if "poly" in o:
                XY.append(o["poly"][:, :2])
            for b in o.get("boxes") or []:
                XY.append(np.asarray(b["center"])[None, :2])
        cam = S.cam[:, :2] if len(S.cam) else np.zeros((1, 2))
        allp = np.concatenate(XY + [cam]) if XY else cam
        lo, hi = np.percentile(allp, 0.5, 0), np.percentile(allp, 99.5, 0); lo -= 2; hi += 2
        s = 1100 / max(1e-6, float(max(hi - lo))); W, H = (np.ceil((hi - lo) * s) + 1).astype(int)
        im = np.full((H + 30, W, 3), 250, np.uint8)
        px = lambda Y: np.c_[(Y[:, 0] - lo[0]) * s, (hi[1] - Y[:, 1]) * s + 30].astype(np.int32)
        for t in S.gT:
            cv2.fillPoly(im, [px(t[:, :2])], (215, 215, 215))
        bad = {}
        for k, v in r["items"].items():
            if v["status"] == "fail" and k in self.hard:
                for vid in v.get("violators") or []:
                    bad.setdefault(str(vid if not isinstance(vid, dict) else vid.get("id")), k)
        for o in S.objects:
            c = RC.cat_of(o); oid = str(o.get("id"))
            col = (60, 160, 60) if any(w in c for w in ("tree", "vegetation", "palm", "shrub", "bush")) else (120, 120, 120)
            if oid in bad:
                col = (0, 0, 230)
            if "poly" in o and float(o.get("height", 0) or 0) >= 0.05 and not RC.is_ground_cat(c):
                cv2.polylines(im, [px(o["poly"][:, :2])], True, col, 1)
            elif "poly" in o and oid in bad:
                cv2.polylines(im, [px(o["poly"][:, :2])], True, col, 2)
            for b in (o.get("boxes") or [])[:1]:
                cn = RC.box_corners(np.asarray(b["center"]), np.asarray(b["R"]), np.asarray(b["size"]))[:4, :2]
                cv2.polylines(im, [px(cn)], True, col, 2 if oid in bad else 1)
            if oid in bad:
                q = px((o["poly"][:, :2].mean(0) if "poly" in o else np.asarray(o["boxes"][0]["center"])[:2])[None])[0]
                cv2.putText(im, f"{bad[oid]}:{oid}"[:28], (int(q[0]) + 3, int(q[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 200), 1, cv2.LINE_AA)
        cv2.polylines(im, [px(cam)], False, (200, 120, 0), 2)
        cv2.putText(im, "grey fill = ground | dark grey = solids | green = trees | blue line = camera path | red = violators of FAILED items (item:id)",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
        return im

    def line(self, r):
        return "OC: " + " ".join(f"{k}:{'PASS' if v else 'FAIL'}" for k, v in r["pass"].items()) + f" | all {'PASS' if r['all_pass'] else 'FAIL'}"

    def text(self, r):
        L = []
        for k in self.hard + [w for w in WARN if w in r["items"]]:
            v = r["items"].get(k) or {}
            val = json.dumps(v.get("value"), ensure_ascii=False, default=str)
            if len(val) > 260:
                val = val[:260] + "..."
            tag = "HARD" if k in self.hard else "info"
            st = (v.get("status") or "na").upper()
            L.append(f"{k} [{tag}] {SHORT.get(k, '')}: {st}  value {val}" + (f"  violators {v.get('violators')[:8]}" if v.get("violators") and st == "FAIL" else "")
                     + (f"  ({v.get('note')})" if v.get("note") and st in ("NA", "ERROR", "WARN") else ""))
            if st in ("FAIL", "WARN") and v.get("threshold"):
                L.append(f"      threshold: {v['threshold']}")
        L.append(f"OC all (hard items): {'PASS' if r['all_pass'] else 'FAIL'}")
        return "\n".join(L)

LEGEND = ("blk ad = the regression checklist (R-items, thresholds in metres; relative-scale scenes are converted with "
          "scene_auto.json scale_ref.metres_per_unit). Image: top view, red = objects named by a FAILED item.")

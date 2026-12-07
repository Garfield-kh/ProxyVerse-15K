

import numpy as np

import hg_core as C

LOCAL_ABS, LOCAL_REL = 0.003, 0.03
GLOBAL_TOL_C, GLOBAL_TOL_ABSREL = 0.0003, 0.002
HOLE_ABS, HOLE_RATIO = 0.0002, 0.25
import os as _os
if _os.environ.get("HG_LEGACY_V3"):
    HOLE_ABS, HOLE_RATIO = 1.0, 1.0
MIN_LOCAL_EV, MIN_FRAMES = 200, 2

class Referee:
    def __init__(self, ad, sc, frames, scale=0.25, nproc=16):
        self.ad, self.frames, self.scale, self.nproc = ad, list(frames), scale, nproc
        self.sc = sc
        self.passes = C.render_passes(sc, self.frames, scale, nproc=nproc, tag="ref0")
        self.fs = {f: C.frame_stats(*self.passes[f], self._gd(f)) for f in self.frames}

    def _gd(self, f):
        d = self.passes[f][0]
        return self.ad.gt_depth(f, d.shape[1], d.shape[0])

    def total(self, fs=None):
        return sum((fs or self.fs).values())

    def evaluate(self, sc_new, touched, region, render_only_if_needed=False):
        ids_b = {i + 1 for i, o in enumerate(self.sc["objects"]) if str(o["id"]) in touched}
        ids_a = {i + 1 for i, o in enumerate(sc_new["objects"]) if str(o["id"]) in touched}
        boxes = [C.obj_aabb(o) for o in self.sc["objects"] if str(o["id"]) in touched] +\
                [C.obj_aabb(o) for o in sc_new["objects"] if str(o["id"]) in touched]
        rlo, rhi = np.array(region["aabb"][0]), np.array(region["aabb"][1])
        lo = np.min([b[0] for b in boxes] + [rlo], 0); hi = np.max([b[1] for b in boxes] + [rhi], 0)
        aff = C.visible_frames(self.sc, self.frames, lo, hi, self.scale)
        if not aff:
            return dict(accept=False, reason="no held-out referee frame sees the edit", n_frames=0), {}
        newp = C.render_passes(sc_new, aff, self.scale, nproc=self.nproc, tag="cand")
        loc_b = np.zeros(5); loc_a = np.zeros(5)
        fs_new = dict(self.fs)
        for f in aff:
            gd = self._gd(f)
            db, ib = self.passes[f]; da, ia = newp[f]
            fs_new[f] = C.frame_stats(da, ia, gd)
            ev = gd > 0.1
            Xw, v, u = C.unproject(gd, sc_new["frames"][f], self.scale, ev)
            m = np.zeros_like(ev)
            inreg = C.in_aabb(Xw, rlo, rhi, 0.15)
            for b in boxes:
                inreg |= C.in_aabb(Xw, b[0], b[1], 0.05)
            m[v[inreg], u[inreg]] = True
            m |= np.isin(ib, list(ids_b)) | np.isin(ia, list(ids_a))
            loc_b += C.frame_stats(db, ib, gd, m); loc_a += C.frame_stats(da, ia, gd, m)
        gb, ga = C.summarize(self.total()), C.summarize(self.total(fs_new))
        lb, la = C.summarize(loc_b), C.summarize(loc_a)
        need = max(LOCAL_ABS, LOCAL_REL * lb["err_c"])
        reasons = []
        if lb["n_ev"] < MIN_LOCAL_EV or len(aff) < MIN_FRAMES:
            reasons.append(f"insufficient held-out sensor coverage ({lb['n_ev']} px in {len(aff)} frames; need >= {MIN_LOCAL_EV} px, {MIN_FRAMES} frames)")
        if lb["err_c"] - la["err_c"] < need:
            reasons.append(f"local err_c {lb['err_c']:.4f}->{la['err_c']:.4f} (need -{need:.4f})")
        if ga["err_c"] > gb["err_c"] + GLOBAL_TOL_C:
            reasons.append(f"global err_c worse {gb['err_c']:.4f}->{ga['err_c']:.4f}")
        if ga["absrel"] > gb["absrel"] + GLOBAL_TOL_ABSREL:
            reasons.append(f"global AbsRel worse {gb['absrel']:.4f}->{ga['absrel']:.4f}")
        hole_tol = max(HOLE_ABS, HOLE_RATIO * max(gb["err_c"] - ga["err_c"], 0))
        if ga["hole"] > gb["hole"] + hole_tol:
            reasons.append(f"global hole worse {gb['hole']:.4f}->{ga['hole']:.4f} (tol {hole_tol:.4f})")
        res = dict(accept=not reasons, reason="; ".join(reasons) or "improves local, global within tolerance",
                   n_frames=len(aff), local_before=lb, local_after=la, global_before=gb, global_after=ga)
        return res, dict(passes=newp, fs=fs_new)

    def choose(self, sc_cands):

        out = {}
        for key, sc_new, touched, region in sc_cands:
            out[key] = self.evaluate(sc_new, touched, region)
        ok = [(k, r) for k, (r, _) in out.items() if r["accept"]]
        if not ok:
            return None, out
        best = max(ok, key=lambda kr: kr[1]["global_before"]["err_c"] - kr[1]["global_after"]["err_c"])[0]
        return best, out

    def commit(self, sc_new, cand):

        old_ids = [str(o["id"]) for o in self.sc["objects"]]
        new_ids = {str(o["id"]): i + 1 for i, o in enumerate(sc_new["objects"])}
        if len(new_ids) != len(sc_new["objects"]):
            raise ValueError("duplicate object IDs in candidate scene")
        lut = np.array([0] + [new_ids.get(oid, 0) for oid in old_ids])
        for f, (dep, idx) in list(self.passes.items()):
            if f not in cand["passes"]:
                self.passes[f] = (dep, lut[idx].astype(idx.dtype))
        self.sc = sc_new
        for f, p in cand["passes"].items():
            self.passes[f] = p
        self.fs = cand["fs"]

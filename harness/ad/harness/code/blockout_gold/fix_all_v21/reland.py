#!/usr/bin/env python
"""fix_all_v21 item 3: people re-landed on the new ground, height only: every frame of every person (category person /
pedestrian, kind dynamic box people and kind human posed people) is moved vertically so its lowest point touches the topmost GROUND
surface (road / sidewalk / curb / terrain / crosswalk ..., gf_common.GROUND_CATS) under it; x / y, rotation, size, joints relative to
each other are not changed.
  lowest point : box frames = box bottom (centre z - |R_z| . size / 2; the lparts envelope glyph is local to the box);
                 posed frames (joints) = lowest point of the rendered skeleton (gpu_render.posed_person_parts boxes / head sphere, exact)
  ground under : xy of the box centre (box frames) / of the lowest skeleton part (posed frames); topmost ground polygon plane there
  support      : the ground polygon plane under it (topmost; where several ground levels lie under one xy -- overpass deck over a
                 street -- the level nearest to the person); if a static solid (box object / raised polygon: platform, stairs, planter)
                 has its top between that ground and (current lowest point + 0.3 m) at the same xy, the person stands on that top instead
  not moved    : no ground polygon under it (outside the built ground footprint) -> logged. Every other frame is snapped, however
                 large the shift (no cap; v1's 0.5 m cap was dropped: it left far people floating where the ground moved); shifts
                 > 0.5 m are listed in the report
  --measure    : only measure (bottom - ground per person-frame) on a scene, no output.
  python reland.py --in IN --out OUT --report REP [--poses-in DIR] | --measure IN"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/common/scripts'))
import gpu_render as GR
GROUND_CATS = ("road", "drivable_area", "lane", "sidewalk", "walkway", "curb", "terrain", "grass", "ground", "parking", "carpark",
               "path", "crosswalk", "marking", "ped_crossing", "road_marking", "driveway")
BIG = 0.5          # report only
STEP_UP = 0.3      # a solid top at most this far above the current lowest point can be what the person stands on
FLOAT, SINK = 0.15, 0.10        # people_check / pose_v2 physical thresholds (report only)


def is_person(o):
    c = str(o.get("category", "")).lower()
    return ("person" in c or "pedestrian" in c) and "boxes" in o


def _pip(x, y, q):
    X, Y = q[:, 0], q[:, 1]; Xn, Yn = np.roll(X, -1), np.roll(Y, -1)
    c = ((Y > y) != (Yn > y)) & (x < (Xn - X) * (y - Y) / np.where(Yn - Y == 0, 1e-12, Yn - Y) + X)
    return bool(c.sum() % 2)


class Ground:
    """topmost ground polygon plane under a point (numpy only: bbox prefilter + even-odd point-in-polygon)"""
    def __init__(self, sc):
        self.Q, self.B = [], []
        for o in sc["objects"]:
            c = str(o.get("category", "")).lower()
            if "poly" in o and any(c == g or c.startswith(g) for g in GROUND_CATS) and c not in ("marking", "road_marking") and len(o["poly"]) >= 3:
                q = np.asarray(o["poly"], float)
                A_ = np.c_[q[:, :2], np.ones(len(q))]; b = np.linalg.lstsq(A_, q[:, 2], rcond=None)[0]
                self.Q.append(q[:, :2]); self.B.append(b)
        self.bb = np.array([[q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()] for q in self.Q]) if self.Q else np.zeros((0, 4))
        # static solids a person could stand on: single-box static objects (top face) and raised polygons (poly z + height)
        self.S = []
        for o in sc["objects"]:
            c = str(o.get("category", "")).lower()
            if "poly" in o and float(o.get("height", 0) or 0) >= 0.05 and len(o["poly"]) >= 3 and not any(c == g or c.startswith(g) for g in GROUND_CATS):
                q = np.asarray(o["poly"], float); self.S.append(("poly", q[:, :2], float(q[:, 2].max() + float(o["height"])), str(o.get("id"))))
            elif "boxes" in o and o.get("kind") == "static" and len(o["boxes"]) == 1 and int(o["boxes"][0].get("frame", -1)) == -1:
                b = o["boxes"][0]; R = np.asarray(b["R"], float); sz = np.abs(np.asarray(b["size"], float)); cc = np.asarray(b["center"], float)
                self.S.append(("box", (cc, R, sz), float(cc[2] + 0.5 * np.abs(R[2]) @ sz), str(o.get("id"))))
        self.sbb = np.array([self._sbb(x) for x in self.S]) if self.S else np.zeros((0, 4))

    @staticmethod
    def _sbb(x):
        if x[0] == "poly":
            q = x[1]; return [q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()]
        cc, R, sz = x[1]; r = 0.5 * np.abs(R[:2]) @ sz; return [cc[0] - r[0], cc[1] - r[1], cc[0] + r[0], cc[1] + r[1]]

    def solid_top(self, xy, lo, hi):
        """highest static solid top in (lo, hi] under xy, or None"""
        x, y = float(xy[0]), float(xy[1]); best = None
        for i in np.nonzero((self.sbb[:, 0] <= x) & (self.sbb[:, 2] >= x) & (self.sbb[:, 1] <= y) & (self.sbb[:, 3] >= y))[0]:
            t, g, top, _ = self.S[i]
            if not (lo < top <= hi):
                continue
            if t == "poly":
                ok = _pip(x, y, g)
            else:
                cc, R, sz = g; l = R.T @ (np.array([x, y, cc[2]]) - cc); ok = abs(l[0]) <= sz[0] / 2 and abs(l[1]) <= sz[1] / 2
            if ok and (best is None or top > best):
                best = top
        return best

    def support(self, xy, z_low):
        g = self.z(xy, z_low)
        if g is None:
            return None, None
        s_ = self.solid_top(xy, g + 0.05, z_low + STEP_UP)
        return (s_, "solid") if s_ is not None else (g, "ground")

    def z(self, xy, zref=None):
        """topmost ground plane under xy; with zref: the ground level nearest to zref (several levels under one xy = overpass deck
        over a street / ramp, the person is on the level it is closest to)"""
        x, y = float(xy[0]), float(xy[1])
        ii = np.nonzero((self.bb[:, 0] <= x) & (self.bb[:, 2] >= x) & (self.bb[:, 1] <= y) & (self.bb[:, 3] >= y))[0]
        zz = [float(self.B[i] @ [x, y, 1.0]) for i in ii if _pip(x, y, self.Q[i])]
        if not zz:
            return None
        if zref is None or len(zz) == 1:
            return max(zz)
        zz = np.array(zz); lv = [zz.max()]
        for v in np.sort(zz)[::-1]:          # merge planes within 0.6 m into one level (its top)
            if lv[-1] - v > 0.6:
                lv.append(v)
        lv = np.array(lv); return float(lv[np.argmin(np.abs(lv - zref))])


def box_bottom(b):
    R = np.asarray(b["R"], float); s = np.abs(np.asarray(b["size"], float)); c = np.asarray(b["center"], float)
    return float(c[2] - 0.5 * np.abs(R[2]) @ s), c[:2]


def skel_bottom(o, f):
    best = (np.inf, None)
    for t, M, _ in GR.posed_person_parts(o, f):
        M = np.asarray(M, float)
        lo = M[2, 3] - (np.linalg.norm(M[2, :3]) if t == "sph" else 0.5 * np.abs(M[2, :3]).sum())
        if lo < best[0]:
            best = (float(lo), M[:2, 3].copy())
    return best


def frames_of(o):
    """[(frame, kind, bottom_z, xy)] ; posed frames use the skeleton"""
    poses = {int(k) for k in (o.get("poses") or {})}
    out = []
    for b in o["boxes"]:
        f = int(b["frame"])
        if f in poses:
            z, xy = skel_bottom(o, f)
            out.append((f, "pose", z, xy))
        else:
            z, xy = box_bottom(b); out.append((f, "box", z, xy))
    return out


def measure(sc, G=None):
    G = G or Ground(sc); d = []
    for o in sc["objects"]:
        if not is_person(o):
            continue
        for f, k, z, xy in frames_of(o):
            g, _ = G.support(xy, z)
            if g is not None:
                d.append(z - g)
    d = np.array(d)
    if not len(d):
        return dict(n=0)
    return dict(n=int(len(d)), med_cm=round(float(np.median(d)) * 100, 1), p10_cm=round(float(np.percentile(d, 10)) * 100, 1), p90_cm=round(float(np.percentile(d, 90)) * 100, 1),
                float_gt15=int((d > FLOAT).sum()), sink_gt10=int((d < -SINK).sum()), within_5cm=int((np.abs(d) <= 0.05).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp"); ap.add_argument("--out"); ap.add_argument("--report"); ap.add_argument("--poses-in")
    ap.add_argument("--measure"); a = ap.parse_args()
    if a.measure:
        print(json.dumps(measure(json.load(open(a.measure))))); return
    sc = json.load(open(a.inp)); G = Ground(sc)
    # sidecar poses (gpu_render.find_poses) override inline poses at render time: load them so the shift is applied to what is drawn
    side = None
    if a.poses_in and os.path.exists(f"{a.poses_in}/poses.json"):
        side = json.load(open(f"{a.poses_in}/poses.json"))
        for o in sc["objects"]:
            if str(o["id"]) in side["objects"] and side["objects"][str(o["id"])]:
                o["poses"] = side["objects"][str(o["id"])]
    rep = dict(n_people=0, n_frames=0, moved=0, not_moved_no_ground=0, on_solid=0, big_shift=[], before=measure(sc, G), shift_cm=[])
    for o in sc["objects"]:
        if not is_person(o):
            continue
        rep["n_people"] += 1; byf = {int(b["frame"]): b for b in o["boxes"]}
        for f, k, z, xy in frames_of(o):
            rep["n_frames"] += 1; g, how = G.support(xy, z)
            if g is None:
                rep["not_moved_no_ground"] += 1; continue
            rep["on_solid"] += how == "solid"
            dz = g - z
            if abs(dz) > BIG:
                rep["big_shift"].append([o["id"], f, round(dz, 3)])
            if abs(dz) < 1e-4:
                continue
            byf[f]["center"][2] = float(byf[f]["center"][2] + dz)
            if k == "pose":
                kk = next(q for q in o["poses"] if int(q) == f)
                J = np.asarray(o["poses"][kk], float); J[:, 2] += dz; o["poses"][kk] = np.round(J, 5).tolist()
            rep["moved"] += 1; rep["shift_cm"].append(round(dz * 100, 1))
    sh = np.array(rep["shift_cm"]) if rep["shift_cm"] else np.zeros(1)
    rep["shift_summary_cm"] = dict(p10=float(np.percentile(sh, 10)), p50=float(np.median(sh)), p90=float(np.percentile(sh, 90)), max_abs=float(np.abs(sh).max()))
    rep["shift_cm"] = rep["shift_cm"][:200]; rep["n_big_shift_gt50cm"] = len(rep["big_shift"]); rep["big_shift"] = rep["big_shift"][:50]
    rep["after"] = measure(sc, G)
    sc["fix_all_v21_reland"] = dict(rule="person lowest point -> topmost ground surface (or a static solid top within +0.3 m), z only, every frame")
    json.dump(sc, open(a.out, "w"))
    posed = {str(o["id"]): o["poses"] for o in sc["objects"] if is_person(o) and o.get("poses")}
    if posed:
        d0 = dict(side) if side else {}
        d0["objects"] = dict((side or {}).get("objects", {}), **posed); d0["fix_all_v21_reland"] = "joints shifted in z with the scene (reland.py)"
        json.dump(d0, open(os.path.join(os.path.dirname(a.out), "poses.json"), "w"))
    json.dump(rep, open(a.report, "w"), indent=1)
    print("reland", rep["n_people"], rep["n_frames"], "moved", rep["moved"], "big>0.5m", rep["n_big_shift_gt50cm"], "on_solid", rep["on_solid"], "noground", rep["not_moved_no_ground"], rep["before"], "->", rep["after"], flush=True)


if __name__ == "__main__":
    main()

"""phys_fix.py (R8 indoor physics post-step, zero token; physfix2: ff excludes resting pairs + lift, float slides along the camera
ray (exam: no visible gain, NOT for production), detector float_stand, indoor_phys C/D floor at the object's storey; pen unchanged byte for byte.
Production order: --steps ff,pen[,cam]; cam only with the d17 render_person_sw hide/show hook): IN scene.json -> OUT scene_phys.json + LOG.json (what changed, detector counts before/after).
  python phys_fix.py IN.json OUT.json LOG.json [--steps float,pen,tilt,ff,cam] [--detect]
Steps (default order tilt,ff,float,pen,cam; each re-detected at the end, counts in LOG before/after):
  tilt  : static floor/wall furniture whose main part is tilted 2..45 deg -> yaw-only. (corpus example: 1 object in 1 house, child chair 8 deg.)
  ff    : furniture-furniture interpenetration (indoor_phys class A, frac > .25; embedded pairs skipped): same category and > .6 -> drop the smaller
          (duplicate); else minimum horizontal move of the smaller (<= .6 m, 16 dirs) clearing the pair without new wall / furniture hits; else
          shrink its footprint x .9 .. .6.
  float : person frames with feet > .10 m above the floor under them. Resting on something (top surface .30 m under the pelvis, or a seat within
          40 cm / .65 m for sitting poses) -> only lowered onto it if hovering (pelvis = top + .12). Sitting pose with nothing under it -> left
          (known issue). Standing -> vertical snap, toes at floor + .02, only if the floor is at the wearer's level (camera z - 1.6 - .6) and the
          drop <= 1 m (else another storey / missing floor), and never into furniture (largest share of the drop without new body-in-furniture).
  pen   : person frames inside non-seat furniture (humpen rule). Pelvis within .7 m of the camera -> skipped (wearer's own body). Candidates: seat
          snap for sitting poses, horizontal moves <= .8 m (24 dirs) clearing non-seat furniture, no new wall / seat penetration, never within
          .6 m of the camera; cost = distance x (1 + off-camera-ray share). Viterbi over frames (2 x step size), runs < 5 frames ignored,
          gaps <= 8 bridged, gaussian smoothing, 6-frame ramps.
  cam   : camera centre inside a solid object: hide_frames on it + a 3 cm shell copy (open on the entry side) with show_frames. Needs the
          hide/show hook (R8/physfix/render_person_sw_pf.py); without it the shell z-fights, so never enable cam without the hook.
--detect: only counts, no OUT."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import json, sys, os, re, copy, argparse, numpy as np, cv2
LIB = (V2B_PROJ + "/code/blockout_gold/indoor_v30/local_p1/lib")
sys.path.insert(0, LIB); sys.path.insert(0, os.environ.get("PF_IPDIR", LIB)); import indoor_phys as IP
sys.path.insert(0, (V2B_HV + "/help9/d40")); import pdet40 as D
SEAT = re.compile(r"seat|sofa|chair|stool|bench|bed|couch|armchair|toilet|ottoman", re.I)
TILT = re.compile(r"^(sofa|couch|chair|armchair|table|desk|bed|cabinet|shelf|bookshelf|dresser|nightstand|stool|ottoman|bench|seat|counter|countertop|"
                  r"refrigerator|fridge|toilet|bathtub|sink|stove|oven|appliance|dishwasher|fireplace|radiator|piano|washer|dryer|wardrobe|door|tv|television|water heater|furnace)$")
CAMSOLID = re.compile(r"^(sofa|couch|armchair|table|desk|bed|cabinet|shelf|bookshelf|dresser|nightstand|counter|countertop|refrigerator|fridge|stove|oven|"
                      r"appliance|dishwasher|fireplace|piano|washer|dryer|wardrobe|wall|water heater|furnace|column|pillar)$")
GR = IP.G   # 125-point grid in [-.4,.4]^3
cat = IP.cat
def jl(J): return [[round(float(v), 4) for v in r] for r in J]
def r4(v): return [round(float(x), 4) for x in v]
def obb(p): return (np.asarray(p["center"], float), np.asarray(p.get("R", np.eye(3)), float), np.asarray(p["size"], float) / 2)
def sparts(o): return [p for p in (o.get("parts") or o.get("boxes") or []) if isinstance(p, dict) and "center" in p and "size" in p and p.get("frame", -1) in (-1, None)]
def inside_obbs(Q, L, shrink=0.0):
    m = np.zeros(Q.shape[:-1], bool)
    for c, R, h in L: m |= np.all(np.abs((Q - c) @ R) < np.maximum(h - shrink, 1e-3), -1)
    return m
def corners(c, R, h):
    g = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)], float); return c + (g * h) @ R.T

class Ctx:
    """static context of one scene: floors, non-seat obstacles (humpen rule), seats, walls"""
    def __init__(s, sc):
        s.sc = sc; s.floors = []
        for o in sc["objects"]:
            if cat(o) == "floor" and "poly" in o:
                q = np.asarray(o["poly"], float); s.floors.append((q[:, :2].astype(np.float32).reshape(-1, 1, 2), float(q[:, 2].mean())))
        s.fz = float(np.median([z for _, z in s.floors])) if s.floors else None
        s.obst = []; s.seats = []; s.walls = []; s.support = []
        for o in sc["objects"]:
            if o.get("kind") != "static": continue
            ps = sparts(o)
            if not ps: continue
            L = [obb(p) for p in ps]
            if cat(o) == "wall": s.walls += L; continue
            if cat(o) in ("floor", "ceiling", "rug", "window", "door", "curtain", "picture", "mirror", "lamp"): continue
            s.support += L
            P = np.concatenate([corners(*x) for x in L]); lo, hi = P.min(0), P.max(0)
            if SEAT.search(cat(o) + " " + str(o.get("id", ""))): s.seats.append((o["id"], cat(o), L)); continue
            if np.prod(hi - lo) > 8: continue
            s.obst.append((o["id"], cat(o), lo, hi, L))
        s.allobst = [x for _, _, _, _, L in s.obst for x in L]
    def floor_at(s, xy, zref):
        ins = [z for poly, z in s.floors if cv2.pointPolygonTest(poly, (float(xy[0]), float(xy[1])), False) >= 0 and z < zref + 0.5]
        return max(ins) if ins else None
    def pen_obj(s, c, sz):
        """humpen rule for one person box: (frac, oid, cat) of the worst non-seat object, frac 0 if none"""
        lo = c - sz * 0.4; hi = c + sz * 0.4; vh = np.prod(hi - lo); Q = c + GR * sz; best = (0.0, None, None)
        for oid, oc, a, bb, L in s.obst:
            ov = np.minimum(hi, bb) - np.maximum(lo, a)
            if not (np.all(ov > 0) and np.prod(ov) > 0.2 * vh): continue
            f = float(inside_obbs(Q, L).mean())
            if f > best[0]: best = (f, oid, oc)
        return best

def seated(J):
    th = [J[4] - J[1], J[5] - J[2]]; v = np.mean([abs(t[2]) / (np.linalg.norm(t) + 1e-6) for t in th])
    return v < 0.55 and (J[0, 2] - J[[7, 8, 10, 11], 2].min()) < 0.75
def hboxes(h): return {b["frame"]: b for b in h.get("boxes", [])}

def detect(sc):
    """counts: humpen floating/penetrating person-frames (+ by category), indoor_phys A/B/C/D, tilted furniture, camera-inside frames"""
    X = Ctx(sc); r = dict(person_frames=0, floating=0, penetrating=0, pen_cat={}, sunk=0, seated_float=0)
    for h in sc["objects"]:
        if h.get("kind") != "human": continue
        for b in h.get("boxes", []):
            c = np.asarray(b["center"], float); sz = np.asarray(b["size"], float); r["person_frames"] += 1; bot = c[2] - sz[2] / 2
            zf = X.floor_at(c, bot)
            if zf is not None and bot - zf > 0.10: r["floating"] += 1
            f, oid, oc = X.pen_obj(c, sz)
            if f > 0.2: r["penetrating"] += 1; r["pen_cat"][oc] = r["pen_cat"].get(oc, 0) + 1
    A, B, C, Dd = scan_s(sc)
    r.update(A=len(A), B=len(B), C=len(C), D=len(Dd), A_list=A[:6])
    r["tilt"] = [t[0] for t in tilts(sc)]
    dd = {}; fix_float(sc, [], dry=dd); r["float_stand"] = dd.get("stand", 0)   # b: floating minus seated / supported / other-storey / wearer frames
    ci = cam_inside(sc); r["cam_frames"] = len(set(f for v in ci.values() for f in v)); r["cam_objs"] = {k: len(v) for k, v in ci.items()}
    return r
def scan_s(sc):
    """indoor_phys.scan on an in-memory scene"""
    import tempfile
    sc2 = dict(sc, objects=[o for o in sc["objects"] if not o.get("shell_of")])
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, dir=(V2B_HV + "/help9/R8/physfix/_tmp")) as t: json.dump(sc2, t); p = t.name
    try: A, B, C, Dd, _ = IP.scan(p)
    finally: os.remove(p)
    return A, B, C, Dd

# ---------------- tilt ----------------
def tilts(sc):
    out = []
    for o in sc["objects"]:
        if o.get("kind") != "static" or not TILT.match(cat(o)): continue
        ps = sparts(o)
        if not ps: continue
        main = max(ps, key=lambda p: np.prod(np.asarray(p["size"], float)))
        R = np.asarray(main.get("R", np.eye(3)), float); k = int(np.argmax(np.abs(R[2, :]))); a = float(np.degrees(np.arccos(min(1., abs(R[2, k])))))
        if 2.0 < a < 45.0: out.append((o["id"], cat(o), round(a, 1), k))
    return out
def fix_tilt(sc, log):
    by = {o["id"]: o for o in sc["objects"]}
    for oid, oc, a, k in tilts(sc):
        o = by[oid]; ps = sparts(o); main = max(ps, key=lambda p: np.prod(np.asarray(p["size"], float)))
        R = np.asarray(main.get("R", np.eye(3)), float); u = R[:, k] * np.sign(R[2, k]); z = np.array([0, 0, 1.])
        ax = np.cross(u, z); sn = np.linalg.norm(ax); cs = float(u @ z)
        if sn < 1e-6: continue
        ax /= sn; Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); Rt = np.eye(3) + sn * Kx + (1 - cs) * Kx @ Kx
        P = np.concatenate([corners(*obb(p)) for p in ps]); piv = np.r_[P[:, :2].mean(0), P[:, 2].min()]
        for p in (o.get("parts") or []) + (o.get("boxes") or []):
            if not isinstance(p, dict) or "center" not in p: continue
            p["center"] = r4(piv + Rt @ (np.asarray(p["center"], float) - piv)); p["R"] = jl(Rt @ np.asarray(p.get("R", np.eye(3)), float))
        log.append(dict(step="tilt", obj=oid, cat=oc, tilt_deg=a))

# ---------------- furniture-furniture ----------------
def _frac(La, Lb):
    Pa = np.concatenate([c + (GR * 2 * h) @ R.T for c, R, h in La]); Pb = np.concatenate([c + (GR * 2 * h) @ R.T for c, R, h in Lb])
    return max(inside_obbs(Pa, Lb).mean(), inside_obbs(Pb, La).mean())
def _mv(L, d): return [(c + d, R, h) for c, R, h in L]
def _sc(L, piv, k): return [(np.r_[piv[:2] + (c[:2] - piv[:2]) * k, c[2]], R, np.where(np.abs(R[2, :]) < 0.5, h * k, h)) for c, R, h in L]
def _zr(L):
    P = np.concatenate([corners(*x) for x in L]); return float(P[:, 2].min()), float(P[:, 2].max())
def fix_ff(sc, log):
    """b: pairs = indoor_phys class A, where resting pairs are already excluded (indoor_phys.resting: overlap only within 6 cm of the upper
    object's bottom, e.g. TV on its cabinet -> untouched). Uses static objects only, so every window of one recording gets the same furniture.
    Per pair, the smaller object (volume): same category and > .6 -> drop (duplicate); stacked (its bottom in the upper half of the bigger one,
    centre over a part of it) and sunk <= .25 m -> lift onto that top; else minimum horizontal move <= .6 m (16 dirs) clearing the pair without
    new wall / furniture hits; else shrink its footprint x .9 .. .6."""
    A, _, _, _ = scan_s(sc); by = {o["id"]: o for o in sc["objects"]}
    sol = {o["id"]: [obb(p) for p in sparts(o)] for o in sc["objects"] if o.get("kind") == "static" and IP.SOLID.match(cat(o)) and sparts(o)}
    walls = [obb(p) for o in sc["objects"] if cat(o) == "wall" for p in sparts(o)]
    vol = lambda L: sum(float(np.prod(2 * h)) for _, _, h in L)
    drop = set(); dirs = [np.array([np.cos(t), np.sin(t), 0.]) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    for ia, ib, f in A:
        if ia in drop or ib in drop or ia not in sol or ib not in sol: continue
        sm, bg = (ia, ib) if vol(sol[ia]) <= vol(sol[ib]) else (ib, ia)
        if cat(by[sm]) == cat(by[bg]) and f > 0.6:
            drop.add(sm); log.append(dict(step="ff", act="drop_dup", obj=sm, cat=cat(by[sm]), other=bg, frac=f)); continue
        L = sol[sm]; others = [v for k, v in sol.items() if k not in (sm, bg) and k not in drop]
        P0 = np.concatenate([c + (GR * 2 * h) @ R.T for c, R, h in L]); w0 = inside_obbs(P0, walls).mean() if walls else 0.
        o0 = [_frac(L, v) for v in others]; done = None
        def ok_(L2, P2):
            if walls and inside_obbs(P2, walls).mean() > w0 + 0.02: return False
            return not any(_frac(L2, v) > max(0.1, a0) + 0.02 for v, a0 in zip(others, o0))
        bs_, _ = _zr(L); bb_, tb_ = _zr(sol[bg]); xy = np.mean([c for c, _, _ in L], 0)
        tops = [float((c + np.abs(R) @ h)[2]) for c, R, h in sol[bg] if np.all(np.abs((np.r_[xy[:2], c[2]] - c) @ R)[:2] < h[:2])]
        if tops and bs_ > bb_ + 0.5 * (tb_ - bb_):
            dz = max(tops) + 0.005 - bs_; d = np.array([0., 0., dz])
            if 0 < dz <= 0.25 and _frac(_mv(L, d), sol[bg]) <= 0.1 and ok_(_mv(L, d), P0 + d): done = ("lift", d)
        if done is None:
            for dist in np.arange(0.05, 0.61, 0.05):
                best = None
                for d in dirs:
                    L2 = _mv(L, d * dist); fp = _frac(L2, sol[bg])
                    if fp > 0.1 or not ok_(L2, P0 + d * dist): continue
                    if best is None or fp < best[0]: best = (fp, d * dist)
                if best: done = ("move", best[1]); break
        if done is None:
            P = np.concatenate([corners(*x) for x in L]); piv = P.mean(0)
            for k in (0.9, 0.8, 0.7, 0.6):
                L2 = _sc(L, piv, k)
                if _frac(L2, sol[bg]) <= 0.1: done = ("shrink", k); break
        if done is None: log.append(dict(step="ff", act="none", obj=sm, cat=cat(by[sm]), other=bg, frac=f)); continue
        o = by[sm]
        if done[0] in ("move", "lift"):
            for p in (o.get("parts") or []) + (o.get("boxes") or []):
                if isinstance(p, dict) and "center" in p: p["center"] = r4(np.asarray(p["center"], float) + done[1])
            sol[sm] = _mv(L, done[1]); log.append(dict(step="ff", act=done[0], obj=sm, cat=cat(o), other=bg, ocat=cat(by[bg]), frac=f, d=r4(done[1])))
        else:
            P = np.concatenate([corners(*x) for x in L]); piv = P.mean(0); k = done[1]
            for p in (o.get("parts") or []) + (o.get("boxes") or []):
                if not isinstance(p, dict) or "center" not in p: continue
                c = np.asarray(p["center"], float); p["center"] = r4(np.r_[piv[:2] + (c[:2] - piv[:2]) * k, c[2]])
                R = np.asarray(p.get("R", np.eye(3)), float); s = np.asarray(p["size"], float)
                # scale the extent along world x/y: local axes that are horizontal get k
                hz = np.abs(R[2, :]) < 0.5; p["size"] = r4(np.where(hz, s * k, s))
            sol[sm] = [obb(p) for p in sparts(o)]; log.append(dict(step="ff", act="shrink", obj=sm, cat=cat(o), other=bg, ocat=cat(by[bg]), frac=f, k=k))
    if drop: sc["objects"] = [o for o in sc["objects"] if o.get("id") not in drop]

# ---------------- people helpers ----------------
def smooth_offsets(n, flag, req, gap=8, ramp=6, sig=2.0, maxstep=0.08):
    """flag: bool[n], req: [n,3] required offsets on flagged frames -> smooth [n,3] offsets"""
    d = np.zeros((n, 3)); idx = np.where(flag)[0]
    if not len(idx): return d
    runs = []; a = idx[0]; b = idx[0]
    for i in idx[1:]:
        if i - b <= gap: b = i
        else: runs.append((a, b)); a = b = i
    runs.append((a, b))
    for a, b in runs:
        seg = np.arange(a, b + 1); fi = seg[flag[seg]]
        for k in range(3): d[seg, k] = np.interp(seg, fi, req[fi, k])
        if sig > 0 and len(seg) > 3:
            pad = np.concatenate([np.repeat(d[a:a + 1], 6, 0), d[seg], np.repeat(d[b:b + 1], 6, 0)])
            ker = np.exp(-0.5 * (np.arange(-6, 7) / sig) ** 2); ker /= ker.sum()
            sm = np.stack([np.convolve(pad[:, k], ker, "same") for k in range(3)], 1)[6:-6]
            # keep at least the required magnitude on flagged frames (smoothing must not undo the fix)
            for j, i in enumerate(seg):
                if flag[i] and np.linalg.norm(sm[j]) < np.linalg.norm(req[i]) * 0.95: sm[j] = req[i]
            d[seg] = sm
        for j in range(1, ramp + 1):
            w = 1 - j / (ramp + 1)
            if a - j >= 0 and not flag[a - j]: d[a - j] = np.where(np.abs(d[a] * w) > np.abs(d[a - j]), d[a] * w, d[a - j])
            if b + j < n and not flag[b + j]: d[b + j] = np.where(np.abs(d[b] * w) > np.abs(d[b + j]), d[b] * w, d[b + j])
    return d
def drop_short(flag, mn=5, gap=8):
    """unflag runs (gaps <= gap merged) with fewer than mn flagged frames: one-frame blips are detector noise, moving for them makes a visible jump"""
    idx = np.where(flag)[0]
    if not len(idx): return flag, 0
    runs = []; a = [idx[0]]
    for i in idx[1:]:
        if i - a[-1] <= gap: a.append(i)
        else: runs.append(a); a = [i]
    runs.append(a); f2 = flag.copy(); nd = 0
    for r in runs:
        if len(r) < mn: f2[r] = False; nd += len(r)
    return f2, nd
def apply_off(h, off, frames):
    bs = hboxes(h)
    for i, f in enumerate(frames):
        if not np.any(off[i]): continue
        if str(f) in h["poses"]: h["poses"][str(f)] = jl(np.asarray(h["poses"][str(f)], float) + off[i])
        if f in bs: bs[f]["center"] = r4(np.asarray(bs[f]["center"], float) + off[i])
def person_frames(h):
    fs = sorted(int(k) for k in h.get("poses", {}).keys()); bs = hboxes(h)
    return [f for f in fs if f in bs]

# ---------------- float ----------------
def _cams(sc):
    """frame -> (camera centre, world->camera 4x4, K, image w, h); OpenCV camera (z forward), as pick.py / the renderer"""
    out = {}
    for fr_ in sc["frames"]:
        M = np.asarray(fr_["c2w"], float); K = np.asarray(fr_["K"], float)
        out[fr_["frame"]] = (M[:3, 3], np.linalg.inv(M), K, 2 * K[0, 2], 2 * K[1, 2])
    return out
def _anchor(J, cam):
    """mean of the joints that project into the image (what the viewer sees of this person); pelvis if none"""
    C, W2C, K, w, h = cam; p = (W2C[:3, :3] @ J.T).T + W2C[:3, 3]; z = p[:, 2]
    u = K[0, 0] * p[:, 0] / np.maximum(z, 1e-6) + K[0, 2]; v = K[1, 1] * p[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    m = (z > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return (J[m].mean(0), int(m.sum())) if m.any() else (J[0], 0)
RAY_RATIO = 1.15   # anchor depth may grow at most 15 % (apparent size -13 %): near people are left (mostly) as they are (b exam: 1.25 shrank / reordered near people, Loc48 f250)
RAY_XY = 1.0       # at most 1 m horizontal slide
def _box2(J, cam):
    """projected joint bbox (u0, v0, u1, v1) and pelvis depth, None if behind the camera"""
    C, W2C, K, w, h = cam; p = (W2C[:3, :3] @ J.T).T + W2C[:3, 3]
    if p[0, 2] < 0.1: return None
    z = np.maximum(p[:, 2], 0.05); u = K[0, 0] * p[:, 0] / z + K[0, 2]; v = K[1, 1] * p[:, 1] / z + K[1, 2]
    return (u.min(), v.min(), u.max(), v.max(), p[0, 2])
def _reorder(J, d, others, cam):
    """True if moving J by d swaps its depth order with another person it overlaps on screen (> 20 % of the smaller box)"""
    a0 = _box2(J, cam); a1 = _box2(J + d, cam)
    if a0 is None or a1 is None: return False
    for Jo in others:
        b = _box2(Jo, cam)
        if b is None: continue
        iw = min(a1[2], b[2]) - max(a1[0], b[0]); ih = min(a1[3], b[3]) - max(a1[1], b[1])
        if iw <= 0 or ih <= 0: continue
        sm = min((a1[2] - a1[0]) * (a1[3] - a1[1]), (b[2] - b[0]) * (b[3] - b[1]))
        if iw * ih > 0.2 * sm and (a0[4] < b[4]) != (a1[4] < b[4]): return True
    return False
def fix_float(sc, log, dry=None):
    """b float: standing person whose feet are > .10 m above the floor under them -> slide the whole body along the camera ray through its
    visible part (anchor = mean of in-image joints) until the feet are at floor + .02, so the person stays where the photo shows it (a
    vertical drop made near heads visibly lower, Loc48 f61/f151). Guards kept: sitting pose or folded legs with a seat within 40 cm,
    or any top surface under the pelvis / feet -> supported, never pressed into the seat (no seat lowering any more); floor polygon far below the
    wearer's level (camera z - 1.6 - .6) or drop > 1 m -> other storey / missing floor, left. New: the ray must point down (|u_z| >= .15),
    anchor depth ratio <= 1.15 and horizontal slide <= 1 m (else the largest share >= .5 inside both caps, else left), the floor at the new
    position must be the same floor (+-5 cm), no new body-in-furniture / wall, pelvis path not through a wall, no depth-order swap with another person overlapping it on screen."""
    X = Ctx(sc); zw = float(np.median([np.asarray(f["c2w"], float)[2, 3] for f in sc["frames"]])) - 1.6   # wearer's floor level from the head-mounted camera
    CAM = _cams(sc); PF = {}
    for h_ in sc["objects"]:
        if h_.get("kind") == "human":
            for f_, J_ in h_.get("poses", {}).items(): PF.setdefault(int(f_), []).append((h_["id"], np.asarray(J_, float)))
    for h in [o for o in sc["objects"] if o.get("kind") == "human"]:
        fs = person_frames(h); n = len(fs)
        if not n: continue
        bs = hboxes(h); flag = np.zeros(n, bool); req = np.zeros((n, 3)); why = dict(seated=0, supported=0, nofloor=0)
        for i, f in enumerate(fs):
            J = np.asarray(h["poses"][str(f)], float); b = bs[f]; c = np.asarray(b["center"], float); sz = np.asarray(b["size"], float); bot = c[2] - sz[2] / 2
            zf = X.floor_at(c, bot)
            if zf is None: why["nofloor"] += 1; continue
            if bot - zf <= 0.10: continue
            feet = J[[7, 8, 10, 11]]; mz = J[:, 2].min()
            sit_ = seated(J) or (J[0, 2] - J[[7, 8, 10, 11], 2].min()) < 0.70   # sitting pose, or legs folded (crossed legs on a sofa)
            pz = J[0]; held = None   # resting on something: a top surface just under the pelvis (.40 m sitting, else .30 m); sitting: a seat within 40 cm counts
            cand_ = [(x, 0.1) for x in X.support] + ([(x, 0.4) for _, _, L in X.seats for x in L] if sit_ else [])
            for (pc, R, hs), mg in cand_:
                top = (pc + np.abs(R) @ hs)[2]
                if pz[2] - (0.65 if (sit_ and mg > 0.3) else 0.40 if sit_ else 0.30) <= top <= pz[2] - 0.0 and np.all(np.abs(((np.r_[pz[:2], pc[2]]) - pc) @ R)[:2] < hs[:2] + mg): held = True; break
            if held: why["seated"] += 1; continue   # on a seat / surface: left (b: no pressing into seats)
            if sit_: why["seated_noseat"] = why.get("seated_noseat", 0) + 1; continue   # sitting pose with nothing under it: left (known issue, needs the seat itself)
            sup = False
            for pc, R, hs in X.support:
                top = (pc + np.abs(R) @ hs)[2]
                if mz - 0.15 <= top <= mz + 0.05 and np.any(np.all(np.abs(((np.c_[feet[:, :2], np.full(4, pc[2])]) - pc) @ R)[:, :2] < hs[:2], 1)): sup = True; break
            if sup: why["supported"] += 1; continue
            if zf < zw - 0.6 or bot - zf > 1.0: why["floor_unsure"] = why.get("floor_unsure", 0) + 1; continue   # other storey / missing floor
            cam = CAM.get(f)
            if cam is None: why["nocam"] = why.get("nocam", 0) + 1; continue
            C = cam[0]
            if np.linalg.norm((J[0] - C)[:2]) < 0.7: why["near_cam"] = why.get("near_cam", 0) + 1; continue   # the wearer's own body
            if dry is not None: dry["stand"] = dry.get("stand", 0) + 1; continue   # detector: unsupported standing person floating (what this step targets)
            A_, nv = _anchor(J, cam); ray = A_ - C; dA = float(np.linalg.norm(ray)); u = ray / max(dA, 1e-6)
            dz = zf + 0.02 - bot   # < 0
            if u[2] > -0.15: why["ray_flat"] = why.get("ray_flat", 0) + 1; continue
            t = dz / u[2]; kmax = min(1.0, (RAY_RATIO - 1) * dA / t, RAY_XY / max(t * np.linalg.norm(u[:2]), 1e-6))
            if kmax < 0.5: why["ray_cap"] = why.get("ray_cap", 0) + 1; continue
            B = D.body_pts(J); LS = _near(X.support, J[0]); pre = inside_obbs(B, LS, 0.02).mean() if LS else 0.
            LW = _near(X.walls, J[0], 3.6); w0 = inside_obbs(B, LW, 0.01).mean() if LW else 0.
            ok = None
            for k in [x for x in (1.0, 0.875, 0.75, 0.625, 0.5) if x <= kmax + 1e-9] or [kmax]:
                d = u * t * k
                zf2 = X.floor_at(c + d, bot + d[2])
                if zf2 is None or abs(zf2 - zf) > 0.05: continue   # slid onto another floor polygon / off the floor
                if (inside_obbs(B + d, LS, 0.02).mean() if LS else 0.) > pre + 0.03: continue
                if LW and (inside_obbs(B + d, LW, 0.01).mean() > w0 + 0.02 or inside_obbs(J[0] + np.linspace(0, 1, 9)[:, None] * d, LW, 0.0).any()): continue
                if _reorder(J, d, [Jo for pid_, Jo in PF.get(f, []) if pid_ != h["id"]], cam): continue   # would go behind / in front of another person it overlaps
                ok = k; break
            if ok is None: why["blocked"] = why.get("blocked", 0) + 1; continue
            if ok < 1.0: why["partial"] = why.get("partial", 0) + 1
            flag[i] = True; req[i] = u * t * ok
        flag, nshort = drop_short(flag); why["short_run"] = nshort
        if not flag.any():
            if any(why.values()): log.append(dict(step="float", pid=h["id"], fixed=0, skipped=why))
            continue
        off = smooth_offsets(n, flag, req, sig=2.0)
        apply_off(h, off, fs)
        log.append(dict(step="float", pid=h["id"], fixed=int(flag.sum()), dz_med=round(float(np.median(req[flag, 2])), 3),
                        dxy_med=round(float(np.median(np.linalg.norm(req[flag, :2], axis=1))), 3), skipped=why))

# ---------------- pen ----------------
def _near(L, p, r=2.6):
    return [x for x in L if np.linalg.norm((x[0] - p)[:2]) < r + np.linalg.norm(x[2][:2])]
def _clear(X, B0, c, sz, d, w0, LO, LW, LS=None, s0=0.):
    """penetration after offset d: (worst humpen frac, body-point frac in nearby non-seat furniture, wall and seat frac increase ok)"""
    f = X.pen_obj(c + d, sz)[0]
    B = B0 + d
    bf = inside_obbs(B, LO, 0.02).mean() if LO else 0.
    wf = inside_obbs(B, LW, 0.01).mean() if LW else 0.
    sf = inside_obbs(B, LS, 0.02).mean() if LS else 0.
    return f, bf, (wf <= w0 + 0.02 and sf <= s0 + 0.03)
def seat_snap(X, J):
    p = J[0]; best = None
    for sid, sc_, L in X.seats:
        for c, R, h in L:
            top = (c + np.abs(R) @ h)[2]; zf = X.floor_at(c, top)
            if zf is None: zf = X.fz if X.fz is not None else top - 0.45
            if not (0.25 <= top - zf <= 0.75): continue           # a sitting surface, not a back rest / bed frame top
            q = (p - c) @ R; hs = np.maximum(h - 0.2, 0.05); q2 = np.clip(q, -hs, hs); q2[2] = 0   # pelvis at least 20 cm inside the seat edge
            tgt = c + R @ q2; tgt[2] = top + 0.12; dxy = np.linalg.norm((tgt - p)[:2])
            if dxy <= 1.0 and (best is None or dxy < best[0]): best = (dxy, tgt - p, sid)
    return best
def fix_pen(sc, log):
    X = Ctx(sc); dirs = np.array([[np.cos(t), np.sin(t), 0.] for t in np.linspace(0, 2 * np.pi, 24, endpoint=False)])
    for h in [o for o in sc["objects"] if o.get("kind") == "human"]:
        fs = person_frames(h); n = len(fs)
        if not n: continue
        bs = hboxes(h); flag = np.zeros(n, bool); req = np.zeros((n, 3)); sit = np.zeros(n, bool); cats = {}; unres = 0; seatfix = 0
        Js = [np.asarray(h["poses"][str(f)], float) for f in fs]
        CA = {}   # frame index -> list of (offset, unary cost)
        CAM = {fr_["frame"]: np.asarray(fr_["c2w"], float)[:3, 3] for fr_ in sc["frames"]}; nearcam = 0
        for i, f in enumerate(fs):
            c = np.asarray(bs[f]["center"], float); sz = np.asarray(bs[f]["size"], float)
            fr, oid, oc = X.pen_obj(c, sz)
            if fr <= 0.2: continue
            J = Js[i]; Cf = CAM.get(f)
            if Cf is not None and np.linalg.norm((J[0] - Cf)[:2]) < 0.7: nearcam += 1; continue   # pelvis under the camera: the wearer's own body, not a person to move
            flag[i] = True; cats[oc] = cats.get(oc, 0) + 1; sit[i] = seated(J)
            B = D.body_pts(J); LO = _near(X.allobst, J[0]); LW = _near(X.walls, J[0]); w0 = inside_obbs(B, LW, 0.01).mean() if LW else 0.
            LS = _near([x for _, _, L in X.seats for x in L], J[0]); s0 = inside_obbs(B, LS, 0.02).mean() if LS else 0.
            cand = []
            if sit[i]:
                s_ = seat_snap(X, J)
                if s_ is not None:
                    f2, bf2, wok = _clear(X, B, c, sz, s_[1], w0, _near(X.allobst, J[0] + s_[1]), _near(X.walls, J[0] + s_[1]))
                    if f2 <= 0.15 and wok: cand.append((s_[1], 0.0, "seat"))
            dmin = None
            ray = (J[0] - Cf)[:2] if Cf is not None else np.zeros(2); ray = ray / (np.linalg.norm(ray) + 1e-9)
            cmin0 = float(np.linalg.norm(B - Cf, axis=1).min()) if Cf is not None else 9.
            for dist in np.arange(0.05, 0.81, 0.05):
                if dmin is not None and dist > dmin + 0.4: break
                for d in dirs * dist:
                    if Cf is not None and np.linalg.norm(B + d - Cf, axis=1).min() < min(0.6, cmin0): continue   # never into the camera's face
                    f2, bf2, wok = _clear(X, B, c, sz, d, w0, LO, LW, LS, s0)
                    if f2 <= 0.12 and bf2 <= 0.05 and wok:
                        sn = abs(ray[0] * d[1] - ray[1] * d[0]) / dist   # off-ray share: moving along the camera ray keeps the person where the photo shows it
                        cand.append((d, float(dist) * (1 + sn), "push")); dmin = dist if dmin is None else dmin
            if not cand: unres += 1; flag[i] = False; continue
            CA[i] = cand
        flag, nshort = drop_short(flag)
        CA = {i: v for i, v in CA.items() if flag[i]}
        # temporal coherence: Viterbi over the flagged frames, cost = |offset| + 2 |offset_t - offset_prev| (prev = previous flagged frame)
        idx = sorted(CA)
        if idx:
            cost = [np.array([u for _, u, _ in CA[idx[0]]])]; back = []
            for a, b in zip(idx[:-1], idx[1:]):
                Pa = np.array([d for d, _, _ in CA[a]]); Pb = np.array([d for d, _, _ in CA[b]]); ub = np.array([u for _, u, _ in CA[b]])
                w = 2.0 if b - a <= 8 else 0.5
                M = cost[-1][:, None] + w * np.linalg.norm(Pa[:, None] - Pb[None], axis=2)
                back.append(M.argmin(0)); cost.append(M.min(0) + ub)
            k = int(cost[-1].argmin()); pick = [k]
            for bk in reversed(back): k = int(bk[k]); pick.append(k)
            pick = pick[::-1]
            for i, k in zip(idx, pick):
                req[i] = CA[i][k][0]; seatfix += CA[i][k][2] == "seat"
        if not flag.any():
            if unres or nearcam or nshort: log.append(dict(step="pen", pid=h["id"], fixed=0, unresolved=unres, near_cam=nearcam, short_run=nshort, cats=cats))
            continue
        off = smooth_offsets(n, flag, req, sig=2.0)
        # limit per-frame jumps
        for i in range(1, n):
            st = off[i] - off[i - 1]; m = np.linalg.norm(st)
            if m > 0.08 and not flag[i]: off[i] = off[i - 1] + st * 0.08 / m
        apply_off(h, off, fs)
        jump = float(max([np.linalg.norm(off[i] - off[i - 1]) for i in range(1, n)] or [0]))
        log.append(dict(step="pen", pid=h["id"], fixed=int(flag.sum()), seat_snap=seatfix, unresolved=unres, near_cam=nearcam, short_run=nshort, cats=cats,
                        d_med=round(float(np.median(np.linalg.norm(req[flag], axis=1))), 3), max_step=round(jump, 3)))

# ---------------- camera inside ----------------
def cam_inside(sc):
    C = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in sc["frames"]]); fr = [f["frame"] for f in sc["frames"]]; out = {}
    for o in sc["objects"]:
        if o.get("kind") != "static" or not CAMSOLID.match(cat(o)) or o.get("shell_of"): continue
        L = [obb(p) for p in sparts(o)]
        if not L: continue
        m = inside_obbs(C, L, 0.02); hid = set(o.get("hide_frames") or [])
        v = [fr[i] for i in np.where(m)[0] if fr[i] not in hid]
        if v: out[o["id"]] = v
    return out
def fix_cam(sc, log):
    ci = cam_inside(sc); by = {o["id"]: o for o in sc["objects"]}
    C = {f["frame"]: np.asarray(f["c2w"], float)[:3, 3] for f in sc["frames"]}; allf = sorted(C)
    for oid, fl in ci.items():
        o = by[oid]; o["hide_frames"] = sorted(set(o.get("hide_frames", [])) | set(fl))
        if cat(o) == "wall": log.append(dict(step="cam", obj=oid, cat="wall", act="hide", frames=len(fl))); continue
        ps = sparts(o); main = max(ps, key=lambda p: np.prod(np.asarray(p["size"], float))); c, R, hs = obb(main)
        # entry side: camera position at the last outside frame before the first inside frame (else the first after the last)
        sfl = set(fl); prev = [f for f in allf if f < fl[0] and f not in sfl]; nxt = [f for f in allf if f > fl[-1] and f not in sfl]
        ref = C[prev[-1]] if prev else (C[nxt[0]] if nxt else C[fl[0]])
        q = (ref - c) @ R / hs; ax = int(np.argmax(np.abs(q[:2]))); sg = np.sign(q[ax]) or 1.
        # shell of the main part, thickness 3 cm, open on face (ax, sg)
        t = 0.03; sh = []
        for a in range(3):
            for s_ in (-1, 1):
                if a == ax and s_ == sg: continue
                sz = 2 * hs.copy(); sz[a] = t; cc = np.zeros(3); cc[a] = s_ * (hs[a] - t / 2)
                sh.append(dict(shape="box", center=r4(c + R @ cc), size=r4(sz), R=jl(R)))
        shell = dict(id=oid + "__shell", category=o.get("category"), kind="static", boxes=[dict(frame=-1, center=r4(c), size=r4(2 * hs), R=jl(R))],
                     parts=sh, show_frames=sorted(fl), shell_of=oid)
        for k in ("color", "tint_rgb", "template"):
            if k in o: shell[k] = o[k]
        sc["objects"].append(shell)
        log.append(dict(step="cam", obj=oid, cat=cat(o), act="hollow", frames=len(fl), open_face=[ax, int(sg)]))

STEPS = dict(tilt=fix_tilt, ff=fix_ff, float=fix_float, pen=fix_pen, cam=fix_cam)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("log")
    ap.add_argument("--steps", default="tilt,ff,float,pen,cam"); ap.add_argument("--detect", action="store_true"); ap.add_argument("--stepdet", action="store_true"); a = ap.parse_args()
    os.makedirs((V2B_HV + "/help9/R8/physfix/_tmp"), exist_ok=True)
    sc = json.load(open(a.inp)); R = dict(inp=a.inp, before=detect(sc))
    if a.detect: json.dump(R, open(a.log, "w"), ensure_ascii=False); print(json.dumps(R["before"], ensure_ascii=False)); sys.exit(0)
    log = []
    for st in a.steps.split(","):
        n0 = len(log); STEPS[st](sc, log); R.setdefault("after_step", {})[st] = len(log) - n0
        if a.stepdet: R.setdefault("det_after", {})[st] = {k: v for k, v in detect(sc).items() if k in ("floating", "float_stand", "penetrating", "A", "B", "C", "D", "cam_frames")}
    R["changes"] = log; R["after"] = detect(sc)
    sc.setdefault("post", {})["phys_fix"] = dict(code="R8/phys_fix.py", steps=a.steps, n_changes=len(log))
    tmp = a.out + ".tmp"; json.dump(sc, open(tmp, "w")); os.replace(tmp, a.out)
    json.dump(R, open(a.log, "w"), ensure_ascii=False, indent=1)
    b, f = R["before"], R["after"]
    print("PF", " ".join(f"{k}={b[k]}->{f[k]}" for k in ("floating", "penetrating", "A", "B", "C", "D", "cam_frames")), "tilt", len(b["tilt"]), "->", len(f["tilt"]), "changes", len(log))

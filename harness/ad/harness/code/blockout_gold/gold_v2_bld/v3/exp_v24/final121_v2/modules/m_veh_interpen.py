#!/usr/bin/env python
"""m_veh_interpen (W3, FINAL121_v2): vehicle-vehicle interpenetration (static + per-frame) and tipped vehicles.
detect: for every frame, every pair of vehicles present in that frame whose geometry overlaps (volume fraction of one member
        inside the other, 6^3 sample grid) > OV_MIN; a static entity with explicit world parts is tested by its parts, never by
        its envelope box; tractor+trailer pairs and two moving bus boxes (bendy bus) are articulated, allowed up to OV_HITCH.
        tipped: a box whose up axis deviates from the median up axis of the scene's vehicles by > TILT_DEG (slab-like car).
fix (evidence order, never a per-scene rule): a moving GT track (displacement > MOVE_M) proves the space it sweeps is free;
     between two tracks the one with more frames, then the larger volume, is the stronger.  The weaker one yields:
  N  nested (>= NEST of the weaker inside the stronger) -> the weaker entity is removed whole (duplicate label);
  S  a static (single-box) entity swept by a moving track with overlap >= SWEPT -> absent over the conflict frame span (time split,
     kind -> dynamic with the same box on every other frame; empty -> removed whole); a parked per-frame track -> removed whole;
  T  otherwise translate the weaker in the ground plane by the minimum separating vector (2-D SAT) + 2 cm, if <= MAX_SHIFT
     (static/parked: one shift for all frames = max over frames; moving: per conflict frame); must not create a new overlap;
  else logged unresolved.  tipped -> re-levelled to the median vehicle up axis (keeps yaw, centre, size).
  python m_veh_interpen.py --in IN/scene.json --out OUTDIR --key K [--detect-only] [--frozen]"""
import argparse, collections, copy, itertools, json, math, os, sys
import numpy as np
NAME = "m_veh_interpen"
VEH = ("car", "truck", "bus", "trailer", "van", "vehicle", "motorcycle", "bicycle", "construction_vehicle", "emergency_vehicle")
OV_MIN = 0.05; OV_HITCH = 0.35; NEST = 0.8; SWEPT = 0.3; MAX_SHIFT = 1.0; MOVE_M = 2.0; TILT_DEG = 15.0
G3 = np.stack(np.meshgrid(*[np.linspace(-.42, .42, 6)] * 3, indexing="ij"), -1).reshape(-1, 3)


def is_static(o):
    return len(o["boxes"]) == 1 and o["boxes"][0].get("frame") == -1


def frac(a, b):
    Ra = np.asarray(a["R"], float); Rb = np.asarray(b["R"], float)
    pts = (G3 * np.asarray(a["size"], float)) @ Ra.T + np.asarray(a["center"], float)
    q = (pts - np.asarray(b["center"], float)) @ Rb
    return float(np.all(np.abs(q) <= np.asarray(b["size"], float) / 2, 1).mean())


def rect(b):
    R = np.asarray(b["R"], float); S = np.asarray(b["size"], float); C = np.asarray(b["center"], float)
    ax = []
    for i in range(3):
        if abs(R[2, i]) < 0.7:
            v = R[:2, i]; n = np.linalg.norm(v); ax.append((v / max(n, 1e-9), S[i] / 2 * n))
    ax = sorted(ax, key=lambda t: -t[1])[:2]
    return C[:2], ax


def mtv(a, b):
    """minimum translation (xy) moving a out of b (2-D SAT on the ground-plane footprints)."""
    ca, aa = rect(a); cb, ab = rect(b); best = None
    for n, _ in aa + ab:
        pa = abs(np.dot(ca, n)); ra = sum(h * abs(np.dot(u, n)) for u, h in aa); rb = sum(h * abs(np.dot(u, n)) for u, h in ab)
        d = np.dot(ca - cb, n); ov = ra + rb - abs(d)
        if ov <= 0:
            return np.zeros(2)
        if best is None or ov < best[0]:
            best = (ov, n * (1 if d >= 0 else -1))
    return best[1] * (best[0] + 0.02)


def cnorm(o):
    return str(o.get("category", "")).lower()


def articulated(a, b):
    ca, cb = cnorm(a), cnorm(b); ta = str((a.get("vehicle_tmpl") or {}).get("template", "")); tb = str((b.get("vehicle_tmpl") or {}).get("template", ""))
    tr = lambda c, t: "trailer" in c or "trailer" in t
    if "bus" in ca and "bus" in cb and moving(a) and moving(b):       # bendy bus = two GT boxes moving together
        return True
    return (tr(ca, ta) and not tr(cb, tb)) or (tr(cb, tb) and not tr(ca, ta))


def moving(o):
    if is_static(o):
        return False
    C = np.array([b["center"] for b in o["boxes"]]); return float(np.ptp(C, 0).max()) > MOVE_M


def strength(o):
    S = np.asarray(o["boxes"][0]["size"], float)
    return (1 if moving(o) else 0, len(o["boxes"]), float(np.prod(S)))


def members(o, b):
    """geometry used for overlap: a static entity with explicit world parts (bus / truck template) uses its parts, not its envelope
    box (0318: 11.5 x 10.3 m envelope of a 2.5 m wide bus); otherwise the per-frame box."""
    if is_static(o) and o.get("parts"):
        return [p for p in o["parts"] if "center" in p and "size" in p and "R" in p]
    return [b]


def ov(oa, ba, ob, bb):
    best = (0.0, None, None)
    for x in members(oa, ba):
        for y in members(ob, bb):
            if np.linalg.norm(np.asarray(x["center"]) - np.asarray(y["center"])) > (np.linalg.norm(x["size"]) + np.linalg.norm(y["size"])) / 2:
                continue
            v = max(frac(x, y), frac(y, x))
            if v > best[0]:
                best = (v, x, y)
    return best


def bmap(o):
    return {-1: o["boxes"][0]} if is_static(o) else {b["frame"]: b for b in o["boxes"]}


def pairs(scene):
    veh = [o for o in scene["objects"] if cnorm(o) in VEH and o.get("boxes")]
    bm = {o["id"]: bmap(o) for o in veh}; nf = len(scene["frames"]); P = collections.defaultdict(list)
    for f in range(nf):
        cur = [(o, bm[o["id"]].get(-1) or bm[o["id"]].get(f)) for o in veh]; cur = [(o, b) for o, b in cur if b]
        if len(cur) < 2:
            continue
        C = np.array([b["center"] for o, b in cur]); r = np.array([np.linalg.norm(b["size"]) / 2 for o, b in cur])
        D = np.linalg.norm(C[:, None] - C[None], axis=-1); I, J = np.where(np.triu(D < r[:, None] + r[None], 1))
        for i, j in zip(I, J):
            (oa, ba), (ob, bb) = cur[i], cur[j]
            x = ov(oa, ba, ob, bb)[0]
            lim = OV_HITCH if articulated(oa, ob) else OV_MIN
            if x > lim:
                P[(oa["id"], ob["id"])].append((f, x))
    return veh, P


def tipped(veh):
    ups = []
    for o in veh:
        for b in o["boxes"][:: max(1, len(o["boxes"]) // 5)]:
            R = np.asarray(b["R"], float); i = int(np.argmax(np.abs(R[2, :]))); u = R[:, i] * np.sign(R[2, i]); ups.append(u)
    if len(ups) < 3:
        return None, []
    med = np.median(np.array(ups), 0); med /= np.linalg.norm(med); out = []
    for o in veh:
        for b in o["boxes"]:
            R = np.asarray(b["R"], float); i = int(np.argmax(np.abs(R[2, :]))); u = R[:, i] * np.sign(R[2, i])
            if math.degrees(math.acos(min(1, float(u @ med)))) > TILT_DEG:
                out.append(o["id"]); break
    return med, out


def detect(scene, ctx=None):
    veh, P = pairs(scene); med, tp = tipped(veh)
    h = [dict(kind="veh_interpen", a=a, b=b, nfr=len(v), maxfrac=round(max(x for _, x in v), 3), f0=v[0][0]) for (a, b), v in P.items()]
    h += [dict(kind="veh_tipped", id=i) for i in tp]
    return h


def relevel(b, med):
    R = np.asarray(b["R"], float); i = int(np.argmax(np.abs(R[2, :]))); j = [k for k in range(3) if k != i]
    x = R[:, j[0]] - (R[:, j[0]] @ med) * med; x /= np.linalg.norm(x); y = np.cross(med * np.sign(R[2, i]), x)
    Rn = R.copy(); Rn[:, i] = med * np.sign(R[2, i]); Rn[:, j[0]] = x
    Rn[:, j[1]] = np.cross(Rn[:, i], Rn[:, j[0]]) if np.linalg.det(np.column_stack([Rn[:, i], Rn[:, j[0]], np.cross(Rn[:, i], Rn[:, j[0]])])) > 0 else -np.cross(Rn[:, i], Rn[:, j[0]])
    if np.linalg.det(Rn) < 0:
        Rn[:, j[1]] *= -1
    b["R"] = [[float(v) for v in r] for r in Rn]


def fix(scene, ctx=None):
    sc = copy.deepcopy(scene); om = {o["id"]: o for o in sc["objects"]}
    before = detect(sc); log = dict(module=NAME, before=len(before), actions=[], unresolved=[])
    veh, P = pairs(sc); removed = set()
    for (ia, ib), v in sorted(P.items(), key=lambda kv: -max(x for _, x in kv[1])):
        if ia in removed or ib in removed:
            continue
        a, b = om[ia], om[ib]
        w, s_ = (a, b) if strength(a) < strength(b) else (b, a)
        bw, bs = bmap(w), bmap(s_)
        fw = [f for f, _ in v]
        nest = max(frac(bw.get(-1) or bw[f], bs.get(-1) or bs[f]) for f in fw) if not (w.get("parts") or s_.get("parts")) else 0.0
        mx = max(x for _, x in v)
        if nest >= NEST:
            removed.add(w["id"]); log["actions"].append(dict(how="N_nested_removed", id=w["id"], cat=w["category"], by=s_["id"], frac=round(nest, 3), nfr=len(fw))); continue
        if moving(s_) and is_static(w) and mx >= SWEPT and not w.get("parts"):
            # the mover proves the space free only at its frames: the static entity is absent over the conflict span (time split,
            # 0318 bus at the stop arrives after the van passed); nothing left -> removed whole
            nf = len(sc["frames"]); f0, f1 = min(fw), max(fw); keep = [f for f in range(nf) if f < f0 or f > f1]
            if not keep:
                removed.add(w["id"]); log["actions"].append(dict(how="S_swept_removed", id=w["id"], cat=w["category"], by=s_["id"], frac=round(mx, 3), nfr=len(fw))); continue
            b0 = w["boxes"][0]; w["boxes"] = [dict(copy.deepcopy(b0), frame=f) for f in keep]; w["kind"] = "dynamic"
            log["actions"].append(dict(how="S_time_split", id=w["id"], cat=w["category"], by=s_["id"], frac=round(mx, 3), hidden=[f0, f1])); continue
        if moving(s_) and not moving(w) and mx >= SWEPT and not w.get("parts"):
            removed.add(w["id"]); log["actions"].append(dict(how="S_swept_removed", id=w["id"], cat=w["category"], by=s_["id"], frac=round(mx, 3), nfr=len(fw))); continue
        if is_static(w) or not moving(w):
            vs = []
            for f in fw:
                _, x, y = ov(w, bw.get(-1) or bw[f], s_, bs.get(-1) or bs[f])
                if x is not None:
                    vs.append(mtv(x, y))
            d = max(vs, key=np.linalg.norm) if vs else np.zeros(2)
            if 0 < np.linalg.norm(d) <= MAX_SHIFT:
                new = copy.deepcopy(w)
                for bb in new["boxes"] + (new.get("parts") or []):
                    if "center" in bb:
                        bb["center"][0] += float(d[0]); bb["center"][1] += float(d[1])
                trial = dict(sc, objects=[new if o is w else o for o in sc["objects"] if o["id"] not in removed])
                _, P2 = pairs(trial)
                if not any(w["id"] in k for k in P2):
                    w["boxes"] = new["boxes"]
                    if new.get("parts"):
                        w["parts"] = new["parts"]
                    log["actions"].append(dict(how="T_shift", id=w["id"], cat=w["category"], from_=s_["id"], d=[round(float(x), 3) for x in d], frames="all")); continue
        else:
            ok = True; sh = {}
            for f in fw:
                d = mtv(bw[f], bs.get(-1) or bs[f])
                if np.linalg.norm(d) > MAX_SHIFT / 2:
                    ok = False; break
                sh[f] = d
            if ok:
                for f, d in sh.items():
                    bw[f]["center"][0] += float(d[0]); bw[f]["center"][1] += float(d[1])
                log["actions"].append(dict(how="T_shift_per_frame", id=w["id"], cat=w["category"], from_=s_["id"], nfr=len(sh), max_d=round(max(float(np.linalg.norm(d)) for d in sh.values()), 3))); continue
        log["unresolved"].append(dict(a=ia, b=ib, maxfrac=round(mx, 3), nfr=len(fw)))
    if removed:
        sc["objects"] = [o for o in sc["objects"] if o["id"] not in removed]
    veh = [o for o in sc["objects"] if cnorm(o) in VEH and o.get("boxes")]
    med, tp = tipped(veh)
    for i in tp:
        o = next(o for o in sc["objects"] if o["id"] == i)
        for b in o["boxes"]:
            relevel(b, med)
        log["actions"].append(dict(how="R_relevel", id=i, cat=o["category"]))
    for x in log["actions"]:
        o = next((o for o in sc["objects"] if o["id"] == x["id"]), None)
        if o is not None:
            o.setdefault(NAME, []).append(x["how"])
    log["removed"] = sorted(removed)
    after = detect(sc); log["after"] = len(after); log["after_hits"] = after
    return sc, log


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True); ap.add_argument("--key", required=True)
    ap.add_argument("--detect-only", action="store_true"); ap.add_argument("--frozen", action="store_true"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); so = os.path.join(a.out, "scene.json"); sc = json.load(open(a.inp))
    if a.detect_only:
        h = detect(sc); json.dump(dict(module=NAME, key=a.key, hits=h), open(os.path.join(a.out, NAME + "_detect.json"), "w"), indent=1)
        print(json.dumps(dict(key=a.key, n=len(h)))); return
    if os.path.exists(so):
        sys.exit(f"refuse: {so} exists")
    out, log = fix(sc, dict(key=a.key)); log.update(key=a.key, src=a.inp, frozen=a.frozen)
    out.setdefault("converted_from", {})[NAME] = dict(src=a.inp, n_actions=len(log["actions"]))
    json.dump(out, open(so, "w")); json.dump(log, open(os.path.join(a.out, NAME + "_log.json"), "w"), indent=1)
    print(json.dumps(dict(key=a.key, before=log["before"], after=log["after"], actions=dict(collections.Counter(x["how"] for x in log["actions"])), unresolved=len(log["unresolved"]))))


if __name__ == "__main__":
    main()

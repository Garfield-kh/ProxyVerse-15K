"""flush tape. Old tape = free boxes 19 cm / 11 cm from the joints: it floated off the 11 cm torso front and sat inside the head ball.
New tape is built per frame from the body parts actually drawn: chest strip on the torso box front face (torso local frame, so it bends and turns with it),
face strip as small tiles lying on the head ellipsoid. Same colour and size as before. Frames with no reliable facing get no tape (decided by person_tape.py, unchanged)."""
import os
import sys, numpy as np
sys.path.insert(0, (os.environ["V2B_HV"] + '/help9/d8'))
import pp_tape as P1
RGB = (0.30, 0.40, 0.48); TH = 0.004      # 4 mm proud of the surface
CH_Z = 0.22                                # chest height on torso, local z in [-.5,.5]
EL = 0.14                                  # eye line above head centre, radians
NA, NE = 9, 3
def add(sc):
    d, rep = P1.add(sc); fr = {}
    for o in d["objects"]:
        if o.get("category") == "front_tape" and str(o["id"]).endswith("_tape_chest"):
            fr[str(o["id"])[:-len("_tape_chest")]] = [b["frame"] for b in o["boxes"]]
    objs = []
    for o in d["objects"]:
        if o.get("category") == "front_tape": continue
        if o.get("kind") == "human" and str(o["id"]) in fr: o = dict(o, tape_fr=fr[str(o["id"])])
        objs.append(o)
    return dict(d, objects=objs), rep
def tape_parts(r, h, GR):
    if len(r) < 3 or r[-1][0] != "sph" or r[-2][0] != "box": return []
    Mt = np.asarray(r[-2][1], float); Mh = np.asarray(r[-1][1], float)
    sx, sy, sz = (np.linalg.norm(Mt[:3, i]) for i in range(3))
    out = [("box", Mt @ GR.T((.5 + TH / 2 / sx, 0, CH_Z)) @ GR.S((TH / sx, min(.115 * h, .92 * sy) / sy, .034 * h / sz)), RGB)]
    x = Mt[:3, 0] / sx; y = Mt[:3, 1] / sy; z = Mt[:3, 2] / sz       # body front, side, up
    A = Mh[:3, :3]; c = Mh[:3, 3]; Ai = np.linalg.inv(A).T; rad = float(np.cbrt(abs(np.linalg.det(A))))
    wa = .06 * h / rad; we = .024 * h / rad
    for i in range(NA):
        a = (i + .5) / NA * wa - wa / 2
        for j in range(NE):
            e = EL + (j + .5) / NE * we - we / 2
            n = np.cos(e) * (np.cos(a) * x + np.sin(a) * y) + np.sin(e) * z; n /= np.linalg.norm(n)
            p = c + A @ n; nn = Ai @ n; nn /= np.linalg.norm(nn)
            ty = np.cross(z, nn); ty /= max(np.linalg.norm(ty), 1e-6); tz = np.cross(nn, ty)
            R = np.eye(4); R[:3, 0], R[:3, 1], R[:3, 2] = nn, ty, tz
            out.append(("box", GR.T(p + nn * (TH / 2)) @ R @ GR.S((TH, 1.2 * rad * wa / NA, 1.2 * rad * we / NE)), RGB))
    return out
def install(GR):
    if getattr(GR, "_pp_tape2", False): return
    oi0 = GR.object_instances; seen = {}
    def oi(o, f, outdoor, L0, cache):
        r = oi0(o, f, outdoor, L0, cache)
        if o.get("kind") == "human" and o.get("tape_fr") and r:
            k = ("tf", id(o))
            if k not in cache: cache[k] = set(o["tape_fr"])
            if f in cache[k]: r = list(r) + tape_parts(r, float(o.get("person_h_m") or 1.7), GR)
        return r
    GR.object_instances = oi; GR._pp_tape2 = True

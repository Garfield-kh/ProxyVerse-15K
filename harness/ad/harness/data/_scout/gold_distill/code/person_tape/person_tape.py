#!/usr/bin/env python3
"""Person facing tapes. One horizontal gray-blue rectangle at eye height and one at the chest; the same module for gold and automation, only adds objects, renderer unchanged.
Usage: person_tape.py in.json out.json [rep.json]
Facing comes from data only: real SMPL uses the shoulder line and torso for body orientation; template poses or people without pose use the walking direction only; frames where neither is reliable get no tape, there is no default facing.
Output: at most two dynamic objects with category=front_tape per person, using the renderer's existing lparts; colors in RGB."""
import json, math, sys, collections
import numpy as np
RGB = [0.30, 0.40, 0.48]   # gray-blue, matching the reference image ref_person_tape_v34.jpeg
L_SH, R_SH, PELVIS, SPINE3, NECK, HEAD = 16, 17, 0, 9, 12, 15
MIN_SPEED = 0.6      # m/s; below this the walking direction does not count
WIN = 4              # frames looked at before and after for the walking direction
MAX_DEV = 60         # degrees; too far from the neighboring-frame median counts as jitter, no tape
OPPOSE = 120         # degrees; when walking fast, body facing opposite to the walking direction is unreliable


def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi


def cmed(v):
    a = np.array(v); m = math.atan2(np.sin(a).mean(), np.cos(a).mean())
    return wrap(m + float(np.median([wrap(x - m) for x in a])))


def real_smpl(o):
    s = str(o.get("pose_src") or "")
    return bool(o.get("poses")) and "template" not in s and "stand" not in s and any(k in s for k in ("humans_tc", "Human3R", "SMPL", "GT"))


def body_yaw(J, H):
    a = J[L_SH] - J[R_SH]; u = J[NECK] - J[PELVIS]
    if np.hypot(a[0], a[1]) < 0.08 * H or np.linalg.norm(u) < 0.1 * H: return None
    f = np.cross(a, u)
    return math.atan2(f[1], f[0]) if np.hypot(f[0], f[1]) > 1e-9 else None


def run(d):
    assert d.get("up", "z") == "z", d.get("up")
    ft = {f["frame"]: f.get("t") for f in d["frames"]}; add = []
    st = collections.Counter(); agree = []; turns = []
    for o in d["objects"]:
        if o.get("kind") != "human" or o.get("category") == "front_tape": continue
        B = sorted((b for b in o.get("boxes", []) if b.get("frame", -1) >= 0), key=lambda b: b["frame"])
        if len(B) < 2: st["person_too_short"] += 1; continue
        P = {int(k): np.array(v, float) for k, v in (o.get("poses") or {}).items()}
        pk = sorted(P); real = real_smpl(o)
        H = float(np.median([b["size"][2] for b in B])); hm = float(o.get("person_h_m") or 1.7); upm = hm / max(H, 1e-9)  # meters per scene unit
        C = {b["frame"]: np.array(b["center"], float) for b in B}; fr = [b["frame"] for b in B]
        vel = {}
        for i, f in enumerate(fr):
            g, h = fr[max(0, i - WIN)], fr[min(len(fr) - 1, i + WIN)]
            dt = (ft.get(h) or 0) - (ft.get(g) or 0)
            if h > g and dt > 0:
                v = (C[h] - C[g])[:2] * upm / dt; sp = float(np.hypot(*v))
                vel[f] = (math.atan2(v[1], v[0]), sp)
        raw = {}
        for f in fr:
            y = None
            if real and pk:
                k = min(pk, key=lambda x: abs(x - f))
                if abs(k - f) <= 3: y = body_yaw(P[k], H)
                if y is not None:
                    w = vel.get(f)
                    if w and w[1] >= 1.0:
                        dv = abs(math.degrees(wrap(y - w[0]))); agree.append(dv)
                        if dv > OPPOSE: st["frame_body_opposes_walk"] += 1; y = None
            elif f in vel and vel[f][1] >= MIN_SPEED: y = vel[f][0]
            if y is not None: raw[f] = y
        keep = {}
        ks = sorted(raw)
        for i, f in enumerate(ks):
            m = cmed([raw[x] for x in ks[max(0, i - 2):i + 3]])
            if abs(math.degrees(wrap(raw[f] - m))) <= MAX_DEV: keep[f] = m
            else: st["frame_jitter"] += 1
        keep = {f: y for f, y in keep.items() if real or sum(abs(x - f) <= 6 for x in keep) >= 3}  # walking direction must be continuous; isolated frames get no tape
        st["frame_taped"] += len(keep); st["frame_not_taped"] += len(fr) - len(keep)
        st["person_body_facing" if real and keep else "person_walk_dir" if keep else "person_not_taped"] += 1
        if not keep: continue
        ys = [keep[f] for f in sorted(keep)]
        if len(ys) > 5: turns.append((round(sum(abs(wrap(b - a)) for a, b in zip(ys, ys[1:])) * 57.3), str(o["id"]), len(ys), "body" if real else "walk"))
        face, chest = [], []
        for f in sorted(keep):
            y = keep[f]; c, s = math.cos(y), math.sin(y); fw = np.array([c, s, 0.0]); R = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
            b = next(x for x in B if x["frame"] == f); h = float(b["size"][2])
            if pk:
                k = min(pk, key=lambda x: abs(x - f)); off = C[f] - np.array(next((x for x in B if x["frame"] == k), b)["center"], float); J = P[k] + off
                hd, ch = J[HEAD], J[SPINE3]
            else:
                hd = C[f] + [0, 0, .42 * h]; ch = C[f] + [0, 0, .16 * h]
            face.append(dict(frame=f, center=(hd + fw * .065 * h + np.array([0, 0, .012 * h])).tolist(), size=[.012 * h, .06 * h, .024 * h], R=R))
            chest.append(dict(frame=f, center=(ch + fw * .115 * h).tolist(), size=[.012 * h, .115 * h, .034 * h], R=R))
        for nm, bx in (("face", face), ("chest", chest)):
            add.append(dict(id=f"{o['id']}_tape_{nm}", category="front_tape", kind="dynamic", boxes=bx, provenance="person_tape",
                            lparts=[dict(center=[0, 0, 0], R=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], size=[1, 1, 1], shape="box", rgb=RGB)], lparts_size=[1, 1, 1]))
    d["objects"] = d["objects"] + add
    a = np.array(agree) if agree else np.zeros(0)
    rep = dict(st, tape_pieces=len(add), body_vs_walk_samples=int(len(a)), body_vs_walk_lt45deg=round(float((a < 45).mean()), 3) if len(a) else None, body_vs_walk_gt135deg=round(float((a > 135).mean()), 3) if len(a) else None, top_turns=sorted(turns, reverse=True)[:6])
    return d, rep


if __name__ == "__main__":
    d, rep = run(json.load(open(sys.argv[1]))); json.dump(d, open(sys.argv[2], "w"))
    if len(sys.argv) > 3: json.dump(rep, open(sys.argv[3], "w"), ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False))

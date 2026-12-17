#!/usr/bin/env python
"""object_tmpl motorcycle template: the gold motorcycles are drawn with the bicycle glyph (two 6 cm wheels + bar +
seat).  Here each motorcycle (static parts or moving lparts) is redrawn in its own GT box: two wheels (diameter min(0.62 m, 0.65 H, 0.36 L),
tyre width from the box width), engine / tank block, seat, fork rod and handlebar; <= 300 triangles; frames of every box unchanged.
A rider stays the temporal SMPL person (separate object, untouched).
  python moto_tmpl.py --key K --scene IN.json --out DIR  ->  DIR/scene.json, DIR/moto_report.json"""
import argparse, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obj_templates as OT
MOTO = ("motorcycle", "vehicle.motorcycle")
TYRE = (0.08, 0.08, 0.08); BODY = (0.25, 0.27, 0.32); SEAT = (0.1, 0.1, 0.1); BAR = (0.5, 0.5, 0.52)


def moto_parts(L, W, H):
    """local frame: +x forward (box long axis), z = 0 at the box bottom, centred in x / y"""
    b = OT.B()
    d = min(0.62, 0.65 * H, 0.36 * L); t = float(np.clip(0.25 * W, 0.1, 0.18))
    xf, xr = L / 2 - d / 2, -(L / 2 - d / 2)
    for role, x in (("wheel_front", xf), ("wheel_rear", xr)):
        b.add(role, "cyl", (x, 0, d / 2), (d, t, d), TYRE, axis=1)
    zb = d * 0.55; hb = max(0.12, 0.3 * H)
    b.add("body", "box", (0.02 * L, 0, zb + hb / 2), (0.45 * L, min(0.45 * W, 0.4), hb), BODY)
    zs = min(H - 0.04, zb + hb + 0.04)
    b.add("seat", "box", (-0.15 * L, 0, zs), (0.3 * L, min(0.35 * W, 0.32), 0.08), SEAT)
    zh = min(H - 0.03, max(zs + 0.1, 0.9 * H)); xh = xf - 0.12
    b.rod("fork", (xf, 0, d / 2), (xh, 0, zh), 0.07, BAR)
    b.add("handlebar", "box", (xh, 0, zh), (0.06, max(0.6, min(0.8, 0.95 * W)), 0.06), BAR)
    return b.P


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); sc = json.load(open(a.scene)); rep = []
    for o in sc["objects"]:
        if str(o.get("category", "")).lower() not in MOTO or "poly" in o or not o.get("boxes"):
            continue
        b0 = o["boxes"][0]; s = np.array(o.get("lparts_size") or b0["size"], float)
        swap = s[1] > s[0]; L, W, H = (s[1], s[0], s[2]) if swap else (s[0], s[1], s[2])
        if L < 0.8 or H < 0.5:
            rep.append(dict(id=o["id"], action="kept_box_too_small", size=s.tolist())); continue
        P = moto_parts(L, W, H)
        th, vol, nr = OT.check_parts(P)
        if th < OT.MIN_T - 1e-6 or vol < 2.0:
            rep.append(dict(id=o["id"], action="kept_template_too_small", min_thick=th, min_vol_L=vol)); continue
        Rl = OT.Rz(math.pi / 2) if swap else np.eye(3)
        loc = []
        for p in P:
            q = dict(p); c = np.array(p["center"], float) - [0, 0, H / 2]          # box-centred
            q["center"] = (Rl @ c).tolist(); q["R"] = (Rl @ np.array(p["R"], float)).tolist(); loc.append(q)
        static = len(o["boxes"]) == 1 and o["boxes"][0]["frame"] == -1 and not o.get("lparts")
        if static:
            R = np.array(b0["R"], float); C = np.array(b0["center"], float)
            o["parts"] = [dict(q, center=(R @ np.array(q["center"]) + C).tolist(), R=(R @ np.array(q["R"])).tolist()) for q in loc]
            o.pop("lparts", None)
        else:
            o["lparts"] = loc; o["lparts_size"] = s.tolist(); o.pop("parts", None)
        o["obj_tmpl"] = dict(version="moto_v23", family="furniture", group="vehicle_small", items=[dict(template="motorcycle", how="class")])
        rep.append(dict(id=o["id"], action="replaced", static=static, L=round(L, 2), W=round(W, 2), H=round(H, 2), n_parts=len(P)))
    os.makedirs(a.out, exist_ok=True)
    sc.setdefault("converted_from", {})["moto_tmpl"] = f"moto_v23 (moto_tmpl.py; base {a.scene})"
    json.dump(sc, open(f"{a.out}/scene.json", "w")); json.dump(rep, open(f"{a.out}/moto_report.json", "w"), indent=1)
    print(a.key, "replaced", sum(r["action"] == "replaced" for r in rep), "kept", sum(r["action"] != "replaced" for r in rep))


if __name__ == "__main__":
    main()

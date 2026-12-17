#!/usr/bin/env python3
"""pm_fix.py SCENE_IN KEY DET.json VLM.jsonl SCENE_OUT [--no-add] [--no-grow] —— whole missing-pole repair (pole_miss_v40, rule templates)
A) Add whole poles: LiDAR candidate columns classified as pole by both pm_vlm views → new objects (templated entities, not fragments):
   utility_pole d0.30 / street_lamp d0.20 + 2 m arm toward trajectory + lamp head / traffic_signal d0.22 + pole-top signal head 0.35×0.35×1.0 toward trajectory /
   sign_pole d0.08 + 0.06×0.75×0.75 thin sign toward trajectory / plain_pole d0.15.
   bottom = LiDAR ground (pm_detect 2 m grid 5th percentile; candidates without reliable ground are not emitted at detection stage).
   height = max(LiDAR column top, photo segmentation height pm_lib.seg_height); if segmentation height is unavailable use type prior (utility 8 / lamp 7 / signal 4.5 / sign 2.8 / plain 3.5 m), record provenance.
B) Grow pole height: existing pole / traffic light single vertical cylinder with no arm/head child parts, photo segmentation height ≥1.5 m above current top → raise to segmentation height (cap 15 m). Raise only, never shorten.
   Root cause: Waymo top LiDAR FOV reaches only about +2.4°, nearby utility poles/street lamps are scanned only to 3–5 m, so the product is a short stub that looks like "no pole".
Production path: LiDAR + Qwen + SegFormer pseudo-segmentation + rules."""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pm_lib import seg_height
from scipy.spatial import cKDTree
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging/')
DIA = dict(utility_pole=0.30, street_lamp=0.20, traffic_signal=0.22, sign_pole=0.08, plain_pole=0.15)
PRIOR = dict(utility_pole=8.0, street_lamp=7.0, traffic_signal=4.5, sign_pole=2.8, plain_pole=3.5)
CAT = dict(utility_pole="pole", street_lamp="pole", traffic_signal="traffic light", sign_pole="traffic_sign", plain_pole="pole")
GREY = [0.3, 0.3, 0.32]

def Rz(d):
    d = np.array([d[0], d[1], 0.]); d /= np.linalg.norm(d); y = np.cross([0, 0, 1.], d)
    return np.stack([d, y, [0, 0, 1.]], 1).tolist()   # local x = d
def Rax(d):
    d = np.asarray(d, float); d /= np.linalg.norm(d); x = np.cross([0, 0, 1.], d); x /= np.linalg.norm(x); y = np.cross(d, x)
    return np.stack([x, y, d], 1).tolist()            # local z = d (horizontal-arm cylinder)
def cyl(c, dia, L, R=None, role=None, rgb=GREY):
    return dict(shape="cyl", center=[float(v) for v in c], size=[dia, dia, float(L)], R=R or np.eye(3).tolist(), axis=2, role=role, rgb=rgb)
def box(c, s, R=None, role=None, rgb=GREY):
    return dict(shape="box", center=[float(v) for v in c], size=[float(v) for v in s], R=R or np.eye(3).tolist(), role=role, rgb=rgb)
def prov(o, msg):
    v = o.get("provenance")
    if isinstance(v, dict):
        k = v.get("pole_miss_v40"); v["pole_miss_v40"] = (k if isinstance(k, list) else ([k] if k else [])) + [msg]
    else: o["provenance"] = (str(v) + "; " if v else "") + "pole_miss_v40: " + msg
def aabb_box(parts):
    P = []
    for p in parts:
        c = np.asarray(p["center"]); e = np.abs(np.asarray(p.get("R") or np.eye(3), float)) @ (np.asarray(p["size"]) / 2); P += [c - e, c + e]
    P = np.array(P); lo, hi = P.min(0), P.max(0)
    return [dict(frame=-1, center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), R=np.eye(3).tolist())]
def boxes_to_parts(o):
    st = [x for x in (o.get("boxes") or []) if isinstance(x, dict) and x.get("frame") == -1 and x.get("center") is not None]
    if len(st) != 1: return None
    x = st[0]; s = [float(v) for v in x["size"]]
    return [dict(shape="cyl", center=[float(v) for v in x["center"]], size=[max(s[0], s[1])] * 2 + [s[2]], R=x.get("R") or np.eye(3).tolist(), axis=2, role="pole", rgb=GREY)]

def main(sin, key, detp, vlmp, sout, *flags):
    S = json.load(open(sin)); T = np.array([np.asarray(f["c2w"], float)[:3, 3] for f in S["frames"]])
    n = dict(add=0, grow=0, grow_skip=0)
    det = json.load(open(detp))
    V = [json.loads(l) for l in open(vlmp) if l.strip()] if os.path.exists(vlmp) else []
    def facing(xy):
        """Sign/signal facing: toward ego vehicle's incoming direction (reverse of travel direction at nearest trajectory point), not toward nearest trajectory point (that would be off by 90°)."""
        j = int(np.argmin(np.linalg.norm(T[:, :2] - xy, axis=1))); a, b = max(j - 5, 0), min(j + 5, len(T) - 1)
        t = T[b, :2] - T[a, :2]
        return -t / np.linalg.norm(t) if np.linalg.norm(t) > 0.5 else None
    def to_traj(xy):
        j = np.argmin(np.linalg.norm(T[:, :2] - xy, axis=1)); d = T[j, :2] - xy
        return d / np.linalg.norm(d) if np.linalg.norm(d) > 0.3 else None
    # ---- A add whole poles
    if "--no-add" not in flags:
        for r in V:
            t = r.get("ans")
            if t not in DIA: continue
            if r["n"] >= len(det["cands"]): n["skip_bind"] = n.get("skip_bind", 0) + 1; continue
            c = det["cands"][r["n"]]; xy = np.asarray(c["xy"], float); g = c["ground"]
            # Qwen result must match this detection (coordinates/ground consistent, still a candidate), otherwise skip
            if not c.get("cand") or g is None or np.linalg.norm(xy - np.asarray(r["xy"], float)) > 1e-3 or abs(g - r["ground"]) > 1e-3 or len(set(r.get("frames") or [])) < 2:
                n["skip_bind"] = n.get("skip_bind", 0) + 1; continue
            if any(str(o.get("id", "")).startswith("pm_pole_") and np.linalg.norm(np.asarray(o["parts"][0]["center"][:2]) - xy) < 2.0 for o in S["objects"] if o.get("parts")):
                n["skip_dup"] = n.get("skip_dup", 0) + 1; continue
            d = to_traj(xy)
            if d is None: continue
            sh = seg_height(S, key, xy, g, c["top_hag"])
            # If height cannot be measured, do not add (no type prior); if segmentation height is more than 1.5 m below LiDAR top, they disagree, do not add
            if sh is None: n["skip_noh"] = n.get("skip_noh", 0) + 1; continue
            if sh < c["top_hag"] - 1.5: n["skip_hconf"] = n.get("skip_hconf", 0) + 1; continue
            h = max(c["top_hag"], sh)
            h = float(min(h, 15.0)); dia = DIA[t]
            parts = []; zt = g + h
            if t == "sign_pole":
                ph = 0.75; parts.append(cyl([xy[0], xy[1], g + (h - ph) / 2], dia, h - ph + 0.05, role="post"))
                fd = facing(xy)
                if fd is None: n["skip_face"] = n.get("skip_face", 0) + 1; continue
                parts.append(box(np.array([xy[0], xy[1], zt - ph / 2]) + np.r_[fd, 0] * (dia / 2 + 0.02), [0.06, 0.75, ph], Rz(fd), role="face", rgb=[0.9, 0.9, 0.88]))
            else:
                parts.append(cyl([xy[0], xy[1], g + h / 2], dia, h, role="pole"))
                if t == "street_lamp":
                    dd = np.array([d[0], d[1], 0.])
                    parts.append(cyl(np.array([xy[0], xy[1], zt - 0.1]) + dd * 1.0, 0.1, 2.0, Rax(dd), role="lamp_arm"))
                    parts.append(box(np.array([xy[0], xy[1], zt - 0.2]) + dd * 2.0, [0.7, 0.3, 0.15], Rz(d), role="lamp_head"))
                if t == "traffic_signal":
                    fd = facing(xy)
                    if fd is not None:
                        parts.append(box(np.array([xy[0], xy[1], zt - 0.5]) + np.r_[fd, 0] * (dia / 2 + 0.16), [0.35, 0.35, 1.0], Rz(fd), role="signal_head", rgb=[0.12, 0.12, 0.12]))
            ids = {o.get("id") for o in S["objects"]}; q = 0
            while f"pm_pole_{q:03d}" in ids: q += 1
            o = dict(id=f"pm_pole_{q:03d}", category=CAT[t], kind="static", parts=parts, boxes=aabb_box(parts),
                     provenance=f"pole_miss_v40: LiDAR column (ground {g:.2f}, top_hag {c['top_hag']}) + Qwen 2 views {r.get('per')} -> {t}; "
                                + f"height from photo seg {sh:.1f} m")
            S["objects"].append(o); n["add"] += 1
    # ---- B grow pole height
    if "--no-grow" not in flags:
        z = np.load(ST + key + "/materials/points.npz")["P"]; KT = cKDTree(z[:, :2])
        kids = {}
        for o in S["objects"]:
            if o.get("parent_id"): kids.setdefault(o["parent_id"], []).append(o)
        def shift(p, dz): p["center"] = [p["center"][0], p["center"][1], float(p["center"][2] + dz)]
        def pz(p):
            e = np.abs(np.asarray(p.get("R") or np.eye(3), float)) @ (np.asarray(p["size"], float) / 2); return p["center"][2] - e[2]
        for o in S["objects"]:
            if o.get("category") not in ("pole", "traffic light", "traffic_light") or str(o.get("id", "")).startswith("pm_pole_") or o.get("parent_id"): continue
            # B only grows poles that are a single vertical cylinder with no other parts and no child objects; boxes format accepts only thin boxes (horizontal ≤0.5 m); attachments never move
            # Child objects are allowed only for v6 street-lamp arm/head templates placed on the "LiDAR pole top" (provenance "inferred: photograph lamp ...", bottom within 1.5 m of original pole top):
            # They are placed relative to the truncated pole top and move up together when the pole is raised; poles with other child objects (e.g. signal arms seen by LiDAR) stay unchanged.
            kk = kids.get(o.get("id"), [])
            LAMP = ("inferred: photograph lamp arm + LiDAR shaft", "inferred: photograph lamp head")
            movable = all(str(k.get("provenance", "")).startswith(LAMP) and k.get("parts") and not kids.get(k.get("id")) for k in kk)
            if kk and not movable: n["grow_skip"] += 1; continue
            conv = False; parts = o.get("parts")
            if not parts:
                parts = boxes_to_parts(o); conv = True
                if not parts or max(parts[0]["size"][:2]) > 0.5: n["grow_skip"] += 1; continue
            if len(parts) != 1: n["grow_skip"] += 1; continue
            p = parts[0]
            if p.get("shape") != "cyl" or p.get("center") is None: n["grow_skip"] += 1; continue
            R = np.asarray(p.get("R") or np.eye(3), float)
            if p.get("axis", 2) != 2 or abs(R[2, 2]) < 0.999: n["grow_skip"] += 1; continue
            c = np.asarray(p["center"], float); L = float(p["size"][2]); z0 = c[2] - L / 2; ztop = z0 + L
            ii = KT.query_ball_point(c[:2], 1.5)
            g = float(np.percentile(z[ii, 2], 5)) if len(ii) >= 10 else z0
            if abs(g - z0) > 1.0: g = z0
            top = ztop - g
            sh = seg_height(S, key, c[:2], g, top)
            if sh is None or sh < top + 1.5: continue
            nt = float(min(sh, 15.0))
            # With street-lamp template children, segmentation measures the top of the whole fixture (lamp head); shaft top = measured height − template fixture height above original pole top
            ktop = max([q["center"][2] + (np.abs(np.asarray(q.get("R") or np.eye(3), float)) @ (np.asarray(q["size"], float) / 2))[2] for k in kk for q in k["parts"]] + [ztop])
            dz = (g + nt) - ktop
            if dz < 1.5: continue
            ax = R[:, 2] / np.linalg.norm(R[:, 2]); dl = dz / ax[2]       # extend along pole axis, pole bottom stays fixed
            p["center"] = [float(v) for v in (c + ax * dl / 2)]; p["size"] = [float(p["size"][0]), float(p["size"][1]), float(L + dl)]
            if kk:
                c_top = ztop
                if not all(abs(pz(q) - c_top) <= 1.5 for k in kk for q in k["parts"]):
                    p["center"] = [float(v) for v in c]; p["size"] = [float(p["size"][0]), float(p["size"][1]), float(L)]
                    n["grow_skip"] += 1; continue
                for k in kk:
                    for q in k["parts"]: shift(q, dz)
                    for bx in (k.get("boxes") or []):
                        if isinstance(bx, dict) and bx.get("frame") == -1 and bx.get("center") is not None: shift(bx, dz)
                    prov(k, f"moved up {dz:.1f} m with parent pole (lamp template sat on LiDAR-cut top)")
            if conv: o["parts"] = parts
            # Recompute static boxes from final parts (renderer needs boxes)
            if any(isinstance(x, dict) and x.get("frame") == -1 for x in (o.get("boxes") or [])):
                o["boxes"] = [x for x in o["boxes"] if not (isinstance(x, dict) and x.get("frame") == -1)] + aabb_box(o["parts"])
            prov(o, f"top raised {top:.1f}->{top + dz:.1f} m above ground (fixture top {nt:.1f}) from photo seg (LiDAR top FOV cut)")
            n["grow"] += 1
    if os.path.realpath(sout) == os.path.realpath(sin): raise SystemExit("refuse: output == input")
    json.dump(S, open(sout + ".new", "w"), allow_nan=False); os.replace(sout + ".new", sout)
    print(key, n)

if __name__ == "__main__": main(*sys.argv[1:])

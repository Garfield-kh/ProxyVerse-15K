"""lightfix_v24 fixer: object layer (OT) with light / signal assemblies made whole.  Generic, no per-scene rules.

Per scene: W = the final merged scene (round inputs.json "new"), O = its object layer (inputs "ot").  Loop (<= 8 passes):
  analyze(W) -> violations (lightlib).  Pass kind: while any pole / arm / render violation exists only those are fixed,
  then heads (so heads see the repaired arms).
  render_mismatch / any violating box-only sub-part (arm, head, housing, cap ...): the entity becomes explicit parts = its own
      box (LiDAR / detection fit, same centre / size / R), so the renderer draws exactly that box instead of the category template.
  floating_pole / pole_base_gap / carrier_pole_base_gap: the vertical member is extended down to the local ground (top kept).
  floating_arm: arm kept as measured; at the arm end nearer to a grounded vertical member (<= 3 m) an extension of the arm's own
      cross-section is added to the member axis (+ riser if the member is lower than the arm); with no member in reach a
      grounded pole is added at the arm end that is away from the arm's heads (or, without heads, the end farther from the
      ego trajectory = the kerb side).  Direction and length always come from the arm's own box.
  floating_head: under an arm (<= 1 m horizontally, below it): a hanger to the arm; else nearest grounded vertical member
      (<= 6 m): a horizontal arm from the member axis to the head top (+ riser); else a grounded pole under the head.
Changes go into O (same object ids -> merge_gold3 sees them as the OT layer's changes); ids changed by the bld / vt layers are
never edited -- additions then go into a new object lightfix_<id>_<n> (category pole).
Out: OUT/<key>/scene.json (+ fix_log.json); unchanged scenes are copied so OT_DIR covers all keys."""
import json, os, sys, copy, argparse, math, time, collections
import numpy as np
import lightlib as L

POLE_RGB = list(L.GR.POLE) if hasattr(L.GR, "POLE") else [0.35, 0.35, 0.37]
HEAD_RGB = [0.2, 0.2, 0.22]
LAMP_RGB = [0.85, 0.85, 0.8]
SNAP_ARM = 3.0
SNAP_HEAD = 6.0


def Rz(d):
    d = np.asarray(d, float)[:2]; d = d / max(np.linalg.norm(d), 1e-9)
    return [[float(d[0]), float(-d[1]), 0.0], [float(d[1]), float(d[0]), 0.0], [0.0, 0.0, 1.0]]


def cyl(x, y, z0, z1, r, role):
    return dict(shape="cyl", axis=2, center=[float(x), float(y), float((z0 + z1) / 2)], size=[2 * r, 2 * r, float(z1 - z0)],
                R=[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], rgb=POLE_RGB, role=role)


def hbar(p0, p1, z, w, h, role):
    p0 = np.asarray(p0, float)[:2]; p1 = np.asarray(p1, float)[:2]; L_ = float(np.linalg.norm(p1 - p0))
    m = (p0 + p1) / 2
    return dict(shape="box", center=[float(m[0]), float(m[1]), float(z)], size=[max(L_, 0.05), w, h], R=Rz(p1 - p0 if L_ > 1e-6 else (1, 0)), rgb=POLE_RGB, role=role)


def vbar(x, y, z0, z1, w, role):
    return dict(shape="box", center=[float(x), float(y), float((z0 + z1) / 2)], size=[w, w, float(z1 - z0)], R=[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], rgb=POLE_RGB, role=role)


def envelope(parts):
    pts = []
    for p in parts:
        C = np.asarray(p["center"], float); R = np.asarray(p["R"], float); S = np.asarray(p["size"], float)
        pts.append(np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)]) * S @ R.T + C)
    pts = np.concatenate(pts); lo, hi = pts.min(0), pts.max(0)
    return dict(frame=-1, center=[float(x) for x in (lo + hi) / 2], size=[float(x) for x in np.maximum(hi - lo, 0.02)], R=[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])


def part_rgb(o, mg):
    c = L.cnorm(o)
    if mg["t"] in ("pole", "arm"):
        return POLE_RGB
    return LAMP_RGB if "lamp" in c or "streetlight" in c else HEAD_RGB


def to_parts(o):
    """explicit parts = the entity's own geometry (box -> one box part)."""
    if o.get("parts"):
        return
    mem = L.box_members(o)
    for p in mem:
        p.setdefault("shape", "box"); p["rgb"] = part_rgb(o, L.member_geom(p)); p["role"] = "own_box (lightfix_v24)"
    o["parts"] = mem


class Fixer:
    def __init__(self, W, O, locked, key):
        self.W = W; self.O = O; self.locked = locked; self.key = key
        self.wm = {o["id"]: o for o in W["objects"]}; self.om = {o["id"]: o for o in O["objects"]}
        self.log = []; self.nadd = collections.Counter()

    def solids(self):
        """hard static solids a NEW pole must not enter (vehicles, buildings, walls, barriers ...; vegetation is soft)."""
        if getattr(self, "_sol", None) is None:
            sol = []
            for o in self.W["objects"]:
                c = L.cnorm(o)
                if L.is_support(o) or any(v in c for v in ("tree", "vegetation", "shrub", "bush", "palm", "hedge", "grass")):
                    continue
                if "poly" in o:
                    if o.get("height") and o.get("kind") != "stuff" or (o.get("height") and c in ("building", "wall", "fence")):
                        V = np.asarray(o["poly"], float); z0 = float(V[:, 2].min()); sol.append(("prism", V[:, :2], z0, z0 + float(o["height"])))
                    continue
                if not o.get("boxes"):
                    continue
                if L.is_static(o) or len(o["boxes"]) >= 1 and o.get("kind") != "human":
                    mem = L.box_members(o) if L.is_static(o) else [dict(center=b["center"], R=b["R"], size=b["size"]) for b in o["boxes"]]
                    for p in mem:
                        sol.append(("box", np.asarray(p["center"], float), np.asarray(p["R"], float), np.asarray(p["size"], float)))
            self._sol = sol
        return self._sol

    def pole_free(self, x, y, z0, z1, r):
        zs = np.linspace(z0 + 0.1, z1, max(3, int((z1 - z0) / 0.2)))
        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        pts = np.array([[x + r * math.cos(t), y + r * math.sin(t), z] for z in zs for t in ang] + [[x, y, z] for z in zs])
        for s in self.solids():
            if s[0] == "prism":
                _, V, a0, a1 = s
                m = (pts[:, 2] >= a0) & (pts[:, 2] <= a1) & (pts[:, 0] >= V[:, 0].min()) & (pts[:, 0] <= V[:, 0].max()) & (pts[:, 1] >= V[:, 1].min()) & (pts[:, 1] <= V[:, 1].max())
                if m.any() and any(L._pip(V, px, py) for px, py in pts[m][:64, :2]):
                    return False
            else:
                _, C, R, S = s
                if np.all(np.abs((pts - C) @ R) <= S / 2, axis=1).any():
                    return False
        return True

    def edit(self, oid):
        """the entity to edit (same object in W and O), or None when locked."""
        if oid in self.locked:
            return None
        w = self.wm[oid]
        if oid in self.om:
            self.om[oid].clear(); self.om[oid].update(copy.deepcopy(w))
        else:
            o2 = copy.deepcopy(w); self.O["objects"].append(o2); self.om[oid] = o2
        return w

    def sync(self, oid):
        w = self.wm[oid]
        if w.get("parts"):
            w["boxes"] = [envelope(w["parts"])]
        prov = w.get("lightfix_v24") or []
        w["lightfix_v24"] = prov
        if oid in self.om:
            self.om[oid].clear(); self.om[oid].update(copy.deepcopy(w))

    def add_parts(self, oid, parts, why):
        w = self.edit(oid)
        if w is not None:
            to_parts(w); w["parts"] += parts; w.setdefault("lightfix_v24", []).append(why); self.sync(oid)
        else:
            self.nadd[oid] += 1; nid = f"lightfix_{oid}_{self.nadd[oid]}"
            no = dict(id=nid, category="pole", kind="static", parts=parts, boxes=[envelope(parts)], provenance=f"lightfix_v24: {why} (support for {oid})")
            self.W["objects"].append(no); self.O["objects"].append(copy.deepcopy(no)); self.wm[nid] = no; self.om[nid] = self.O["objects"][-1]
        self.log.append(dict(id=oid, why=why))

    # ---------------------------------------------------------------- anchors from the current analysis
    def anchors(self, a):
        """vertical members (all, with grounded flag) and grounded arms of the current drawn geometry."""
        poles, arms = [], []
        for p in a["prims"]:
            g = a["comp_g"][p["root"]]; pts = p["pts"]
            if p["type"] == "pole":
                xy = pts[:, :2].mean(0); r = float(np.max(np.linalg.norm(pts[:, :2] - xy, axis=1)))
                poles.append(dict(oid=p["oid"], xy=xy, zl=float(p["lo"][2]), zh=float(p["hi"][2]), r=r, tgt=p["tgt"], g=g,
                                  pole=("pole" in L.cnorm(self.wm[p["oid"]]) or p["tgt"])))
            elif p["type"] == "arm" and g:
                xy = pts[:, :2]; m = xy.mean(0); w, v = np.linalg.eigh(np.cov((xy - m).T) + 1e-12 * np.eye(2)); ax = v[:, -1]
                t = (xy - m) @ ax
                arms.append(dict(oid=p["oid"], e0=m + ax * t.min(), e1=m + ax * t.max(), zl=float(p["lo"][2]), zh=float(p["hi"][2])))
        return poles, arms

    @staticmethod
    def seg_dist(q, e0, e1):
        d = e1 - e0; L2 = float(d @ d)
        t = 0.0 if L2 < 1e-9 else float(np.clip((q - e0) @ d / L2, 0, 1))
        return float(np.linalg.norm(q - (e0 + t * d))), e0 + t * d

    # ---------------------------------------------------------------- fixes
    def fix_render(self, oid):
        w = self.edit(oid)
        if w is None:
            return False
        to_parts(w); w.setdefault("lightfix_v24", []).append("render_mismatch: drawn as own box (category template drew it wrong)"); self.sync(oid)
        self.log.append(dict(id=oid, why="to_parts")); return True

    def fix_pole_down(self, oid, G):
        w0 = self.wm[oid]; mem = L.box_members(w0)
        gi = [i for i, p in enumerate(mem) if L.member_geom(p)["t"] == "pole"]
        if not gi:
            gi = [min(range(len(mem)), key=lambda i: L.member_geom(mem[i])["zl"])]
        i = min(gi, key=lambda i: L.member_geom(mem[i])["zl"]); mg = L.member_geom(mem[i])
        gz, gd = G.z(float(mg["C"][0]), float(mg["C"][1]))
        if gz is None:
            return False
        z0 = gz - 0.05
        if mg["zl"] <= z0 + L.GTOL:
            return False
        w = self.edit(oid)
        if w is None:
            self.add_parts(oid, [cyl(mg["C"][0], mg["C"][1], z0, mg["zl"] + 0.1, max(0.06, min(mg["W"], mg["L"]) / 2), "pole_extension")], f"pole base {mg['zl'] - gz:.2f} m above ground -> extension")
            return True
        if w.get("parts"):
            p = w["parts"][i]; zh = mg["zh"]
            p["center"][2] = float((z0 + zh) / 2)
            S = list(p["size"]); R = np.asarray(p["R"], float); ax = int(np.argmax(np.abs(R[2, :])))
            if p.get("shape") == "cyl":
                ax = int(p.get("axis", 2))
            S[ax] = float(zh - z0); p["size"] = S
        else:
            b = w["boxes"][0]; R = np.asarray(b["R"], float); ax = int(np.argmax(np.abs(R[2, :]))); zh = mg["zh"]
            b["center"][2] = float((z0 + zh) / 2); S = list(b["size"]); S[ax] = float(zh - z0); b["size"] = S
        w.setdefault("lightfix_v24", []).append(f"pole base {mg['zl'] - gz:.2f} m above ground -> extended to ground")
        self.sync(oid); self.log.append(dict(id=oid, why="pole_down", gap=round(mg["zl"] - gz, 2))); return True

    def fix_part_down(self, oid, p, a, G):
        """parts entity: drawn primitive p (= part p['k']) is a vertical member hanging in the air -> extend its bottom down to the
        highest support top right below it (same axis, <= r + 0.3 m) or to the ground."""
        w0 = self.wm[oid]
        if not w0.get("parts") or p["k"] >= len(w0["parts"]):
            return self.fix_pole_down(oid, G)
        pts = p["pts"]; xy = pts[:, :2].mean(0); r = float(np.max(np.linalg.norm(pts[:, :2] - xy, axis=1))); zb = float(p["lo"][2])
        tgt = None
        for q in a["prims"]:
            if q is p or q["hi"][2] > zb + 0.05 or not a["comp_g"][q["root"]]:
                continue
            qxy = q["pts"][:, :2]
            if np.min(np.linalg.norm(qxy - xy, axis=1)) <= r + 0.3:
                tgt = float(q["hi"][2]) if tgt is None else max(tgt, float(q["hi"][2]))
        gz, gd = G.z(float(xy[0]), float(xy[1]))
        z0 = tgt - 0.02 if tgt is not None else (gz - 0.05 if gz is not None else None)
        if z0 is None or zb - z0 <= 0.0:
            return False
        w = self.edit(oid)
        if w is None:
            self.add_parts(oid, [cyl(xy[0], xy[1], z0, zb + 0.1, max(0.05, r), "member_extension")], f"part {p['k']} hanging {zb - z0:.2f} m -> extension")
            return True
        part = w["parts"][p["k"]]; R = np.asarray(part["R"], float)
        ax = int(part.get("axis", 2)) if part.get("shape") == "cyl" else int(np.argmax(np.abs(R[2, :])))
        zh = float(p["hi"][2]); S = list(part["size"]); S[ax] = float(zh - z0); part["size"] = S; part["center"][2] = float((zh + z0) / 2)
        w.setdefault("lightfix_v24", []).append(f"part {p['k']} hanging {zb - z0:.2f} m -> extended down to {'support' if tgt is not None else 'ground'}")
        self.sync(oid); self.log.append(dict(id=oid, why="part_down", part=p["k"], gap=round(zb - z0, 2))); return True

    def heads_near(self, e0, e1, z):
        out = []
        for o in self.W["objects"]:
            if not L.is_target(o):
                continue
            for p in L.box_members(o):
                mg = L.member_geom(p)
                if mg["t"] == "head" and abs(mg["C"][2] - z) < 2.5 and self.seg_dist(mg["C"][:2], e0, e1)[0] < 1.5:
                    out.append(mg["C"][:2])
        return out

    def fix_arm(self, oid, poles, G, fl):
        w0 = self.wm[oid]; done = False
        for p in L.box_members(w0):
            mg = L.member_geom(p)
            if mg["t"] != "arm" or not any(np.linalg.norm(f["pts"].mean(0) - mg["C"]) < 0.5 for f in fl):
                continue
            ends = [mg["C"][:2] - mg["ax"][:2] * mg["L"] / 2, mg["C"][:2] + mg["ax"][:2] * mg["L"] / 2]
            z = float(mg["C"][2]); th = max(0.08, mg["zh"] - mg["zl"]); wd = max(0.08, mg["W"])
            mid = None
            for q in poles:          # a vertical member right under the arm (mast-arm mounted mid-span): riser to the arm
                if q["zl"] > z or q["zh"] < z - 1.5:
                    continue
                d, foot = self.seg_dist(q["xy"], ends[0], ends[1])
                if d <= max(0.5, q["r"] + wd) and (mid is None or d < mid[0]):
                    mid = (d, q, foot)
            if mid is not None:
                d, q, foot = mid; parts = []
                if not q["g"]:
                    self.fix_pole_down(q["oid"], G)
                if q["zh"] < z - th / 2 + 0.02:
                    parts.append(cyl(q["xy"][0], q["xy"][1], q["zh"] - 0.05, z + th / 2, max(0.06, q["r"]), "riser_pole_to_arm"))
                if d > q["r"] + wd / 2:
                    parts.append(hbar(q["xy"], foot, z, wd, th, "bracket_pole_to_arm"))
                if parts:
                    self.add_parts(oid, parts, f"pole {q['oid']} beside the arm ({d:.2f} m): " + "+".join(p["role"] for p in parts))
                done = True
                continue
            best = None
            for k, e in enumerate(ends):
                for q in poles:
                    if q["zl"] > z or q["zh"] < z - 1.0:
                        continue
                    d = float(np.linalg.norm(q["xy"] - e)); sc = d - (0.0 if q["pole"] else -1.0)
                    if d <= SNAP_ARM and (best is None or sc < best[3]):
                        best = (d, k, q, sc)
            if best is not None:
                d, k, q, _ = best; parts = []
                if not q["g"]:
                    self.fix_pole_down(q["oid"], G)
                if d > q["r"] * 0.5:
                    parts.append(hbar(ends[k], q["xy"], z, wd, th, "arm_extension_to_pole"))
                if q["zh"] < z + th / 2:
                    parts.append(cyl(q["xy"][0], q["xy"][1], q["zh"] - 0.05, z + th / 2, max(0.06, q["r"]), "riser_to_arm"))
                if parts:
                    self.add_parts(oid, parts, f"arm end -> pole {q['oid']} ({d:.2f} m)")
                else:
                    self.edit(oid) and (to_parts(self.wm[oid]), self.sync(oid))
                done = True
            else:
                hs = self.heads_near(ends[0], ends[1], z)
                if hs:
                    hc = np.mean(hs, axis=0); k = int(np.argmax([np.linalg.norm(e - hc) for e in ends])); src = "end away from its heads"
                else:
                    cams = G.cams[:, :2] if len(G.cams) else np.zeros((1, 2))
                    k = int(np.argmax([np.min(np.linalg.norm(cams - e, axis=1)) for e in ends])); src = "end away from the ego path (kerb side)"
                cand = []
                for kk in (k, 1 - k):
                    inward = ends[1 - kk] - ends[kk]; inward = inward / max(np.linalg.norm(inward), 1e-9)
                    cand += [(kk, ends[kk] + inward * s_) for s_ in np.arange(0.0, min(1.51, mg["L"] * 0.3), 0.25)]
                placed = False
                for kk, e in cand:
                    gz, gd = G.z(float(e[0]), float(e[1]))
                    if gz is None or not self.pole_free(e[0], e[1], gz - 0.05, z + th / 2, 0.12):
                        continue
                    where = src if kk == k else "other end (first choice blocked by a solid)"
                    self.add_parts(oid, [cyl(e[0], e[1], gz - 0.05, z + th / 2, 0.12, "new_pole_for_arm")], f"no pole within {SNAP_ARM} m: new grounded pole at the {where}, {np.linalg.norm(e - ends[kk]):.2f} m in from the end")
                    placed = done = True; break
                if not placed:
                    self.log.append(dict(id=oid, why="UNFIXED: every pole spot along the arm ends is blocked by a solid"))
        if not done:
            return False
        w = self.edit(oid)
        if w is not None:
            to_parts(w); self.sync(oid)
        return True

    def fix_head(self, oid, poles, arms, G, fl):
        pts = np.concatenate([f["pts"] for f in fl])      # the floating drawn primitives of this entity
        zl = float(pts[:, 2].min()); zh = float(pts[:, 2].max()); c = pts[:, :2].mean(0)
        # 1) under a grounded arm
        best = None
        for a in arms:
            if a["oid"] == oid:
                continue
            d, foot = self.seg_dist(c, a["e0"], a["e1"])
            if d <= 1.0 and a["zl"] >= zh - 0.6 and a["zl"] - zh <= 2.5 and (best is None or d < best[0]):
                best = (d, a, foot)
        if best is not None:
            d, a, foot = best; parts = []
            if d > 0.05:
                parts.append(hbar(c, foot, zh - 0.06, 0.08, 0.08, "bracket_to_arm"))
                parts.append(vbar(foot[0], foot[1], zh - 0.1, a["zl"] + 0.02, 0.08, "hanger_to_arm"))
            else:
                parts.append(vbar(c[0], c[1], zh - 0.05, a["zl"] + 0.02, 0.08, "hanger_to_arm"))
            self.add_parts(oid, parts, f"head hung on arm {a['oid']} ({d:.2f} m)"); return True
        # 2) nearest grounded vertical member -> new arm at head top
        best = None
        for q in poles:
            if q["zl"] > zl or q["zh"] < zl - 1.0:
                continue
            d = float(np.linalg.norm(q["xy"] - c)); sc = d - (0.5 if q["tgt"] else 0) + (0 if q["pole"] else 1.0)
            if d <= SNAP_HEAD and (best is None or sc < best[0]):
                best = (sc, d, q)
        if best is not None:
            _, d, q = best; za = zh + 0.04; parts = []
            if not q["g"]:
                self.fix_pole_down(q["oid"], G)
            if d > q["r"] + 0.05:
                parts.append(hbar(q["xy"], c, za, 0.12, 0.12, "arm_pole_to_head"))
            if q["zh"] < za + 0.06:
                parts.append(cyl(q["xy"][0], q["xy"][1], q["zh"] - 0.05, za + 0.06, max(0.06, q["r"]), "riser_to_arm"))
            if d > 0.05:
                parts.append(vbar(c[0], c[1], zh - 0.05, za, 0.08, "head_mount"))
            self.add_parts(oid, parts, f"head -> pole {q['oid']} ({d:.2f} m): arm from the pole axis to the head")
            return True
        # 3) own grounded pole
        gz, gd = G.z(float(c[0]), float(c[1]))
        if gz is None:
            return False
        if not self.pole_free(c[0], c[1], gz - 0.05, zl - 0.05, 0.07):
            self.log.append(dict(id=oid, why="UNFIXED: no pole / arm in reach and the spot under the head is blocked by a solid")); return False
        self.add_parts(oid, [cyl(c[0], c[1], gz - 0.05, zl + 0.05, 0.07, "new_pole_for_head")], "no pole / arm in reach: new grounded pole under the head")
        return True


def structure_ok(a, W):
    """floating components that rest on / are fixed to a structure (building, wall, bridge ...) count as supported."""
    ST = ("building", "wall", "bridge", "overpass", "roof", "gantry", "tunnel", "shelter", "station", "platform", "facade")
    sol = []
    for o in W["objects"]:
        c = L.cnorm(o)
        if not any(s in c for s in ST) or L.is_support(o):
            continue
        if "poly" in o and o.get("height"):
            V = np.asarray(o["poly"], float); z0 = float(V[:, 2].min()); sol.append(("prism", V[:, :2], z0, z0 + float(o["height"])))
        elif L.is_static(o):
            for p in L.box_members(o):
                sol.append(("box", np.asarray(p["center"], float), np.asarray(p["R"], float), np.asarray(p["size"], float)))
    if not sol:
        return set()
    bad_roots = {p["root"] for p in a["prims"] if not a["comp_g"][p["root"]]}
    ok = set()
    for r in bad_roots:
        pts = np.concatenate([p["pts"] for p in a["prims"] if p["root"] == r])
        if len(pts) > 3000:
            pts = pts[np.random.default_rng(0).choice(len(pts), 3000, replace=False)]
        for s in sol:
            if s[0] == "prism":
                _, V, z0, z1 = s
                lo = V.min(0) - L.TOL; hi = V.max(0) + L.TOL
                m = (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]) & (pts[:, 2] >= z0 - L.TOL) & (pts[:, 2] <= z1 + L.TOL)
                if m.any() and any(L._pip(V, x, y) for x, y in pts[m][:200, :2]):
                    ok.add(r); break
            else:
                _, C, R, S = s
                q = (pts - C) @ R
                if np.all(np.abs(q) <= S / 2 + L.TOL, axis=1).any():
                    ok.add(r); break
    return ok


def analyze_s(W):
    a = L.analyze(W, want_prims=True)
    ok = structure_ok(a, W)
    if ok:
        for r in ok:
            a["comp_g"][r] = True
        a["viol"] = [v for v in a["viol"] if not (v["kind"].startswith("floating") and _root_of(a, v) in ok)]
    a["structure_supported"] = len(ok)
    return a


def _root_of(a, v):
    for p in a["prims"]:
        if p["oid"] == v["id"] and p["k"] == v["prim"]:
            return p["root"]
    return None


def run(key, I, out_dir, max_pass=10):
    W = json.load(open(I["new"])); O = json.load(open(I["ot"])); B = json.load(open(I["base"]))
    bi = {o["id"]: o for o in B["objects"]}; locked = set()
    for n in ("bld", "vt"):
        S = {o["id"]: o for o in json.load(open(I[n]))["objects"]}
        locked |= {i for i in bi if (i not in S or S[i] != bi[i])}
    F = Fixer(W, O, locked, key)
    a = analyze_s(W); before = a["viol"]; hist = [len(before)]
    for it in range(max_pass):
        v = a["viol"]
        if not v:
            break
        G = a["ground"]; poles, arms = F.anchors(a)
        tiers = [("render_mismatch", "floating_pole", "pole_base_gap", "carrier_pole_base_gap"), ("floating_arm",), ("floating_head",)]
        flo = collections.defaultdict(list)
        for p in a["prims"]:
            if not a["comp_g"][p["root"]]:
                flo[p["oid"]].append(p)
        pk = {(p["oid"], p["k"]): p for p in a["prims"]}
        changed = 0
        for tier in tiers:
            todo = [x for x in v if x["kind"] in tier]
            if not todo:
                continue
            seen = set()
            for x in sorted(todo, key=lambda x: tier.index(x["kind"])):
                oid = x["id"]
                if x["kind"] == "render_mismatch":
                    if (oid, "r") not in seen:
                        seen.add((oid, "r")); changed += F.fix_render(oid)
                elif x["kind"] in ("floating_pole", "pole_base_gap", "carrier_pole_base_gap"):
                    if (oid, "p") in seen:
                        continue
                    seen.add((oid, "p")); p = pk.get((oid, x["prim"]))
                    changed += F.fix_part_down(oid, p, a, G) if (p is not None and F.wm[oid].get("parts")) else F.fix_pole_down(oid, G)
                elif x["kind"] == "floating_arm":
                    if (oid, "a") not in seen:
                        seen.add((oid, "a")); changed += F.fix_arm(oid, poles, G, flo[oid])
                elif x["kind"] == "floating_head":
                    if (oid, "h") in seen or not flo[oid]:
                        continue
                    seen.add((oid, "h"))
                    if L.is_subpart(F.wm[oid]) and not F.wm[oid].get("parts") and oid not in locked:
                        F.fix_render(oid); changed += 1
                        continue                   # re-analyse first: the own box may already touch its support
                    groups = collections.defaultdict(list)
                    for p in flo[oid]:
                        groups[p["root"]].append(p)
                    for r, ps in groups.items():
                        p = max(ps, key=lambda q: len(q["pts"]))
                        changed += F.fix_head(oid, poles, arms, G, [p])
            if changed:
                break
        a = analyze_s(W); hist.append(len(a["viol"]))
        if not changed:
            break
    after = a["viol"]
    os.makedirs(f"{out_dir}/{key}", exist_ok=True)
    cf = dict(O.get("converted_from") or {}); cf["lightfix_v24"] = f"lightfix_v24 fix_lights.py on {I['ot']} (final checked: {I['new']})"; O["converted_from"] = cf
    json.dump(O, open(f"{out_dir}/{key}/scene.json", "w"))
    lg = dict(key=key, ot_in=I["ot"], final_in=I["new"], n_before=len(before), n_after=len(after), passes=hist, locked_hit=sorted({l["id"] for l in F.log} & locked),
              fixes=F.log, before=before, after=after, structure_supported=a.get("structure_supported", 0))
    json.dump(lg, open(f"{out_dir}/{key}/fix_log.json", "w"), indent=1)
    return key, len(before), len(after), hist, len(F.log)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import glob
    ap = argparse.ArgumentParser(); ap.add_argument("--round_dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--keys", default="")
    ap.add_argument("-j", type=int, default=24)
    a = ap.parse_args()
    jobs = []
    for f in sorted(glob.glob(a.round_dir + "/*/inputs.json")):
        k = os.path.basename(os.path.dirname(f))
        if ".bak" in k or (a.keys and k not in open(a.keys).read().split()):
            continue
        I = json.load(open(f))
        if I.get("new"):
            jobs.append((k, I))
    with ProcessPoolExecutor(a.j) as ex:
        futs = [ex.submit(run, k, I, a.out) for k, I in jobs]
        tb = ta = 0
        for fu in futs:
            k, b, af, h, nf = fu.result(); tb += b; ta += af
            if b or af:
                print(k, "before", b, "after", af, "passes", h, "fixes", nf, flush=True)
    print("TOTAL before", tb, "after", ta)

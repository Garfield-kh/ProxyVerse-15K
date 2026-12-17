"""sim2blockout second-batch main flow (SimReady shelf zones / Infinigen dining room): (1) read -> (3) structure layer -> (4) per-class fit -> (5) gate (with gate_marginal)
-> support / mounting -> (6) visibility -> (7) assembly + validation (validate_v03 wrapper). SAGE's build_scene.py is untouched.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python build_sim.py {simready|infinigen} OUT_DIR [--legacy-furniture]
  --legacy-furniture: tables / chairs use the SAGE fitters (fitters.fit_table / fit_seat), only for the before/after comparison of the task acceptance.
Gate (definition): three-view silhouette IoU >= 0.7 and chamfer <= 3% of the diagonal (thin items: chamfer only); vIoU only reported.
  If neither passes: keep the best template candidate if it is closer to the original mesh than a single envelope (smaller chamfer and higher silhouette IoU), marked gate_marginal;
  potted plants fall back to "pot + 1 canopy envelope" (fit_plant_canopy), not a single box; everything else falls back to obb.
"""
import csv, hashlib, json, os, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rendering as RD           # import first: sys.path gets the v02 renderer dir / common/scripts
import v02_lib as L
import v02_render as VR
import tmpl_ext_v03 as X
import validate_v03 as VV
import meshops as M
import fitters as FT
import fitters_v03 as F3
import structure as ST
import structure_v03 as S3
import quality as Q
from scipy.spatial import cKDTree

TIMES = {}
LIC = {
    "simready": dict(spdx="CC-BY-4.0", dataset="NVIDIA PhysicalAI-SimReady-Warehouse-01 v1.1.0 (metro shelving section)",
                     url="https://huggingface.co/datasets/nvidia/PhysicalAI-SimReady-Warehouse-01/blob/c7fe115cb79c7ddbd0532630d7768b5736b0ecc4/README.md",
                     attribution="NVIDIA Corporation, CC BY 4.0", modifications="USD instance expansion and triangulation; this blockout is parametric template geometry, not the original asset"),
    "infinigen": dict(spdx="BSD-3-Clause (generator code; GPLv3 submodule)", dataset="Infinigen Indoors HelloRoom DiningRoom seed 0",
                      url="https://github.com/princeton-vl/infinigen/blob/b11700ebac77695d8f53538705cfdc0cd890c54d/LICENSE",
                      attribution="Princeton VL Infinigen; output license as recorded by the data exporter", modifications="generator meshes fitted into a parametric blockout via sim2blockout"),
}


def tick(name, t0):
    TIMES[name] = round(time.time() - t0, 2)
    print(f"[{name}] {TIMES[name]} s", flush=True)
    return time.time()


def rel(p):
    return os.path.relpath(p, X.L.__dict__.get("P", RD.P)) if p.startswith("/") else p


def safe_id(s):
    s = re.sub(r"[^A-Za-z0-9_]", "_", s)
    return s if re.match(r"[A-Za-z_]", s) else "_" + s


def load_mapping(ds):
    m = json.load(open(f"{HERE}/class_mapping_{ds}.json"))
    return m


def lookup(m, key):
    for e in m["entries"]:
        if re.search(e["match"], key or ""):
            return e
    raise KeyError(f"no mapping for {key!r}")


def to_world(part, T):
    R = T[:3, :3]; t = T[:3, 3]
    d = {k: v for k, v in part.items() if not k.startswith("_")}
    d["center"] = [round(float(x), 5) for x in (R @ np.array(part["center"], float) + t)]
    d["R"] = np.round(R @ np.array(part.get("R", np.eye(3)), float), 8).tolist()
    d["size_xyz"] = [round(float(x), 5) for x in part["size_xyz"]]
    return d


# ------------------------------------------------------------------ candidates
def candidates(c, fz, legacy):
    out = []
    if fz == "fit_table_v03":
        f, why = (FT.fit_table(c) if legacy else F3.fit_table_v03(c))
        out.append(("table", f, "fit_table(SAGE)" if legacy else "fit_table_v03", why))
    elif fz == "fit_seat_v03":
        if legacy:
            for allow in (True, False):
                f, why = FT.fit_seat(c, allow_legs=allow); out.append(("seat", f, f"fit_seat(SAGE, allow_legs={allow})", why))
        else:
            f, why = F3.fit_seat_v03(c); out.append(("seat", f, "fit_seat_v03", why))
    elif fz == "fit_rack":
        f, why = F3.fit_rack(c); out.append(("shelf_open_v03", f, "fit_rack", why))
    elif fz.startswith("fit_boards_v03"):
        tpl = fz.split(":")[1]; f, why = F3.fit_boards_v03(c, tpl); out.append((tpl, f, f"fit_boards_v03({tpl})", why))
    elif fz == "fit_pallet":
        f, why = F3.fit_pallet(c); out.append(("pallet", f, "fit_pallet", why))
    elif fz == "fit_small":
        a, wa = FT.fit_stack(c, "body", kmax=3); b, wb = FT.fit_split(c, 3)
        out += [("small_object", a, "fit_stack(body)", wa), ("small_object", b, "fit_split(3)", wb)]
    elif fz == "fit_plant":
        f, why = FT.fit_stack(c, "plant", kmax=4); out.append(("potted_plant", f, "fit_stack(plant)", why))
    elif fz.startswith("fit_split_as"):
        role = fz.split(":")[1]; f, why = F3.fit_split_as(c, role); out.append(("ramp", f, f"fit_split_as({role})", why))
    else:
        raise ValueError(fz)
    return out


def ent_local(tpl, f, cls):
    e = dict(id="tmp", layer="object", template=tpl, motion="S", parts=f["parts"], pose=None)
    e["class"] = cls
    return e


def mrow(fname, tpl, f, m, ok):
    return dict(fitter=fname, template=tpl, variant=f.get("variant") if f else None, viou=round(m["viou"], 3), sil_iou=round(m["sil_iou"], 3),
                chamfer_m=round(m["chamfer"], 4), chamfer_rel=round(m["chamfer_rel"], 4), thin=m["thin"],
                parts=sum(len(v) for v in f["parts"].values()) if f else 1, passed=ok, params=(f or {}).get("params"), notes=(f or {}).get("notes"))


def fit_object(o, mp, legacy):
    """Fit in the local frame + gate -> (status, tpl, fit, row, tried, m). status in pass / gate_marginal / degraded."""
    c = FT.Ctx(o["V_local"], o["F"])
    V, Fc = o["V_local"], o["F"]
    tried = []; best_pass = None; best_any = None
    for tpl, f, fname, why in candidates(c, mp["fitter"], legacy):
        if f is None:
            tried.append(dict(fitter=fname, error=why)); continue
        tpl = f.get("template") or tpl
        m = Q.metrics(ent_local(tpl, f, mp["class"]), V, Fc); ok = Q.passes(m)
        r = mrow(fname, tpl, f, m, ok); tried.append(r)
        if ok and (best_pass is None or (mp["fitter"] == "fit_small" and m["sil_iou"] > best_pass[3]["sil_iou"] + 0.02)):
            best_pass = (tpl, f, r, m)
        if best_any is None or m["chamfer_rel"] < best_any[3]["chamfer_rel"]:
            best_any = (tpl, f, r, m)
    if best_pass:
        return ("pass",) + best_pass + (tried, None)
    fo, _ = FT.fit_envelope(c, "body")
    mo = Q.metrics(ent_local("obb", fo, mp["class"]), V, Fc)
    ro = mrow("obb", "obb", fo, mo, Q.passes(mo)); ro["parts"] = 1
    if best_any and best_any[3]["chamfer"] < mo["chamfer"] and best_any[3]["sil_iou"] > mo["sil_iou"]:
        tried.append(ro)
        why = (f"gate fail (silhouette IoU {best_any[3]['sil_iou']:.3f}, chamfer/diagonal {best_any[3]['chamfer_rel']:.4f}), but closer to the original mesh than a single envelope"
               f"(envelope: silhouette {mo['sil_iou']:.3f}, chamfer/diagonal {mo['chamfer_rel']:.4f}) -> keep template, gate_marginal")
        return ("gate_marginal",) + best_any + (tried, why)
    if mp["fitter"] == "fit_plant":
        f, w = F3.fit_plant_canopy(c)
        if f is not None:
            m = Q.metrics(ent_local("potted_plant", f, mp["class"]), V, Fc)
            r = mrow("fit_plant_canopy", "potted_plant", f, m, Q.passes(m)); tried.append(r)
            if r["passed"]:
                return ("pass", "potted_plant", f, r, m, tried, None)
            tried.append(ro)
            why = f"potted plant gate fail: fall back to one envelope for pot + canopy (silhouette {m['sil_iou']:.3f}, chamfer/diagonal {m['chamfer_rel']:.4f}), not a whole-object box"
            return ("degraded", "potted_plant", f, r, m, tried, why)
    tried.append(ro)
    reasons = "; ".join(f"{x.get('fitter')}: " + (x.get("error") or f"silhouette IoU {x['sil_iou']} chamfer/diagonal {x['chamfer_rel']}") for x in tried[:-1])
    return ("degraded", "obb", None, ro, mo, tried, f"gate fail and template is not better than the envelope; fall back to 1 envelope ({reasons})")


# ------------------------------------------------------------------ main flow
def main(ds, out, legacy=False):
    T0 = time.time(); os.makedirs(out, exist_ok=True)
    ext_ids = X.register()
    A = __import__(f"{ds}_adapter")
    t = time.time()
    src = A.load_scene(); clips = [A.load_clip(k) for k in range(A.n_clips())]
    mp_doc = load_mapping(ds); objs = src["objects"]
    t = tick("1_read", t)
    sources = {
        f"{ds}_semantic": dict(kind="annotation", ref=("SimReady native semantics (catalog label / Wikidata q_code) + USD prim names" if ds == "simready"
                                                        else "Infinigen generator factory names source_factory / room structure naming (engine annotation)"), inputs=[f"data_sim/{ds}/scene/results/instances.json"]),
        f"{ds}_transform": dict(kind="annotation", ref=("world matrix transform_world after USD composition (de-scaled, columns reordered to Z-up)" if ds == "simready"
                                                         else "Blender source_matrix_world (object orientation / origin; vertices are already in world coordinates)"), inputs=[f"data_sim/{ds}/scene/results/instances.json"]),
        f"{ds}_mesh": dict(kind="annotation", ref="bounding box of the original mesh in the object local frame (full length)", inputs=[f"data_sim/{ds}/scene/results/geometry"]),
        "class_map": dict(kind="annotation", ref=f"code_sim/sim2blockout/class_mapping_{ds}.json: source type -> classes-0.2 (per-rule mapping in the table)",
                          inputs=[f"code_sim/sim2blockout/class_mapping_{ds}.json"]),
    }
    ents = []; gt = {}; gate_rows = []; excluded = []; struct_extra_gt = []
    cams_all = np.concatenate([[np.array(f["c2w"])[:3, 3] for f in cl["frames"]] for cl in clips])
    floors = {}; ceilings = {}; walls = []
    # ---------------- (3) structure layer
    if ds == "simready":
        geom, info = S3.inferred_floor(objs)
        sources["infer:floor"] = dict(kind="inferred", ref="no building layer in the source: convex hull of the bottom footprints of objects with bottom |z| <= 2 cm = floor polygon (inferred from support contacts, physical constraint); 5 cm thickness is for rendering only (prior)",
                                      inputs=["instances.json"], **info)
        e = dict(id="floor_inferred", layer="structure", **{"class": "floor"}, subtype=None, src_cls="(none: inferred from support contacts)",
                 template="floor_slab", motion="S", geom=geom, provenance={"class": "infer:floor", "geom": "infer:floor", "geom.thickness": "infer:floor"},
                 presence="present", extent=dict(scope="partial"), notes=dict(simplified="source data has no floor mesh; inferred from support contacts, no extrapolation beyond the convex hull"))
        ents.append(e); gt[e["id"]] = []; floors[e["id"]] = dict(z=info["plane_z"], poly=np.array(geom["outer_uv"]))
    else:
        rooms = {}
        for o in objs:
            if o["is_architecture"] and o["room"]:
                rooms.setdefault(o["room"], {})[o["src_type"]] = o
        room_geo = {}
        for r, d in sorted(rooms.items()):
            gf, inf = ST.fit_slab(d["floor"]["V_world"], d["floor"]["F"], up=True)
            gc, inc = ST.fit_slab(d["ceiling"]["V_world"], d["ceiling"]["F"], up=False)
            room_geo[r] = dict(wall=(d["wall"]["V_world"], d["wall"]["F"]), exterior=(d["exterior"]["V_world"], d["exterior"]["F"]), floor_outer=np.array(gf["outer_uv"]))
            for kind, g, info, oo in (("floor", gf, inf, d["floor"]), ("ceiling", gc, inc, d["ceiling"])):
                eid = f"{kind}_{safe_id(r)}"; sid = f"fit:{eid}"
                sources[sid] = dict(kind="fitted", ref=f"structure.fit_slab ({kind} mesh at 1 cm grid)", inputs=oo["inputs"], **{k: v for k, v in info.items() if k in ("area_m2", "plane_z")})
                ents.append(dict(id=eid, layer="structure", **{"class": kind}, subtype=None, src_cls=oo["src_name"], template=f"{kind}_slab", motion="S", geom=g,
                                 provenance={"class": "class_map", "geom": sid, "geom.thickness": sid}, presence="present", extent=dict(scope="full"), room=r))
                gt[eid] = [(oo["V_world"], oo["F"])]
                (floors if kind == "floor" else ceilings)[eid] = dict(z=g["frame"]["origin"][2], poly=np.array(gf["outer_uv"]), room=r)
        # the room containing the camera first (partition wall observation faces taken on this side)
        cnt = {r: int(L.point_in_poly(cams_all[:, :2], g["floor_outer"]).sum()) for r, g in room_geo.items()}
        rank = {r: i for i, r in enumerate(sorted(cnt, key=lambda r: (-cnt[r], r)))}
        walls = S3.build_walls(room_geo, rank)
        for w in walls:
            sid = f"fit:{w['id']}"
            sources[sid] = dict(kind="fitted", ref=f"structure_v03.build_walls (per-room wall inner-surface plane clustering + partition dedup); thickness source: {w['thickness_source']}",
                                inputs=rooms[w["room"]]["wall"]["inputs"] + rooms[w["room"]]["exterior"]["inputs"], n_openings=len(w["geom"]["openings"]), thickness=w["geom"]["thickness"])
            e = dict(id=w["id"], layer="structure", **{"class": "wall"}, subtype=None, src_cls=f"{w['room']}/0.wall", template="wall", motion="S", geom=w["geom"],
                     provenance={"class": "class_map", "geom": sid, "geom.thickness": sid}, presence="present", extent=dict(scope="full"), room=w["room"],
                     notes=dict(partner_room=w["partner_room"], thickness_source=w["thickness_source"]))
            if not w["thickness_known"]:
                e["missing"] = {"geom.thickness": "not_observed"}
            ents.append(e); gt[e["id"]] = []
        # wall GT meshes: attached per room to the room's first wall segment (only for visibility / occlusion, no per-wall metrics)
        for r, d in rooms.items():
            wid = next((w["id"] for w in walls if w["room"] == r), None)
            if wid:
                gt[wid] += [(d["wall"]["V_world"], d["wall"]["F"]), (d["exterior"]["V_world"], d["exterior"]["F"])]
        room_info = dict(camera_frames_in_room=cnt, priority=sorted(rank, key=rank.get))
        for o in objs:
            if o["src_type"] == "skirtingboard_support":
                mpx = lookup(mp_doc, "skirtingboard_support")
                excluded.append(dict(id=o["id"], src=o["src_name"], reason=mpx["rule"], triangles=int(len(o["F"]))))
                fl = next(iter(floors)); gt[fl] = gt[fl] + [(o["V_world"], o["F"])]     # kept in the GT render (occlusion), not drawn in the blockout
        # doors / windows
        for o in objs:
            if o["is_architecture"]:
                continue
            mp = lookup(mp_doc, o["src_type"])
            if not mp["fitter"].startswith("structure:"):
                continue
            kind = mp["fitter"].split(":")[1]
            p = np.array(o["source_matrix_world"])[:3, 3]
            hb = S3.host_wall(p, walls)
            if hb is None:
                cV = o["V_world"].mean(0); hb = S3.host_wall(cV, walls)
            eid = o["id"]; sid = f"fit:{eid}"
            if hb is None:
                excluded.append(dict(id=eid, src=o["src_name"], reason="no host wall opening found (door / window origin is not inside any wall opening)", triangles=int(len(o["F"]))))
                continue
            _, w, op = hb; g = w["geom"]; a, u, ww, Lw = ST.wall_frame(g)
            corners = [np.round(q, 4).tolist() for q in S3.opening_corners(g, op)]
            cc, s3, Rb = ST.obb_of(o["V_world"])
            if kind == "door":                       # door leaves: thickness direction from the 10-90 percentiles (handles do not thicken the leaf), length / height from the 1-99 percentiles
                Xs = M.sample_surface(o["V_world"], o["F"], 40000)
                Lc = (Xs - cc) @ Rb
                qa = np.array([np.percentile(Lc[:, k], 1 if k != 1 else 10) for k in range(3)]); qb = np.array([np.percentile(Lc[:, k], 99 if k != 1 else 90) for k in range(3)])
                qa[2], qb[2] = Lc[:, 2].min(), Lc[:, 2].max()
                cc = cc + Rb @ ((qa + qb) / 2); s3 = qb - qa
            if kind == "door":
                ang = float(np.degrees(np.arccos(min(1.0, abs(Rb[:2, 0] @ u[:2])))))
                state = "closed" if ang < 5 else "open"
                parts = {"leaf": [dict(shape="box", center=cc.tolist(), size_xyz=s3.tolist(), R=Rb.tolist())]}
                variant = "door_leaf"; extra = dict(state=state, door_leaf_angle_deg=round(ang, 2))
                ref = "door leaf mesh OBB (structure.obb_of); host wall opening = the opening measured on the wall segment; door leaf counts as closed when its long axis is < 5 deg from the wall"
            else:
                fb = ST.fit_frame_boards(o["V_world"], o["F"], u, ww, a)
                fb = sorted(fb, key=lambda d: -np.prod(d["size_xyz"]))[:4]
                dd = (o["V_world"] - a) @ ww
                gc = a + u * (op["u0"] + op["width"] / 2) + ww * float((dd.min() + dd.max()) / 2); gc[2] = op["z0"] + op["height"] / 2
                Rw = np.stack([u, ww, [0, 0, 1.0]], 1)
                glass = dict(shape="box", center=gc.tolist(), size_xyz=[op["width"], 0.01, op["height"]], R=Rw.tolist())
                parts = {"glass": [glass]} | ({"frame": fb} if fb else {})
                variant = "window_glass"; extra = dict(see_through=True, blocks_motion=True)
                ref = "window frame split into boards by front projection (structure.fit_frame_boards, <=4 boards) + glass surface = host wall opening rectangle (at the window mesh depth midpoint, 1 cm thick, render only)"
            sources[sid] = dict(kind="fitted", ref=ref, inputs=o["inputs"])
            e = dict(id=eid, layer="structure", **{"class": mp["class"]}, subtype=None, src_cls=o["src_type"], template="opening", variant=variant, motion="S",
                     host_wall=w["id"], geom=dict(type="opening", corners_world=corners), parts=parts,
                     provenance={"class": "class_map", "geom": f"fit:{w['id']}", "host_wall": f"fit:{w['id']}", **{f"parts.{k}": sid for k in parts}},
                     presence="present", extent=dict(scope="full"), **extra)
            if "state" in extra:
                e["provenance"]["state"] = sid
            if kind == "window":
                sources.setdefault("rule:glass", dict(kind="inferred", ref="window class (generator WindowFactory) + section 2.5: glass see_through=true, blocks_motion=true", inputs=["class_mapping_infinigen.json"]))
                e["provenance"]["see_through"] = "rule:glass"; e["provenance"]["blocks_motion"] = "rule:glass"
            ents.append(e); gt[eid] = [(o["V_world"], o["F"])]
        for o in objs:
            if o["is_architecture"] and o["src_type"] == "exterior":
                excluded.append(dict(id=o["id"], src=o["src_name"], reason=lookup(mp_doc, "exterior")["rule"], triangles=int(len(o["F"]))))
    t = tick("3_structure", t)
    # ---------------- (4)(5) objects (cached by proto_key)
    cache = {}; nproto = 0
    obj_ents = []
    used_ids = set(e["id"] for e in ents)
    for o in objs:
        if o["is_architecture"]:
            continue
        mp = lookup(mp_doc, o["src_type"])
        if mp["fitter"].startswith("structure:"):
            continue
        key = (o["proto_key"], mp["fitter"])
        if key not in cache:
            cache[key] = fit_object(o, mp, legacy); nproto += 1
            st = cache[key]
            print(f"  proto {nproto:3d} {o['src_type'][:24]:24s} {st[0]:13s} {st[1]:15s} sil {st[4]['sil_iou']:.3f} ch/diag {st[4]['chamfer_rel']:.4f}", flush=True)
        status, tpl, f, row, m, tried, why = cache[key]
        Tm = o["T"]; Rm = Tm[:3, :3]
        lo, hi = o["V_local"].min(0), o["V_local"].max(0)
        eid = safe_id(o["id"] if ds == "infinigen" else "__".join(o["id"].split("/")[-3:]))
        k = 1
        while eid in used_ids:
            k += 1; eid = f"{eid}_{k}"
        used_ids.add(eid)
        pose = dict(center=np.round(Rm @ ((lo + hi) / 2) + Tm[:3, 3], 5).tolist(), R=np.round(Rm, 8).tolist())
        e = dict(id=eid, layer="object", **{"class": mp["class"]}, subtype=mp.get("subtype"), src_cls=o["src_type"], motion="S",
                 pose=pose, size_xyz=np.round(hi - lo, 5).tolist(), presence="present", template=tpl)
        if ds == "simready":
            e["src_id"] = o["id"]
        pid = "proto_" + hashlib.sha1(repr(key).encode()).hexdigest()[:10]
        sid = f"fit:{pid}"
        if f is not None:
            e["parts"] = {r: [to_world(p, Tm) for p in ps] for r, ps in f["parts"].items()}
            if f.get("variant"):
                e["variant"] = f["variant"]
            if tpl == "cabinet_open":
                e["state"] = "open"
            if f.get("arrangement"):
                arr = {r: v for r, v in f["arrangement"].items() if v}
                if arr:
                    e["arrangement"] = dict(frame="entity pose (local axes)", **arr)
        if sid not in sources:
            sources[sid] = dict(kind="fitted", ref=f"{'fitters_v03' if 'v03' in row['fitter'] or row['fitter'] in ('fit_rack', 'fit_pallet', 'fit_plant_canopy') else 'fitters'}.py {row['fitter']} (local solid voxels, voxel size {m['pitch'] * 100:.1f} cm)",
                                inputs=o["inputs"], residual_m=round(m["chamfer"], 4), viou=round(m["viou"], 3), sil_iou=round(m["sil_iou"], 3), chamfer_rel=round(m["chamfer_rel"], 4),
                                gate=status)
        pv = {"class": "class_map", "pose": f"{ds}_transform", "size_xyz": f"{ds}_mesh"}
        for r in (e.get("parts") or {}):
            pv[f"parts.{r}"] = sid
        for k2 in ("variant", "state", "arrangement"):
            if e.get(k2):
                pv[k2] = sid
        e["provenance"] = pv
        notes = {}
        if status == "gate_marginal":
            e["gate_marginal"] = True; notes["gate_marginal"] = why
        elif status == "degraded":
            notes["simplified"] = why
            if tpl == "obb":
                e["missing"] = {"parts": "fit_failed"}
        if "glass" in str(mp.get("subtype") or ""):
            e["see_through"] = True; e["blocks_motion"] = True; pv["see_through"] = "rule:glass_object"; pv["blocks_motion"] = "rule:glass_object"
            sources.setdefault("rule:glass_object", dict(kind="inferred", ref="glassware (wine glass): transparent see_through=true, solid blocks_motion=true (section 2.5 glass fields)", inputs=["class_mapping"]))
        if mp["class"] == "potted_plant":
            e["blocks_motion"] = "unknown"; pv["blocks_motion"] = "rule:foliage"
            sources.setdefault("rule:foliage", dict(kind="inferred", ref="section 4 vegetation: the crown is a visual envelope, blocks_motion=unknown (the pot is still a solid part)", inputs=["class_mapping"]))
        if e["template"] in X.EXT_ALL:
            e["template_ext"] = X.EXT_VERSION
        if notes:
            e["notes"] = notes
        ents.append(e); gt[eid] = o["meshes"]; obj_ents.append((e, o))
        gate_rows.append(dict(id=eid, src=o["src_type"], cls=e["class"], subtype=e.get("subtype"), template=tpl, variant=e.get("variant"),
                              status=status, degraded_reason=why if status != "pass" else None, chosen=row, tried=tried, proto=pid,
                              src_semantic=o["semantic"].get("label") or o["semantic"].get("factory")))
    t = tick("4_5_fit_and_gate", t)
    # ---------------- support / mounting (GT mesh contact)
    allV = []; own = []
    for i, (e, o) in enumerate(obj_ents):            # surface sampling (about 2 cm spacing), not vertices only: low-poly items such as cartons only have vertices at the corners
        area = float(M.tri_areas(o["V_world"], o["F"]).sum())
        V = M.sample_surface(o["V_world"], o["F"], int(np.clip(area / 0.0004, 500, 30000)), seed=i)
        allV.append(V); own.append(np.full(len(V), i))
    allV = np.concatenate(allV); own = np.concatenate(own); tree = cKDTree(allV)
    zmin_of = np.array([o["V_world"][:, 2].min() for e, o in obj_ents])
    sup_stats = dict(object=0, floor=0, ceiling=0, none=0)
    for i, (e, o) in enumerate(obj_ents):
        V = o["V_world"]; zb, zt = V[:, 2].min(), V[:, 2].max()
        Vs = allV[own == i]; bot = Vs[Vs[:, 2] <= zb + 0.01]
        if not len(bot):
            bot = V[V[:, 2] <= zb + 0.01]
        if len(bot) > 64:
            bot = bot[np.random.default_rng(1).choice(len(bot), 64, replace=False)]
        hits = {}
        for lst in tree.query_ball_point(bot - [0, 0, 0.012], r=0.03):
            for j in set(own[lst].tolist()) - {i}:
                if zmin_of[j] < zb - 0.02:              # a supporter must reach below this object's bottom face (side-by-side pallets / boxes of the same height do not count as support)
                    hits[j] = hits.get(j, 0) + 1
        cxy = V[:, :2].mean(0)
        fl = [k for k, v in floors.items() if L.point_in_poly(cxy[None], v["poly"])[0]]
        ce = [k for k, v in ceilings.items() if L.point_in_poly(cxy[None], v["poly"])[0]]
        if ce and abs(zt - ceilings[ce[0]]["z"]) <= 0.03 and e["class"] in ("lamp", "fixture", "decor"):
            e["mounted_on"] = ce[0]; e["provenance"]["mounted_on"] = "contact"; sup_stats["ceiling"] += 1
        elif fl and abs(zb - floors[fl[0]]["z"]) <= 0.03:
            e["support_surface"] = fl[0]; e["provenance"]["support_surface"] = "contact"; sup_stats["floor"] += 1
        elif hits and max(hits.values()) >= 3:
            j = max(hits, key=hits.get); e["support_surface"] = obj_ents[j][0]["id"]; e["provenance"]["support_surface"] = "contact"; sup_stats["object"] += 1
        else:
            sup_stats["none"] += 1
            e.setdefault("notes", {})["support"] = "contact detection found no support (no other mesh within 2 cm below the bottom face, and not touching the floor)"
            if fl:
                gap = float(zb - floors[fl[0]]["z"])
                e["source_anomaly"] = dict(kind="gt_floats", grounding_gap_m=round(gap, 4),
                                           note=f"the GT mesh itself has its bottom face {gap * 100:.1f} cm above the floor with no other mesh below; the blockout keeps the GT position and does not snap it to the ground")
    sources["contact"] = dict(kind="inferred", ref="GT mesh contact: the other object hit most often by the bottom face points going down 1.2 cm within a 3 cm radius; otherwise bottom face <=3 cm from the floor of its room -> floor; a lamp whose top face is <=3 cm from the ceiling -> ceiling mount",
                              inputs=["instances.json", "geometry"])
    t = tick("support_mount", t)
    # ---------------- gate metrics for structural entities (doors / windows)
    for e in ents:
        if e["layer"] == "structure" and e["class"] in ("door", "window"):
            V = np.concatenate([v for v, f in gt[e["id"]]]); Fm = gt[e["id"]][0][1]
            m = Q.metrics(dict(e, geom=None), V, Fm)
            gate_rows.append(dict(id=e["id"], src=e["src_cls"], cls=e["class"], subtype=None, template=e["template"], variant=e.get("variant"),
                                  status="pass" if Q.passes(m) else "fail", degraded_reason=None, proto=None, src_semantic=None,
                                  chosen=dict(fitter="structure", viou=round(m["viou"], 3), sil_iou=round(m["sil_iou"], 3), chamfer_m=round(m["chamfer"], 4),
                                              chamfer_rel=round(m["chamfer_rel"], 4), thin=m["thin"], parts=sum(len(v) for v in e["parts"].values())), tried=[]))
    t = tick("5_gate_structure", t)
    # ---------------- (6) visibility
    order = [e["id"] for e in ents]
    meshes = []; owner = []
    for i, eid in enumerate(order):
        for v, f in gt[eid]:
            meshes.append((v, f)); owner.append(i)
    G = RD.GTRenderer(meshes); owner = np.array(owner)
    vis = {eid: dict(frames=0, max_area720=0.0, per_clip={}) for eid in order}
    for cl in clips:
        cams = RD.cams_of(cl); s720 = (720.0 / cl["height"]) ** 2
        cnt_ = np.zeros((len(order), cl["n_frames"]))
        for fidx in range(cl["n_frames"]):
            d, idx, _ = G.frame(cams, fidx)
            ids, n = np.unique(idx[idx > 0] - 1, return_counts=True)
            np.add.at(cnt_[:, fidx], owner[ids], n)
        for i, eid in enumerate(order):
            vf = int((cnt_[i] > 0).sum()); vis[eid]["frames"] += vf
            vis[eid]["max_area720"] = max(vis[eid]["max_area720"], float(cnt_[i].max() * s720))
            vis[eid]["per_clip"][f"clip_{cl['clip']:02d}"] = dict(frames=vf, max_area720=round(float(cnt_[i].max() * s720), 1))
    SMALL = set(L.CLASS_GROUPS["small"])
    nclip = len(clips)
    for e in ents:
        v = vis[e["id"]]
        e["visibility"] = "visible" if v["frames"] > 0 else "out_of_view"
        if e["layer"] == "object" and e["class"] in SMALL:
            if v["frames"] >= 1:
                e["render_status"] = dict(status="rendered", reason=f"section 5.3 (sim GT exemption): {nclip} clips, visible in {v['frames']} frames, max {v['max_area720']:.0f} px@720")
            else:
                e["render_status"] = dict(status="omitted", reason=f"section 5.3: none of the {nclip} clips shows it in any frame (out_of_view); entity kept, not rendered")
        else:
            e["render_status"] = dict(status="rendered", reason="not a small object, all rendered per section 4")
        e["notes"] = dict(e.get("notes") or {}, visibility=v)
    t = tick("6_visibility", t)
    # ---------------- (7) assembly + validation
    for e in ents:
        e.pop("room", None)
    sc = {"format": VV.FORMAT_V03, "template_lib_version": VV.TEMPLATE_LIB_V03, "template_lib_base": L.TEMPLATE_LIB, "template_lib_ext": X.EXT_VERSION,
          "template_ext_ids": ext_ids, "classes_version": L.CLASSES_VERSION, "spec": "BLOCKOUT_SPEC_v0.3_draft r3",
          "scene_id": src["info"]["case_id"], "dataset": ds, "source_type": "sim", "license": LIC[ds],
          "clips": [dict(clip_id=f"clip_{cl['clip']:02d}", cameras=os.path.relpath(cl["cameras_json"], RD.P), frames=[0, cl["n_frames"]], fps=cl["fps"],
                         camera_convention="c2w_cv in cameras.json (= camera_to_world_blender @ diag(1,-1,-1,1)") for cl in clips],
          "cameras": os.path.relpath(clips[0]["cameras_json"], RD.P), "scale_mode": "metric", "source_to_scene": np.eye(4).tolist(), "outdoor": False,
          "sources": sources, "entities": ents,
          "notes": dict(sequence=f"one static scene + {nclip} camera trajectories; all objects motion=S",
                        coord=("Z-up meters, OpenCV camera; USD instances are expanded, transform_world includes the 0.01 scale (centimeter assets), object local frames are un-scaled and permuted so that Z points up" if ds == "simready"
                               else "Z-up meters, OpenCV camera; vertices are already world coordinates, object local frame takes the source_matrix_world rotation (windows whose local Z pointed down are permuted)"),
                        mapping=f"code_sim/sim2blockout/class_mapping_{ds}.json", excluded_source_items=excluded,
                        legacy_furniture_fitters=bool(legacy))}
    body = json.dumps(sc["entities"], sort_keys=True).encode()
    sc["versions"] = dict(renderer_version="code/common/scripts/gpu_render.py via blk_v02/v02_render.py", template_lib_version=sc["template_lib_version"],
                          classes_version=L.CLASSES_VERSION, params_hash=hashlib.sha256(body).hexdigest()[:16],
                          inputs_sha256=dict(scene=f"data_sim/{ds}/scene.sha256", clips=f"data_sim/{ds}/clips.sha256"))
    val = VV.validate(sc, ctx=dict(dataset=ds, outdoor=False, cams=cams_all, n_frames=clips[0]["n_frames"]), tris_fn=VR.prims_to_tris)
    t = tick("7_assemble_validate", t)
    json.dump(sc, open(f"{out}/scene.json", "w"), indent=1, ensure_ascii=False)
    byid = {e["id"]: e for e in ents}
    rows = []
    for g in gate_rows:
        e = byid[g["id"]]; v = vis[g["id"]]
        rows.append(dict(id=g["id"], src_cls=g["src"], src_semantic=g.get("src_semantic") or "", cls=g["cls"], subtype=g["subtype"] or "",
                         template=g["template"] + (" [ext]" if g["template"] in X.EXT_ALL else ""), variant=g["variant"] or "",
                         parts=g["chosen"].get("parts"), viou=g["chosen"].get("viou"), sil_iou=g["chosen"].get("sil_iou"), chamfer_cm=round(100 * g["chosen"].get("chamfer_m", 0), 2),
                         chamfer_rel=g["chosen"].get("chamfer_rel"), thin=g["chosen"].get("thin"), gate=g["status"],
                         visible_frames=v["frames"], max_area720=round(v["max_area720"], 1), visibility=e["visibility"],
                         render_status=e["render_status"]["status"], render_reason=e["render_status"]["reason"],
                         degraded="yes" if g["status"] == "degraded" else "no", degraded_reason=g["degraded_reason"] or "",
                         fitter=g["chosen"].get("fitter"), proto=g.get("proto") or "", support=e.get("support_surface") or e.get("mounted_on") or e.get("host_wall") or "",
                         mapping_rule=lookup(mp_doc, g["src"])["rule"]))
    for e in ents:
        if e["layer"] == "structure" and e["class"] in ("wall", "floor", "ceiling"):
            rows.append(dict(id=e["id"], src_cls=e["src_cls"], src_semantic="", cls=e["class"], subtype="", template=e["template"], variant="", parts=0, viou=None, sil_iou=None,
                             chamfer_cm=None, chamfer_rel=None, thin=None, gate="structure", visible_frames=vis[e["id"]]["frames"], max_area720=round(vis[e["id"]]["max_area720"], 1),
                             visibility=e["visibility"], render_status="rendered", render_reason="structure layer", degraded="no", degraded_reason="", fitter="structure", proto="",
                             support="", mapping_rule=(e.get("notes") or {}).get("thickness_source") or (e.get("notes") or {}).get("simplified") or ""))
    json.dump(rows, open(f"{out}/mapping_table.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{out}/mapping_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    objs_rows = [g for g in gate_rows if byid[g["id"]]["layer"] == "object"]
    rep = dict(dataset=ds, times_s=TIMES, total_s=round(time.time() - T0, 1), validation=val, gate=Q.GATE, gate_rule_extra="gate_marginal: keep the template when it misses the threshold but beats the single envelope in both chamfer and silhouette; potted plant falls back to pot + crown envelope",
               fits=gate_rows, source_checks=src["checks"], source_info=src["info"], n_proto_fitted=nproto, support_stats=sup_stats,
               excluded_source_items=excluded, room_info=room_info if ds == "infinigen" else None,
               counts=dict(structure=sum(1 for e in ents if e["layer"] == "structure"), objects=sum(1 for e in ents if e["layer"] == "object"),
                           walls=sum(1 for e in ents if e["class"] == "wall"), doors=sum(1 for e in ents if e["class"] == "door"), windows=sum(1 for e in ents if e["class"] == "window"),
                           passed=sum(1 for g in objs_rows if g["status"] == "pass"), gate_marginal=sum(1 for g in objs_rows if g["status"] == "gate_marginal"),
                           degraded=sum(1 for g in objs_rows if g["status"] == "degraded"), degraded_obb=sum(1 for g in objs_rows if g["status"] == "degraded" and g["template"] == "obb"),
                           omitted=sum(1 for e in ents if e["render_status"]["status"] == "omitted"),
                           out_of_view=sum(1 for e in ents if e["visibility"] == "out_of_view"), parts=val["stats"].get("parts"), entities=len(ents),
                           excluded_source_items=len(excluded)))
    json.dump(rep, open(f"{out}/build_report.json", "w"), indent=1, ensure_ascii=False, default=str)
    print("VALIDATION hard:", len(val["hard"]), val["hard"][:20]); print("warn:", len(val["warn"]), val["warn"][:10]); print(rep["counts"], TIMES)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], legacy="--legacy-furniture" in sys.argv)

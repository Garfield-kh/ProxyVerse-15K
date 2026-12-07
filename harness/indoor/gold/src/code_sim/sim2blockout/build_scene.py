

import csv, hashlib, json, os, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sage_adapter as A
import rendering as RD
import v02_lib as L
import v02_render as VR
import tmpl_ext
import meshops as M
import fitters as FT
import structure as ST
import quality as Q

TIMES = {}

def tick(name, t0):
    TIMES[name] = round(time.time() - t0, 2)
    print(f"[{name}] {TIMES[name]} s", flush=True)
    return time.time()

def rel(p):
    return os.path.relpath(p, A.P)

def load_mapping():
    m = json.load(open(f"{HERE}/class_mapping_sage.json"))
    return {e["src"]: e for e in m["entries"]}, m

def src_key(t):
    return re.sub(r"_\d+$", "", t or "")

def to_world(part, T):
    R = T[:3, :3]; t = T[:3, 3]
    d = dict(part)
    d["center"] = (R @ np.array(part["center"], float) + t).tolist()
    Rl = np.array(part.get("R", np.eye(3)), float)
    d["R"] = np.round(R @ Rl, 8).tolist()
    d["size_xyz"] = [round(float(x), 5) for x in part["size_xyz"]]
    d["center"] = [round(float(x), 5) for x in d["center"]]
    for k in list(d):
        if k.startswith("_"):
            d.pop(k)
    return d

def object_candidates(c, mp):

    fz = mp["fitter"]; out = []
    if fz == "fit_table":
        f, why = FT.fit_table(c)
        if f:
            out.append(("table", f["variant"], None, f, "fit_table"))
        else:
            out.append((None, None, None, dict(error=why), "fit_table"))
    elif fz == "fit_seat":
        for allow in (True, False):
            f, why = FT.fit_seat(c, allow_legs=allow)
            if f:
                out.append(("seat", f["variant"], None, f, f"fit_seat(allow_legs={allow})"))
    elif fz.startswith("fit_boards"):
        f, why = FT.fit_boards(c, roles_mode="cabinet")
        if f:
            out.append((mp["template"], mp.get("variant", "open"), "open", f, "fit_boards"))
        f2, _ = FT.fit_envelope(c, "body")
        out.append(("cabinet_closed", "closed", "unknown", f2, "fit_envelope(body) [variant fallback]"))
    elif fz.startswith("fit_stack"):
        pol = fz.split(":")[1]
        f, why = FT.fit_stack(c, pol, kmax=5 if pol != "seat" else 1)
        if f:
            tv = "solid" if pol == "seat" else None
            out.append((mp["template"], mp.get("variant", tv), None, f, f"fit_stack({pol})"))
    elif fz == "fit_small":
        a, _ = FT.fit_stack(c, "body", kmax=3); b, _ = FT.fit_split(c, 3)
        for f, n in ((a, "fit_stack(body)"), (b, "fit_split(3)")):
            if f:
                out.append(("small_object", None, None, f, n))
    elif fz.startswith("fit_envelope"):
        role = fz.split(":")[1]
        f, _ = FT.fit_envelope(c, role)
        st = "closed" if mp["template"] == "cabinet_closed" else None
        out.append((mp["template"], "closed" if mp["template"] == "cabinet_closed" else None, st, f, f"fit_envelope({role})"))
    return out

def main(out):
    T0 = time.time(); os.makedirs(out, exist_ok=True)
    ext = tmpl_ext.register()

    t = time.time()
    sc_src = A.load_scene(); clips = [A.load_clip(k) for k in range(A.n_clips())]
    maps, mapdoc = load_mapping()
    insts = sc_src["instances"]
    t = tick("1_read", t)
    sources = {
        "sage_semantic": dict(kind="annotation", ref="SAGE-10k instances.json semantic.type / place_id（引擎生成标注；gt 不等于独立测量）",
                              inputs=[rel(f"{A.SAGE}/scene/results/instances.json")]),
        "sage_transform": dict(kind="annotation", ref="SAGE-10k transform_world（引擎真值位姿，Z-up，米）",
                               inputs=[rel(f"{A.SAGE}/scene/results/instances.json")]),
        "sage_mesh": dict(kind="annotation", ref="SAGE-10k 原始 PLY 网格局部包围盒（与 semantic.dimensions 一致，width=x、length=y、height=z）",
                          inputs=[rel(f"{A.SAGE}/scene/results/geometry")]),
        "class_map": dict(kind="annotation", ref="code_sim/sim2blockout/class_mapping_sage.json：源类型 -> classes-0.2（规则逐条见映射表）",
                          inputs=["code_sim/sim2blockout/class_mapping_sage.json"]),
    }
    ents = []; fitlog = {}; gt_mesh = {}

    arch = {it["id"]: it for it in insts if it["is_architecture"]}
    floor_it = next(it for it in arch.values() if it["src_type"] == "floor")
    g_floor, inf_floor = ST.fit_slab(floor_it["V_world"], floor_it["F"], up=True)
    outer = np.array(g_floor["outer_uv"]); room_c = outer.mean(0)
    walls = {}
    for it in arch.values():
        st = it["src_type"]; eid = it["id"]; sid = f"fit:{eid}"
        if st == "floor":
            geom, info = g_floor, inf_floor; cls, tpl = "floor", "floor_slab"
        elif st == "ceiling":
            geom, info = ST.fit_slab(it["V_world"], it["F"], up=False); cls, tpl = "ceiling", "ceiling_slab"
        elif st == "wall":
            geom, info = ST.fit_wall(it["V_world"], it["F"], room_c); cls, tpl = "wall", "wall"; walls[eid] = geom
        else:
            continue
        sources[sid] = dict(kind="fitted", ref=f"structure.py fit_{'wall' if st == 'wall' else 'slab'}（建筑构件网格 1 cm 栅格）",
                            inputs=[rel(f"{A.SAGE}/scene/results/{it['mesh_source']}") if False else f"official_kit:{eid}"], **{k: v for k, v in info.items() if k in ("n_openings", "area_m2", "thickness")})
        e = dict(id=eid, layer="structure", **{"class": cls}, subtype=None, src_cls=st, template=tpl, motion="S", geom=geom,
                 provenance={"class": "class_map", "geom": sid, "geom.thickness": sid}, presence="present",
                 extent=dict(scope="full"), notes=dict(simplified="官方 kit 构件，几何本身即平板/墙体，未简化"))
        ents.append(e); gt_mesh[eid] = [(it["V_world"], it["F"])]
    t = tick("3_structure_walls_floor_ceiling", t)

    for it in arch.values():
        if it["src_type"] != "door":
            continue
        eid = it["id"]; fr = arch.get(eid + "_frame")
        Vd = it["V_world"]; cdoor = Vd.mean(0)

        best = None
        for wid, g in walls.items():
            a, u, w, Lw = ST.wall_frame(g)
            s = (cdoor - a) @ u; dist = abs((cdoor - a) @ w)
            for o in g["openings"]:
                if o["u0"] - 0.05 <= s <= o["u0"] + o["width"] + 0.05 and (best is None or dist < best[0]):
                    best = (dist, wid, o, a, u, w)
        _, wid, o, a, u, w = best
        corners = [a + u * o["u0"] + [0, 0, o["z0"] - a[2]], a + u * (o["u0"] + o["width"]) + [0, 0, o["z0"] - a[2]],
                   a + u * (o["u0"] + o["width"]) + [0, 0, o["z0"] + o["height"] - a[2]], a + u * o["u0"] + [0, 0, o["z0"] + o["height"] - a[2]]]
        c, s3, R = ST.obb_of(Vd)
        leaf = dict(shape="box", center=c.tolist(), size_xyz=s3.tolist(), R=R.tolist())

        ang = np.degrees(np.arccos(min(1.0, abs(R[:2, 0] @ u[:2]))))
        state = "closed" if ang < 5 else "open"
        parts = {"leaf": [leaf]}
        if fr is not None:
            fb = ST.fit_frame_boards(fr["V_world"], fr["F"], u, w, a)
            if fb:
                parts["frame"] = fb[:4]
        sid = f"fit:{eid}"
        sources[sid] = dict(kind="fitted", ref="structure.py obb_of（门扇）+ fit_frame_boards（门框正视分板）", inputs=[f"official_kit:{eid}", f"official_kit:{eid}_frame"],
                            leaf_wall_angle_deg=round(float(ang), 3))
        e = dict(id=eid, layer="structure", **{"class": "door"}, subtype=None, src_cls=["door", "door_frame"] if fr is not None else "door",
                 template="opening", variant="door_leaf", state=state, motion="S", host_wall=wid,
                 geom=dict(type="opening", corners_world=[np.round(q, 4).tolist() for q in corners]),
                 parts=parts, provenance={"class": "class_map", "geom": f"fit:{wid}", "parts.leaf": sid, "parts.frame": sid, "state": sid, "host_wall": f"fit:{wid}"},
                 presence="present", extent=dict(scope="full"))
        ents.append(e); gt_mesh[eid] = [(it["V_world"], it["F"])] + ([(fr["V_world"], fr["F"])] if fr is not None else [])
    t = tick("3_structure_door", t)

    floor_id = floor_it["id"]
    gate_rows = []
    for it in insts:
        if it["is_architecture"]:
            continue
        eid = it["id"]; sem = it["semantic"]; mp = maps[src_key(it["src_type"])]
        Tm = it["T"]; Rm = Tm[:3, :3]
        assert np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-6), eid
        c = FT.Ctx(it["V_local"], it["F"])
        lo, hi = c.lo, c.hi
        pose = dict(center=np.round(Rm @ ((lo + hi) / 2) + Tm[:3, 3], 5).tolist(), R=np.round(Rm, 8).tolist())
        size = np.round(hi - lo, 5).tolist()
        base = dict(id=eid, layer="object", **{"class": mp["class"]}, subtype=mp.get("subtype"), src_cls=it["src_type"], motion="S",
                    pose=pose, size_xyz=size, presence="present")
        tried = []; chosen = None
        for tpl, var, state, f, fname in object_candidates(c, mp):
            if tpl is None:
                tried.append(dict(fitter=fname, error=f.get("error"))); continue
            e = dict(base, template=tpl)
            if var:
                e["variant"] = var
            if state:
                e["state"] = state
            e["parts"] = {r: [to_world(p, Tm) for p in ps] for r, ps in f["parts"].items()}
            m = Q.metrics(e, it["V_world"], it["F"])
            ok = Q.passes(m)
            tried.append(dict(fitter=fname, template=tpl, variant=var, viou=round(m["viou"], 3), sil_iou=round(m["sil_iou"], 3), chamfer_m=round(m["chamfer"], 4),
                              chamfer_rel=round(m["chamfer_rel"], 4), thin=m["thin"], parts=sum(len(v) for v in e["parts"].values()), passed=ok,
                              params=f.get("params"), notes=f.get("notes")))
            if fname.startswith("fit_split") and chosen and chosen[0] == "pass" and chosen[2]["fitter"].startswith("fit_stack"):

                if ok and m["sil_iou"] > chosen[3]["sil_iou"] + 0.02:
                    chosen = ("pass", e, tried[-1], m)
                continue
            if ok and (chosen is None or chosen[0] != "pass"):
                chosen = ("pass", e, tried[-1], m)
                if mp["fitter"] != "fit_small":
                    break
        degraded = None
        if chosen is None:
            e = dict(base, template="obb")
            m = Q.metrics(e, it["V_world"], it["F"])
            reasons = "; ".join(f"{x.get('fitter')}: " + (x.get("error") or f"轮廓IoU {x['sil_iou']} 倒角/对角线 {x['chamfer_rel']}") for x in tried)
            degraded = f"闸门不过，退成 1 个包络（{reasons}）"
            tried.append(dict(fitter="obb", template="obb", viou=round(m["viou"], 3), sil_iou=round(m["sil_iou"], 3), chamfer_m=round(m["chamfer"], 4), chamfer_rel=round(m["chamfer_rel"], 4), thin=m["thin"], parts=1, passed=Q.passes(m)))
            chosen = ("degraded", e, tried[-1], m)
        _, e, row, m = chosen
        sid = f"fit:{eid}"
        sources[sid] = dict(kind="fitted", ref=f"fitters.py {row['fitter']}（局部实心体素，体素 {m['pitch']*100:.1f} cm）",
                            inputs=[rel(f"{A.SAGE}/scene/results/geometry/asset_{it['asset_id']:05d}.npz")],
                            residual_m=round(m["chamfer"], 4), viou=round(m["viou"], 3), sil_iou=round(m["sil_iou"], 3), chamfer_rel=round(m["chamfer_rel"], 4))
        pv = {"class": "class_map", "pose": "sage_transform", "size_xyz": "sage_mesh"}
        for r in (e.get("parts") or {}):
            pv[f"parts.{r}"] = sid
        if e.get("variant"):
            pv["variant"] = sid
        if e.get("state"):
            pv["state"] = sid
        e["provenance"] = pv
        if degraded:
            e["notes"] = dict(simplified=degraded); e["missing"] = {"parts": "fit_failed"}
        if e["class"] == "decor" and e.get("subtype") == "mirror":
            e["see_through"] = False; e["blocks_motion"] = True
            sources.setdefault("rule:mirror", dict(kind="inferred", ref="类别 decor/mirror（标注）+ §2.5：镜子 see_through=false，镜中虚像不建模；实体镜面 blocks_motion=true",
                                                   inputs=["class_mapping_sage.json"]))
            pv["see_through"] = "rule:mirror"; pv["blocks_motion"] = "rule:mirror"
        if e["template"] in tmpl_ext.EXT:
            e["template_ext"] = tmpl_ext.EXT_VERSION

        pid = sem.get("place_id")
        if pid == "floor":
            e["support_surface"] = floor_id; pv["support_surface"] = "sage_semantic"
        elif pid == "wall":
            ctr = np.array(pose["center"]); best = None
            for wid, g in walls.items():
                a, u, w, Lw = ST.wall_frame(g)
                d = abs((ctr - a) @ w) - size[1] / 2 if False else None
                Vw = it["V_world"]; dmin = float(np.min(np.abs((Vw - a) @ w)))
                if best is None or dmin < best[0]:
                    best = (dmin, wid)
            e["mounted_on"] = best[1]; pv["mounted_on"] = "mount_contact"
            sources.setdefault("mount_contact", dict(kind="inferred", ref="place_id=wall（标注）+ 离网格最近的墙面（顶点到墙观测面最小距离）",
                                                     inputs=["instances.json", "structure fits"]))
            e.setdefault("_mount_gap_m", round(best[0], 4))
        elif pid:
            e["support_surface"] = pid; pv["support_surface"] = "sage_semantic"
        ents.append(e); gt_mesh[eid] = [(it["V_world"], it["F"])]
        gate_rows.append(dict(id=eid, src=it["src_type"], cls=e["class"], subtype=e.get("subtype"), template=e["template"], variant=e.get("variant"),
                              status=chosen[0], degraded_reason=degraded, chosen=row, tried=tried))
        print(f"  {eid[-28:]:28s} {e['class']:12s} {e['template']:14s} {str(e.get('variant')):8s} vIoU {m['viou']:.2f} sil {m['sil_iou']:.2f} ch/diag {m['chamfer_rel']:.3f} {'DEGRADED' if degraded else ''}", flush=True)
    t = tick("4_5_fit_and_gate", t)

    for e in ents:
        if e["layer"] == "structure":
            V = np.concatenate([v for v, f in gt_mesh[e["id"]]]); off = np.cumsum([0] + [len(v) for v, f in gt_mesh[e["id"]]])
            F = np.concatenate([f + off[i] for i, (v, f) in enumerate(gt_mesh[e["id"]])])
            m = Q.metrics(e, V, F)
            gate_rows.append(dict(id=e["id"], src=e["src_cls"], cls=e["class"], subtype=None, template=e["template"], variant=e.get("variant"),
                                  status="pass" if Q.passes(m) else "fail", degraded_reason=None,
                                  chosen=dict(fitter="structure", viou=round(m["viou"], 3), sil_iou=round(m["sil_iou"], 3), chamfer_m=round(m["chamfer"], 4), chamfer_rel=round(m["chamfer_rel"], 4), thin=m["thin"],
                                              parts=sum(len(v) for v in (e.get("parts") or {}).values())), tried=[]))
    t = tick("5_gate_structure", t)

    order = [e["id"] for e in ents]
    meshes = []; owner = []
    for i, eid in enumerate(order):
        for v, f in gt_mesh[eid]:
            meshes.append((v, f)); owner.append(i)
    G = RD.GTRenderer(meshes)
    owner = np.array(owner)
    vis = {eid: dict(frames=0, max_area720=0.0, per_clip={}) for eid in order}
    for cl in clips:
        cams = RD.cams_of(cl); s720 = (720.0 / cl["height"]) ** 2
        cnt = np.zeros((len(order), cl["n_frames"]))
        for f in range(cl["n_frames"]):
            d, idx, _ = G.frame(cams, f)
            ids, n = np.unique(idx[idx > 0] - 1, return_counts=True)
            ent_ids = owner[ids]
            np.add.at(cnt[:, f], ent_ids, n)
        for i, eid in enumerate(order):
            vf = int((cnt[i] > 0).sum()); vis[eid]["frames"] += vf
            vis[eid]["max_area720"] = max(vis[eid]["max_area720"], float(cnt[i].max() * s720))
            vis[eid]["per_clip"][f"clip_{cl['clip']:02d}"] = dict(frames=vf, max_area720=round(float(cnt[i].max() * s720), 1))
    SMALL = set(L.CLASS_GROUPS["small"])
    for e in ents:
        v = vis[e["id"]]
        e["visibility"] = "visible" if v["frames"] > 0 else "out_of_view"
        if e["class"] in SMALL:
            if v["frames"] >= 2 and v["max_area720"] >= 64:
                e["render_status"] = dict(status="rendered", reason=f"§5.3：可见 {v['frames']} 帧（>=2），最大投影 {v['max_area720']:.0f} px@720（>=64）")
            elif v["frames"] >= 1:
                e["render_status"] = dict(status="rendered", reason=f"§5.3 豁免：有可信 GT 框（仿真真值）；可见 {v['frames']} 帧、最大 {v['max_area720']:.0f} px@720")
            else:
                e["render_status"] = dict(status="omitted", reason="§5.3：3 条 clip 全部帧都看不到（out_of_view）；实体保留，不渲染")
        else:
            e["render_status"] = dict(status="rendered", reason="非小物件，按 §4 全部渲染")
        e["notes"] = dict(e.get("notes") or {}, visibility=v)
    t = tick("6_visibility", t)

    lic = json.load(open(f"{A.SAGE}/scene/metadata/license_record.json"))
    sc = {"format": L.FORMAT, "template_lib_version": L.TEMPLATE_LIB, "template_lib_ext": tmpl_ext.EXT_VERSION, "template_ext_ids": ext,
          "classes_version": L.CLASSES_VERSION, "spec": "BLOCKOUT_SPEC_v0.3_draft (v0.2 + v0.3 已定条目)",
          "scene_id": sc_src["info"]["case_id"], "dataset": "sage", "source_type": "sim",
          "license": dict(spdx="Apache-2.0", dataset="NVIDIA SAGE-10k", source_commit=sc_src["info"]["source_commit"],
                          url="https://huggingface.co/datasets/nvidia/SAGE-10k/blob/d425de49ff445fd3903d790a11461d23ffd0c7dd/README.md",
                          attribution=lic.get("attribution"), modifications="引擎真值网格经 sim2blockout 拟合成参数化白模（模板几何），非原始资产"),
          "clips": [dict(clip_id=f"clip_{cl['clip']:02d}", cameras=rel(cl["cameras_json"]), frames=[0, cl["n_frames"]], fps=cl["fps"],
                         camera_convention="cameras.json 的 c2w_cv（= camera_to_world_blender @ diag(1,-1,-1,1)）") for cl in clips],
          "cameras": rel(clips[0]["cameras_json"]),
          "scale_mode": "metric", "source_to_scene": np.eye(4).tolist(), "outdoor": False,
          "sources": sources, "entities": [{k: v for k, v in e.items() if not k.startswith("_")} for e in ents],
          "notes": dict(sequence="一个静态场景 + 3 条相机轨迹（clip）；场景时间不变，物体全部 motion=S",
                        coord="Z-up 米，OpenCV 相机；SAGE 原生 Z-up，GLB 的 Zup_to_Yup 根节点已去掉并逐实例核对",
                        mapping="code_sim/sim2blockout/class_mapping_sage.json")}
    body = json.dumps(sc["entities"], sort_keys=True).encode()
    sc["versions"] = dict(renderer_version="code/common/scripts/gpu_render.py via blk_v02/v02_render.py", template_lib_version=L.TEMPLATE_LIB + "+" + tmpl_ext.EXT_VERSION,
                          classes_version=L.CLASSES_VERSION, params_hash=hashlib.sha256(body).hexdigest()[:16],
                          inputs_sha256=dict(scene=open(f"{A.SAGE}/scene.sha256").read()[:0] or "data_sim/sage/scene.sha256", clips="data_sim/sage/clips.sha256"))
    cams_all = np.concatenate([[np.array(f["c2w"])[:3, 3] for f in cl["frames"]] for cl in clips])
    val = L.validate(sc, ctx=dict(dataset="sage", outdoor=False, cams=cams_all, n_frames=240), tris_fn=VR.prims_to_tris)
    t = tick("7_assemble_validate", t)
    json.dump(sc, open(f"{out}/scene.json", "w"), indent=1, ensure_ascii=False)

    byid = {e["id"]: e for e in ents}
    rows = []
    for g in gate_rows:
        e = byid[g["id"]]; v = vis[g["id"]]
        rows.append(dict(id=g["id"], src_cls=g["src"] if isinstance(g["src"], str) else "+".join(g["src"]), cls=g["cls"], subtype=g["subtype"] or "",
                         template=g["template"] + (" [ext]" if g["template"] in tmpl_ext.EXT else ""), variant=g["variant"] or "",
                         parts=g["chosen"].get("parts"), viou=g["chosen"].get("viou"), sil_iou=g["chosen"].get("sil_iou"), chamfer_cm=round(100 * g["chosen"].get("chamfer_m", 0), 2),
                         chamfer_rel=g["chosen"].get("chamfer_rel"), thin=g["chosen"].get("thin"), gate=g["status"],
                         visible_frames=v["frames"], max_area720=round(v["max_area720"], 1), visibility=e["visibility"],
                         render_status=e["render_status"]["status"], render_reason=e["render_status"]["reason"],
                         degraded="yes" if g["status"] == "degraded" else "no", degraded_reason=g["degraded_reason"] or "",
                         fitter=g["chosen"].get("fitter"), support=e.get("support_surface") or e.get("mounted_on") or e.get("host_wall") or "",
                         mapping_rule=maps[src_key(g["src"] if isinstance(g["src"], str) else g["src"][0])]["rule"]))
    json.dump(rows, open(f"{out}/mapping_table.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{out}/mapping_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    rep = dict(times_s=TIMES, total_s=round(time.time() - T0, 1), validation=val, gate=Q.GATE, fits=gate_rows,
               counts=dict(structure=sum(1 for e in ents if e["layer"] == "structure"), objects=sum(1 for e in ents if e["layer"] == "object"),
                           degraded=sum(1 for g in gate_rows if g["status"] == "degraded"),
                           omitted=sum(1 for e in ents if e["render_status"]["status"] == "omitted"),
                           out_of_view=sum(1 for e in ents if e["visibility"] == "out_of_view"),
                           parts=val["stats"].get("parts"), entities=len(ents)),
               mount_gaps_m={e["id"]: e["_mount_gap_m"] for e in ents if "_mount_gap_m" in e})
    json.dump(rep, open(f"{out}/build_report.json", "w"), indent=1, ensure_ascii=False, default=str)
    print("VALIDATION hard:", len(val["hard"]), val["hard"][:20]); print("warn:", val["warn"][:20]); print(rep["counts"], TIMES)

if __name__ == "__main__":
    main(sys.argv[1])

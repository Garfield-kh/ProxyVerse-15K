#!/usr/bin/env python
"""tc_v17 teacher pack (usage copied from pack_teacher.py; original script unchanged; class TCPack inherits pack_teacher.TPack).

Difference from pack_teacher.py is only the label layer:
  1. Objects: each clip uses <clip>/<--objects> (default objects_tc_v17.json; fall back to objects.json if absent); in the pack it is still called labels/<clip>/objects.json,
     objects_merged.json and dynamic_boxes() (remove dynamic objects from pseudo point cloud) both read it.
  2. inst: copy according to inst_layer in <clip>/tc_v17_meta.json (oxspires = inst_tc_v17); in the pack it is still labels/inst/. When falling back to objects.json, use inst.
     When inst is replaced, do not copy old inst_conf (old ids) unless <inst_layer>_conf exists.
  3. boxcheck tiers moved to new ids (only write the copy in new staging; original labels unchanged):
     id chain = sam3v_tc_v17_meta.id_map (old dynamic id -> new sam3v trajectory, only when tc_v17_meta.input_objects is objects_sam3v_tc_v17.json)
            then chain tc_v17_meta.id_map (static fragment merge, iterate to fixed point); if the resulting id is not in new objects = cannot be moved (record as lost).
     multiple old ids map to the same new id: take the tier row of the member with the most frames (static: n_frames/len(frames) in old objects.json; dynamic: n_boxes),
       ties: take the better tier (A>B>C>U); write all member tiers and the best tier into the row field tc_v17_remap.
     static recommended box: when recommended points to a non-existing box in boxes (e.g. sensor) and the tc_v17 static box differs from the old box (or was merged / renumbered),
       replace boxes[recommended] with the tc_v17 box (old box kept in boxes_orig_v16) so the pipeline does not use the old sensor box to override tc_v17 size.
     Dynamic:
       - trajectory with same id and still dynamic: per-frame decision unchanged; when recommended=smoothed and that frame's tc_v17 box differs from the old box, replace smoothed.box with the tc_v17 box
         (tier unchanged; old box kept in smoothed_box_orig_v16); remove frames deleted by tc_v17; for frames added by tc_v17 add an entry with tier=old track_tier and recommended=existing.
       - new sam3v trajectory (replaced from old dynamic id): use track_tier by the member rule above; per-frame tier = that track_tier, recommended=existing
         (old per-frame decisions correspond to old boxes/frames and cannot be inherited per frame).
       - new trajectory with no old member: do not create a tier (= U; the pipeline drops it), record new_untiered.
       - old dynamic object changed to static by tc_v17: keep the dynamic row as is (id unchanged), so it still has boxcheck_dyn.track_tier in objects_merged (dl3dv/spatialvid
         old behavior uses it to determine the static tier); the oxspires pipeline skips dynamic rows automatically when it cannot find per-frame boxes.
  Report: <out>/<key>/TC_v17_PACK.json (object source, inst layer, move statistics and details for each clip).

  python pack_teacher_tc_v17.py --key K --out $P/blockout/gold/expert_v17_tc_v17/_staging [--objects objects_tc_v17.json]
  self-check regression (should match labels in original _staging): --objects objects.json --legacy
"""
import argparse, copy, json, os, shutil, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pack_teacher as PT

PV = PT.PV
P = PT.P
DEF_OUT = f"{P}/blockout/gold/expert_v17_tc_v17/_staging"
FORBID = [f"{P}/blockout/gold/expert_teacher/_staging", f"{P}/blockout/gold/expert_v17_strict1/_staging"]
RANK = {"A": 0, "B": 1, "C": 2, "U": 3}
BC_S, BC_D = "objects_boxcheck_v16.json", "objects_boxcheck_dyn_v16.json"
EXTRA = ("tc_v17_meta.json", "sam3v_tc_v17_meta.json", "humans_pose_v2_tc_v17.json", "humans_tc_v17b.json")


def objs_of(p):
    o = PV.jload(p, [])
    return o if isinstance(o, list) else o.get("objects", [])


def rk(t):
    return RANK.get(t or "U", 3)


def bx(b):
    return dict(center=[float(x) for x in b["center"]], size=[float(x) for x in b["size"]], R=np.asarray(b.get("R", np.eye(3)), float).tolist())


def same(a, b, tol=1e-4):
    if a is None or b is None:
        return False
    return all(np.allclose(np.asarray(a.get(k, np.eye(3) if k == "R" else 0), float), np.asarray(b.get(k, np.eye(3) if k == "R" else 0), float), atol=tol)
               for k in ("center", "size", "R"))


def static_box(o):
    tr = o.get("track") or []
    s = [b for b in tr if b.get("f", -1) is None or b.get("f", -1) < 0]
    return (s or tr or [None])[0]


def is_dyn(o):
    return (not o.get("static")) and any((b.get("f", -1) is not None and b.get("f", -1) >= 0) for b in o.get("track", []))


def nframes(o):
    return int(o.get("n_frames") or len(o.get("frames") or []) or len(o.get("track") or [])) if o else 0


class ClipRemap:
    def __init__(self, cdir, objects_name, legacy):
        self.cdir = cdir; self.name = os.path.basename(cdir); self.legacy = legacy
        self.meta = PV.jload(f"{cdir}/tc_v17_meta.json", {}) or {}
        p = f"{cdir}/{objects_name}"
        self.obj_name = objects_name if os.path.exists(p) else "objects.json"
        self.tc = self.obj_name != "objects.json"
        self.inst_layer = (self.meta.get("inst_layer") or "inst") if self.tc else "inst"
        if not os.path.isdir(f"{cdir}/{self.inst_layer}"):
            raise SystemExit(f"{cdir}: inst layer {self.inst_layer} missing")
        self.old = {int(o["id"]): o for o in objs_of(f"{cdir}/objects.json")}
        self.new_list = objs_of(f"{cdir}/{self.obj_name}")
        self.new = {int(o["id"]): o for o in self.new_list}
        self.sammap, self.tcmap = {}, {}
        if self.tc and not legacy:
            self.tcmap = {int(k): int(v) for k, v in (self.meta.get("id_map") or {}).items()}
            if str(self.meta.get("input_objects", "")).startswith("objects_sam3v"):
                sm = PV.jload(f"{cdir}/sam3v_tc_v17_meta.json", {}) or {}
                self.sammap = {int(k): int(v) for k, v in (sm.get("id_map") or {}).items()}
        self.report = dict(clip=self.name, objects_file=self.obj_name, inst_layer=self.inst_layer, n_old=len(self.old), n_new=len(self.new),
                           id_map_sizes=dict(sam3v=len(self.sammap), tc_v17=len(self.tcmap)))

    def nid(self, old):
        x = self.sammap.get(old, old); seen = set()
        while x in self.tcmap and self.tcmap[x] != x and x not in seen:
            seen.add(x); x = self.tcmap[x]
        return x if x in self.new else None

    # ---------------------------------------------------------- static boxcheck
    def remap_static(self, src):
        J = PV.jload(src); rows = J.get("objects", [])
        if self.legacy or not self.tc:
            return J
        groups, lost = {}, []
        for r in rows:
            n = self.nid(int(r["id"]))
            if n is None:
                lost.append(dict(old_id=int(r["id"]), cls=r.get("cls"), tier=r.get("conf_tier"))); continue
            groups.setdefault(n, []).append(r)
        out, merged, diff_best, repl = [], 0, 0, []
        for n, mem in sorted(groups.items()):
            mem.sort(key=lambda r: (-nframes(self.old.get(int(r["id"]))), rk(r.get("conf_tier"))))
            rep = mem[0]; best = min(mem, key=lambda r: rk(r.get("conf_tier")))
            row = copy.deepcopy(rep); row["id"] = type(rep["id"])(n)
            info = dict(from_ids=[int(r["id"]) for r in mem], member_tiers={str(r["id"]): r.get("conf_tier") for r in mem},
                        member_n_frames={str(r["id"]): nframes(self.old.get(int(r["id"]))) for r in mem}, best_member_tier=best.get("conf_tier"),
                        rule="tier row of the member with most frames (old objects.json n_frames); tie -> better tier")
            if len(mem) > 1:
                merged += 1
                diff_best += rk(best.get("conf_tier")) < rk(rep.get("conf_tier"))
            no = self.new[n]; rec = row.get("recommended"); boxes = row.get("boxes") or {}
            if rec in boxes and rec != "existing" and not is_dyn(no) and static_box(no) is not None:
                ob = static_box(self.old[int(rep["id"])]) if int(rep["id"]) in self.old else None
                if len(mem) > 1 or int(rep["id"]) != n or not same(static_box(no), ob):
                    row["boxes_orig_v16"] = {rec: boxes[rec]}; boxes[rec] = bx(static_box(no)); row["boxes"] = boxes
                    info["recommended_box"] = f"boxes[{rec}] replaced by the tc_v17 static box"; repl.append(n)
            if int(rep["id"]) != n or len(mem) > 1:
                row["tc_v17_remap"] = info
            out.append(row)
        moved = [g for g in groups if not (len(groups[g]) == 1 and int(groups[g][0]["id"]) == g)]
        self.report["static"] = dict(rows_old=len(rows), rows_new=len(out), same_id=len(out) - len(moved), moved_to_new_id=len(moved), merged_groups=merged,
                                     merged_where_best_member_tier_better=diff_best, lost=lost, recommended_box_replaced=repl,
                                     tiers_old=_cnt(r.get("conf_tier") for r in rows), tiers_new=_cnt(r.get("conf_tier") for r in out))
        J = dict(J); J["objects"] = out
        J["tc_v17_remap_note"] = "remapped copy for expert_v17_tc_v17 staging (pack_teacher_tc_v17.py); original labels untouched"
        return J

    # ---------------------------------------------------------- dynamic boxcheck
    def remap_dyn(self, src):
        J = PV.jload(src); rows = J.get("objects", [])
        if self.legacy or not self.tc:
            return J
        groups, lost = {}, []
        for r in rows:
            n = self.nid(int(r["id"]))
            if n is None:
                lost.append(dict(old_id=int(r["id"]), cls=r.get("cls"), tier=r.get("track_tier"))); continue
            groups.setdefault(n, []).append(r)
        out = []; st = dict(kept_same_track=0, now_static=0, new_track_inherited=0, frames_smoothed_box_replaced=0, frames_dropped=0, frames_added=0)
        for n, mem in sorted(groups.items()):
            no = self.new[n]
            mem.sort(key=lambda r: (-int(r.get("n_boxes") or len(r.get("frames") or [])), rk(r.get("track_tier"))))
            rep = mem[0]; best = min(mem, key=lambda r: rk(r.get("track_tier")))
            info = dict(from_ids=[int(r["id"]) for r in mem], member_tiers={str(r["id"]): r.get("track_tier") for r in mem},
                        member_n_boxes={str(r["id"]): r.get("n_boxes") for r in mem}, best_member_tier=best.get("track_tier"),
                        rule="track_tier of the member with most boxes (n_boxes); tie -> better tier")
            if not is_dyn(no):
                row = copy.deepcopy(rep); row["id"] = type(rep["id"])(n); row["tc_v17_now_static"] = True
                if len(mem) > 1 or int(rep["id"]) != n:
                    row["tc_v17_remap"] = info
                out.append(row); st["now_static"] += 1; continue
            ntr = {int(b["f"]): b for b in no.get("track", []) if b.get("f", -1) is not None and b.get("f", -1) >= 0}
            if len(mem) == 1 and int(rep["id"]) == n and n in self.old:
                row = copy.deepcopy(rep); otr = {int(b["f"]): b for b in self.old[n].get("track", []) if b.get("f", -1) is not None and b.get("f", -1) >= 0}
                fr2 = []
                for fr in row.get("frames", []):
                    f = int(fr["f"])
                    if f not in ntr:
                        st["frames_dropped"] += 1; continue
                    if fr.get("recommended") == "smoothed" and isinstance(fr.get("smoothed"), dict) and "box" in fr["smoothed"] and not same(ntr[f], otr.get(f)):
                        fr["smoothed_box_orig_v16"] = fr["smoothed"]["box"]; fr["smoothed"]["box"] = bx(ntr[f]); st["frames_smoothed_box_replaced"] += 1
                    fr2.append(fr)
                have = {int(fr["f"]) for fr in fr2}
                for f in sorted(set(ntr) - have):
                    fr2.append(dict(f=f, tier=row.get("track_tier"), recommended="existing", tc_v17_added=True)); st["frames_added"] += 1
                row["frames"] = sorted(fr2, key=lambda fr: int(fr["f"])); out.append(row); st["kept_same_track"] += 1; continue
            t = rep.get("track_tier"); nb = len(ntr)
            row = dict(id=type(rep["id"])(n), cls=no.get("cls"), box_src=no.get("box_src"), n_boxes=nb, track_tier=t, recommended="existing",
                       frame_tiers={t: nb}, recommended_per_frame={"existing": nb},
                       why=f"tc_v17 remap: new sam3v track replacing old ids {info['from_ids']}; track tier inherited ({info['rule']}); per-frame tier = track tier",
                       frames=[dict(f=f, tier=t, recommended="existing", tc_v17_inherited=True) for f in sorted(ntr)], tc_v17_remap=info)
            out.append(row); st["new_track_inherited"] += 1
        untiered = [dict(id=i, cls=o.get("cls"), n_frames=nframes(o)) for i, o in sorted(self.new.items()) if is_dyn(o) and i not in groups]
        self.report["dynamic"] = dict(rows_old=len(rows), rows_new=len(out), lost=lost, new_untiered=untiered, **st,
                                      tiers_old=_cnt(r.get("track_tier") for r in rows), tiers_new=_cnt(r.get("track_tier") for r in out))
        J = dict(J); J["objects"] = out
        J["tc_v17_remap_note"] = "remapped copy for expert_v17_tc_v17 staging (pack_teacher_tc_v17.py); original labels untouched"
        return J


def _cnt(it):
    d = {}
    for x in it:
        d[str(x)] = d.get(str(x), 0) + 1
    return dict(sorted(d.items()))


class TCPack(PT.TPack):
    def __init__(self, key, out, objects_name, legacy):
        super().__init__(key, out)
        self.RM = {os.path.basename(c): ClipRemap(c, objects_name, legacy) for c in self.clips}

    def run(self):
        super().run()
        rep = dict(key=self.key, packed=(time.strftime("%Y-%m-%d %H:%M:%S") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), script=(os.path.abspath(__file__) if os.environ.get("PV_PROVENANCE_HOST") == "1" else os.path.basename(__file__)), clips=[self.RM[c["name"]].report for c in self.C])
        PV.jdump(rep, f"{self.root}/TC_v17_PACK.json", indent=1)
        for r in rep["clips"]:
            s, d = r.get("static", {}), r.get("dynamic", {})
            self.say(f"{r['clip']}: objects={r['objects_file']} inst={r['inst_layer']} static moved={s.get('moved_to_new_id')} lost={len(s.get('lost', []))} "
                     f"dyn kept={d.get('kept_same_track')} inherited={d.get('new_track_inherited')} lost={len(d.get('lost', []))} untiered={len(d.get('new_untiered', []))}")

    def dynamic_boxes(self):
        out = {}
        for c in self.C:
            for o in self.RM[c["name"]].new_list:
                if o.get("static") or not o.get("track") or str(o.get("moving")) == "False" and self.ds in ("waymo", "nuscenes", "physai"):
                    if not (o.get("kind") in ("human",) or str(o.get("cls", "")).startswith("human")):
                        continue
                for b in o["track"]:
                    f = b.get("f", -1)
                    if f is None or f < 0:
                        continue
                    g = c["g0"] + f; cc = np.array(b["center"], float); RR = np.array(b["R"], float)
                    T = self.Tf(c, f)
                    if T is not None:
                        cc = PV.apply_T(T, cc[None])[0]; RR = T[:3, :3] @ RR
                    out.setdefault(g, []).append((cc, np.array(b["size"], float), RR))
        return out

    def labels(self):
        LD = f"{self.M}/labels"; os.makedirs(LD)
        vis = set(self.visible); self.lab_files = {}
        st_path = None
        for c in self.C:
            s = c["meta"].get("structure")
            if s and s.get("path"):
                st_path = os.path.normpath(os.path.join(c["dir"], s["path"])); break
        self.structure = PV.jload(st_path) if st_path else None
        if self.structure:
            shutil.copy(st_path, f"{LD}/structure.json"); self.lab_files["structure.json"] = st_path
            for im in ("check_topdown.png", "check_views.jpg"):
                p = os.path.join(os.path.dirname(st_path), im)
                if os.path.exists(p):
                    shutil.copy(p, f"{LD}/structure_{im}")
        for c in self.C:
            rm = self.RM[c["name"]]; cd = f"{LD}/{c['name']}"; os.makedirs(cd)
            for fn in ("meta.json", "qc.json", "objects.json", "objects_gt.json", "humans.json", "humans_pose_v2.json",
                       BC_S, BC_D, "inst_stats.json", "zfix_clip_v16.json") + (EXTRA if not rm.legacy else ()):
                p = f"{c['dir']}/{rm.obj_name}" if fn == "objects.json" else f"{c['dir']}/{fn}"
                if not os.path.exists(p):
                    continue
                if fn == BC_S:
                    PV.jdump(rm.remap_static(p), f"{cd}/{fn}") if rm.tc and not rm.legacy else shutil.copy(p, f"{cd}/{fn}")
                elif fn == BC_D:
                    PV.jdump(rm.remap_dyn(p), f"{cd}/{fn}") if rm.tc and not rm.legacy else shutil.copy(p, f"{cd}/{fn}")
                else:
                    shutil.copy(p, f"{cd}/{fn}")
                self.lab_files[f"{c['name']}/{fn}"] = p
        layers = [("depth", True), ("depth_conf", True), ("depth_src", True), ("inst", False), ("inst_conf", False), ("seg", False),
                  ("seg8_segprop", False)]
        for lay, visible_only in layers:
            n = 0
            for g in self.G:
                if visible_only and g["frame"] not in vis:
                    continue
                c = next(c for c in self.C if c["name"] == g["clip"]); rm = self.RM[c["name"]]
                src_lay = lay
                if lay == "inst":
                    src_lay = rm.inst_layer
                elif lay == "inst_conf" and rm.inst_layer != "inst":
                    src_lay = f"{rm.inst_layer}_conf"
                p = f"{c['dir']}/{src_lay}/{g['clip_frame']:05d}.png"
                if os.path.exists(p):
                    os.makedirs(f"{LD}/{lay}", exist_ok=True); dst = f"{LD}/{lay}/{g['frame']:05d}.png"
                    if lay.startswith("depth"):
                        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
                        if im.shape[1] > PV.REF_W:
                            im = cv2.resize(im, (PV.REF_W, int(round(im.shape[0] * PV.REF_W / im.shape[1]))), interpolation=cv2.INTER_NEAREST)
                        cv2.imwrite(dst, im)
                    else:
                        shutil.copy(p, dst)
                    n += 1
            if n:
                self.lab_files[f"{lay}/"] = f"{n} frames"
        self.merge_objects(LD)

    def merge_objects(self, LD):
        save = self.C
        self.C = [dict(c, dir=f"{LD}/{c['name']}") for c in save]     # read the staged (chosen / remapped) json copies
        try:
            super().merge_objects(LD)
        finally:
            self.C = save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", action="append", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--objects", default="objects_tc_v17.json")
    ap.add_argument("--legacy", action="store_true", help="no remap / no extra files (regression check against the original pack)")
    a = ap.parse_args()
    out = os.path.realpath(a.out)
    for f in FORBID:
        if out == os.path.realpath(f) or out.startswith(os.path.realpath(f) + "/"):
            raise SystemExit(f"refusing to write into {f}")
    if not a.legacy and out != os.path.realpath(DEF_OUT):
        print(f"WARNING: --out is not {DEF_OUT}", flush=True)
    os.makedirs(out, exist_ok=True)
    PT.write_kit(out); bad = []
    for k in a.key:
        try:
            TCPack(k, out, a.objects, a.legacy).run()
        except Exception:
            import traceback; traceback.print_exc(); bad.append(k)
    if bad:
        print("FAILED:", bad); sys.exit(1)


if __name__ == "__main__":
    main()

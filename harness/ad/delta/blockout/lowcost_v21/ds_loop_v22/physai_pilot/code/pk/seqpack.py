#!/usr/bin/env python
"""init_seq_vs_clip_v20: build the two label packages of one scene with the SAME packager (pack_teacher_tc_v17.TCPack, unchanged).

  arm a  = clip package, as done today: every clip labels/<ds>/<seq>_c* of the sequence packed into one package
           (objects layer = the sequence run's final layer name, see OBJ_LAYER; boxcheck tiers remapped as TCPack does).
  arm b  = seqrun package: labels/_seqrun_v19/<ds>/<seq>/ seen as ONE clip. Format adapter only (build_vseq):
           a virtual clip directory whose frames are exactly the seqrun frames that ARE the clip frames of arm a, in the
           same order (frame_map.json origin=reused_clip), so both packages have identical frames / cameras / held-out
           sets / sensor depth; per-frame layers are symlinks to the seqrun files; object tracks / humans re-indexed to the
           virtual frame index; frames that exist only in the seqrun (CA-1M / ScanNet++ gap frames) are left out.
           The seqrun has no objects_boxcheck_v16 (it was computed per clip on the old ids), so arm b has no boxcheck.
  arm a_nb = arm a's package with every boxcheck field removed (made in run_arm.py at labelpack-view time), to separate
           "no boxcheck" from "seqrun labels".
  python seqpack.py --key K --arm a|b --out OUTROOT          -> OUTROOT/<arm>/<key>/{materials,referee,MANIFEST.json,...}
"""
import argparse, json, os, sys, glob, shutil, time
import numpy as np
P = (__import__("os").environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/pk")
import pack_teacher as PT
import pack_teacher_tc_v17 as TC
PV = PT.PV
SEQ = f"{P}/blockout/lowcost_v21/ds_loop_v22/physai_pilot/labels/_seqrun"
OBJ_LAYER = {"physai": "objects_tc_v17.json", "waymo": "objects_tc_v17.json", "nuscenes": "objects_tc_v17.json", "ca1m": "objects.json", "scannetpp": "objects.json"}
FRAME_LAYERS = ("frames", "depth", "depth_conf", "depth_src", "depth_lidar", "depth_laser", "depth_mesh", "inst", "inst_conf",
                "inst_tc_v17", "inst_tc_v17_conf", "seg", "seg8_segprop", "points")


def jl(p, d=None):
    try:
        return json.load(open(p))
    except Exception:
        return d


def build_vseq(key, vroot):
    """virtual one-clip directory of the seqrun, restricted to arm a's frames. Returns its path + a report."""
    ds, seq = key.split("_", 1)
    S = f"{SEQ}/{ds}/{seq}"; clips = PV.resolve(key)[2]
    name = f"{seq}_seq"; V = f"{vroot}/{key}/{name}"
    if os.path.exists(f"{V}/VSEQ_DONE"):
        return V, jl(f"{V}/vseq_report.json")
    os.makedirs(V, exist_ok=True)
    fm = json.load(open(f"{S}/frame_map.json")); scams = json.load(open(f"{S}/cameras.json"))
    by = {(e["clip"], int(e["local"])): int(e["f"]) for e in fm if e.get("origin") == "reused_clip"}
    sel = []; cams = []; cam_diff = 0.0; tdiff = 0.0; last_t = None
    for cd in clips:
        cn = os.path.basename(cd); cc = json.load(open(f"{cd}/cameras.json"))
        ts = [float(x["t"]) for x in cc]; toff = 0.0          # same timestamp offset rule as pack_v02.Pack.frames_and_cams
        if last_t is not None and ts[0] <= last_t:
            toff = last_t - ts[0] + (ts[1] - ts[0] if len(ts) > 1 else 0.1)
        last_t = ts[-1] + toff
        for l, cam in enumerate(cc):
            f = by.get((cn, l))
            if f is None:
                raise SystemExit(f"{key}: clip frame {cn}:{l} not in seqrun frame_map")
            sel.append(f); sc = scams[f]
            cam_diff = max(cam_diff, float(np.abs(np.array(sc["c2w"], float) - np.array(cam["c2w"], float)).max()),
                           float(np.abs(np.array(sc["K"], float) - np.array(cam["K"], float)).max()))
            tdiff = max(tdiff, abs(float(sc.get("t", 0)) - float(cam.get("t", 0))))
            cams.append(dict(sc, t=ts[l] + toff))       # t = arm a's packaged time (format only; K / c2w are the seqrun's, checked equal)
    v_of = {f: i for i, f in enumerate(sel)}
    json.dump(cams, open(f"{V}/cameras.json", "w"))
    # per-frame layers: symlink seqrun file of seq frame f -> virtual index i
    nlay = {}
    for lay in FRAME_LAYERS:
        src = f"{S}/{lay}"
        if not os.path.isdir(src):
            continue
        os.makedirs(f"{V}/{lay}", exist_ok=True); n = 0
        ext = ".npz" if lay == "points" else (".jpg" if lay == "frames" else ".png")
        for i, f in enumerate(sel):
            p = f"{src}/{f:05d}{ext}"
            if os.path.exists(p):
                dst = f"{V}/{lay}/{i:05d}{ext}"
                if not os.path.lexists(dst):
                    os.symlink(os.path.realpath(p), dst)
                n += 1
        nlay[lay] = n
    # meta: structure path made absolute (the virtual dir lives elsewhere); window = the selected frames
    m = json.load(open(f"{S}/meta.json")); st = m.get("structure")
    if isinstance(st, dict) and st.get("path"):
        st = dict(st); st["path"] = os.path.normpath(os.path.join(S, st["path"])); m["structure"] = st
    m["n_frames"] = len(sel); m["clip"] = name
    m["vseq_v20"] = dict(note="init_seq_vs_clip_v20 virtual clip: seqrun labels restricted to the clip frames (arm a's frames); frame i = seqrun frame seq_frames[i]",
                          seqrun_dir=S, seq_frames=sel)
    json.dump(m, open(f"{V}/meta.json", "w"))
    tm = jl(f"{S}/tc_v17_meta.json")
    if tm is not None:
        json.dump(tm, open(f"{V}/tc_v17_meta.json", "w"))
    for fn in ("inst_stats.json", "qc_seqrun.json"):
        if os.path.exists(f"{S}/{fn}"):
            shutil.copy(f"{S}/{fn}", f"{V}/{fn}")
    # objects: re-index tracks / per-frame lists
    rep = dict(key=key, seqrun=S, clips=[os.path.basename(c) for c in clips], n_frames=len(sel), n_seq_frames=len(scams),
               max_abs_cam_diff=cam_diff, max_abs_t_diff=tdiff, layers=nlay, objects={})
    for fn in ("objects.json", "objects_tc_v17.json", "objects_gt.json"):
        p = f"{S}/{fn}"
        if not os.path.exists(p):
            continue
        J = json.load(open(p)); L = J if isinstance(J, list) else J.get("objects", [])
        out = []; dropped = 0; tr_drop = 0; collapsed = 0
        for o in L:
            o = dict(o); tr = []
            for b in o.get("track", []) or []:
                f = b.get("f", -1)
                if f is None or f < 0:
                    tr.append(b); continue
                if int(f) in v_of:
                    b = dict(b); b["f"] = v_of[int(f)]; tr.append(b)
                else:
                    tr_drop += 1
            if o.get("track") and not tr:
                dropped += 1; continue
            # seqrun writes a static GT box once per frame (seq_static_from); the clip format writes it once with f=-1
            if o.get("static") and len(tr) > 1 and all((b.get("f", -1) or 0) >= 0 for b in tr) and all(
                    np.allclose(b["center"], tr[0]["center"]) and np.allclose(b["size"], tr[0]["size"]) and np.allclose(b["R"], tr[0]["R"]) for b in tr):
                tr = [dict(tr[0], f=-1)]; collapsed += 1
            o["track"] = tr
            if isinstance(o.get("inst_conf"), list):
                o["inst_conf"] = [[v_of[int(r[0])]] + list(r[1:]) for r in o["inst_conf"] if isinstance(r, (list, tuple)) and int(r[0]) in v_of]
            if isinstance(o.get("frames"), list) and len(o["frames"]) == 2 and all(isinstance(x, (int, float)) for x in o["frames"]):
                a, b = int(o["frames"][0]), int(o["frames"][1]); vs = [v_of[f] for f in range(a, b + 1) if f in v_of]
                o["frames"] = [min(vs), max(vs)] if vs else o["frames"]
            out.append(o)
        J2 = out if isinstance(J, list) else dict(J, objects=out)
        json.dump(J2, open(f"{V}/{fn}", "w"))
        rep["objects"][fn] = dict(n_in=len(L), n_out=len(out), dropped_no_frames=dropped, track_boxes_outside=tr_drop, static_collapsed=collapsed)
    # humans.json (seqrun, seq-indexed): frame re-index
    h = jl(f"{S}/humans.json")
    if isinstance(h, list):
        for x in h:
            sk = x.get("skeleton") or {}
            if isinstance(sk.get("frames"), list):
                sk["frames"] = [dict(fr, f=v_of[int(fr["f"])]) for fr in sk["frames"] if int(fr.get("f", -1)) in v_of]
        json.dump(h, open(f"{V}/humans.json", "w"))
    # humans_pose_v2.json: the seqrun has none -> the per-clip files merged, clip-local frame -> virtual frame,
    # clip-local GT person id -> seqrun id (objects_* seq_members); a person without a seqrun id is kept under a new id
    mem = {}
    for fn in ("objects_tc_v17.json", "objects.json"):
        for o in (jl(f"{S}/{fn}", []) or []):
            for c, i in (o.get("seq_members") or []):
                mem.setdefault((c, int(i)), int(o["id"]))
    base = None; persons = {}; nh = dict(clips_with_file=0, persons_in=0, mapped=0, unmapped=0)
    off = 0
    for cd in clips:
        cn = os.path.basename(cd); nloc = len(json.load(open(f"{cd}/cameras.json")))
        d = jl(f"{cd}/humans_pose_v2.json")
        if d:
            nh["clips_with_file"] += 1; base = base or {k: v for k, v in d.items() if k != "persons"}
            for p in d.get("persons", []):
                nh["persons_in"] += 1; sid = mem.get((cn, int(p["id"])))
                if sid is None:
                    nh["unmapped"] += 1; sid = 900000 + len(persons)
                else:
                    nh["mapped"] += 1
                q = persons.setdefault(sid, dict({k: v for k, v in p.items() if k != "frames"}, id=sid, frames=[]))
                q["frames"] += [dict(fr, f=off + int(fr["f"])) for fr in p.get("frames", [])]
        off += nloc
    if base is not None:
        base = dict(base, clip=name, persons=list(persons.values()),
                    vseq_v20="merged from the clip files; frame = virtual frame index; id = seqrun object id via seq_members")
        json.dump(base, open(f"{V}/humans_pose_v2.json", "w"))
    rep["humans_pose_v2"] = nh
    # nuScenes zfix_clip_v16.json (per-clip record of the already-applied height correction; the clip pipeline asserts it):
    # the clip files concatenated in frame order
    zs = [jl(f"{cd}/zfix_clip_v16.json") for cd in clips]
    if all(zs) and zs:
        T = []
        for cd, z in zip(clips, zs):
            T += list(z["T_per_frame"])[:len(json.load(open(f"{cd}/cameras.json")))]
        json.dump(dict(zs[0], clip=name, T_per_frame=T, vseq_v20="clip files concatenated (virtual frame order)"), open(f"{V}/zfix_clip_v16.json", "w"))
        rep["zfix_frames"] = len(T)
    json.dump(rep, open(f"{V}/vseq_report.json", "w"), indent=1)
    open(f"{V}/VSEQ_DONE", "w").write(time.strftime("%F %T") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else "done")
    return V, rep


class SeqPack(TC.TCPack):
    def __init__(self, key, out, vdir, objects_name):
        PT.TPack.__init__(self, key, out)
        self.clips = [vdir]
        self.RM = {os.path.basename(vdir): TC.ClipRemap(vdir, objects_name, False)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--arm", choices=["a", "b"], required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    ds = a.key.split("_")[0]; out = f"{a.out}/{a.arm}"; os.makedirs(out, exist_ok=True); t0 = time.time()
    if os.path.exists(f"{out}/{a.key}/MANIFEST.json"):
        print("exists", a.key, a.arm); return
    if a.arm == "a":
        pk = TC.TCPack(a.key, out, OBJ_LAYER[ds], False)
    else:
        V, rep = build_vseq(a.key, f"{a.out}/vseq")
        print("vseq", json.dumps(rep)[:600], flush=True)
        if rep["max_abs_cam_diff"] > 1e-4:
            raise SystemExit(f"camera mismatch seqrun vs clips: {rep['max_abs_cam_diff']}")
        pk = SeqPack(a.key, out, V, OBJ_LAYER[ds])
    pk.run()
    json.dump(dict(key=a.key, arm=a.arm, secs=round(time.time() - t0, 1), objects_layer=OBJ_LAYER[ds]), open(f"{out}/{a.key}/PACK_v20.json", "w"))
    print("packed", a.key, a.arm, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()

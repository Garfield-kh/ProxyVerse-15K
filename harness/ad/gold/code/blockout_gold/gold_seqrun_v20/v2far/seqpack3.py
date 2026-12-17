#!/usr/bin/env python
"""gold_seqrun_v20 v2far: label package of a scene = step2 seqpack2.py (whole seqrun, objects_tc_v17, unchanged, imported) into
blockout/gold_seqrun_v20/v2far/_staging/<key>, PLUS the two IMPROVE5 item3 label layers when they exist:
  materials/labels/objects_farbld_v2.json   <- labels/_seqrun_v19/<ds>/<seq>/objects_farbld_v2.json   (far building boxes + facade)
  materials/points_static_sem.npz           <- labels/_seqrun_v19/<ds>/<seq>/points_static_sem.npz    (static points + seg class)
Missing layer -> not copied, recorded in FAR_LAYERS.json (init pipelines / teacher then behave as before).
A short section is appended to materials/SOURCES.md describing the two files (only when copied).
  python seqpack3.py KEY [KEY ...]
  python seqpack3.py --step1 KEY ...   step1 variant: the step1 virtual clip (clip frames only, init_seq_vs_clip_v20/staging/vseq) packed
                                       with the SAME tc_v17 packer (objects_tc_v17) -> v2far/_staging_step1/<key>  (unifies step1 / step2 objects)"""
import glob, hashlib, json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "step2"))
import seqpack2 as S2P          # unchanged step2 code (build_full, bridge)
SP = S2P.SP; P = S2P.P; SEQ = S2P.SEQ
V2 = f"{P}/blockout/gold_seqrun_v20/v2far"; OUT = f"{V2}/_staging"; VROOT = f"{V2}/_vseq"
OUT1 = f"{V2}/_staging_step1"; VSEQ1 = f"{P}/blockout/init_seq_vs_clip_v20/staging/vseq"

SRC_MD = """

## v2far rev20: two added layers (IMPROVE5 item 3, distant buildings)
| file | content | reliability |
|---|---|---|
| labels/objects_farbld_v2.json | far boxes for building instances without a 3D box in the final objects layer (box_src=far_facade_fit, id = the objects_merged id); `facade` = vertical facade (origin, u horizontal direction, n normal towards the camera, u_range, z_range, width_m, height_m, depth_spread_m); a box only when fit_status=ok | fitted from conf>=2 pseudo depth, large error far away; use it as a hint and check it against the photos / points |
| points_static_sem.npz | static point cloud (same convention as labels-side points_static.npz, pack coordinates): xyz, rgb, weight, plus sem (seg class id, class names in seg_classes, 255 = no vote) and sem_frac (vote share) | back-projected conf>=2 pseudo depth; points outside camera depth (0.1, 150) m are cut; sparse far away |
"""


SRC_MD_HUM = """

## hd rev20: human pose layer
| file | content | reliability |
|---|---|---|
| labels/humans_pose_v2_seq.json | humans_pose_v2 of the whole sequence (format as humans_pose_v2.json above; frame number = pack frame number, person id = whole-sequence GT id) | pseudo labels, near people only; A/B-tier joints are already written into init as kind=human people (per-frame poses, neutral mannequin in the other frames); keep these people as they are, do not delete or edit them |
"""


def sha(p):
    h = hashlib.sha256(); f = open(p, "rb")
    for b in iter(lambda: f.read(1 << 20), b""):
        h.update(b)
    return h.hexdigest()


def add_far(key, root):
    ds, seq = key.split("_", 1); S = f"{SEQ}/{ds}/{seq}"; M = f"{root}/{key}/materials"; rep = dict(key=key, src=S, when=(time.strftime("%F %T") if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None))
    # hd_v20 people fix: the seqrun pose layer (labels/_seqrun_v19/<ds>/<seq>/humans_pose_v2.json, written, after seqpack2 had
    # "humans_pose_v2: none") goes into the package as labels/humans_pose_v2_seq.json -- deliberately NOT under labels/<clip>/, so the
    # init pipelines' pose_data (which would turn people into person_skeleton entities that conv_v03_old freezes into one rigid pose)
    # does not see it; the init gets its people from hd/humans_v2.py instead (init3.py), teacher can read it as a hint.
    for name, dst in (("objects_farbld_v2.json", f"{M}/labels/objects_farbld_v2.json"), ("points_static_sem.npz", f"{M}/points_static_sem.npz"),
                      ("humans_pose_v2.json", f"{M}/labels/humans_pose_v2_seq.json")):
        s = f"{S}/{name}"
        if os.path.exists(s):
            if os.path.exists(dst) and sha(dst) != sha(s):
                shutil.move(dst, f"{dst}.bak_{int(time.time())}")
            shutil.copy2(s, dst); rep[name] = dict(present=True, sha256=sha(dst), bytes=os.path.getsize(dst))
        else:
            rep[name] = dict(present=False)
    sm = f"{M}/SOURCES.md"
    if any(rep[n]["present"] for n in ("objects_farbld_v2.json", "points_static_sem.npz")) and os.path.exists(sm) and "v2far rev20" not in open(sm).read():
        open(sm, "a").write(SRC_MD)
    if rep["humans_pose_v2.json"]["present"] and os.path.exists(sm) and "humans_pose_v2_seq" not in open(sm).read():
        open(sm, "a").write(SRC_MD_HUM)
    pr = f"{S}/_work/points_sem_report.json"
    if os.path.exists(pr):
        r = json.load(open(pr)); rep["points_sem_z150"] = dict(rule=r.get("rule"), n_points=r.get("n_points"), n_building_samples_dropped_by_z150=r.get("n_building_samples_dropped_by_z150"))
    json.dump(rep, open(f"{root}/{key}/FAR_LAYERS.json", "w"), indent=1)
    return rep


def pack2(key):
    ds = key.split("_")[0]; t0 = time.time(); S2P.OUT = OUT
    if not os.path.exists(f"{OUT}/{key}/MANIFEST.json"):
        V, rep = S2P.build_full(key, VROOT); print("vseq", json.dumps(rep)[:300], flush=True)
        SP.SeqPack(key, OUT, V, SP.OBJ_LAYER[ds]).run()
    F = json.load(open(f"{OUT}/{key}/referee/frames.json")); S2P.bridge(key, len(F["frames"]))
    far = add_far(key, OUT)
    json.dump(dict(key=key, secs=round(time.time() - t0, 1), objects_layer=SP.OBJ_LAYER[ds], n_frames=len(F["frames"]), far_layers={k: v.get("present") for k, v in far.items() if isinstance(v, dict) and "present" in v}),
              open(f"{OUT}/{key}/PACK_v20.json", "w"))
    print("packed", key, len(F["frames"]), round(time.time() - t0, 1), json.dumps({k: v.get("present") for k, v in far.items() if isinstance(v, dict) and "present" in v}), flush=True)


def pack1(key):
    ds = key.split("_")[0]; t0 = time.time()
    V = sorted(glob.glob(f"{VSEQ1}/{key}/*_seq")); assert len(V) == 1 and os.path.exists(f"{V[0]}/VSEQ_DONE"), V
    if not os.path.exists(f"{OUT1}/{key}/MANIFEST.json"):
        SP.SeqPack(key, OUT1, V[0], SP.OBJ_LAYER[ds]).run()
    far = add_far(key, OUT1)
    print("packed step1", key, round(time.time() - t0, 1), json.dumps({k: v.get("present") for k, v in far.items() if isinstance(v, dict) and "present" in v}), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--step1":
        for k in a[1:]:
            pack1(k)
    else:
        for k in a:
            pack2(k)

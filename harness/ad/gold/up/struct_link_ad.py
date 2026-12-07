#!/usr/bin/env python3
"""Structure layer of one driving scene (nuScenes scene / Waymo segment) and its link into the clip label packs (single-scene
form of the production steps structure/outdoor.py merge mode -> link_structure.py -> install_zfix_v16.py for nuScenes).

  python struct_link_ad.py DS SCENE        (DS = nuscenes | waymo)

1. structure/outdoor.py --ds DS --clip SCENE_c0,SCENE_c1,... --group SCENE (nuScenes: ego-height correction on)
   -> labels/DS/_structure/SCENE/structure.json (+ check images)
2. per clip: meta.json["structure"] = path (relative), scene_or_segment, T_clip_to_structure (segment.clip_to_segment),
   layer, check (camera centres inside the structure bbox, 20 m pad) and z_correction (per-frame [A, gx, gy] rows of the
   structure, rule / provenance as production; nuScenes only). structure/zfix_clips_v16.py then applies it to the clip packs.
"""
import glob, json, os, subprocess, sys
import numpy as np

DS, S = sys.argv[1], sys.argv[2]
assert DS in ("nuscenes", "waymo"), DS
P = os.environ["V2B_PROJ"]; L = f"{P}/labels/{DS}"; OUT = f"{L}/_structure/{S}"
LAYER = "structure_layer-0.1; spec: docs/spec/LABELPACK_SPEC.md §structure"
RULE = ("nuScenes clip worlds are distorted per frame (ego z pinned to 0, approximate pitch/roll). The structure is in the corrected "
        "frame. For an observation at clip frame f at clip coords (x, y, z): dz = A + gx*x + gy*y, [A, gx, gy] = dz_per_frame[f]; "
        "X_structure = T_clip_to_structure @ (x, y, z + dz). Slab height in this clip's frame f: z_clip = z_structure - dz. "
        "Ignoring dz reproduces the uncorrected bias (up to ~1-2 m on slopes).")

clips = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{L}/{S}_c*/STAGE_A_DONE"))
assert clips, f"no stage-A clips for {S}"
if not os.path.exists(f"{OUT}/structure.json"):
    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    with open(f"{OUT}/run.log", "w") as f:
        subprocess.run([os.environ.get("PV_PY_RGBD") or sys.executable, "outdoor.py", "--ds", DS, "--clip", ",".join(clips),
                        "--group", S, "--out", OUT], cwd=f"{P}/code/labelpack/structure", stdout=f, stderr=subprocess.STDOUT,
                       env=env, check=True, timeout=3600)
st = json.load(open(f"{OUT}/structure.json"))
zc = st["frame"].get("z_correction") or {}
seg = st["segment"]


def struct_bbox(s):
    pts = []
    for e in s["entities"]:
        g = e.get("geometry", {})
        geoms = g.get("parts", []) if g.get("type") == "slab_chain" else ([g] if g.get("type") == "extruded_polygon" else [])
        for q in geoms:
            o, u, v = np.array(q["frame"]["origin"]), np.array(q["frame"]["u"]), np.array(q["frame"]["v"])
            R = np.array(q["outer_uv"])
            pts.append(o + R[:, :1] * u + R[:, 1:2] * v)
        if g.get("type") == "swept_profile":
            pts.append(np.array(g["path"]))
    if not pts:
        return None
    X = np.vstack(pts)
    return X.min(0), X.max(0)


bb = struct_bbox(st)
for c in clips:
    d = f"{L}/{c}"; mp = f"{d}/meta.json"; m = json.load(open(mp))
    if (m.get("structure") or {}).get("z_corrected"):
        print(c, "already z-corrected, left as is"); continue
    T = seg["clip_to_segment"][c]
    cams = json.load(open(f"{d}/cameras.json"))
    C = np.array([np.array(x["c2w"])[:3, 3] for x in cams]) @ np.array(T)[:3, :3].T + np.array(T)[:3, 3]
    inside = None if bb is None else round(float(np.mean(np.all((C >= bb[0] - 20.0) & (C <= bb[1] + 20.0), 1))), 3)
    field = dict(path=os.path.relpath(f"{OUT}/structure.json", d), scene_or_segment=S, T_clip_to_structure=T, layer=LAYER,
                 check=dict(cams_inside_structure_bbox_frac=inside, bbox_pad_m=20.0))
    rows = (zc.get("dz_per_frame") or {}).get(c)
    if rows is not None:
        assert len(rows) == m.get("n_frames", len(rows)) == len(cams), (c, len(rows), len(cams))
        field["z_correction"] = dict(version="zfix-v16", rule=RULE, dz_per_frame=rows,
                                     source="structure.json frame.z_correction (authoritative copy)", provenance=zc.get("provenance"))
    m["structure"] = field
    tmp = mp + ".tmp_structure_link"
    with open(tmp, "w") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    os.replace(tmp, mp)
    print(c, "linked", "inside", inside, "z_correction rows", None if rows is None else len(rows))
print("STRUCT_LINK_OK", S, len(st["entities"]), "entities")

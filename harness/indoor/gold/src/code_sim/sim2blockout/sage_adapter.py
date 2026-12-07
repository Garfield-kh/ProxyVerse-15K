

import json, os, struct
import numpy as np

P = (__import__('os').environ['V2B_PROJ'])
SAGE = f"{P}/data_sim/sage"
FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])

def _glb_json(path):
    b = open(path, "rb").read(20)
    n = struct.unpack("<I", b[12:16])[0]
    with open(path, "rb") as f:
        f.seek(20)
        return json.loads(f.read(n))

def load_scene(root=SAGE, check_glb=True):
    R = f"{root}/scene/results"
    meta = json.load(open(f"{R}/instances.json"))
    assets = {a["asset_id"]: a for a in meta["assets"]}
    geo = {}
    for aid, a in assets.items():
        z = np.load(f"{R}/{a['geometry_file']}")
        geo[aid] = (z["vertices"].astype(np.float64), z["faces"].astype(np.int64))
    insts = []
    for it in meta["instances"]:
        T = np.array(it["transform_world"], float)
        V, F = geo[it["asset_id"]]
        sem = it.get("semantic", {})
        insts.append(dict(id=it["instance_id"], asset_id=it["asset_id"], src_type=sem.get("type"), semantic=sem, T=T,
                          V_local=V, F=F, V_world=V @ T[:3, :3].T + T[:3, 3],
                          mesh_source=assets[it["asset_id"]]["mesh_name"],
                          is_architecture=str(assets[it["asset_id"]]["mesh_name"]).startswith("official_kit")))
    info = dict(case_id=meta["case_id"], source_commit=meta["source_commit"], source_layout=meta["source_layout"],
                source_up_axis=meta["source_up_axis"], source_unit_scale=meta["source_unit_scale"])
    assert info["source_up_axis"] == "Z" and float(info["source_unit_scale"]) == 1.0, info
    checks = {}
    if check_glb:
        checks["glb"] = check_glb_matrices(f"{R}/original_mesh.glb", insts, assets)
    return dict(info=info, instances=insts, checks=checks)

def check_glb_matrices(path, insts, assets):

    j = _glb_json(path)
    nodes = j["nodes"]; root = nodes[j["scenes"][j.get("scene", 0)]["nodes"][0]]
    assert root["name"] == "Zup_to_Yup", root["name"]
    Mroot = np.array(root["matrix"], float).reshape(4, 4).T

    assert np.allclose(Mroot @ np.array([0, 0, 1, 0.0]), [0, 1, 0, 0]), "Zup_to_Yup root does not map +Z to +Y"
    byname = {nodes[c]["name"]: nodes[c] for c in root["children"]}
    worst = 0.0; nv_bad = []
    for it in insts:
        nd = byname[it["id"]]
        M = np.array(nd.get("matrix", np.eye(4).T.ravel()), float).reshape(4, 4).T
        worst = max(worst, float(np.abs(M - it["T"]).max()))
        acc = j["accessors"][j["meshes"][nd["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
        if acc["count"] != len(it["V_local"]):
            nv_bad.append((it["id"], acc["count"], len(it["V_local"])))
    return dict(root="Zup_to_Yup", n_nodes=len(byname), max_abs_matrix_diff=worst, vertex_count_mismatch=nv_bad,
                ok=worst < 1e-6 and len(byname) == len(insts) and not nv_bad)

def load_clip(clip, root=SAGE):
    d = f"{root}/clips/results/clip_{clip:02d}"
    c = json.load(open(f"{d}/cameras.json"))
    W, H = c["resolution"]
    frames = []; worst = 0.0
    for fr in c["frames"]:
        cb = np.array(fr["camera_to_world_blender"], float)
        cv = cb @ FLIP_YZ
        worst = max(worst, float(np.abs(cv - np.array(fr["c2w_cv"], float)).max()))
        frames.append(dict(frame=int(fr["frame"]), t=float(fr["t"]), K=fr["K"], c2w=cv.tolist()))
    return dict(clip=clip, dir=d, cameras_json=f"{d}/cameras.json", width=W, height=H, fps=c["fps"], frames=frames,
                n_frames=len(frames), flip_check_max_diff=worst)

def n_clips(root=SAGE):
    return len([x for x in os.listdir(f"{root}/clips/results") if x.startswith("clip_")])

def local_aabb(inst):
    V = inst["V_local"]
    return V.min(0), V.max(0)

def sage_size_xyz(sem):

    d = sem.get("dimensions") or {}
    if not d:
        return None
    return [float(d["width"]), float(d["length"]), float(d["height"])]

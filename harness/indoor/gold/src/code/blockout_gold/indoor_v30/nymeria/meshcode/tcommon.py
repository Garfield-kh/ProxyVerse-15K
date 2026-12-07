
"""mesh_v2b_trial 公共：路径、段定义、读写。z 朝上世界系（ADT 原 Y 朝上，绕 x 转 +90°）。"""
import json, os, sys, numpy as np
P = (__import__('os').environ['V2B_PROJ'])
TR = f"{P}/data/indoor_v30/nymeria_work"
VIZ = f"{P}/data/_scout/_viz"
SEGS = {
    "lamar_CAB_0120": dict(ds="lamar", spec="lamar_CAB_ios_2022-01-20_15.01.57_000", scan_date="2022-06-21", cap_date="2022-01-20"),
    "lamar_CAB_0703": dict(ds="lamar", spec="lamar_CAB_ios_2022-07-03_14.07.18_001", scan_date="2022-06-21", cap_date="2022-07-03"),
    "crocodl_B5": dict(ds="crocodl", spec="crocodl_ARCHE_B5_ios_2023-07-12_15.34.42_000", scan_date="2023-07-11", cap_date="2023-07-12"),
    "crocodl_D2": dict(ds="crocodl", spec="crocodl_ARCHE_D2_ios_2024-07-03_13.49.13_000", scan_date="2023-07-13", cap_date="2024-07-03"),
    "adt_clean131": dict(ds="adt", spec="adt_Apartment_release_clean_seq131_M1292", seq="Apartment_release_clean_seq131_M1292"),
    "adt_work107": dict(ds="adt", spec="adt_Apartment_release_work_seq107_M1292", seq="Apartment_release_work_seq107_M1292"),
}
A_ADT = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
WIN_S, OUT_FPS = 40.0, 5.0

def sd(sid):
    return f"{TR}/segs/{sid}"

def jload(p):
    return json.load(open(p))

def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    json.dump(o, open(tmp, "w"), ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    os.replace(tmp, p)

def load_mesh(sid):
    z = np.load(f"{sd(sid)}/mesh_crop.npz")
    return z["V"].astype(np.float64), z["F"].astype(np.int64)

def cams(sid):
    return jload(f"{sd(sid)}/cameras.json")

def tri_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-12)[:, None], a / 2

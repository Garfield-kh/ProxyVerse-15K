"""local_p1: common paths / io. Same API as indoor_v30/mesh/tcommon.py but sd(sid) = local_p1/<sid>/base (built by p1_l0.py from the gold input package)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_CONDA = _v2b_os.environ["V2B_CONDA"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import json, os, sys, numpy as np
P = (V2B_PROJ)
GOLD = f"{P}/data/indoor_v30/gold"
OUT = os.environ.get("DSH_OUT", f"{P}/data/indoor_v30/dsh_in/ws")
CODE = f"{P}/code/blockout_gold/indoor_v30/dsh_in/p1snap_f4n"
PY = (V2B_CONDA + "/envs/main/bin/python")
A_ADT = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
OUT_FPS = 5.0
TR = f"{GOLD}/_work_mesh"; VIZ = f"{TR}/specs"   # ADT adapter (objects_adt.py): segment specs of the gold work tree, read only
SEGS = json.load(open(f"{TR}/segs.json")) if os.path.exists(f"{TR}/segs.json") else {}
DS = {"adt": "adt", "ego": "egobody", "lamar": "lamar", "nym": "nymeria"}


def ds_of(sid):
    return DS[sid.split("_")[0]]


def pkg(sid):
    return f"{GOLD}/_pkgs/{sid}"


def od(sid):
    return f"{OUT}/{sid}"


def sd(sid):
    return f"{OUT}/{sid}/base"


def jload(p):
    return json.load(open(p))


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    json.dump(o, open(tmp, "w"), ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    os.replace(tmp, p)


def load_mesh(sid, aug=True):
    """scan / GT mesh; + the low-confidence estimated-depth voxel cubes of p1_estfill.py (base/estfill.npz) appended at the end when present
    (aug=False or env P1_ESTFILL=0 -> scan only)"""
    z = np.load(f"{sd(sid)}/mesh_crop.npz"); V, F = z["V"].astype(np.float64), z["F"].astype(np.int64)
    fa = f"{sd(sid)}/estfill.npz"
    if aug and os.environ.get("P1_ESTFILL", "0") == "1" and os.path.exists(fa):
        a = np.load(fa)
        if len(a["F"]): F = np.concatenate([F, a["F"].astype(np.int64) + len(V)]); V = np.concatenate([V, a["V"].astype(np.float64)])
    return V, F


def cams(sid):
    return jload(f"{sd(sid)}/cameras.json")


def tri_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-12)[:, None], a / 2


def gold_scene(sid):
    r = jload(f"{GOLD}/post/{sid}/row.json")
    return r.get("orbit_of") or r.get("fb") or r.get("std")


def start_scene(sid):
    return f"{GOLD}/starts/{sid}/init_scene.json"

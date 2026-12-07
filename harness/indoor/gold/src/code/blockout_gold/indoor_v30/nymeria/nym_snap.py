

import sys, os, json, shutil, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nymlib import WK
key = sys.argv[1]; S = f"{WK}/segs/{key}"

if not os.path.exists(f"{S}/structure_mesh_raw.json") or "snap" not in json.load(open(f"{S}/structure.json")).get("info", {}):
    shutil.copy(f"{S}/structure.json", f"{S}/structure_mesh_raw.json")
st = json.load(open(f"{S}/structure_mesh_raw.json")); Pw = np.load(f"{S}/points_sd.npz")["P"].astype(np.float64)

def peak(z, z0, rng=0.3, bw=0.02, nmin=300):
    m = np.abs(z - z0) < rng
    if m.sum() < nmin:
        return None, int(m.sum())
    b = np.arange(z0 - rng, z0 + rng + bw, bw); h, _ = np.histogram(z[m], b); h = np.convolve(h, [1, 2, 1], "same")
    k = int(np.argmax(h)); zz = (b[k] + b[k + 1]) / 2; sel = m & (np.abs(z - zz) < 0.03)
    return float(np.median(z[sel])), int(m.sum())

rep = {}; fz_old = st["info"]["floor_z"]; cz_old = st["info"]["ceil_z"]; fz_new = fz_old; cz_new = cz_old
for e in st["entities"]:
    if e["class"] not in ("floor", "ceiling"):
        continue
    g = e["geom"]; z0 = g["frame"]["origin"][2]; uv = np.array(g["outer_uv"]); s = 1 if e["class"] == "floor" else -1
    xy = uv * [1, s]; lo, hi = xy.min(0), xy.max(0)
    m = np.all((Pw[:, :2] >= lo) & (Pw[:, :2] <= hi), 1)
    zn, n = peak(Pw[m, 2], z0)
    if zn is not None:
        g["frame"]["origin"][2] = zn; e.setdefault("notes", {})["snap"] = dict(from_z=round(z0, 4), to_z=round(zn, 4), n_pts=n, src="MPS semidense GT points z peak")
        if e["class"] == "floor" and abs(z0 - fz_old) < 1e-6:
            fz_new = zn
        if e["class"] == "ceiling" and cz_old is not None and abs(z0 - cz_old) < 1e-6:
            cz_new = zn
    rep[e["id"]] = dict(z0=z0, zn=zn, n=n)
H_old = (cz_old - fz_old) if cz_old is not None else None
for e in st["entities"]:
    if e["class"] != "wall":
        continue
    g = e["geom"]; a = np.array(g["a"], float); b = np.array(g["b"], float); L = np.linalg.norm(b[:2] - a[:2]); u = (b[:2] - a[:2]) / max(L, 1e-9)
    n = np.array([-u[1], u[0]]); d = Pw[:, :2] - a[:2]; t = d @ u; off = d @ n
    ztop = (cz_new if cz_new is not None else fz_new + 2.6)
    m = (t > 0.05) & (t < L - 0.05) & (np.abs(off) < 0.3) & (Pw[:, 2] > fz_new + 0.3) & (Pw[:, 2] < ztop - 0.3)
    sn = dict(n_pts=int(m.sum()))
    if m.sum() >= 150:
        h, bb = np.histogram(off[m], np.arange(-0.3, 0.3001, 0.02)); h = np.convolve(h, [1, 2, 1], "same"); k = int(np.argmax(h))
        o0 = (bb[k] + bb[k + 1]) / 2; sel = m & (np.abs(off - o0) < 0.03); o = float(np.median(off[sel]))
        a[:2] += o * n; b[:2] += o * n; sn["shift_m"] = round(o, 4)
    reached = H_old is not None and abs(g["height"] - H_old) < 0.05
    a[2] = b[2] = fz_new; g["a"] = np.round(a, 4).tolist(); g["b"] = np.round(b, 4).tolist()
    for op in g.get("openings", []):
        op["z0"] = round(fz_new, 3)
    if reached and cz_new is not None:
        g["height"] = round(cz_new - fz_new, 4)
    else:
        g["height"] = round(g["height"] + (g["z0"] - fz_new), 4)
    g["z0"] = round(fz_new, 4); sn["src"] = "MPS semidense GT points (mode of signed offsets)"; e.setdefault("notes", {})["snap"] = sn
st["info"]["snap"] = dict(floor_z=[fz_old, fz_new], ceil_z=[cz_old, cz_new], slabs=rep)
st["info"]["floor_z"] = fz_new; st["info"]["ceil_z"] = cz_new
json.dump(st, open(f"{S}/structure.json", "w"), indent=1)
print(key, "floor", round(fz_old, 3), "->", round(fz_new, 3), "ceil", cz_old and round(cz_old, 3), "->", cz_new and round(cz_new, 3),
      "walls shifted", sum(1 for e in st["entities"] if e["class"] == "wall" and "shift_m" in e["notes"].get("snap", {})),
      "/", sum(1 for e in st["entities"] if e["class"] == "wall"), flush=True)

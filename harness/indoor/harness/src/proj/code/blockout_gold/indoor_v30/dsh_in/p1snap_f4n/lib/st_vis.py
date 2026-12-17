"""st_vis.py <key> [in.json] [out.json] : make the shell's walls agree with what the segment's cameras actually saw (GT visibility).

For every frame of the segment the MPS semidense GT depth (pkg sensor_depth, z-buffered, visible + held-out frames) is cast as rays.  For each wall part
(box) a ray that passes through the part and ends >= 0.25 m BEHIND it means the camera saw through that spot ("seen"); a ray that ends inside
the part +-0.15 m is a hit on the wall ("solid").  Counted per 10 cm (along) x 10 cm (height) cell of the part's face.
A cell is see-through when seen >= 5 and seen >= 4 x solid; a column counts when >= 40 cm of it is see-through.  See-through cells are cut out of the part as rectangular openings
(one opening per contiguous along-run >= 0.5 m, spanning the rows see-through in >= 50 % of the run's columns (>= 40 cm); snapped to the floor / top when within 0.3 m),
remaining pieces < 0.10 m are dropped (no fragments).  A wall whose remaining area is < 25 % of the original is removed (it was not there).
Writes report WK/struct/<key>/vis.json.
"""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys, os, json, glob, numpy as np, cv2
P = (V2B_PROJ); WK = os.environ.get("DSH_OUT", f"{P}/data/indoor_v30/dsh_in/ws") + "/_st"; OUT = f"{P}/data/indoor_v30/gold"
key = sys.argv[1]
fin = sys.argv[2] if len(sys.argv) > 2 else f"{WK}/struct/{key}/structure_fix.json"
fout = sys.argv[3] if len(sys.argv) > 3 else fin
sc = json.load(open(f"{OUT}/starts/{key}/init_scene.json")); PK = f"{OUT}/_pkgs/{key}"
sf = json.load(open(fin)); objs = sf["objects"]
floors = [o for o in objs if o["category"] == "floor"]
zf = float(np.median([o["poly"][0][2] for o in floors])) if floors else None
C = 0.10
walls = []
for wi, o in enumerate(objs):
    if o["category"] != "wall":
        continue
    for pi, p in enumerate(o["parts"]):
        R = np.array(p["R"], float); c = np.array(p["center"], float); s = np.array(p["size"], float)
        na, nz = max(int(np.ceil(s[0] / C)), 1), max(int(np.ceil(s[1] / C)), 1)
        walls.append(dict(wi=wi, pi=pi, R=R, c=c, h=s / 2, seen=np.zeros((na, nz)), solid=np.zeros((na, nz))))
dfiles = {}
for d in (f"{PK}/materials/sensor_depth", f"{PK}/referee/sensor_depth"):
    for f in glob.glob(f"{d}/*.png"):
        dfiles[int(os.path.basename(f)[:5])] = f
nfr = 0
for fi, f in sorted(dfiles.items()):
    fr = sc["frames"][fi]; K = np.array(fr["K"], float); c2w = np.array(fr["c2w"], float)
    D = cv2.imread(f, cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.001
    v, u = np.nonzero(D > 0)
    if len(u) == 0:
        continue
    if len(u) > 20000:
        k = np.random.RandomState(fi).choice(len(u), 20000, replace=False); u, v = u[k], v[k]
    z = D[v, u]
    dc = np.stack([(u + .5 - K[0, 2]) / K[0, 0], (v + .5 - K[1, 2]) / K[1, 1], np.ones_like(z)], 1)
    rng = z * np.linalg.norm(dc, axis=1)                      # distance along the ray
    dw = dc @ c2w[:3, :3].T; dw /= np.linalg.norm(dw, axis=1, keepdims=True); o = c2w[:3, 3]
    nfr += 1
    for w in walls:
        ol = w["R"].T @ (o - w["c"]); dl = dw @ w["R"]; h = w["h"]
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-h - ol) / dl; t2 = (h - ol) / dl
        tn = np.nanmax(np.minimum(t1, t2), 1); tf = np.nanmin(np.maximum(t1, t2), 1)
        hit = (tn <= tf) & (tf > 0.1)
        if not hit.any():
            continue
        idx = np.nonzero(hit)[0]; tm = 0.5 * (np.maximum(tn[idx], 0) + tf[idx])
        X = ol[None] + dl[idx] * tm[:, None]                       # local coords at the crossing
        ia = ((X[:, 0] + h[0]) / C).astype(int).clip(0, w["seen"].shape[0] - 1); iz = ((X[:, 1] + h[1]) / C).astype(int).clip(0, w["seen"].shape[1] - 1)
        behind = rng[idx] > tf[idx] + 0.25; on = np.abs(rng[idx] - tm) < h[2] + 0.15
        np.add.at(w["seen"], (ia[behind], iz[behind]), 1); np.add.at(w["solid"], (ia[on], iz[on]), 1)
# rebuild parts
rep = dict(key=key, frames=nfr, walls={}); new_parts = {}
for w in walls:
    st = (w["seen"] >= 5) & (w["seen"] >= 4 * w["solid"])
    na, nz = st.shape; L, Hh = 2 * w["h"][0], 2 * w["h"][1]
    col = st.sum(1) >= 4                                                  # >= 40 cm of see-through height in this 10 cm column
    rects = []
    a = 0
    while a < na:
        if not col[a]:
            a += 1; continue
        b = a
        while b + 1 < na and col[b + 1]:
            b += 1
        if (b - a + 1) * C >= 0.5:
            zz = np.nonzero(st[a:b + 1].mean(0) >= 0.5)[0]
            if len(zz) < 4:
                a = b + 1; continue
            z0, z1 = zz.min() * C, (zz.max() + 1) * C
            if z0 < 0.3:
                z0 = 0.0
            if z1 > Hh - 0.45:          # no lintel thinner than 0.45 m (a floating strip is noise, not a header)
                z1 = Hh
            rects.append((a * C, min((b + 1) * C, L), z0, z1))
        a = b + 1
    pieces = [(0.0, L, 0.0, Hh)]
    for (a0, a1, z0, z1) in rects:
        nxt = []
        for (p0, p1, q0, q1) in pieces:
            if a1 <= p0 or a0 >= p1 or z1 <= q0 or z0 >= q1:
                nxt.append((p0, p1, q0, q1)); continue
            if a0 > p0: nxt.append((p0, a0, q0, q1))
            if a1 < p1: nxt.append((a1, p1, q0, q1))
            lo_, hi_ = max(a0, p0), min(a1, p1)
            if z0 > q0: nxt.append((lo_, hi_, q0, z0))
            if z1 < q1: nxt.append((lo_, hi_, z1, q1))
        pieces = nxt
    pieces = [p for p in pieces if p[1] - p[0] >= 0.10 and p[3] - p[2] >= 0.10]
    area0 = L * Hh; area1 = sum((p[1] - p[0]) * (p[3] - p[2]) for p in pieces)
    parts = []
    for (p0, p1, q0, q1) in pieces:
        lc = np.array([(p0 + p1) / 2 - w["h"][0], (q0 + q1) / 2 - w["h"][1], 0.0])
        parts.append(dict(shape="box", center=(w["c"] + w["R"] @ lc).tolist(), size=[p1 - p0, q1 - q0, 2 * w["h"][2]], R=w["R"].tolist()))
    new_parts.setdefault(w["wi"], []).append((parts, area0, area1, len(rects)))
out_objs = []; removed = []; cut = 0
for wi, o in enumerate(objs):
    if o["category"] != "wall":
        out_objs.append(o); continue
    lst = new_parts.get(wi, [])
    a0 = sum(x[1] for x in lst); a1 = sum(x[2] for x in lst); nr = sum(x[3] for x in lst)
    parts = [p for x in lst for p in x[0]]
    fullh = [p for p in parts if p["size"][1] >= 1.5]
    if a0 > 0 and a1 < 0.25 * a0 or not parts or (nr and not fullh and a1 < 0.5 * a0):   # only lintel / sill strips left -> the wall was not there
        removed.append(o["id"]); rep["walls"][o["id"]] = dict(removed=True, kept_area_frac=round(a1 / max(a0, 1e-9), 3)); continue
    if nr:
        cut += 1
        o = dict(o); o["parts"] = parts
        o["evidence"] = (o.get("evidence", "") + f" | GT visibility: {nr} see-through opening(s) cut (the segment's cameras saw MPS points behind the wall there)").strip(" |")
        allc = []
        for pp in parts:
            hl = np.array(pp["size"]) / 2; Rr = np.array(pp["R"])
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        allc.append(np.array(pp["center"]) + Rr @ (hl * [sx, sy, sz]))
        allc = np.array(allc); o["boxes"] = [dict(frame=-1, center=((allc.min(0) + allc.max(0)) / 2).tolist(), size=(allc.max(0) - allc.min(0)).tolist(), R=np.eye(3).tolist())]
        rep["walls"][o["id"]] = dict(openings_cut=nr, kept_area_frac=round(a1 / max(a0, 1e-9), 3))
    out_objs.append(o)
sf["objects"] = out_objs
rep.update(n_removed=len(removed), removed=removed, n_cut=cut)
if removed or cut:
    sf["note"] = sf.get("note", "") + f" GT-visibility check over {nfr} frames: {len(removed)} wall(s) the cameras saw through removed, openings cut in {cut}."
json.dump(sf, open(fout, "w"), indent=1)
json.dump(rep, open(f"{WK}/struct/{key}/vis.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "walls"}))

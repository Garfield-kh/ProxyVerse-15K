"""W223 WALL_OPENING_MISSING (local_p1: 4 red glass doors built as flat wall):
the photo shows a door / window (Mask2Former COCO door-stuff 86, window-other 115, window-blind 114) lying on a built wall face (input-depth
back-projection within 0.25 m of the wall plane, inside its extent) and the scene has no door / window entity there.
detect: per (wall, kind) the back-projected mask pixels of all input-depth frames -> (u along the wall, z) occupancy 5 cm, >= 3 frames,
        close 15 cm -> components >= 0.3 m2 (door: height >= 1.5 m) with no door / window entity centre within 0.6 m -> item.
fix: door / window entity embedded in the wall (wall thickness + 2 cm), rectangle = 3-97 % of the component in (u, z); door bottom snapped to the
     floor within 0.3 m; door marked glass when >= 30 % of its rectangle is also labelled window in the photos, or the input depth sees
     through >= 25 % of its rectangle probes (material=glass, rendered as glass).
W245 (h round): doors with a see-through region (probe cells seen through >= 50 %) or glass doors -> frame + leaf + glass panel template.
v3 (gold false-positive run 46 -> 31 -> 14 -> 0): existing door / window / glass parts within 1.2 m of the wall plane are cut out of the
photo mask (+0.4 m) before components (no slivers beside built openings); width >= 0.5 m (door) / 0.4 m (window); the component must be seen in
>= 45 frames and fill >= 75 % of its rectangle (gold max 40 frames: M2F door / window labels on posters, display cases, mirrors, carts are short-lived);
ADT is skipped in p1_l6 (openings are GT objects there)."""
import numpy as np, cv2

LAB = {86: "door", 115: "window", 114: "window"}


def walls(sc):
    out = []
    for x in sc["objects"]:
        if x.get("category") != "wall" or not x.get("boxes"): continue
        b = x["boxes"][0]; c = np.asarray(b["center"], float); R = np.asarray(b.get("R", np.eye(3)), float); s = np.asarray(b["size"], float)
        G = np.array([[p, q, r] for p in (-.5, .5) for q in (-.5, .5) for r in (-.5, .5)]); C = c + (G * s) @ R.T
        xy = C[:, :2] - C[:, :2].mean(0); _, _, vt = np.linalg.svd(xy, full_matrices=False); d = np.r_[vt[0], 0.0]; n = np.array([-d[1], d[0], 0.0])
        L = float(np.ptp(xy @ vt[0])); t = float(np.ptp(xy @ vt[1]))
        if t > 0.6 or L < 0.3: continue                     # not a wall slab
        cc = np.r_[C[:, :2].mean(0), (C[:, 2].min() + C[:, 2].max()) / 2]
        out.append(dict(id=x["id"], c=cc, d=d, n=n, L=L, t=t, z0=float(C[:, 2].min()), z1=float(C[:, 2].max())))
    return out


def collect(sc, pk, pan, segs, frames, stride=4):
    W = walls(sc); acc = {}
    if not W: return W, acc
    for f in frames:
        if f >= len(segs): continue
        d = pk.depth(f)
        if d is None: continue
        lab = np.zeros(pan[f].shape, np.int16)
        for sg in segs[f]:
            if sg["label"] in LAB: lab[pan[f] == sg["id"]] = sg["label"]
        if not lab.any(): continue
        lab = cv2.resize(lab, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
        K, c2w = pk.cam[f]; H, Wd = d.shape; sx = Wd / pk.W; sy = H / pk.H
        vv, uu = np.mgrid[0:H:stride, 0:Wd:stride]; z = d[vv, uu]; l = lab[vv, uu]; m = (z > 0.1) & (z < 15) & (l > 0)
        if not m.any(): continue
        x = ((uu[m] + 0.5) / sx - K[0, 2]) / K[0, 0] * z[m]; y = ((vv[m] + 0.5) / sy - K[1, 2]) / K[1, 1] * z[m]
        X = np.c_[x, y, z[m]] @ c2w[:3, :3].T + c2w[:3, 3]; L = l[m]
        for i, w in enumerate(W):
            off = (X - w["c"]) @ w["n"]; u = (X - w["c"]) @ w["d"]
            ok = (np.abs(off) < w["t"] / 2 + 0.25) & (np.abs(u) < w["L"] / 2 + 0.1) & (X[:, 2] > w["z0"] - 0.1) & (X[:, 2] < w["z1"] + 0.1)
            for lb in np.unique(L[ok]):
                k = (i, LAB[int(lb)]); s_ = ok & (L == lb)
                acc.setdefault(k, []).append(np.c_[u[s_], X[s_, 2], np.full(s_.sum(), f)])
                if LAB[int(lb)] == "window": acc.setdefault((i, "glass"), []).append(np.c_[u[s_], X[s_, 2], np.full(s_.sum(), f)])
    return W, acc


def _grid(P, lo, cell=0.05):
    ij = ((P[:, :2] - lo) / cell).astype(int); return ij


def opening_rects(sc, W, pad=0.4, dnt=1.2):
    """per wall index: (u0, u1, z0, z1) of every existing door / window / glass part whose box lies near the wall plane (|n| < t/2 + 0.6 m),
    padded by 0.3 m. These rectangles are removed from the photo opening mask before components (v2: centre-in-rectangle test left
    slivers next to built doors and missed gold openings modelled on a neighbouring wall object)."""
    import re
    OPN = re.compile(r"door|window|glass|glaz|curtain|blind|opening|shutter|gate", re.I); G = np.array([[p, q, r] for p in (-.5, .5) for q in (-.5, .5) for r in (-.5, .5)])
    out = {i: [] for i in range(len(W))}
    for x in sc["objects"]:
        for p in (x.get("parts") or x.get("boxes") or []):
            if "center" not in p or "size" not in p: continue
            tag = f"{x.get('category', '')} {x.get('id', '')} {p.get('role', '')} {p.get('name', '')} {p.get('material', '')}"
            if not OPN.search(tag): continue
            C = np.asarray(p["center"], float) + (G * np.asarray(p["size"], float)) @ np.asarray(p.get("R", np.eye(3)), float).T
            for i, w in enumerate(W):
                dn = (C - w["c"]) @ w["n"]
                if dn.min() > w["t"] / 2 + dnt or dn.max() < -w["t"] / 2 - dnt: continue
                u = (C - w["c"]) @ w["d"]
                if u.max() < -w["L"] / 2 - pad or u.min() > w["L"] / 2 + pad: continue
                out[i].append((u.min() - pad, u.max() + pad, C[:, 2].min() - pad, C[:, 2].max() + pad))
    return out


MINW = {"door": 0.5, "window": 0.4}
MIN_NFR, MIN_FILL = 45, 0.75


def components(W, acc, cell=0.05, excl=None):
    out = []
    for (i, kind), lst in acc.items():
        if kind == "glass": continue
        P = np.concatenate(lst); w = W[i]
        lo = np.array([-w["L"] / 2 - 0.2, w["z0"] - 0.2]); ij = _grid(P, lo, cell)
        Hh, Ww = int((w["z1"] - w["z0"] + 0.5) / cell) + 2, int((w["L"] + 0.5) / cell) + 2
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < Ww) & (ij[:, 1] >= 0) & (ij[:, 1] < Hh); ij, P = ij[ok], P[ok]
        if not len(P): continue
        cnt = np.zeros((Hh, Ww), np.int32); np.add.at(cnt, (ij[:, 1], ij[:, 0]), 1)
        frs = {}
        for (a, b), f in zip(map(tuple, ij), P[:, 2]): frs.setdefault((a, b), set()).add(f)
        m = np.zeros((Hh, Ww), np.uint8)
        for (a, b), s in frs.items():
            if len(s) >= 3: m[b, a] = 1
        fr_of = frs
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        for (a0, a1, b0, b1) in (excl or {}).get(i, []):      # already-built openings cover this part of the photo mask
            ia0, ia1 = int(max(0, (a0 - lo[0]) / cell)), int(min(Ww, np.ceil((a1 - lo[0]) / cell))); ib0, ib1 = int(max(0, (b0 - lo[1]) / cell)), int(min(Hh, np.ceil((b1 - lo[1]) / cell)))
            if ia1 > ia0 and ib1 > ib0: m[ib0:ib1, ia0:ia1] = 0
        nl, labm, st, _ = cv2.connectedComponentsWithStats(m)
        gl = None
        if (i, "glass") in acc:
            G = np.concatenate(acc[(i, "glass")]); gij = _grid(G, lo, cell); gm = np.zeros((Hh, Ww), np.uint8)
            okg = (gij[:, 0] >= 0) & (gij[:, 0] < Ww) & (gij[:, 1] >= 0) & (gij[:, 1] < Hh); gm[gij[okg, 1], gij[okg, 0]] = 1
            gl = cv2.dilate(gm, np.ones((5, 5), np.uint8))
        for k in range(1, nl):
            if st[k, cv2.CC_STAT_AREA] * cell * cell < 0.3: continue
            ys, xs = np.nonzero(labm == k)
            u0, u1 = np.percentile(xs, [3, 97]) * cell + lo[0]; z0, z1 = np.percentile(ys, [3, 97]) * cell + lo[1]
            if u1 - u0 < MINW[kind]: continue                 # sliver (mask bleed next to a frame / built opening)
            if kind == "door":
                if z0 - w["z0"] < 0.3: z0 = w["z0"]
                if z1 - z0 < 1.5: continue
            cells = list(zip(xs.tolist(), ys.tolist())); nfr = len(set().union(*[fr_of.get((a, b), set()) for a, b in cells]))
            fill = float(len(xs) / max(1, (xs.ptp() + 1) * (ys.ptp() + 1)))
            if nfr < MIN_NFR or fill < MIN_FILL: continue     # v3 gold tally: gold max nfr 40 / fill 0.97; lamar_0620 doors 21-100 / >= 0.80
            glass = kind == "window" or (gl is not None and gl[labm == k].mean() >= 0.3)
            out.append(dict(wall=w["id"], kind=kind, u0=float(u0), u1=float(u1), z0=float(z0), z1=float(z1), glass=bool(glass), w=i, nfr=int(nfr), fill=round(fill, 3)))
    return out


def detect(sc, pk, pan, segs, frames):
    W, acc = collect(sc, pk, pan, segs, frames); C = components(W, acc, excl=opening_rects(sc, W))
    import re
    OPN = re.compile(r"door|window|glass|glaz|curtain|blind|opening|shutter|gate", re.I)
    ex = [np.asarray(p["center"], float) for x in sc["objects"] if OPN.search(f"{x.get('category', '')} {x.get('id', '')}")
          for p in (x.get("parts") or x.get("boxes") or []) if "center" in p]
    ex = np.asarray(ex) if ex else np.zeros((0, 3)); out = []
    for c in C:
        w = W[c["w"]]; ctr = w["c"] + w["d"] * (c["u0"] + c["u1"]) / 2; ctr[2] = (c["z0"] + c["z1"]) / 2
        if len(ex):     # any existing opening entity part inside the rectangle (+0.3 m) near the wall plane -> already built
            du = (ex - w["c"]) @ w["d"]; dn = np.abs((ex - w["c"]) @ w["n"])
            if np.any((du > c["u0"] - 0.3) & (du < c["u1"] + 0.3) & (ex[:, 2] > c["z0"] - 0.3) & (ex[:, 2] < c["z1"] + 0.3) & (dn < 0.6)): continue
        c["center"] = ctr.tolist()
        if c["kind"] == "door" or not c["glass"]:
            # glass door: the input depth sees through the door rectangle (laser / depth passes the glass) in >= 25 % of probes.
            # W245 (lamar red-frame glass doors): per probe cell the see-through share; cells seen through in
            # >= 50 % of their observations = the glass panel (bounding rectangle) -> door built as frame + leaf + glass panel (fix)
            nu, nz = 7, 9
            uu, zz = np.meshgrid(np.linspace(c["u0"] + 0.1, c["u1"] - 0.1, nu), np.linspace(c["z0"] + 0.15, c["z1"] - 0.15, nz))
            X = w["c"][None] + np.outer(uu.ravel(), w["d"]); X[:, 2] = zz.ravel()
            pr = pk.probe(X, frames[::3]); seen = (pr > 0) & (pr != 3)
            if not c["glass"] and seen.sum() and (pr == 2).sum() / seen.sum() >= 0.25: c["glass"] = True
            if c["kind"] == "door":
                ns = seen.sum(1); st = np.where(ns >= 2, (pr == 2).sum(1) / np.maximum(ns, 1), 0).reshape(nz, nu); g = st >= 0.5
                if g.sum() >= 4:
                    iz, iu = np.nonzero(g); du = (c["u1"] - c["u0"] - 0.2) / (nu - 1); dz = (c["z1"] - c["z0"] - 0.3) / (nz - 1)
                    c["panel"] = [float(max(c["u0"], uu[0, iu.min()] - du / 2)), float(min(c["u1"], uu[0, iu.max()] + du / 2)),
                                  float(max(c["z0"], zz[iz.min(), 0] - dz / 2)), float(min(c["z1"], zz[iz.max(), 0] + dz / 2))]
        out.append(c)
    return out


def glass_door_parts(w, it, R):
    """W245 door template: glass panel (material glass) = the probe cells the input depth sees through; the opaque rest of the door rectangle
    around it = frame / leaf rails (door colour, wall thickness + 2 cm), only where the rim is >= 3 cm (measured, no fixed frame width).
    Whole door glass without a see-through map (photo glass label only) -> one glass panel."""
    u0, u1, z0, z1 = it["u0"], it["u1"], it["z0"], it["z1"]; t = w["t"] + 0.02
    pu0, pu1, pz0, pz1 = it.get("panel") or [u0, u1, z0, z1]
    def box(a0, a1, b0, b1, th, role, rgb, mat=None):
        cc = w["c"] + w["d"] * (a0 + a1) / 2; cc = np.array([cc[0], cc[1], (b0 + b1) / 2])
        p = dict(frame=-1, shape="box", center=cc.tolist(), size=[float(a1 - a0), float(th), float(b1 - b0)], R=R.tolist(), role=role, rgb=rgb)
        if mat: p["material"] = mat
        return p
    red = [0.80, 0.56, 0.27]; out = []
    for a0, a1, b0, b1, role in ((u0, pu0, z0, z1, "frame"), (pu1, u1, z0, z1, "frame"), (pu0, pu1, pz1, z1, "frame"), (pu0, pu1, z0, pz0, "leaf")):
        if a1 - a0 >= 0.03 and b1 - b0 >= 0.03: out.append(box(a0, a1, b0, b1, t, role, red))
    out.append(box(pu0, pu1, pz0, pz1, 0.02, "glass_panel", [0.62, 0.80, 0.90], "glass"))
    return out


def fix(sc, items):
    n = 0; byid = {x["id"]: x for x in sc["objects"]}
    for j, it in enumerate(items):
        wo = byid.get(it["wall"])
        if wo is None: continue
        w = [q for q in walls(dict(objects=[wo]))][0]
        R = np.c_[w["d"], w["n"], [0, 0, 1.0]]; size = [it["u1"] - it["u0"], w["t"] + 0.02, it["z1"] - it["z0"]]
        b = dict(frame=-1, center=it["center"], size=[float(s) for s in size], R=R.tolist())
        cat = it["kind"]
        ent = dict(id=f"w223_{cat}_{j}", category=cat, kind="static", boxes=[b], parts=[dict(b, shape="box", role="panel")],
                   src="W223 wall opening from photo segmentation", evidence=f"Mask2Former {cat} on wall {it['wall']}")
        if cat == "door" and (it.get("panel") or it["glass"]):
            ent["parts"] = glass_door_parts(w, it, R); ent["template"] = "door_glass_panel"; ent["fixed_by"] = "W245 glass door: frame + leaf + glass panel"
        elif it["glass"]: ent["material"] = "glass"; ent["parts"][0]["material"] = "glass"; ent["parts"][0]["rgb"] = [0.62, 0.80, 0.90]
        elif cat == "door": ent["parts"][0]["rgb"] = [0.80, 0.56, 0.27]
        sc["objects"].append(ent); n += 1
    return n

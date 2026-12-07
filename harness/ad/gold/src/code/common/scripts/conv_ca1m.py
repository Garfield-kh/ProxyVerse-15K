"""CA-1M sequence -> scene.json (L0 blockout ground truth).

v2: structure = room shell only, GT-box fronts / see-through cells removed; objects get optional laser-carved
"parts" (ca1m_shape.py). Objects: annotated world boxes (no fitting), kept only if they appear in some
per-frame (visible) instance list. Floor: not annotated, fitted from GT laser
depth fused over the sequence. Camera: gt/RT.json is camera-to-world (OpenCV
axes); world is gravity aligned, z up.

Usage:
  python conv_ca1m.py --seq data/ca1m/val/x/45261179 --out data/_unused/gt_blockout/ca1m/45261179
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FF = os.environ.get("FFMPEG", "ffmpeg")


def jl(p):
    return json.load(open(p))


def fused_points(frames, step=10, pix=4):
    pts = []
    for t in frames[::step]:
        d = np.asarray(Image.open(f"{t}.gt/depth.png"), dtype=np.float32) / 1000.0
        K = np.array(jl(f"{t}.gt/depth/K.json"))
        RT = np.array(jl(f"{t}.gt/RT.json"))
        v, u = np.mgrid[0:d.shape[0]:pix, 0:d.shape[1]:pix]
        z = d[v, u]
        m = z > 0  # 0 = failed registration
        x = (u[m] - K[0, 2]) / K[0, 0] * z[m]
        y = (v[m] - K[1, 2]) / K[1, 1] * z[m]
        pc = np.stack([x, y, z[m], np.ones_like(x)])
        pts.append((RT @ pc)[:3].T)
    return np.concatenate(pts)


def see_through(objs, frames, step=5, pix=4, margin=0.10):
    """Per box: fraction of GT-depth rays that hit the box but end beyond its far side.

    World boxes come from the static laser scan; doors opened or objects moved
    during the video show up as boxes the camera sees straight through.
    """
    hit = np.zeros(len(objs)); thru = np.zeros(len(objs))
    for t in frames[::step]:
        d = np.asarray(Image.open(f"{t}.gt/depth.png"), dtype=np.float32) / 1000.0
        K = np.array(jl(f"{t}.gt/depth/K.json")); RT = np.array(jl(f"{t}.gt/RT.json"))
        v, u = np.mgrid[0:d.shape[0]:pix, 0:d.shape[1]:pix]
        z = d[v, u].ravel(); ok = z > 0
        rc = np.stack([(u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1], np.ones(z.size)])
        dirs = (RT[:3, :3] @ rc)[:, ok]          # world ray per pixel, z-depth parametrisation
        o = RT[:3, 3]; z = z[ok]
        for k, ob in enumerate(objs):
            b = ob["boxes"][0]; R = np.array(b["R"]); h = np.array(b["size"]) / 2
            lo_ = R.T @ (o - np.array(b["center"])); ld = R.T @ dirs
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-h[:, None] - lo_[:, None]) / ld; t2 = (h[:, None] - lo_[:, None]) / ld
            tn = np.nanmax(np.minimum(t1, t2), 0); tf = np.nanmin(np.maximum(t1, t2), 0)
            m = tf > np.maximum(tn, 0)
            if not m.any():
                continue
            hit[k] += m.sum(); thru[k] += (z[m] > tf[m] + margin).sum()
    return np.where(hit > 0, thru / np.maximum(hit, 1), 0), hit


def inside_any(P, objs, pad=0.05):
    m = np.zeros(len(P), bool)
    for o in objs:
        b = o["boxes"][0]; R = np.array(b["R"])
        l = (P - np.array(b["center"])) @ R
        m |= np.all(np.abs(l) <= np.array(b["size"]) / 2 + pad, 1)
    return m


def grid_rects(occ):
    """Greedy cover of a boolean grid by rectangles: row runs merged downward."""
    rects, used = [], np.zeros_like(occ)
    for i in range(occ.shape[0]):
        j = 0
        while j < occ.shape[1]:
            if not occ[i, j] or used[i, j]:
                j += 1; continue
            j2 = j
            while j2 < occ.shape[1] and occ[i, j2] and not used[i, j2]:
                j2 += 1
            i2 = i + 1
            while i2 < occ.shape[0] and occ[i2, j:j2].all() and not used[i2, j:j2].any():
                i2 += 1
            used[i:i2, j:j2] = True
            rects.append((i, i2, j, j2)); j = j2
    return rects


def fit_structure(P, floor_z, cams, rng, views=None, boxes=(), max_planes=18, thr=0.03, cell=0.2, min_frac=0.01,
                  min_cells=12, min_wall_h=0.6):
    """Greedy RANSAC planes on structure points -> room-shell rects (walls / ceiling / slanted roof).

    v2 (shell only): a plane must be vertical (|n_z| < 0.2), horizontal and above the cameras (ceiling), or a
    large slope; every camera on one side; >= min_cells occupied 0.2 m cells; walls >= min_wall_h tall. Cells
    are then dropped where GT-depth rays pass through them or where they are the front of an annotated GT box
    (ca1m_shape.cell_filter), before covering the rest with rectangles.
    """
    from scipy import ndimage
    import ca1m_shape as CS
    P = P[P[:, 2] > floor_z + 0.08]
    n0, out = len(P), []
    stats = dict(planes=0, rejected=0, cells_through=0, cells_box=0)
    camz = float(np.median(cams[:, 2]))
    for _ in range(max_planes):
        if len(P) < n0 * min_frac:
            break
        best = None
        for _ in range(400):
            s = P[rng.choice(len(P), 3, replace=False)]
            nrm = np.cross(s[1] - s[0], s[2] - s[0]); L = np.linalg.norm(nrm)
            if L < 1e-6:
                continue
            nrm /= L; inl = np.abs((P - s[0]) @ nrm) < thr
            if best is None or inl.sum() > best[1].sum():
                best = (nrm, inl)
        nrm, inl = best
        if inl.sum() < n0 * min_frac:
            break
        Q = P[inl]
        c = Q.mean(0); nrm = np.linalg.svd(Q - c, full_matrices=False)[2][2]   # refit
        if nrm[2] < 0:
            nrm = -nrm
        P = P[~inl]
        # in-plane basis: u horizontal (or x for horizontal planes), v = n x u
        u = np.cross([0, 0, 1], nrm); u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-3 else np.array([1., 0, 0])
        v = np.cross(nrm, u)
        uv = np.stack([(Q - c) @ u, (Q - c) @ v], 1)
        lo = uv.min(0); ij = ((uv - lo) / cell).astype(int)
        occ = np.zeros(ij.max(0) + 1, bool); np.add.at(occ, (ij[:, 0], ij[:, 1]), True)
        occ = ndimage.binary_closing(occ, np.ones((3, 3)))
        cnt = np.zeros(occ.shape); np.add.at(cnt, (ij[:, 0], ij[:, 1]), 1)
        R = np.stack([u, v, nrm], 1)
        kind = "ceiling" if abs(nrm[2]) > 0.95 else ("wall" if abs(nrm[2]) < 0.2 else "slope")
        # room shell only: every camera must stay on one side of the plane
        sd = (cams - c) @ nrm
        if min((sd > 0).mean(), (sd < 0).mean()) > 0.02:
            print(f"plane c={np.round(c, 2)} n={np.round(nrm, 2)} {kind} cells={occ.sum()} REJECT cams both sides")
            stats["rejected"] += 1; continue
        cam_sign = 1.0 if np.median(sd) > 0 else -1.0
        vext = (np.ptp(np.nonzero(occ.any(0))[0]) + 1) * cell
        dbg = f"plane c={np.round(c, 2)} n={np.round(nrm, 2)} {kind} cells={occ.sum()} vext={vext:.1f} camside={cam_sign:+.0f}"
        if (occ.sum() < min_cells or (kind == "ceiling" and (c[2] < camz + 0.3 or cam_sign > 0))
                or (kind == "wall" and vext < min_wall_h) or (kind == "slope" and occ.sum() < 2 * min_cells)):
            stats["rejected"] += 1; print(dbg, "REJECT"); continue
        n_occ = occ.sum()
        if views is not None:
            occ, nt, nb = CS.cell_filter(occ, c, u, v, nrm, lo, cell, cam_sign, views, boxes, cnt=cnt)
            stats["cells_through"] += nt; stats["cells_box"] += nb
        stats["planes"] += 1
        print(dbg, f"kept cells {n_occ} -> {occ.sum()} (through {nt if views is not None else 0}, box {nb if views is not None else 0})")
        for (i, i2, j, j2) in grid_rects(occ):
            if (i2 - i) * (j2 - j) < 8:   # skip slivers < 0.32 m^2
                continue
            cu = lo[0] + (i + i2) / 2 * cell; cv = lo[1] + (j + j2) / 2 * cell
            out.append(dict(category=kind, center=(c + cu * u + cv * v).tolist(),
                            size=[(i2 - i) * cell, (j2 - j) * cell, 0.03], R=R.tolist()))
    print("structure:", stats)
    return out


def fit_floor(P):
    z0 = np.percentile(P[:, 2], 0.5)
    near = P[np.abs(P[:, 2] - z0) < 0.05]
    z = float(np.median(near[:, 2]))
    lo, hi = np.percentile(P[:, :2], 1, 0), np.percentile(P[:, :2], 99, 0)
    return z, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seq = os.path.abspath(a.seq)
    frames = sorted(p[:-5] for p in glob.glob(f"{seq}/*.wide"))
    t0 = int(os.path.basename(frames[0]))

    cams, visible = [], set()
    for t in frames:
        K = np.array(jl(f"{t}.wide/image/K.json"))
        cams.append(dict(t=(int(os.path.basename(t)) - t0) / 1e9,
                         image=os.path.relpath(f"{t}.wide/image.png", a.out),
                         K=K.tolist(), c2w=jl(f"{t}.gt/RT.json")))
        visible |= {d["id"] for d in jl(f"{t}.wide/instances.json")}
    W, H = Image.open(f"{frames[0]}.wide/image.png").size

    objs = []
    for d in jl(f"{seq}/world.gt/instances.json"):
        if d["id"] not in visible:
            continue
        objs.append(dict(id=d["id"], category=d["category"], kind="static",
                         boxes=[dict(frame=-1, center=d["position"], size=d["scale"], R=d["R"])]))

    ratio, hits = see_through(objs, frames)
    dropped = [(o["category"], round(float(r), 2)) for o, r in zip(objs, ratio) if r > 0.5]
    for o, r, n in zip(objs, ratio, hits):
        o["see_through"] = round(float(r), 3)
    objs = [o for o, r in zip(objs, ratio) if r <= 0.5]

    P = fused_points(frames, step=5)
    fz, lo, hi = fit_floor(P)
    S = P[~inside_any(P, objs)]
    camc = np.array([np.array(c["c2w"])[:3, 3] for c in cams])
    import ca1m_shape as CS
    views = CS.load_views(frames, step=4)
    gtb = [dict(o["boxes"][0], cat=o["category"].lower()) for o in objs if max(o["boxes"][0]["size"]) >= 0.25]
    planes = fit_structure(S, fz, camc, np.random.default_rng(0), views=views[::2], boxes=gtb)
    st = [dict(id=f"struct{k}", category=pl.pop("category"), kind="stuff", fitted="gt_depth",
               boxes=[dict(frame=-1, **pl)]) for k, pl in enumerate(planes)]
    r_st, _ = see_through(st, frames, margin=0.15)
    st = [o for o, r in zip(st, r_st) if r <= 0.3]
    print("parts:", CS.shape_objects(objs, views))
    objs += st
    c = (lo + hi) / 2
    objs.append(dict(id="floor", category="floor", kind="stuff", fitted="gt_depth",
                     boxes=[dict(frame=-1, center=[float(c[0]), float(c[1]), fz - 0.01],
                                 size=[float(hi[0] - lo[0]), float(hi[1] - lo[1]), 0.02],
                                 R=np.eye(3).tolist())]))
    objs += CS.residual_fill(P, objs, fz, views)

    scene = dict(dataset="ca1m", seq=os.path.basename(seq), level="L0", width=W, height=H,
                 fps=round(1 / np.median(np.diff([c["t"] for c in cams])), 3),
                 up="z", camera_axes="opencv", frames=cams, objects=objs)
    json.dump(scene, open(f"{a.out}/scene.json", "w"))

    # source video for side-by-side checks
    if not os.path.exists(f"{a.out}/rgb.mp4"):
        lst = f"{a.out}/.frames.txt"
        with open(lst, "w") as f:
            for t in frames:
                f.write(f"file '{t}.wide/image.png'\nduration {1 / scene['fps']}\n")
        subprocess.run([FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                        "-vf", f"fps={scene['fps']}", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                        f"{a.out}/rgb.mp4"], check=True)
        os.remove(lst)
    print(f"{scene['seq']}: {len(frames)} frames @ {scene['fps']} fps, {W}x{H}, "
          f"{len(objs) - 1} objects (of {len(jl(f'{seq}/world.gt/instances.json'))}), floor z={fz:.3f}, "
          f"{len(P)} fused pts")
    print("dropped (seen through in GT depth):", dropped)
    print("structure boxes:", {k: sum(o["category"] == k for o in objs if str(o["id"]).startswith("struct"))
                               for k in ("wall", "ceiling", "slope")})


if __name__ == "__main__":
    main()

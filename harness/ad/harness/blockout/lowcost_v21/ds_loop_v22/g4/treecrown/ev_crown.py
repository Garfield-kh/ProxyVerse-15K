#!/usr/bin/env python
"""ev_crown.py LABEL KEY SCENE -> JSON line (TREE-CROWN eval/detector; gold scenes may be read here for counting only).
Per tree (crown parts = role crown / ell / cone of tree entities; shrubs counted separately):
  N_TREE, N_SHR; crown bottom above ground (cb p50), radius p50/p90, volume sum;
  SUP   = share of crown voxels that are occupied in the carved vegetation grid (carve.py; positive LiDAR/camera evidence);
  FREEH = trees with >= 25 % of their crown voxels in observed free space (camera sees road/sky/building through them) and >= 20 voxels;
  BIGV  = trees whose crown volume > 2.5 x their supported volume (and > 60 m3);
  LOWEGO= crowns whose plan meets the camera path +-3.5 m with clearance < 4.5 m above the ground;
  silhouette (sampled frames): IoU of ray-cast crowns (visible against the merged depth) vs the camera vegetation mask; BLOCK = frames
  where crowns closer than 12 m cover > 30 % of the image."""
import json, sys, os
import numpy as np
from carve import rd
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, D + '/g4/treecrown'); sys.path.insert(0, D + '/harness_gold_v3/ds/fill')
import carve as CV
import m_fill_ds as F
MP = F.MP
from shapely.geometry import LineString
from shapely.ops import unary_union


def crowns(o):
    return [p for p in o.get('parts') or [] if p.get('role') == 'crown' or p.get('shape') in ('ell', 'cone', 'sphere')]


def ray_hits(parts, o, dw):
    """nearest z-depth hit of rays o + t dw against the parts (ellipsoids, cones approximated by ellipsoids)"""
    best = np.full(len(dw), np.inf)
    for p in parts:
        c = np.asarray(p['center'], float); h = np.maximum(np.abs(np.asarray(p['size'], float)) / 2, 0.05); R = np.asarray(p.get('R', np.eye(3)), float)
        oo = (R.T @ (o - c)) / h; dd = (dw @ R) / h
        a = (dd * dd).sum(1); b = 2 * dd @ oo; cc = oo @ oo - 1
        disc = b * b - 4 * a * cc; m = disc >= 0
        if not m.any():
            continue
        t = (-b[m] - np.sqrt(disc[m])) / (2 * a[m]); t = np.where(t < 0.3, (-b[m] + np.sqrt(disc[m])) / (2 * a[m]), t)
        t = np.where(t < 0.3, np.inf, t); idx = np.nonzero(m)[0]; best[idx] = np.minimum(best[idx], t)
    return best


def main():
    lab, key, path = sys.argv[1:4]
    S = json.load(open(path)); C = MP.Ctx(S, key); g = CV.build(key, C); OCC, FREEm = CV.occ(g)
    cams = [np.asarray(f['c2w'], float)[:3, 3][:2] for f in S['frames'] if 'c2w' in f]; cor = LineString(cams).buffer(3.5)
    trees = [o for o in S['objects'] if str(o.get('kind', '')).lower() != 'dynamic' and F.is_tree_ent(o) and 'lamp' not in F.cat(o) and crowns(o)]
    nshr = sum(1 for o in S['objects'] if str(o.get('kind', '')).lower() != 'dynamic' and not F.is_tree_ent(o) and F.MV.is_veg(o))
    cb, rad, vol, sup = [], [], [], []; r = dict(FREEH=0, BIGV=0, LOWEGO=0); ids = dict(FREEH=[], BIGV=[], LOWEGO=[])
    allparts = []
    for o in trees:
        cr = crowns(o); allparts += cr
        Cn = np.vstack([np.asarray(MP.corners(p)) for p in cr]); zb = Cn[:, 2].min()
        cxy = Cn[:, :2].mean(0); gz = float(C.ground(cxy[None])[0]); cb.append(zb - gz)
        rr = max(max(abs(p['size'][0]), abs(p['size'][1])) / 2 for p in cr); rad.append(rr)
        nv = no = nf = 0; v = 0.0
        for p in cr:
            sz = np.abs(np.asarray(p['size'], float)); v += np.pi / 6 * sz.prod()
            Rm = np.asarray(p.get('R', np.eye(3)), float); yaw = float(np.arctan2(Rm[1, 0], Rm[0, 0])); c = np.asarray(p['center'], float)
            vv = CV.ell_vox(g, c[:2], yaw, sz[0], sz[1], c[2] - sz[2] / 2, c[2] + sz[2] / 2)
            if vv is None:
                continue
            nv += len(vv[0]); no += int(OCC[vv].sum()); nf += int(FREEm[vv].sum())
        vol.append(v); s = no / max(nv, 1); sup.append(s)
        if nv and nf >= 20 and nf / nv >= 0.25:
            r['FREEH'] += 1; ids['FREEH'].append(o['id'])
        if v > 60 and v > 2.5 * max(s * v, 1e-6):
            r['BIGV'] += 1; ids['BIGV'].append(o['id'])
        fps = unary_union([F.ell_fp(p)[0] for p in cr])
        if fps.intersects(cor) and zb - gz < 4.5:
            r['LOWEGO'] += 1; ids['LOWEGO'].append(o['id'])
    # silhouettes
    M, cj = CV._cams(key); W, H = cj['width'], cj['height']; dfiles = set(os.listdir(M + '/labels/depth'))
    fr = [f for f in cj['frames'] if f'{int(f["frame"]):05d}.png' in dfiles]; fr = fr[::max(1, len(fr) // 20)]
    I = U = 0; blk = 0; ious = []
    for f in fr:
        nm = f'{int(f["frame"]):05d}.png'
        seg = rd(f'{M}/labels/seg/{nm}'); dep = rd(f'{M}/labels/depth/{nm}').astype(np.float32) * CV.dscale(M)
        hs, ws = seg.shape; hd, wd = dep.shape; st = 6
        v, u = np.mgrid[st // 2:hs:st, st // 2:ws:st]; u = u.ravel(); v = v.ravel()
        K = np.asarray(f['K'], float); T = np.asarray(f['c2w'], float)
        px = (u + .5) * W / ws; py = (v + .5) * H / hs
        dw = np.stack([(px - K[0, 2]) / K[0, 0], (py - K[1, 2]) / K[1, 1], np.ones_like(px)], 1) @ T[:3, :3].T
        t = ray_hits(allparts, T[:3, 3], dw) if allparts else np.full(len(u), np.inf)
        d = dep[np.minimum((v * hd / hs).astype(int), hd - 1), np.minimum((u * wd / ws).astype(int), wd - 1)]
        vis = np.isfinite(t) & ((d <= 0.5) | (t < d + 1.5))
        vm = seg[v, u] == CV.VEG
        i_ = int((vis & vm).sum()); u_ = int((vis | vm).sum()); I += i_; U += u_; ious.append(i_ / max(u_, 1))
        if (np.isfinite(t) & (t < 12)).mean() > 0.30:
            blk += 1
    out = dict(label=lab, key=key, N_TREE=len(trees), N_SHR=nshr, **r, BLOCK=blk, n_sil_frames=len(fr), IOU=round(I / max(U, 1), 3),
               cb_p50=round(float(np.median(cb)), 2) if cb else None, rad_p50=round(float(np.median(rad)), 2) if rad else None,
               rad_p90=round(float(np.percentile(rad, 90)), 2) if rad else None, vol=round(float(sum(vol))), sup_p50=round(float(np.median(sup)), 2) if sup else None,
               ids={k: sorted(map(str, x))[:12] for k, x in ids.items()})
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()

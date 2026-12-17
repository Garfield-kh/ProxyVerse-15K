

import argparse, json, os, sys, time
import numpy as np
RE = (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/registry_eval3')
sys.path.insert(0, RE)
import reglib as RL
E2 = RL.E2
GC_DIR = (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/geom_checks')
sys.path.insert(0, GC_DIR)
import gclib as G

LIFT = 0.5; TARGET = 0.25; GROUNDED = 2.5;
MAX_BURY = 1.8; ITERS = 2
STANDING = ('tree', 'palm', 'pole', 'lamp', 'light', 'post', 'column', 'pillar', 'sign', 'bollard', 'hydrant', 'trunk', 'mast')

def floating(ctx):

    P, comp, Z, grid, objs = ctx.P, ctx.comp, ctx.Z, ctx.grid, ctx.objs
    if not len(P):
        return []
    H = np.array([np.abs(p["R"]) @ p["e"] for p in P]); C = np.array([p["c"] for p in P])
    zmin = C[:, 2] - H[:, 2]; vol = np.array([8 * np.prod(p["e"]) for p in P]); out = []
    for r in np.unique(comp):
        ks = np.nonzero(comp == r)[0]
        if float(grid.d(C[ks, :2]).min()) > 100:
            continue
        cats = {str(objs[P[k]["oid"]].get("category", "")) for k in ks}
        if all(E2.WHITE_RE.search(c) for c in cats):
            continue
        k0 = ks[np.argmin(zmin[ks])]
        cx, cy = C[k0, :2]; hx, hy = H[k0, :2]
        g = float(np.max(E2.gh_at(Z, grid, np.array([[cx, cy], [cx - hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy], [cx + hx, cy - hy]]))))
        lift = float(zmin[k0] - g); v = float(vol[ks].sum())
        if lift > LIFT and v > 0.05:
            out.append(dict(oid=int(P[k0]["oid"]), zbot=float(zmin[k0]), zref=g, lift=lift, xy=[float(cx), float(cy)]))
    return out

def extend_down(o, xy, zbot, znew, R):

    lst = o.get('parts') or ([b for b in o.get('boxes') or [] if b.get('frame', -1) == -1] or (o.get('boxes') or [])[:1])
    if lst:
        best = None
        for i, p in enumerate(lst):
            if 'center' not in p or 'size' not in p or p.get('shape', 'box') not in ('box', 'cyl'):
                continue
            Rm = np.asarray(p.get('R', np.eye(3)), float)
            if abs(Rm[2, 2]) < 0.98:
                continue
            c = np.asarray(p['center'], float); sz = np.abs(np.asarray(p['size'], float))
            hz = 0.5 * float((np.abs(Rm) @ sz)[2]); b = c[2] - hz
            d = abs(b - zbot) + 0.2 * np.linalg.norm(c[:2] - xy)
            if best is None or d < best[0]:
                best = (d, i, b, c, sz, Rm)
        if best is None or best[0] > 0.6:
            return None
        _, i, b, c, sz, Rm = best
        gz = R.ground_z(np.array([c[:2]]))[0]
        if not np.isfinite(gz) or b - gz > GROUNDED:
            return None
        if b < gz - 0.3:
            return None
        znew = max(znew, gz - MAX_BURY)
        if znew >= b - 1e-3:
            return None
        top = c[2] + 0.5 * float((np.abs(Rm) @ sz)[2])

        ax = int(np.argmax(np.abs(Rm[2, :])))
        sz2 = sz.copy(); sz2[ax] = sz[ax] + (b - znew) / max(abs(Rm[2, ax]), 1e-6)
        lst[i]['size'] = [float(x) for x in sz2]
        lst[i]['center'] = [float(c[0]), float(c[1]), float(0.5 * (top + znew))]
        return f"part {i} bottom {b:.2f} -> {znew:.2f}"
    if o.get('poly') and float(o.get('height') or 0) > 0:
        P = np.asarray(json.loads(o['poly']) if isinstance(o['poly'], str) else o['poly'], float)
        b = float(P[:, 2].min()) - float(o.get('thickness') or 0)
        gz = R.ground_z(np.array([P[:, :2].mean(0)]))[0]
        if not np.isfinite(gz) or b - gz > GROUNDED:
            return None
        znew = max(znew, gz - MAX_BURY); dz = b - znew
        if dz <= 1e-3:
            return None
        o['thickness'] = float(o.get('thickness') or 0) + dz
        return f"prism thickness +{dz:.2f}"
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--out', required=True); a = ap.parse_args(); t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    s = json.load(open(a.inp)); log = dict(module='m_float_land', fixed=[], skipped=[])
    sys.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2/modules'))
    import _w1_ground as W1
    R = G.Raster(dict(s, objects=[o for o in s['objects'] if W1.is_ground(o)]))
    for it in range(ITERS):
        if it == 0:
            gp = RL.gold_path(a.key)
            ref = RL.Ctx(gp, key=a.key) if gp and os.path.exists(gp) else None
            log['ref'] = gp
        ctx = (RL.Ctx(None, frames=ref.frames, grid=ref.grid, key=a.key, Z=ref.Z, sc=s) if ref is not None
               else RL.Ctx(a.inp if it == 0 else None, key=a.key, sc=s))
        fl = floating(ctx)
        log[f'float_iter{it}'] = len(fl)
        if not fl:
            break
        nfix = 0
        for f in fl:
            o = s['objects'][f['oid']]
            c = str(o.get('category', '')).lower()
            if str(o.get('kind', '')).lower() != 'static' or not any(t in c for t in STANDING):
                if it == 0:
                    log['skipped'].append(dict(id=o.get('id'), cat=o.get('category'), lift=round(f['lift'], 2), why='not a fixed standing structure'))
                continue
            note = extend_down(o, np.array(f['xy']), f['zbot'], f['zref'] + TARGET, R)
            if note:
                nfix += 1; log['fixed'].append(dict(id=o.get('id'), cat=o.get('category'), lift=round(f['lift'], 2), note=note))
            elif it == 0:
                log['skipped'].append(dict(id=o.get('id'), cat=o.get('category'), lift=round(f['lift'], 2)))
        if not nfix:
            break
    log['secs'] = round(time.time() - t0, 1)
    json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_float_land_log.json', 'w'), indent=1)
    print(json.dumps(dict(fixed=len(log['fixed']), skipped=len(log['skipped']), **{k: v for k, v in log.items() if k.startswith('float_iter')}, secs=log['secs'])))

if __name__ == '__main__':
    main()

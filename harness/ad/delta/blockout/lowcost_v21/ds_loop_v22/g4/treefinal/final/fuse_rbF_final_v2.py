#!/usr/bin/env python
"""fuse_rbF.py (TREE-FINAL): fused tree lane rbF = identities from B (camera trunk rays) x crown geometry from rb4c (LiDAR).
  inputs: --rb  rb4c lane output scene (LANE_TREE_RB.sh), --b  B lane output scene (treealt/B/LANE.sh), both on the same base.
  1 identities: every B tree is matched to the nearest rb4c tree (trunk distance < max(3 m, 0.6 x rb crown radius), or B trunk inside
    the rb crown plan = canopy-peak cross-check).
      1 B : 1 rb  -> rb4c LiDAR crown (1/99 extent, camera top already censored inside rb4c), B geometry kept as fallback.
      n B : 1 rb  -> rb merged several trunks: if the B trunks are >= SPLIT m apart each B tree gets its camera crown clipped to the
                     LiDAR crown's vertical extent and radius; else one tree with the rb crown.
      B only      -> camera crown (LiDAR sparse there); conifer only if the camera crown is clearly conical (H/W >= CONE_HW).
      rb only     -> kept only when it is a tall LiDAR crown (>= RBONLY_H m) not covered by any fused crown (fixes B misses).
  2 shrubs/hedges from rb4c, tightened: shrubs under a fused crown plan, or smaller than SHR_MIN m, or isolated tiny blobs dropped.
  3 constraints: TRAJ_HIT ego sweep box (crown base raised, never shrunk in plan) + GT vehicle boxes (inherited).
  4 self-checks with detectors that read no gold: camera FREEH on camera-only crowns, BLOCK (near crowns covering > 30 % of a
    frame) and D12b v2 (frozen) -> swap to the rb geometry, shrink, or drop until clean.
v2 (TREECOUNT, fix A): an rb-only tree whose trunk the camera never observes (camtop n_view < N_MIN=3)
  is kept without the RBONLY_H (6 m) height gate, still requiring not-inside-a-fused-crown and LiDAR support (rb4 instance
  how != trunk_cam and ncol >= rb4 MIN_COLS=6, read from the rb lane rebuild_log.json). Everything else identical to fuse_rbF_final.py.
No gold scene data is read (ds_generator_boundary active)."""
import os
if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import argparse, copy, json, os, re, sys, time
import numpy as np
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, D + '/g4/treecrown'); sys.path.insert(0, D + '/harness_gold_v3/ds/fill')
sys.path.insert(0, D + '/g4/treecrown/d12b_v2_frozen')
import m_tree_rebuild_ds_rb4_lane as RB          # helpers only (RF/F/MP/LV modules); its main() is not run
import carve as CV
import camtop as CT
import lidar_obs as LO
import d12b2 as DB
from shapely.geometry import Point, LineString, Polygon, MultiPoint
from shapely.ops import unary_union
RF, F, MP, LV, MV = RB.RF, RB.F, RB.MP, RB.LV, RB.MV
NAME = 'fuse_rbF_v2'
UNSEEN = int(os.environ.get('RBF_UNSEEN', 1))   # v2 (TREECOUNT): rb-only LiDAR trees the camera never saw skip the RBONLY_H gate
SPLIT = float(os.environ.get('RBF_SPLIT', 4.0))
CONE_HW = float(os.environ.get('RBF_CONE_HW', 2.0))
RBONLY_H = float(os.environ.get('RBF_RBONLY_H', 6.0))
SHR_MIN = float(os.environ.get('RBF_SHR_MIN', 1.6))
BLOCK_T = float(os.environ.get('RBF_BLOCK_T', 0.27))   # ev_crown BLOCK = 0.30; margin
OCC_KEEP = float(os.environ.get('RBF_OCC_KEEP', 0.08))
FREEH_T = float(os.environ.get('RBF_FREEH_T', 0.25))
TRAJ_CLR = 2.7


def crowns(o):
    return [p for p in o.get('parts') or [] if p.get('role') == 'crown' or p.get('shape') in ('ell', 'cone', 'sphere')]


def trunk_xy(o):
    for p in o.get('parts') or []:
        if p.get('role') == 'trunk':
            return np.asarray(p['center'], float)[:2]
    cr = crowns(o)
    return np.asarray((cr[0] if cr else o['boxes'][0])['center'], float)[:2]


def cgeom(o):
    cr = crowns(o)
    if not cr:
        return None
    Cn = np.vstack([np.asarray(MP.corners(p)) for p in cr])
    rad = max(max(abs(p['size'][0]), abs(p['size'][1])) / 2 for p in cr)
    fp = unary_union([F.ell_fp(p)[0] for p in cr])
    return dict(zb=float(Cn[:, 2].min()), top=float(Cn[:, 2].max()), rad=float(rad), fp=fp, cxy=Cn[:, :2].mean(0))


def set_template(o, sub):
    try:
        it = o.setdefault('obj_tmpl', {}).setdefault('items', [{}])[0]; it['template'] = 'tree.' + sub
    except Exception:
        pass


def clip_crown(o, zb=None, top=None, rad=None):
    """clip crown parts vertically to [zb, top] and in plan to radius rad (scaled about the part centre); trunk follows the crown base"""
    for p in crowns(o):
        c = np.asarray(p['center'], float); sz = np.asarray(p['size'], float)
        z0, z1 = c[2] - abs(sz[2]) / 2, c[2] + abs(sz[2]) / 2
        if zb is not None:
            z0 = max(z0, zb)
        if top is not None:
            z1 = min(z1, top)
        if z1 - z0 < 1.0:
            return False
        if rad is not None:
            r0 = max(abs(sz[0]), abs(sz[1])) / 2
            if r0 > rad:
                s = rad / r0; sz[0] *= s; sz[1] *= s
        c[2] = (z0 + z1) / 2; sz[2] = z1 - z0; p['center'] = c.tolist(); p['size'] = sz.tolist()
    z0 = min(float(np.asarray(MP.corners(p))[:, 2].min()) for p in crowns(o))
    for p in o.get('parts') or []:
        if p.get('role') == 'trunk':
            c = np.asarray(p['center'], float); sz = np.asarray(p['size'], float); b = c[2] - sz[2] / 2
            t = max(b + 0.5, z0 + 0.3); c[2] = (b + t) / 2; sz[2] = t - b; p['center'] = c.tolist(); p['size'] = sz.tolist()
    LV.refit_box(o)
    return True


def scale_crown(o, kw=1.0, ktop=0.0):
    """shrink plan by kw, lower the crown top by ktop m (base kept)"""
    for p in crowns(o):
        c = np.asarray(p['center'], float); sz = np.asarray(p['size'], float)
        sz[0] *= kw; sz[1] *= kw
        if ktop > 0:
            z0, z1 = c[2] - sz[2] / 2, c[2] + sz[2] / 2 - ktop
            if z1 - z0 < 1.0:
                return False
            c[2] = (z0 + z1) / 2; sz[2] = z1 - z0
        p['center'] = c.tolist(); p['size'] = sz.tolist()
    LV.refit_box(o)
    return max(max(abs(p['size'][0]), abs(p['size'][1])) for p in crowns(o)) >= F.CROWN_MIN


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--key', required=True); ap.add_argument('--rb', required=True)
    ap.add_argument('--b', required=True); ap.add_argument('--in', dest='inp', default=None); ap.add_argument('--out', required=True); a = ap.parse_args()
    t0 = time.time(); key = a.key
    SR = json.load(open(a.rb)); SBb = json.load(open(a.b))
    isveg = lambda o: str(o.get('kind', '')).lower() != 'dynamic' and (F.is_tree_ent(o) or (MV.is_veg(o) and not re.search('lamp|pole|light', F.cat(o))))
    # non-vegetation entities from the rb4c output (carries its SUP_FLOAT fix: poles/signs that rested on removed DS vegetation
    # extended to the slab; B lacks it -> check_all SUP_FLOAT)
    S = copy.deepcopy(SR); S['objects'] = [o for o in SR['objects'] if not isveg(o)]
    R = [o for o in SR['objects'] if isveg(o) and F.is_tree_ent(o) and crowns(o)]
    RS = [o for o in SR['objects'] if isveg(o) and not F.is_tree_ent(o)]
    Bt = [o for o in SBb['objects'] if isveg(o) and F.is_tree_ent(o) and crowns(o)]
    log = dict(module=NAME, key=key, rb=a.rb, b=a.b, n_rb=len(R), n_rb_shr=len(RS), n_b=len(Bt))
    C = MP.Ctx(S, key)
    gR = [cgeom(o) for o in R]; gB = [cgeom(o) for o in Bt]
    tR = np.array([trunk_xy(o) for o in R]) if R else np.zeros((0, 2)); tB = np.array([trunk_xy(o) for o in Bt]) if Bt else np.zeros((0, 2))
    # ---- 1 identities
    grp = {i: [] for i in range(len(R))}; bonly = []
    for j, b in enumerate(Bt):
        best = None
        if len(R):
            d = np.linalg.norm(tR - tB[j], axis=1)
            for i in np.argsort(d)[:6]:
                ok = d[i] < max(3.0, 0.6 * gR[i]['rad']) or gR[i]['fp'].contains(Point(*tB[j]))
                if ok:
                    best = int(i); break
        (grp[best].append(j) if best is not None else bonly.append(j))
    fused = []   # (obj, alt_obj or None, src)
    nid = [0]

    def newid():
        nid[0] += 1; return f'rbF_tree_{nid[0]:04d}'

    def mk(o, src, how):
        o = copy.deepcopy(o); o['id'] = newid()
        o.setdefault('obj_tmpl', {}).setdefault('items', [{}])[0]['how'] = how; o['obj_tmpl']['items'][0]['item'] = o['id']
        pv = o.get('provenance') if isinstance(o.get('provenance'), dict) else {}
        o['provenance'] = dict(pv, fused=f'{NAME}: {src}')
        return o

    def b_cam(j):
        o = mk(Bt[j], 'B camera crown', 'fuse_rbF (B identity, camera crown)')
        g = gB[j]; hw = (g['top'] - g['zb']) / max(2 * g['rad'], 0.5)
        for p in crowns(o):
            if p.get('shape') == 'cone' and hw < CONE_HW:
                p['shape'] = 'ell'; set_template(o, 'broadleaf')
        return o
    st = dict(m11=0, split=0, mergedup=0, bonly=len(bonly), rbonly_kept=0, rbonly_drop=0)
    for i, js in grp.items():
        if not js:
            continue
        if len(js) == 1:
            o = mk(R[i], 'rb4c LiDAR crown at B identity', 'fuse_rbF (B identity, rb4c LiDAR crown)')
            fused.append([o, b_cam(js[0]), 'rb']); st['m11'] += 1; continue
        P = tB[js]; dd = np.linalg.norm(P[:, None] - P[None], axis=2); dd[np.eye(len(js), dtype=bool)] = 1e9
        if dd.min() >= SPLIT:
            for j in js:
                o = b_cam(j)
                if clip_crown(o, zb=gR[i]['zb'], top=gR[i]['top'], rad=gR[i]['rad']):
                    fused.append([o, None, 'split']); st['split'] += 1
        else:
            o = mk(R[i], 'rb4c LiDAR crown (B duplicates merged)', 'fuse_rbF (B identities merged, rb4c LiDAR crown)')
            fused.append([o, None, 'rb']); st['mergedup'] += 1
    for j in bonly:
        fused.append([b_cam(j), None, 'bonly'])
    # rb-only tall LiDAR crowns not covered by fused crowns
    cov = unary_union([cgeom(o)['fp'] for o, _, _ in fused]) if fused else None
    # v2: camera visibility (camtop n_view) + rb4 LiDAR support per rb-only tree
    rblog = {}
    try:
        for r_ in json.load(open(os.path.join(os.path.dirname(a.rb), 'rebuild_log.json'))).get('trees', []):
            rblog[str(r_.get('id'))] = r_
    except Exception as e_:
        log['rblog_err'] = str(e_)
    CTO0 = CT.CamTop(key, C) if UNSEEN else None
    st.update(rbonly_unseen_kept=0, rbonly_unseen_nolidar=0)
    for i, js in grp.items():
        if js:
            continue
        g = gR[i]; foot = float(C.ground(trunk_xy(R[i])[None])[0])
        inside = cov is not None and Point(*trunk_xy(R[i])).buffer(1.0).intersects(cov)
        tall = g['top'] - foot >= RBONLY_H
        unseen = False; lid = False
        if UNSEEN and not tall and not inside:
            cv0 = CTO0.tree(trunk_xy(R[i]), 2 * g['rad'], hmid=0.6 * (g['top'] - foot), g=foot)
            unseen = int(cv0.get('n_view', 0)) < CT.N_MIN
            r_ = rblog.get(str(R[i].get('id')))
            lid = r_ is not None and r_.get('how') != 'trunk_cam' and int(r_.get('ncol') or 0) >= RB.MIN_COLS
            if unseen and not lid:
                st['rbonly_unseen_nolidar'] += 1
        if (tall or (unseen and lid)) and not inside:
            fused.append([mk(R[i], 'rb4c LiDAR tree (no camera identity)' + ('' if tall else ', camera-unseen v2'), 'fuse_rbF (rb4c LiDAR tree)'), None, 'rbonly'])
            st['rbonly_kept'] += 1; st['rbonly_unseen_kept'] += int(not tall)
        else:
            st['rbonly_drop'] += 1
    log['ident'] = st
    # ---- 3 TRAJ_HIT: raise the crown base over the ego swept box
    rs = []
    for fr_ in S['frames']:
        if 'c2w' not in fr_:
            continue
        T_ = np.asarray(fr_['c2w'], float); c_ = T_[:2, 3]; h_ = T_[:2, 2]; h_ = h_ / max(np.linalg.norm(h_), 1e-6); n_ = np.array([-h_[1], h_[0]])
        rs.append(Polygon([c_ + 2.3 * h_ + 0.95 * n_, c_ - 2.3 * h_ + 0.95 * n_, c_ - 2.3 * h_ - 0.95 * n_, c_ + 2.3 * h_ - 0.95 * n_]))
    SW = unary_union(rs).buffer(0.1) if rs else None

    def traj_fix(o):
        if SW is None:
            return True
        for p in crowns(o):
            cs = np.asarray(MP.corners(p)); fpp = MultiPoint([tuple(x) for x in cs[:, :2]]).convex_hull
            gz = float(C.ground(np.asarray(fpp.centroid.coords)[:, :2])[0])
            if float(cs[:, 2].min()) - gz <= 2.5 and fpp.intersection(SW).area >= 0.2:
                if not clip_crown(o, zb=gz + TRAJ_CLR + 0.3):
                    return False
        return True
    ff = []
    for e in fused:
        if traj_fix(e[0]):
            if e[1] is not None and not traj_fix(e[1]):
                e[1] = None
            ff.append(e)
        else:
            log.setdefault('rej', []).append([e[0]['id'], 'TRAJ_HIT'])
    fused = ff
    # ---- 2 shrubs
    cov = unary_union([cgeom(o)['fp'] for o, _, _ in fused]) if fused else None
    shr = []; sst = dict(under=0, small=0)
    for o in RS:
        p = (o.get('parts') or [None])[0]
        if p is None:
            continue
        sz = np.abs(np.asarray(p['size'], float)); c = np.asarray(p['center'], float)
        if 'hedge' not in F.cat(o) and max(sz[0], sz[1]) < SHR_MIN:
            sst['small'] += 1; continue
        if cov is not None and cov.contains(Point(*c[:2])) and 'hedge' not in F.cat(o):
            sst['under'] += 1; continue
        o = copy.deepcopy(o); o['id'] = 'rbF_shrub_%04d' % len(shr); shr.append(o)
    log['shrubs'] = dict(sst, kept=len(shr))
    # ---- 4 self checks
    g = CV.build(key, C); OCC, FREEm = CV.occ(g)

    def freeh(o, occ_share=False):
        nv = nf = no = 0
        for p in crowns(o):
            sz = np.abs(np.asarray(p['size'], float)); Rm = np.asarray(p.get('R', np.eye(3)), float); c = np.asarray(p['center'], float)
            vv = CV.ell_vox(g, c[:2], float(np.arctan2(Rm[1, 0], Rm[0, 0])), sz[0], sz[1], c[2] - sz[2] / 2, c[2] + sz[2] / 2)
            if vv is not None:
                nv += len(vv[0]); nf += int(FREEm[vv].sum()); no += int(OCC[vv].sum())
        if occ_share:
            return no / max(nv, 1)
        return nv > 0 and nf >= 20 and nf / nv >= FREEH_T
    ff = []; fh = dict(shrunk=0, drop=0)
    for e in fused:
        if e[2] in ('bonly', 'split'):
            # camera crown vs observed free space: shrink plan AND height (base kept) up to 4 x 0.8; still free and no LiDAR
            # vegetation support -> dropped; LiDAR-supported (occupied share >= OCC_KEEP) trees stay at the smallest size
            k = 0; dead = False
            while freeh(e[0]) and k < 4:
                gg = cgeom(e[0])
                if not scale_crown(e[0], 0.8, 0.2 * (gg['top'] - gg['zb'])):
                    dead = True; break
                k += 1
            if dead or (k >= 4 and freeh(e[0]) and freeh(e[0], True) < OCC_KEEP):
                fh['drop'] += 1; continue
            fh['shrunk'] += int(k > 0)
        ff.append(e)
    fused = ff; log['freeh'] = fh
    # D38 (registry f16 CROWN_OVER): crown taller / wider than the LiDAR vegetation envelope -> f16 crown_cap (registry fix hint)
    sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final16_fix'))
    import f16_post as FP
    pts = FP.load_pts(key); cc = dict(capped=0, notveg=0)
    if pts is not None:
        def cap(o):
            for _ in range(3):
                lg = []; o2 = json.loads(json.dumps(o)); FP.crown_cap(o2, pts, lg)
                if any(r['action'] == 'not_vegetation_removed' for r in lg):
                    return None
                if not any(r['action'].startswith('crown_') and r['action'] != 'crown_kept_no_lidar_evidence' for r in lg):
                    return o
                o2.pop('_f16_not_tree', None); LV.refit_box(o2); o = o2; cc['capped'] += 1
            return o
        ff = []
        for e in fused:
            o = cap(e[0])
            if o is None:
                cc['notveg'] += 1; continue
            e[0] = o; ff.append(e)
        fused = ff; s2 = []
        for o in shr:
            o2 = cap(o)
            if o2 is not None:
                s2.append(o2)
            else:
                cc['notveg'] += 1
        shr = s2
    log['crown_cap'] = cc
    # D16: a crown that encloses the shaft of a pole carrying an arm (signal / lamp mast arm >= 1 m from the shaft) hides the arm in
    # the eval (arm := 0) -> crown plan shrunk (x0.85, up to 4 x) until the shaft is outside; camera-only crowns that still enclose it
    # are dropped
    shafts = []
    for o in S['objects']:
        if not re.search(r'signal|traffic|light|lamp', F.cat(o) + ' ' + str(o.get('id', ''))) or F.is_tree_ent(o):
            continue
        ps = [p for p in o.get('parts') or [] if 'center' in p and 'size' in p]
        sh = [p for p in ps if abs(p['size'][2]) >= 2.0 and max(abs(p['size'][0]), abs(p['size'][1])) <= 0.6]
        if not sh:
            continue
        sp = max(sh, key=lambda p: abs(p['size'][2])); sxy = np.asarray(sp['center'], float)[:2]
        arm = [p for p in ps if p is not sp and np.linalg.norm(np.asarray(MP.corners(p))[:, :2] - sxy, axis=1).max() >= 1.0]
        if arm:
            shafts.append(sxy)
    d16 = dict(shafts=len(shafts), shrunk=0, drop=0)
    if shafts:
        ff = []
        for e in fused:
            bad = lambda: any(cgeom(e[0])['fp'].contains(Point(*x)) for x in shafts)
            k = 0
            while bad() and k < 4:
                scale_crown(e[0], 0.85); k += 1
            if bad() and e[2] in ('bonly', 'split'):
                d16['drop'] += 1; continue
            d16['shrunk'] += int(k > 0); ff.append(e)
        fused = ff
    log['d16'] = d16
    # BLOCK: near crowns (< 12 m) covering > 30 % of a sampled frame (same sampling as ev_crown)
    M, cj = CV._cams(key); Wd, Hd = cj['width'], cj['height']; dfiles = set(os.listdir(M + '/labels/depth'))
    frs = [f for f in cj['frames'] if f'{int(f["frame"]):05d}.png' in dfiles]; frs = frs[::max(1, len(frs) // 20)]
    rays = []
    for f in frs:
        K = np.asarray(f['K'], float); T = np.asarray(f['c2w'], float); st_ = 6
        nm = f'{int(f["frame"]):05d}.png'; seg = CV.rd(f'{M}/labels/seg/{nm}'); hs, ws = seg.shape
        v, u = np.mgrid[st_ // 2:hs:st_, st_ // 2:ws:st_]; u = u.ravel(); v = v.ravel()
        px = (u + .5) * Wd / ws; py = (v + .5) * Hd / hs
        dw = np.stack([(px - K[0, 2]) / K[0, 0], (py - K[1, 2]) / K[1, 1], np.ones_like(px)], 1) @ T[:3, :3].T
        rays.append((T[:3, 3], dw))
    import ev_crown as EV

    def block_trees():
        bad = {}; nblk = 0
        for o0, dw in rays:
            near = np.zeros(len(dw), bool); per = []
            for e in fused:
                t = EV.ray_hits(crowns(e[0]), o0, dw); m = np.isfinite(t) & (t < 12)
                if m.any():
                    per.append((e[0]['id'], int(m.sum()))); near |= m
            if near.mean() > BLOCK_T:
                nblk += 1
                for i_, n_ in sorted(per, key=lambda x: -x[1])[:2]:
                    bad[i_] = bad.get(i_, 0) + n_
        return nblk, bad
    bl = []

    def block_loop(tag):
      nonlocal fused
      for it in range(6):
          nblk, bad = block_trees(); bl.append(nblk)
          if not nblk:
              break
          ff = []
          for e in fused:
              if e[0]['id'] not in bad:
                  ff.append(e); continue
              if not scale_crown(e[0], 0.8) or it == 5:
                  log.setdefault('rej', []).append([e[0]['id'], 'BLOCK']); continue
              ff.append(e)
          fused = ff
    block_loop('pre')
    log['block_iter'] = bl
    # D12b v2 (frozen detector, LiDAR see-through + censored camera top/width): swap to rb geometry / shrink / drop
    CTO = CT.CamTop(key, C); LOB = LO.LidarObs(S, C, key); di = []
    for it in range(6):
        S1 = dict(S, objects=S['objects'] + [e[0] for e in fused] + shr)
        _, det_ = DB.env_flags_b2(S1, C, key, ct=CTO, lo_=LOB, detail=True)
        whyd = {}
        for x_ in det_:
            if x_['d12b']:
                for i_ in x_['ids']:
                    whyd[i_] = x_['why_b']
        ids = {e[0]['id'] for e in fused}; bad = {i for i in whyd if i in ids}; di.append(len(bad))
        if not bad:
            break
        ff = []
        for e in fused:
            if e[0]['id'] not in bad:
                ff.append(e); continue
            wb = whyd[e[0]['id']]; o = e[0]
            gg = cgeom(o); ok = True
            if any(w_.startswith('top') for w_ in wb):
                ok = scale_crown(o, 1.0, max(1.0, 0.15 * (gg['top'] - gg['zb'])))
            if ok and any(w_.startswith('w') for w_ in wb):
                ok = scale_crown(o, 0.85)
            if not ok or it == 5:
                log.setdefault('rej', []).append([o['id'], 'D12b ' + ','.join(wb)]); continue
            ff.append(e)
        fused = ff
    log['d12b_iter'] = di
    bl.append(-1); block_loop('post')   # D12b changes crown heights -> BLOCK rechecked (shrink only)
    # ---- support: every new entity reaches the ground slab (eval float rule: lowest point <= 0.5 m above ground); the lowest part
    # (trunk / shrub ellipsoid) is extended down to the slab (min over its footprint corners) - never moved up
    nfl = 0; dropg = set()
    for o in [e[0] for e in fused] + shr:
        ps = [p for p in o.get('parts') or [] if 'center' in p and 'size' in p]
        if not ps:
            continue
        p = min(ps, key=lambda q: float(np.asarray(MP.corners(q))[:, 2].min()))
        cs = np.asarray(MP.corners(p)); zz = float(cs[:, 2].min())
        # footprint samples (centre, 8 rim points of the whole entity plan); ground = min(slab, LiDAR ground) over them, as the eval
        # float test takes the lowest ground under the component (planters / kerbs next to a lower carriageway)
        allc = np.vstack([np.asarray(MP.corners(x)) for x in ps]); cxy = allc[:, :2].mean(0); ext = (allc[:, :2].max(0) - allc[:, :2].min(0)) / 2
        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        q = np.vstack([cxy[None], cxy + np.c_[np.cos(ang) * ext[0], np.sin(ang) * ext[1]] * 0.9])
        zl = []; zsl = []
        for x in q:
            try:
                zsl.append(float(F.ground_slab(S, C, x)))
            except Exception:
                pass
        g_ = C.ground(q); zl = zsl + [float(v) for v in np.asarray(g_, float) if np.isfinite(v)]
        # D62: never deeper than 1.5 m below the highest slab under the foot (registry BELOW_GROUND rule is 2 m)
        zfloor = (max(zsl) - 1.5) if zsl else zz - 1.5
        zs = max(min(zl), zfloor, zz - 3.0) if zl else np.nan
        if zl and min(zl) < zs - 0.3 and not F.is_tree_ent(o):
            dropg.add(o['id'])     # shrub over a drop deeper than the D62 limit (raised planter / wall top): would float in the eval
            continue
        if np.isfinite(zs) and zz - zs > 0.15:
            c = np.asarray(p['center'], float); sz = np.asarray(p['size'], float); tp = c[2] + abs(sz[2]) / 2; nb = zs - 0.05
            sz[2] = tp - nb; c[2] = (tp + nb) / 2; p['center'] = c.tolist(); p['size'] = sz.tolist(); LV.refit_box(o); nfl += 1
    log['grounded'] = nfl; shr = [o for o in shr if o['id'] not in dropg]; log['shrub_drop_float'] = len(dropg)
    # ---- gates + finish
    new = [e[0] for e in fused] + shr
    S1 = copy.deepcopy(S); S1['objects'] = S1['objects'] + new
    S2 = F.gate_filter(S, S1, {o['id'] for o in new}, log)
    # SUP_FLOAT vs the lane input: an existing entity (any class) that rested on removed vegetation gains a check_all SUP_FLOAT ->
    # its lowest part is extended down to the ground slab (rb4 rule, all classes); new vegetation touching it was already gated
    if a.inp:
        try:
            S0 = json.load(open(a.inp)); g0 = MV.gate_items(S0); newid = {o['id'] for o in new}; fix = []
            for _ in range(2):
                g2 = MV.gate_items(S2); todo = [i for (i, c), n in g2.items() if 'FLOAT' in c and n > g0.get((i, c), 0) and i not in newid]
                if not todo:
                    break
                for i in todo:
                    o = next((x for x in S2['objects'] if str(x.get('id')) == str(i)), None)
                    if o is None or not o.get('parts') or re.search(r'building|wall|house|facade', F.cat(o)):
                        continue
                    p = min(o['parts'], key=lambda q: float(np.asarray(MP.corners(q))[:, 2].min()))
                    zz = float(np.asarray(MP.corners(p))[:, 2].min()); zs = F.ground_slab(S, C, np.asarray(p['center'], float)[:2]) - 0.1
                    if zs < zz and zz - zs < 6.0:
                        tp = zz + float(abs(p['size'][2])); p['size'][2] = float(tp - zs); p['center'][2] = float((tp + zs) / 2); LV.refit_box(o); fix.append(str(i))
            log['sup_float_fixed'] = fix
        except Exception as e_:
            log['sup_float_err'] = str(e_)[:300]
    RF.veg_finish(S2, log)
    ids2 = {o['id'] for o in S2['objects']}
    log['n_trees'] = sum(1 for e in fused if e[0]['id'] in ids2); log['n_shrubs'] = sum(1 for o in shr if o['id'] in ids2)
    log['src'] = {s: sum(1 for e in fused if e[2] == s and e[0]['id'] in ids2) for s in ('rb', 'split', 'bonly', 'rbonly')}
    log['secs'] = round(time.time() - t0, 1)
    os.makedirs(a.out, exist_ok=True)
    S2.setdefault('converted_from', {})[NAME] = dict(rb=a.rb, b=a.b, n_trees=log['n_trees'], n_shrubs=log['n_shrubs'])
    json.dump(S2, open(a.out + '/scene.json.tmp', 'w')); os.replace(a.out + '/scene.json.tmp', a.out + '/scene.json')
    json.dump(log, open(a.out + '/log.json', 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    print(json.dumps(dict(key=key, trees=log['n_trees'], shrubs=log['n_shrubs'], src=log['src'], ident=st, shr=log['shrubs'],
                          freeh=fh, cap=log.get('crown_cap'), grounded=nfl, shrub_drop_float=len(dropg), d16=log.get('d16'), block=bl, d12b=di, gate_drop=len(log.get('gate_drop') or []), secs=log['secs'])))


if __name__ == '__main__':
    main()

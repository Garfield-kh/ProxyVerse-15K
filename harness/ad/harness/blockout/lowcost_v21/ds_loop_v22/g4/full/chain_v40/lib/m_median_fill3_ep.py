#!/usr/bin/env python3
"""m_median_fill3.py (curb_slope_v40, new file) = v2 + two changes:
  (1) before LiDAR evidence, drop points inside every object box footprint (+0.2 m) in the scene (returns of static objects such as cones / concrete blocks / parked cars no longer count as a "median step");
  (3) if less than 60% of a strip can be shown flat, the whole strip is not fixed (a half cut is messier than no fix);
  (2) Qwen qwen3.8 photo veto with a targeted question: before fixing each strip pick <= 2 frames facing it (6-35 m, angle < 30 deg) and ask "flat painted marking A / raised median B / unclear C"; if both answer B the strip is not fixed; gateway failures do not veto (logged).
v2 notes:
Class: fake central median -- the official drivable polygon / Waymo GR2 road surface leaves a < 2 m slit at the double yellow line; GR1 puts a 0.2 m curb on both sides of the slit and terrain inside,
   so the image shows a raised light-grey "median" in the middle of the road (curb_or_sidewalk_wrong: the photo shows painted double yellow lines).
Detection (geometry + real LiDAR only):
  candidates = narrow strips added by closing the road union with W_CLOSE (mean width 2A/P < MAX_W, length > MIN_L), with >= 35% of the strip edge band (+-0.15 m) being curb (curb only on one side, full score about 0.5) (really built as a raised strip in the scene).
  Three-state per piece (v2): the strip is cut into SEG m square pieces, each with its own evidence --
    reference surfaces on both sides (item 3): road LiDAR points within +2.5 m of the piece and > 0.4 m outside the strip, split left/right by the normal of the piece long axis; each side needs >= MIN_SIDE points;
      both sides fit a local plane z = a*x + b*y + c (robust: refit once after dropping residuals > 0.1 m); fit residual MAD > 0.04 m -> unknown;
    residuals of in-strip points (edge band included, not only the core) to the plane: |median| < DZ_FLAT and Q90(|dz|) < P90_UP -> flat; Q90(dz) >= RAISE (0.08 m) -> raised;
      Waymo: >= 3 curb-class LiDAR points (lidar_seg 17) in the strip -> raised; in-strip points < MIN_PTS -> unknown.
  Which pieces are fixed: flat pieces; unknown pieces of length <= GAP_FILL between flat pieces are filled too (otherwise fragments remain); raised pieces and anything within RAISE_PAD m of them are never changed.
  Distance to the trajectory uses the time-ordered polyline (not the convex hull); every piece must be <= NEAR_D.
Fix (items 5, 6): build and validate the patch first (all heights finite, patch covers >= 99% of the area to fix), then commit; failed pieces stay unchanged with a reason logged.
  Curbs / sidewalks: the part intersecting the fix area +0.3 m is cut away, the outside part kept (vertex heights from the nearest original polygon vertex); terrain is left alone (the later r4 rebuilds the whole layer and avoids the new road).
  Patch height: each vertex takes the top surface of the nearest original road side (nearest valid sample 0.3-1.0 m outward), cut into 2 m convex pieces; category=road, thickness 0.15.
  m_median_fill2.py --in scene.json --key KEY --out OUTDIR [--detect-only]
"""
import argparse, json, os, sys, time, base64, urllib.request
import numpy as np
import shapely
from shapely.geometry import Polygon, LineString, MultiPoint, box
from shapely.ops import unary_union
from scipy.spatial import cKDTree
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/outdoor_gold_v27/arch/GR1'))
import m_ground_rebuild as G
W = G.W
STG = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging')
MIN_FRAC = 0.6; EDIT_BUF = 0.06; W_CLOSE = 1.5; MAX_W = 2.0; MIN_L = 8.0; NEAR_D = 60.0; SEG = 4.0; CURB_ADJ = 0.35; CURB_BUF = 0.35
MIN_SIDE = 8; MIN_PTS = 12; DZ_FLAT = 0.05; P90_UP = 0.10; RAISE = 0.08; FIT_MAD = 0.04; GAP_FILL = 8.0; RAISE_PAD = 2.0
QWEN_ON = os.environ.get('MF_QWEN', '1') == '1'
ROADC = {'road', 'parking', 'carpark', 'driveway', 'drivable_area'}
CLIPC = {'sidewalk', 'curb', 'median', 'grass'}


def gpoly(o):
    P = G.poly3(o)
    if len(P) < 3: return None, P
    g = Polygon(P[:, :2]).buffer(0)
    return (g if not g.is_empty else None), P


def flat(o):
    return o.get('kind') == 'stuff' and o.get('poly') and not o.get('height')


QWEN = os.environ.get('VLM_EP', ((__import__("os").environ.get('V2B_QWEN_BASE', '<unset:V2B_QWEN_BASE>') + '/v1/chat/completions')))  # chain_v40: endpoint param
QQ = ('这是车载前视相机照片。只看画面里道路中间、把对向车流分开的那条分隔（或本车道旁边的分隔带）。'
      '它是：A 平涂在路面上的标线（双黄线、白线、斜线导流区，没有高度）；B 抬高的实体隔离带（有路缘石、草/灌木、护栏或水泥墩）；C 看不到这类分隔/看不清。'
      '只回答一个字母，然后用不超过15个字说理由。')


def pick_frames(s, c, n=2):
    best = []
    for i, f in enumerate(s['frames']):
        M = np.array(f['c2w']); p = M[:3, 3]; fw = M[:2, 2] / (np.linalg.norm(M[:2, 2]) + 1e-9); v = c - p[:2]; d = np.linalg.norm(v)
        if d < 1e-3: continue
        ang = np.degrees(np.arccos(np.clip(v @ fw / d, -1, 1)))
        if 6 < d < 35 and ang < 30: best.append((ang + d, i))
    best.sort(); out = []
    for _, i in best:
        if all(abs(i - j) >= 15 for j in out): out.append(i)
        if len(out) >= n: break
    return out


def qwen_ask(key, fr):
    try:
        b = base64.b64encode(open(f'{STG}/{key}/materials/frames_all/{int(fr):05d}.jpg', 'rb').read()).decode()
        body = dict(model='qwen3.8', messages=[dict(role='user', content=[dict(type='image_url', image_url=dict(url='data:image/jpeg;base64,' + b)), dict(type='text', text=QQ)])],
                    max_tokens=40, temperature=0, chat_template_kwargs=dict(enable_thinking=False))
        r = urllib.request.Request(QWEN, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        t = json.load(urllib.request.urlopen(r, timeout=120))['choices'][0]['message']['content'].strip()
        return t[:1].upper(), t[:40]
    except Exception as e:
        return 'E', repr(e)[:80]


def judge_piece(q, p, D, X, kd, sg):
    """q piece (a small piece of strip p) -> (state, rec)"""
    rec = dict(c=[round(v, 1) for v in q.representative_point().coords[0]], len=round(q.length / 2, 1))
    reg = q.buffer(2.5); bb = reg.bounds
    idx = kd.query_ball_point(np.array(reg.centroid.coords[0]), 0.5 * np.hypot(bb[2] - bb[0], bb[3] - bb[1]))
    Q = X[idx]; S = sg[idx] if sg is not None else None
    if not len(Q): return 'unknown', dict(rec, why='no pts')
    ring = reg.difference(p.buffer(0.4)).intersection(D)
    inr = shapely.contains_xy(ring, Q[:, 0], Q[:, 1]); inq = shapely.contains_xy(q.buffer(0.05), Q[:, 0], Q[:, 1])
    R, I = Q[inr], Q[inq]
    rr = q.minimum_rotated_rectangle; cs = np.asarray(rr.exterior.coords)[:4]
    e = [cs[1] - cs[0], cs[2] - cs[1]]; ax = e[0] if np.linalg.norm(e[0]) >= np.linalg.norm(e[1]) else e[1]
    ax = ax / (np.linalg.norm(ax) + 1e-9); nrm = np.array([-ax[1], ax[0]]); c0 = np.array(q.centroid.coords[0])
    side = (R[:, :2] - c0) @ nrm
    rec.update(n_l=int((side < 0).sum()), n_r=int((side > 0).sum()), n_in=int(len(I)))
    if S is not None and (S[inq] == 17).sum() >= 3:
        return 'raised', dict(rec, why='waymo curb-class pts in strip')
    if rec['n_l'] < MIN_SIDE or rec['n_r'] < MIN_SIDE: return 'unknown', dict(rec, why='one side has no road pts')
    if len(I) < MIN_PTS: return 'unknown', dict(rec, why='few pts in strip')
    A = np.c_[R[:, 0] - c0[0], R[:, 1] - c0[1], np.ones(len(R))]
    co, *_ = np.linalg.lstsq(A, R[:, 2], rcond=None); res = R[:, 2] - A @ co
    k = np.abs(res) < 0.1
    if k.sum() >= 2 * MIN_SIDE:
        co, *_ = np.linalg.lstsq(A[k], R[k, 2], rcond=None); res = R[:, 2] - A @ co
    kk = np.abs(res) < 0.1
    if (kk & (side < 0)).sum() < MIN_SIDE or (kk & (side > 0)).sum() < MIN_SIDE: return 'unknown', dict(rec, why='one side lost after outlier removal')
    mad = max(float(np.median(np.abs(res[side < 0] - np.median(res[side < 0])))), float(np.median(np.abs(res[side > 0] - np.median(res[side > 0])))))
    # the residual medians of both sides must be close to 0 (same elevation layer); otherwise the plane joins two surfaces at different heights
    if abs(float(np.median(res[kk & (side < 0)]))) > 0.03 or abs(float(np.median(res[kk & (side > 0)]))) > 0.03: return 'unknown', dict(rec, why='two sides not one level')
    rec['fit_mad'] = round(mad, 3)
    if mad > FIT_MAD: return 'unknown', dict(rec, why='road plane fit poor')
    dz = I[:, 2] - (np.c_[I[:, 0] - c0[0], I[:, 1] - c0[1], np.ones(len(I))] @ co)
    rec.update(dz_med=round(float(np.median(dz)), 3), q90_abs=round(float(np.percentile(np.abs(dz), 90)), 3), q90=round(float(np.percentile(dz, 90)), 3))
    if rec['q90'] >= RAISE: return 'raised', dict(rec, why='step/plants in strip')
    if abs(rec['dz_med']) < DZ_FLAT and rec['q90_abs'] < P90_UP: return 'flat', rec
    return 'unknown', dict(rec, why='not clearly flat')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--detect-only', action='store_true')
    a = ap.parse_args(); t0 = time.time(); s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True)
    cam = np.array([[f['c2w'][0][3], f['c2w'][1][3]] for f in s['frames']])
    path = LineString(cam) if len(np.unique(cam.round(2), axis=0)) > 1 else MultiPoint(cam).buffer(0.1)
    roads, rg = [], []
    for o in s['objects']:
        if flat(o) and str(o.get('category', '')).lower() in ROADC:
            g, _ = gpoly(o)
            if g is not None: roads.append(o); rg.append(g)
    log = dict(key=a.key, module='m_median_fill3', strips=[])
    if not rg:
        log['status'] = 'no road'; return finish(a, s, log, t0)
    D = unary_union(rg).buffer(0.02).buffer(-0.02)
    gap = D.buffer(W_CLOSE, quad_segs=4).buffer(-W_CLOSE, quad_segs=4).difference(D)
    cg = [g for g in (gpoly(o)[0] for o in s['objects'] if flat(o) and str(o.get('category', '')).lower() == 'curb') if g is not None]
    CU = unary_union(cg) if cg else Polygon()
    d = np.load(f'{STG}/{a.key}/materials/points.npz'); X = d['P'].astype(float)
    sg = d['lidar_seg'] if a.key.startswith('waymo') else None
    bx = path.buffer(NEAR_D + 10).bounds
    m = (X[:, 0] > bx[0]) & (X[:, 0] < bx[2]) & (X[:, 1] > bx[1]) & (X[:, 1] < bx[3]); X = X[m]; sg = sg[m] if sg is not None else None
    # (1) drop points inside scene object box footprints (returns of static cones / concrete blocks / vehicles are not median steps)
    from shapely.geometry import Polygon as _Pg
    fps = []
    for o in s['objects']:
        if o.get('kind') == 'stuff' or not o.get('boxes'): continue
        bxs = o['boxes']; stp = max(1, len(bxs) // 20)
        for b in bxs[::stp]:
            if not (b.get('center') and b.get('size')): continue
            try:   # chain_v40: a few objects with irregular box formats (nested size/center) crash the original script on the whole segment; skip that box
                c_ = np.asarray(b['center'], float).reshape(-1); sz = np.asarray(b['size'], float).reshape(-1); Rm = np.asarray(b.get('R', np.eye(3)), float).reshape(3, 3)
            except Exception:
                continue
            if c_.size < 2 or sz.size < 2: continue
            hx, hy = float(sz[0]) / 2 + 0.2, float(sz[1]) / 2 + 0.2
            fps.append(_Pg((np.array([[hx, hy, 0], [-hx, hy, 0], [-hx, -hy, 0], [hx, -hy, 0]]) @ Rm.T)[:, :2] + c_[:2]))
    if fps:
        FP = unary_union(fps); inb = shapely.contains_xy(FP, X[:, 0], X[:, 1]); X = X[~inb]; sg = sg[~inb] if sg is not None else None
        log['obj_pts_removed'] = int(inb.sum())
    kd = cKDTree(X[:, :2])
    fix, prot = [], []
    for p in G.polys(gap, 1.0):
        A, Pm = p.area, p.length; w = 2 * A / Pm; L = Pm / 2
        if w >= MAX_W or L <= MIN_L or p.distance(path) > NEAR_D: continue
        edge = p.boundary.buffer(0.15)
        cadj = edge.intersection(CU).area / max(edge.area, 1e-6) if not CU.is_empty else 0.0
        st = dict(width=round(w, 2), length=round(L, 1), curb_adj=round(cadj, 2), c=[round(v, 1) for v in p.representative_point().coords[0]])
        if cadj < CURB_ADJ:
            st['why'] = 'strip edges not curbed in scene (not drawn as a raised median)'; log['strips'].append(st); continue
        x0, y0, x1, y1 = p.bounds; pcs = []
        for i in np.arange(np.floor(x0 / SEG), np.ceil(x1 / SEG)):
            for j in np.arange(np.floor(y0 / SEG), np.ceil(y1 / SEG)):
                for q in G.polys(p.intersection(box(i * SEG, j * SEG, (i + 1) * SEG, (j + 1) * SEG)), 0.05):
                    pcs.append(q)
        states = []
        for q in pcs:
            if q.distance(path) > NEAR_D: states.append(('far', dict(why='far from path'))); continue
            states.append(judge_piece(q, p, D, X, kd, sg))
        lab = np.array([t[0] for t in states], dtype=object)
        raised = unary_union([q for q, t in zip(pcs, lab) if t == 'raised'])
        flatu = unary_union([q for q, t in zip(pcs, lab) if t == 'flat'])
        # short unknown pieces between flat pieces are filled; nothing within +RAISE_PAD of raised pieces
        why = [t[1].get('why', '') for t in states]
        BRIDGE = ('few pts in strip', 'one side has no road pts', 'no pts')
        info_ok = lambda q: why[pcs.index(q)] in BRIDGE
        farU = unary_union([q for q, t in zip(pcs, lab) if t == 'far'])
        sel = []
        for q, t in zip(pcs, lab):
            if t == 'flat': sel.append(q)
            elif t == 'unknown' and info_ok(q) and not flatu.is_empty and len(G.polys(q.buffer(0.3).intersection(flatu), 1e-4)) >= 2:
                sel.append(q)   # unknown pieces with flat on both ends that only lack points (not a fit failure)
        S_ = unary_union(sel) if sel else Polygon()
        if not raised.is_empty: S_ = S_.difference(raised.buffer(RAISE_PAD))
        # keep only connected, long enough pieces to fix (isolated pieces shorter than GAP_FILL are skipped so the strip does not become intermittent)
        keep = [g for g in G.polys(S_, 0.5) if g.length / 2 >= GAP_FILL or g.area >= 0.8 * p.area]
        # remaining unfixed unknown pieces enclosed by fixed pieces on both ends and <= GAP_FILL are filled too
        S_ = unary_union(keep) if keep else Polygon()
        if not S_.is_empty:
            rest = p.difference(S_.buffer(0.01))
            if not farU.is_empty: rest = rest.difference(farU)
            # short pieces enclosed by fixed pieces, or small spikes on one end of a fixed piece (<= 4 m, < 4 m^2, so no isolated slivers remain) are filled too; not near raised pieces
            add = [g for g in G.polys(rest, 0.01) if (raised.is_empty or not g.intersects(raised.buffer(RAISE_PAD))) and g.buffer(0.3).intersection(S_).area > 0
                   and ((g.length / 2 <= GAP_FILL and len(G.polys(g.buffer(0.3).intersection(S_.buffer(0.02)), 1e-4)) >= 2)
                        or (g.length / 2 <= 2.0 and g.area < 1.5))]   # only very small spikes on one end are filled (<= 2 m, < 1.5 m^2); otherwise they are isolated leftover fragments
            S_ = unary_union([S_] + add).intersection(p)
        cnt = {k: int((lab == k).sum()) for k in ('flat', 'raised', 'unknown', 'far')}
        st.update(pieces=cnt, fix_m2=round(S_.area, 1), fix_frac=round(S_.area / A, 2),
                  why_samples=[t[1].get('why') for t in states if t[0] in ('unknown', 'raised')][:6])
        if 0 < S_.area < MIN_FRAC * A:   # fixing only a short stretch cuts the strip into stubs (checked on gold 0626: messier than no fix) -> whole strip not fixed
            st['why'] = f'only {S_.area / A:.0%} of strip provably flat (< {MIN_FRAC:.0%}) -> keep whole strip'; S_ = Polygon(); st['fix_m2'] = 0.0
        if S_.area > 0.5 and QWEN_ON:
            ans = [(fr,) + qwen_ask(a.key, fr) for fr in pick_frames(s, np.array(S_.representative_point().coords[0]))]
            st['qwen'] = ans
            if len(ans) >= 2 and all(x[1] == 'B' for x in ans):
                st['why'] = 'qwen says raised median in photos'; st['fix_m2'] = 0.0; S_ = Polygon()
        log['strips'].append(st)
        if S_.area > 0.5: fix.append(S_); prot.append(raised.buffer(RAISE_PAD) if not raised.is_empty else Polygon())
    log['n_strips'] = len(log['strips']); log['n_fix'] = len(fix)
    if a.detect_only or not fix:
        return finish(a, s, log, t0)
    PR = unary_union(prot) if prot else Polygon()
    F0 = unary_union(fix)
    if not PR.is_empty: F0 = F0.difference(PR)
    # slit-edge curbs: whole curbs with >= 60% inside F0+0.3 m that do not touch the protected zone are deleted, and their footprint is paved as road too (pave where deleted, no band left)
    S03 = F0.buffer(CURB_BUF); curb_del, curb_fp = set(), []
    for o in s['objects']:
        if flat(o) and str(o.get('category', '')).lower() == 'curb':
            g, _ = gpoly(o)
            if g is not None and g.area > 0 and g.intersects(S03) and g.intersection(S03).area / g.area >= 0.6 and (PR.is_empty or not g.intersects(PR)):
                curb_del.add(id(o)); curb_fp.append(g)
    F = unary_union([F0.buffer(EDIT_BUF)] + curb_fp)
    if not PR.is_empty: F = F.difference(PR)
    FB = F   # clip range for the other curbs / sidewalks = the patch range (same F, protected zone already removed)
    rtop = W.top_sampler(roads, res=0.25)
    dirs = np.array([[np.cos(t), np.sin(t)] for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)])

    def zf(xy):
        xy = np.atleast_2d(np.asarray(xy, float)); out = np.full(len(xy), np.nan)
        for i, q in enumerate(xy):
            for r in (0.3, 0.5, 0.7, 1.0, 1.5, 2.0):
                z = np.asarray(rtop(q[None] + dirs * r), float)
                if np.isfinite(z).any():
                    hit = np.isfinite(z); ang = np.arctan2(dirs[hit, 1], dirs[hit, 0]); m0 = np.angle(np.exp(1j * ang).mean())
                    near_side = np.cos(ang - m0) > 0.3        # only the main-direction side of the hit direction (no median mixing across both sides of the slit)
                    out[i] = float(np.median(z[hit][near_side])) if near_side.any() else float(np.nanmedian(z)); break
        return out
    rings = G.tile(F, zf, cell=2.0)
    new, bad = [], 0
    for i, r in enumerate(rings):
        if r is None or any(not np.isfinite(v[2]) for v in r): bad += 1; continue
        new.append(dict(id=f'cs_medfill_road_{i:04d}', category='road', kind='stuff', poly=[[float(v[0]), float(v[1]), float(v[2])] for v in r], thickness=0.15,
                        provenance=dict(module='m_median_fill3', note='fake raised median: narrow gap inside road, LiDAR flat vs two-sided road plane -> paved')))
    cov = unary_union([Polygon(np.asarray(o['poly'])[:, :2]).buffer(0) for o in new]).intersection(F).area / F.area if new else 0.0
    log.update(patch_pieces=len(new), patch_bad=bad, patch_cover=round(cov, 4))
    seam = []
    for o in new:
        V = np.asarray(o['poly']); zr = np.asarray(rtop(V[:, :2]), float)
        ok_ = np.isfinite(zr); seam += list(np.abs(V[ok_, 2] - zr[ok_]))
    log['seam_max'] = round(float(max(seam)), 3) if seam else 0.0
    PU = unary_union([Polygon(np.asarray(o['poly'])[:, :2]).buffer(0) for o in new]) if new else Polygon()
    covs = [PU.intersection(g).area / g.area for g in G.polys(F, 0.05)]
    log['patch_cover_min'] = round(min(covs), 4) if covs else 0.0
    if bad or cov < 0.99 or (covs and min(covs) < 0.99) or log['seam_max'] > 0.04:
        log['status'] = 'patch failed validation -> scene unchanged'; return finish(a, s, log, t0, write_orig=True)
    keepo, clipped = [], dict(deleted=0, clipped=0)
    for o in s['objects']:
        cat = str(o.get('category', '')).lower()
        if id(o) in curb_del:
            clipped['deleted'] += 1; continue
        if flat(o) and cat in CLIPC:
            g, P = gpoly(o)
            if g is not None and g.intersects(FB):
                rem = g.difference(FB); kdp = cKDTree(P[:, :2])
                parts = [pp for pp in G.polys(rem, 0.01) if pp.area >= 0.1]   # only real debris (< 0.1 m^2) is deleted
                Ap = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]; cp, *_ = np.linalg.lstsq(Ap, P[:, 2], rcond=None)
                if not parts: clipped['deleted'] += 1; continue
                clipped['clipped'] += 1
                for k_, pp in enumerate(parts):
                    for cpc in G.convex_pieces(pp):
                        xy = np.asarray(cpc.exterior.coords)[:-1]; zz = np.c_[xy, np.ones(len(xy))] @ cp   # plane interpolation of the original polygon, so no steps from nearest-vertex heights
                        o2 = dict(o); o2['id'] = f"{o.get('id')}_mf{k_}_{len(keepo)}"; o2['poly'] = [[float(x), float(y), float(z)] for (x, y), z in zip(xy, zz)]
                        keepo.append(o2)
                continue
        keepo.append(o)
    s['objects'] = keepo + new
    log.update(clip=clipped, fill_m2=round(F.area, 1))
    s.setdefault('fix_log', {})['m_median_fill3_v40'] = dict(strips_fixed=len(fix), fill_m2=round(F.area, 1), clip=clipped, added_road=len(new))
    return finish(a, s, log, t0)


def finish(a, s, log, t0, write_orig=False):
    log['secs'] = round(time.time() - t0, 1)
    if not a.detect_only:
        json.dump(s, open(f'{a.out}/scene.json.new', 'w')); os.replace(f'{a.out}/scene.json.new', f'{a.out}/scene.json')
    json.dump(log, open(f'{a.out}/m_median_fill_log.json', 'w'), indent=1)
    print(json.dumps(dict(key=log['key'], n_strips=log.get('n_strips'), n_fix=log.get('n_fix'), fill=log.get('fill_m2'), status=log.get('status'))))


if __name__ == '__main__':
    main()

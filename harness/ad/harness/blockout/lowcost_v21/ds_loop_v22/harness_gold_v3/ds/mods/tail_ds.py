

if __name__ == '__main__':
    import sys as _bs
    _bs.path.insert(0, (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/g11/input_boundary_0558'))
    import ds_generator_boundary as _ds_boundary
    _ds_boundary.activate()
import sys, os, json, copy, math, time, subprocess
D = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
H = D + '/harness_gold_v3'
for _p in (D + '/g4/code/modules_ds', D + '/g4/g13/mods'):
    if _p not in sys.path:
        sys.path.insert(1, _p)
import numpy as np
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Polygon, Point, LineString
from shapely.ops import unary_union
from _ds_input_policy import default_ds_staging

ST = default_ds_staging()
MAPD = D + '/g4/g12/mods/ground_inputs/map'
GPY = sys.executable

LOST_MAX = 20
NARROW_W, NARROW_FRAC = 1.5, 0.35
SLAB_H, SLAB_FRAC = 1.0, 0.40
HEDGE_ASPECT, HEDGE_LEN = 2.5, 2.5
TRUNK_FAR = 1.5
STEM_R, STEM_N = 0.6, 5
BLD_BUF = 0.2
LAMP_TL_R, LAMP_TL_N = 2.0, 5
FLAT_DZ, FLAT_ROAD = 0.05, 0.6
KERB_DZ, KERB_NONROAD = 0.08, 0.5
LAWN_H, LAWN_N = 0.35, 12
FLOAT_DZ = 0.3
ROUNDS = 4

def J(p):
    return json.load(open(p))

def W(o, p):
    os.makedirs(os.path.dirname(p) or '.', exist_ok=True)
    json.dump(o, open(p, 'w'), separators=(',', ':') if p.endswith('scene.json') else None, indent=None if p.endswith('scene.json') else 1, default=str)

def cat(o):
    return str(o.get('category', '')).lower().strip()

def words(o):
    return set(cat(o).replace('_', ' ').split())

VEGW = {'tree', 'palm', 'shrub', 'bush', 'hedge', 'vegetation', 'plant'}

def is_veg(o):
    return bool(words(o) & VEGW)

def is_lamp(o):
    c = cat(o)
    return 'lamp' in c or 'street light' in c or 'streetlight' in c

def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)

def lidar(key):
    d = np.load(f'{ST}/{key}/materials/points_static_sem.npz')
    xyz, sem = d['xyz'], d['sem']; lab = [str(x) for x in d['seg_classes']]
    return xyz, sem, lab

class Ground:
    def __init__(self, xyz, sem, lab):
        m = np.isin(sem, [lab.index(c) for c in ('road', 'sidewalk', 'terrain') if c in lab])
        self.gp = xyz[m]; self.t = cKDTree(self.gp[:, :2]) if len(self.gp) else None

    def z(self, xy, r=3.0):
        if self.t is None:
            return None
        idx = self.t.query_ball_point(np.asarray(xy, float)[:2], r)
        return float(np.percentile(self.gp[idx, 2], 10)) if idx else None

def part_box(p):
    c = np.asarray(p['center'], float); s = np.abs(np.asarray(p['size'], float)); R = np.asarray(p.get('R', np.eye(3)), float)
    sg = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    v = c + (sg * s) @ R.T
    return v.min(0), v.max(0)

def obj_parts(o):
    ps = [p for p in (o.get('parts') or []) if 'center' in p and 'size' in p]
    if ps:
        return ps
    return [dict(b, shape='box') for b in (o.get('boxes') or []) if b.get('frame', -1) == -1]

def f16_ids(scp, key):
    r = subprocess.run([GPY, H + '/ds/mods/f16_ids_ds.py', scp, key], capture_output=True, text=True)
    ln = [l for l in r.stdout.splitlines() if l.startswith('F16IDS')]
    if not ln:
        raise RuntimeError('f16 detect failed: ' + (r.stderr or '')[-400:])
    return json.loads(ln[-1][6:])

def gate_attrib_revert(key, inp, scene, tmp, cnt, rows, tag):

    base = J(inp); bo = {o.get('id'): o for o in base['objects']}
    ib = f16_ids(inp, key); fb = {(k, i) for k, v in ib.items() for i in v}
    for it in range(2):
        W(scene, tmp); ia = f16_ids(tmp, key)
        new = {(k, i) for k, v in ia.items() for i in v} - fb
        hit = {}
        for k, i in new:
            hit.setdefault(i, []).append(k)
        nrev = 0
        for j, o in enumerate(scene['objects']):
            i = o.get('id')
            if i in hit and not same(bo.get(i), o):
                if i in bo:
                    scene['objects'][j] = copy.deepcopy(bo[i])
                else:
                    scene['objects'][j] = None
                nrev += 1; cnt['rev_gate_f16'] = cnt.get('rev_gate_f16', 0) + 1
                rows.append(dict(id=i, step=tag, reverted=['gate_f16:' + '+'.join(hit[i])]))
        scene['objects'] = [o for o in scene['objects'] if o is not None]
        if not nrev:
            break
    return scene

def gv(key, inp, out):
    import m_veg_clear_ds as V
    t0 = time.time(); raw = os.path.join(out, 'raw')
    if not os.path.exists(os.path.join(raw, 'scene.json')):
        V.run(inp, key, ST, raw)
    old = J(inp); new = J(os.path.join(raw, 'scene.json'))
    L, _gt = V.load_evidence(ST, key)
    xyz = np.asarray(L['xyz'], float); sem = np.asarray(L['sem']); lab = [str(x) for x in L['seg_classes']]
    veg = xyz[sem == lab.index('vegetation')] if 'vegetation' in lab else np.zeros((0, 3))
    G = Ground(xyz, sem, lab)
    oo = {o.get('id'): o for o in old['objects']}; res = copy.deepcopy(new); rows = []
    cnt = dict(changed=0, kept=0, rev_crown_cut=0, rev_narrow=0, rev_thin_slab=0, rev_hedge_balls=0, rev_float=0, reverted=0)
    for i, o in enumerate(new['objects']):
        b = oo.get(o.get('id'))
        if b is None or same(b, o):
            continue
        cnt['changed'] += 1
        pb = [V.Primitive(p) for _, p in V.object_parts(b)]; pa = [V.Primitive(p) for _, p in V.object_parts(o)]
        bad = []
        if pb and pa:

            lo = np.min([p.lo for p in pb], 0) - .1; hi = np.max([p.hi for p in pb], 0) + .1
            v = veg[np.all((veg >= lo) & (veg <= hi), 1)] if len(veg) else veg
            inb = np.zeros(len(v), bool); ina = np.zeros(len(v), bool)
            for p in pb: inb |= p.contains(v) if p.shape != 'cyl' else p.inside(v)
            for p in pa: ina |= p.contains(v) if p.shape != 'cyl' else p.inside(v)
            lost = v[inb & ~ina]; g = G.z(np.mean([p.c for p in pb], 0))
            la = int(((lost[:, 2] - g) > 2.5).sum()) if (g is not None and len(lost)) else 0
            if la >= LOST_MAX:
                bad.append('crown_cut');

            cb = [V.Primitive(p) for _, p in V.object_parts(b) if V.crown(b, p)] or pb
            ca = [V.Primitive(p) for _, p in V.object_parts(o) if V.crown(o, p)] or pa
            ext = lambda ps: (np.max([p.hi for p in ps], 0) - np.min([p.lo for p in ps], 0))
            eb, ea = ext(cb), ext(ca)
            wb, wa = float(max(eb[:2])), float(max(ea[:2]))
            if wa < NARROW_W and wa < NARROW_FRAC * wb:
                bad.append('narrow')
            if ea[2] < SLAB_H and ea[2] < SLAB_FRAC * eb[2]:
                bad.append('thin_slab')

            fb = sorted(eb[:2]); aspect = fb[1] / max(fb[0], 0.1)
            nell_b = sum(p.shape == 'ell' for p in cb); nell_a = sum(p.shape == 'ell' for p in ca)
            if ('hedge' in words(b) or (aspect >= HEDGE_ASPECT and fb[1] >= HEDGE_LEN)) and nell_a >= 2 and nell_a > nell_b:
                bad.append('hedge_balls')

            lob = float(np.min([p.lo[2] for p in pb])); loa = float(np.min([p.lo[2] for p in pa]))
            if g is not None and loa - g > FLOAT_DZ and lob - g <= FLOAT_DZ:
                bad.append('float')
            tb = [V.Primitive(p) for _, p in V.object_parts(b) if not V.crown(b, p)]; ta = [V.Primitive(p) for _, p in V.object_parts(o) if not V.crown(o, p)]
            if ta and tb and ca is not pa and cb is not pb and 'float' not in bad:
                gap_b = float(np.min([p.lo[2] for p in cb])) - float(np.max([p.hi[2] for p in tb]))
                gap_a = float(np.min([p.lo[2] for p in ca])) - float(np.max([p.hi[2] for p in ta]))
                if gap_a > FLOAT_DZ and gap_b <= FLOAT_DZ:
                    bad.append('float')
            rows.append(dict(id=o.get('id'), cat=cat(o), lost_above_2p5=la, w=[round(wb, 2), round(wa, 2)], h=[round(float(eb[2]), 2), round(float(ea[2]), 2)],
                             ell=[nell_b, nell_a], aspect=round(aspect, 2), reverted=bad))
        else:
            rows.append(dict(id=o.get('id'), cat=cat(o), note='no parts', reverted=[]))
        if bad:
            res['objects'][i] = copy.deepcopy(b); cnt['reverted'] += 1
            for k in bad:
                cnt['rev_' + k] += 1
        else:
            cnt['kept'] += 1
    cnt['rev_gate_f16'] = 0
    res = gate_attrib_revert(key, inp, res, os.path.join(out, 'pre_f16.json'), cnt, rows, 'gv')
    cnt['kept'] -= cnt['rev_gate_f16']; cnt['reverted'] += cnt['rev_gate_f16']
    W(res, os.path.join(out, 'scene.json'))
    log = dict(lane='GV', key=key, inp=inp, counts=cnt, objects=rows, secs=round(time.time() - t0, 1),
               raw_log=os.path.join(raw, 'm_veg_clear_log.json'))
    W(log, os.path.join(out, 'tail_log.json'))
    print(json.dumps(dict(key=key, **cnt)))
    return log

def bld_union(scene):
    gs = []
    for o in scene['objects']:
        if 'building' not in cat(o) and 'house' not in cat(o):
            continue
        if o.get('poly'):
            p = o['poly']; p = json.loads(p) if isinstance(p, str) else p
            try:
                g = Polygon([q[:2] for q in p]).buffer(0)
                if g.area > 0.5: gs.append(g)
            except Exception:
                pass
        else:
            for p in obj_parts(o):
                lo, hi = part_box(p)
                if (hi[0] - lo[0]) * (hi[1] - lo[1]) > 0.5:
                    c = np.asarray(p['center'], float); s = np.abs(np.asarray(p['size'], float)); R = np.asarray(p.get('R', np.eye(3)), float)
                    sg = np.array([[-.5, -.5, 0], [.5, -.5, 0], [.5, .5, 0], [-.5, .5, 0]])
                    gs.append(Polygon((c + (sg * s) @ R.T)[:, :2]).buffer(0))
    return unary_union(gs) if gs else None

def trunk_xy(o, V):
    ts = V.trunks(o)
    if not ts:
        return None
    pts = [V.trunk_base_point(t) for t in ts]
    return np.array([np.mean([p.x for p in pts]), np.mean([p.y for p in pts])])

def gs_trunk_filter(key, before, after, L, cnt, rows):
    import _gs_vendor_veg_clear_ds as V
    xyz, sem, lab = L; G = Ground(xyz, sem, lab)
    stem = xyz[sem == lab.index('vegetation')] if 'vegetation' in lab else np.zeros((0, 3))
    st = cKDTree(stem[:, :2]) if len(stem) else None
    BU = bld_union(before);
    if BU is not None: shapely.prepare(BU)
    oo = {o.get('id'): o for o in before['objects']}; res = copy.deepcopy(after)
    for i, o in enumerate(after['objects']):
        b = oo.get(o.get('id'))
        if b is None or same(b, o) or not is_veg(o):
            continue
        cnt['trunk_changed'] += 1
        pb, pa = trunk_xy(b, V), trunk_xy(o, V)
        bad = []; d = None; nst = None
        if pb is not None and pa is not None:
            d = float(np.linalg.norm(pa - pb))
            if d > TRUNK_FAR:
                g = G.z(pa); nst = 0
                if st is not None and g is not None:
                    idx = st.query_ball_point(pa, STEM_R)
                    hh = stem[idx, 2] - g if idx else np.zeros(0)
                    nst = int(((hh > 0.3) & (hh < 3.0)).sum())
                if nst < STEM_N:
                    bad.append('far_no_lidar')
            if BU is not None and BU.buffer(BLD_BUF).covers(Point(*pa)) and not BU.buffer(BLD_BUF).covers(Point(*pb)):
                bad.append('into_building')
        rows.append(dict(id=o.get('id'), step='trunk', move=None if d is None else round(d, 2), stem_pts=nst, reverted=bad))
        if bad:
            res['objects'][i] = copy.deepcopy(b); cnt['trunk_reverted'] += 1
            for k in bad:
                cnt['rev_' + k] += 1
    return res

def gs_sig_filter(key, before, after, rep, L, cnt, rows):
    xyz, sem, lab = L; G = Ground(xyz, sem, lab)
    tl = xyz[sem == lab.index('traffic_light')] if 'traffic_light' in lab else np.zeros((0, 3))
    tt = cKDTree(tl[:, :2]) if len(tl) else None
    bo = {o.get('id'): o for o in before['objects']}
    res = copy.deepcopy(after); ai = {o.get('id'): k for k, o in enumerate(res['objects'])}
    for fx in rep.get('fixed', []):
        sid = fx['support']; cnt['sig_changed'] += 1
        b = bo.get(sid); bad = []
        if b is not None and sid in ai:
            new = res['objects'][ai[sid]]
            nb = [part_box(p) for p in obj_parts(new)]
            ps = obj_parts(b)
            if ps:
                lo_all = np.min([part_box(p)[0] for p in ps], 0)
                g = G.z(np.mean([np.asarray(p['center'], float) for p in ps], 0)); g = lo_all[2] if g is None else g

                pole = min(ps, key=lambda p: part_box(p)[0][2]); pc = np.asarray(pole['center'], float)[:2]
                for p in ps:
                    lo, hi = part_box(p); c = (lo + hi) / 2
                    if hi[2] - g < 3.0 or np.linalg.norm(c[:2] - pc) < 0.5:
                        continue
                    covered = any(np.all(c >= l - 0.5) and np.all(c <= h + 0.5) for l, h in nb)
                    ntl = len(tt.query_ball_point(c[:2], LAMP_TL_R)) if tt is not None else 0
                    if is_lamp(b) and ntl < LAMP_TL_N:
                        bad.append('lamp_as_signal'); break
                    if not covered and ntl < LAMP_TL_N:
                        bad.append('lamp_head_deleted'); break
        rows.append(dict(id=sid, step='sig', was=fx.get('was'), cls=fx.get('cls'), reverted=bad))
        if bad:
            cnt['sig_reverted'] += 1; cnt['rev_' + bad[0]] += 1
            if b is not None:
                res['objects'][ai[sid]] = copy.deepcopy(b)
            elif sid in ai:
                res['objects'][ai[sid]] = None
            for gid in fx.get('absorbed', []):
                if gid in bo and gid not in ai:
                    res['objects'].append(copy.deepcopy(bo[gid]))
    res['objects'] = [o for o in res['objects'] if o is not None]
    return res

def gs(key, inp, out, variant):
    import m_trunk_setback_ds as T
    import m_signal_mast_ds as S
    t0 = time.time(); L = lidar(key)
    _vp = variant.split('_'); do_trunk = _vp[0] in ('trunk', 'trunkB'); do_sig = 'sig' in _vp; tonly = _vp[0] == 'trunkB'
    cnt = dict(trunk_changed=0, trunk_reverted=0, rev_far_no_lidar=0, rev_into_building=0,
               sig_changed=0, sig_reverted=0, rev_lamp_as_signal=0, rev_lamp_head_deleted=0)
    rows = []; cur = J(inp); cp = inp; steps = []
    os.makedirs(out, exist_ok=True)
    if do_trunk:
        tp = os.path.join(out, 'trunk_raw.json')
        if not os.path.exists(tp):
            T.run(cp, key, tp, False, tonly)
        if os.path.exists(tp):
            cur = gs_trunk_filter(key, cur, J(tp), L, cnt, rows)
        cp = os.path.join(out, 'after_trunk.json'); W(cur, cp); steps.append('m_trunk_setback' + (' --trunk_only' if tonly else ''))
    if do_sig:
        sp = os.path.join(out, 'sig_raw.json')
        if not os.path.exists(sp + '.report.json'):
            S.run(cp, key, sp, False)
        rep = J(sp + '.report.json')
        if os.path.exists(sp):
            cur = gs_sig_filter(key, cur, J(sp), rep, L, cnt, rows)
        steps.append('m_signal_mast')
    cnt['rev_gate_f16'] = 0
    if do_trunk or do_sig:
        cur = gate_attrib_revert(key, inp, cur, os.path.join(out, 'pre_f16.json'), cnt, rows, 'gs')
    W(cur, os.path.join(out, 'scene.json'))
    base = J(inp); bo = {o.get('id'): o for o in base['objects']}
    nchg = sum(1 for o in cur['objects'] if not same(bo.get(o.get('id')), o)) + len(set(bo) - {o.get('id') for o in cur['objects']})
    log = dict(lane='GS', key=key, variant=variant, steps=steps, counts=cnt, objects_changed_final=nchg, objects=rows, secs=round(time.time() - t0, 1))
    W(log, os.path.join(out, 'tail_log.json'))
    print(json.dumps(dict(key=key, variant=variant, final=nchg, **cnt)))
    return log

def gr4build(key, inp, raw, excl):
    import m_raised_island_ds as RI
    RI._gr4_main(['--in', inp, '--key', key, '--out', raw, '--exclude=' + excl])

def selfcheck(key, inp, scp, logp):

    r = subprocess.run([GPY, H + '/ds/mods/gr4_selfcheck_ds.py', key, inp, scp, logp], capture_output=True, text=True, cwd=H + '/gate/C7')
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return dict(error=(r.stderr or '')[-800:], exclude='')

def island_geoms(scene, prefix_cats, rows):

    grp = {}
    for o in scene['objects']:
        oid = str(o.get('id', ''))
        if oid.startswith('gr4_') and o.get('kind') == 'stuff' and o.get('poly') and cat(o) in prefix_cats:
            p = o['poly']; p = json.loads(p) if isinstance(p, str) else p
            g = Polygon([q[:2] for q in p]).buffer(0)
            grp.setdefault(str(o.get('surface_group', oid)).replace('_top', ''), []).append(g)
    out = [None] * len(rows)
    if not rows:
        return out
    for gs_ in grp.values():
        u = unary_union(gs_)
        j = int(np.argmin([math.hypot(u.centroid.x - r['at'][0], u.centroid.y - r['at'][1]) for r in rows]))
        out[j] = u if out[j] is None else unary_union([out[j], u])
    return out

def lidar_step(h, L, G):
    xyz, sem, lab = L
    ids = {c: lab.index(c) for c in lab}
    x0, y0, x1, y1 = h.bounds
    m = (xyz[:, 0] > x0 - 2) & (xyz[:, 0] < x1 + 2) & (xyz[:, 1] > y0 - 2) & (xyz[:, 1] < y1 + 2)
    P = xyz[m]; S = sem[m]
    gl = np.isin(S, [ids[c] for c in ('road', 'sidewalk', 'terrain', 'vegetation') if c in ids])
    inner = h.buffer(-0.3)
    if inner.is_empty:
        inner = h
    ring = h.buffer(1.0).difference(h.buffer(0.2))
    ii = shapely.contains_xy(inner, P[:, 0], P[:, 1])
    oo = shapely.contains_xy(ring, P[:, 0], P[:, 1]) & (S == ids.get('road', -1))
    if ii.sum() < 10 or oo.sum() < 10:
        return None
    Si = S[ii & gl]
    zi = float(np.percentile(P[ii & np.isin(S, [ids[c] for c in ('road', 'sidewalk', 'terrain') if c in ids]), 2], 30)) if (ii & np.isin(S, [ids[c] for c in ('road', 'sidewalk', 'terrain') if c in ids])).sum() >= 5 else float('nan')
    zo = float(np.percentile(P[oo, 2], 30))
    road = float(np.mean(Si == ids.get('road', -1))) if len(Si) else 1.0
    zr = zo
    veg = P[ii & (S == ids.get('vegetation', -1))]
    nveg = int(((veg[:, 2] - zr) > 0.1).sum()) if len(veg) else 0
    return dict(dz=zi - zo, road_frac=road, nonroad_frac=1.0 - road, n_in=int(ii.sum()), veg_den=nveg / max(h.area, 1.0))

def island_detect(key, scene, Lg, L, G):

    built = Lg.get('built', []); rep = Lg.get('repaved', [])
    excl, rows = [], []
    for r, h in zip(built, island_geoms(scene, ('curb', 'terrain', 'sidewalk'), built)):
        if h is None or h.is_empty:
            continue
        m = lidar_step(h, L, G)
        if m is None:
            continue
        flat = np.isfinite(m['dz']) and m['dz'] < FLAT_DZ and m['road_frac'] >= FLAT_ROAD and m['veg_den'] < 0.5
        rows.append(dict(kind='island', at=r['at'], decision=r.get('decision'), **{k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}, flat_paint=bool(flat)))
        if flat:
            excl.append(('flat_paint', f"{r['at'][0]}:{r['at'][1]}"))
    for r, h in zip(rep, island_geoms(scene, ('road',), rep)):
        if h is None or h.is_empty:
            continue
        m = lidar_step(h, L, G)
        if m is None:
            continue
        kerb = (np.isfinite(m['dz']) and m['dz'] >= KERB_DZ) or m['nonroad_frac'] >= KERB_NONROAD
        rows.append(dict(kind='repave', at=r['at'], **{k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}, kerb_flattened=bool(kerb)))
        if kerb:
            excl.append(('kerb_flattened', f"{r['at'][0]}:{r['at'][1]}"))
    return excl, rows

def shrub_filter(base, scene, L, G, cnt, rows):

    xyz, sem, lab = L
    veg = xyz[sem == lab.index('vegetation')] if 'vegetation' in lab else np.zeros((0, 3))
    vt = cKDTree(veg[:, :2]) if len(veg) else None
    others = []
    for o in scene['objects']:
        if str(o.get('id', '')).startswith('gr4_') or o.get('kind') == 'stuff' or o.get('poly'):
            continue

        if o.get('parts'):
            for p in obj_parts(o):
                lo, hi = part_box(p); others.append((lo, hi, o.get('id'), cat(o)))
        for bx in (o.get('boxes') or []):
            if 'center' in bx and 'size' in bx and (not o.get('parts') or bx.get('frame', -1) != -1):
                lo, hi = part_box(bx); others.append((lo, hi, o.get('id'), cat(o)))
    keep = []
    for o in scene['objects']:
        if not str(o.get('id', '')).startswith('gr4_shrub'):
            keep.append(o); continue
        cnt['shrubs_built'] += 1
        b = o['boxes'][0]; lo, hi = part_box(b); c = np.asarray(b['center'], float); s = np.abs(np.asarray(b['size'], float))
        bad = []

        n = 0
        if vt is not None:
            idx = vt.query_ball_point(c[:2], 0.5 * max(s[0], s[1]))
            if idx:
                V_ = veg[idx]; ell = ((V_[:, 0] - c[0]) / (s[0] / 2)) ** 2 + ((V_[:, 1] - c[1]) / (s[1] / 2)) ** 2 <= 1.0
                n = int(((V_[ell, 2] - lo[2]) > LAWN_H + 0.1).sum())
        if n < LAWN_N:
            bad.append('lawn')
        hit = [oid for (l, h, oid, oc) in others if np.all(hi > l) and np.all(lo < h)]
        if hit:
            bad.append('clip')
        rows.append(dict(id=o.get('id'), tall_veg=n, clip=hit[:5], removed=bad))
        if bad:
            cnt['shrubs_removed'] += 1
            for k in bad:
                cnt['rev_shrub_' + k] += 1
        else:
            keep.append(o)
    scene['objects'] = keep
    return scene

def gr4(key, inp, out):
    t0 = time.time(); L = lidar(key); G = Ground(*L)
    cnt = dict(rounds=0, islands_built=0, repaved=0, excl_selfcheck=0, rev_flat_paint=0, rev_kerb_flattened=0,
               shrubs_built=0, shrubs_removed=0, rev_shrub_lawn=0, rev_shrub_clip=0)
    EX = []; hist = []; raw = None
    for rnd in range(1, ROUNDS + 1):
        raw = os.path.join(out, f'raw_r{rnd}')
        if not os.path.exists(os.path.join(raw, 'm_raised_island_log.json')):
            r = subprocess.run([GPY, os.path.abspath(__file__), 'gr4build', key, inp, raw, ','.join(EX)], capture_output=True, text=True)
            open(os.path.join(out, f'build_r{rnd}.log'), 'w').write(r.stdout[-4000:] + '\n' + r.stderr[-4000:])
            if r.returncode:
                raise RuntimeError('m_raised_island failed: ' + r.stderr[-500:])
        cnt['rounds'] = rnd
        Lg = J(os.path.join(raw, 'm_raised_island_log.json'))
        n = len(Lg.get('built', [])) + len(Lg.get('repaved', []))
        if not n:
            hist.append(dict(round=rnd, built=0)); raw = None; break
        sc = selfcheck(key, inp, os.path.join(raw, 'scene.json'), os.path.join(raw, 'm_raised_island_log.json'))
        exs = [e for e in (sc.get('exclude') or '').split(',') if e]
        det, drows = island_detect(key, J(os.path.join(raw, 'scene.json')), Lg, L, G)
        hist.append(dict(round=rnd, built=len(Lg.get('built', [])), repaved=len(Lg.get('repaved', [])), selfcheck=sc, detector=drows, det_exclude=det))
        newx = [e for e in exs if e not in EX] + [e for _, e in det if e not in EX and e not in exs]
        cnt['excl_selfcheck'] += len([e for e in exs if e not in EX])
        for k, e in det:
            if e not in EX and e not in exs:
                cnt['rev_' + k] += 1
        if not newx:
            break
        EX += newx
        if rnd == ROUNDS:
            hist.append(dict(note='unresolved after %d rounds' % ROUNDS)); raw = 'UNRESOLVED'
    res = dict(lane='GR4', key=key, inp=inp, exclude=EX, rounds=hist, counts=cnt)
    if raw is None or raw == 'UNRESOLVED':
        res['result'] = 'no_island' if raw is None else 'unresolved'
        W(res, os.path.join(out, 'tail_log.json')); print(json.dumps(dict(key=key, result=res['result'], **cnt))); return res
    Lg = J(os.path.join(raw, 'm_raised_island_log.json'))
    cnt['islands_built'] = len(Lg.get('built', [])); cnt['repaved'] = len(Lg.get('repaved', []))
    s = J(os.path.join(raw, 'scene.json')); base = J(inp); srows = []
    s = shrub_filter(base, s, L, G, cnt, srows)
    import m_raised_island_ds as _RI
    import m_ground_carry_ds as GC_
    clog = GC_.carry(s, base); W(clog, os.path.join(out, 'm_ground_carry_log.json'))
    import m_ground_reland as RL_
    s, rlog = RL_.fix(s, dict(key=key, ref=base)); W(rlog, os.path.join(out, 'm_ground_reland_log.json'))
    W(s, os.path.join(out, 'scene.json'))
    res.update(result='built', shrubs=srows, secs=round(time.time() - t0, 1))
    W(res, os.path.join(out, 'tail_log.json'))
    print(json.dumps(dict(key=key, result='built', **cnt)))
    return res

if __name__ == '__main__':
    a = sys.argv[1:]
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    if a[0] == 'gv':
        gv(a[1], a[2], a[3])
    elif a[0] == 'gs':
        v = a[a.index('--variant') + 1] if '--variant' in a else 'trunk_sig'
        gs(a[1], a[2], a[3], v)
    elif a[0] == 'gr4':
        gr4(a[1], a[2], a[3])
    elif a[0] == 'gr4build':
        gr4build(a[1], a[2], a[3], a[4] if len(a) > 4 else '')

import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
# r1b37.py MODE OUT.json KEY [KEY...] : R1b "a solid sits right in front of the lens but the camera is not inside it" (d34 S_block, 21 clusters W351 does not reach).
#  per window frame (every 5th = 3 per s): ray-cast 80x60 rays into (a) the scene's solid parts (boxes; cyl/ell as their box) and (b) the
#  sensor reference mesh mesh_crop.npz (MoGe-2 depth scaled to the MPS semidense GT points, GT poses, TSDF fused).
#  wrong-block pixel: scene depth < NEAR (.6 m) and reference mesh depth > scene depth + GAP (.5 m) (the photo sees open space behind).
#  a frame is hit when wrong-block pixels >= FRAC (.25) of the image; hits within 1 s merge into a run; a run needs >= 2 frames.
#  the object owning most wrong-block pixels is reported. camera-inside frames (W351's job) are not counted.
#  MODE ds: e18w windows (or BASE env: a dir with WIN/scene.json overrides); MODE gold: pp10 gold help teacher cell.
import json, sys, os, glob, numpy as np, open3d as o3d
GOLD_HELP_CELL = os.environ.get('V2B_GOLD_HELP_CELL', '')   # exact p27/row.json key of the expert gold-help cell (optional)
MODEL_CELLS = ('gold help DeepSeek',)                          # model cells that share the 'gold help' prefix
def gold_help_cell(cells):
    """value of the expert gold-help cell: the key GOLD_HELP_CELL if set, else the only 'gold help <name>' key that is not
    a model cell; zero or several candidates stop the run"""
    if GOLD_HELP_CELL:
        if GOLD_HELP_CELL not in cells: raise SystemExit(f'gold-help cell {GOLD_HELP_CELL!r} not in row ({sorted(cells)})')
        return cells[GOLD_HELP_CELL]
    m = [c for c in cells if c.startswith('gold help ') and c not in MODEL_CELLS]
    if len(m) != 1: raise SystemExit(f'expected exactly one gold-help cell, found {m}; set V2B_GOLD_HELP_CELL')
    return cells[m[0]]
mode, out = sys.argv[1:3]; keys = sys.argv[3:]
NEAR = float(os.environ.get('R1B_NEAR', '.6')); GAP = float(os.environ.get('R1B_GAP', '.5')); FRAC = float(os.environ.get('R1B_FRAC', '.25'))
H = (V2B_HV); WK = (V2B_PROJ + '/data/indoor_v30/nymeria_work')
NOSOLID = {'floor', 'ceiling', 'rug', 'ground', 'carpet', 'window', 'curtain', 'picture', 'mirror', 'clock', 'display', 'tv', 'screen', 'human_forearm', 'human_hand',
           'phone', 'person', 'lamp', 'foundation', 'terrain', 'sidewalk', 'plant', 'potted_plant', 'tree', 'shrub', 'door'}
BOXF = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
CORN = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
def wins(key):
    ws = sorted(glob.glob(f'{H}/e18w/{key}_*_*/scene.json'), key=lambda p: int(p.split('/')[-2].rsplit('_', 2)[1]))
    out = []
    for w in ws:
        win = w.split('/')[-2]
        if not win.rsplit('_', 2)[1].isdigit(): continue
        if mode == 'gold':
            try: out.append((win, gold_help_cell(json.load(open(f'{H}/help9/pp10/{win}/p27/row.json'))['cells'])))
            except Exception: pass
        else:
            b = os.environ.get('BASE'); out.append((win, f'{b}/{win}/scene.json' if b and os.path.exists(f'{b}/{win}/scene.json') else w))
    return out
res = []
for key in keys:
    M = np.load(f'{WK}/segs/{key}/mesh_crop.npz') if os.path.exists(f'{WK}/segs/{key}/mesh_crop.npz') else None
    if M is None: print('nomesh', key); continue
    rm = o3d.t.geometry.RaycastingScene(); rm.add_triangles(o3d.core.Tensor(M['V'].astype(np.float32)), o3d.core.Tensor(M['F'].astype(np.uint32)))
    hits = []
    for win, sp in wins(key):
        s = json.load(open(sp)); rs = o3d.t.geometry.RaycastingScene(); gid = []; boxes = []
        FC = [f'{x}/{key}.json' for x in os.environ.get('FCDIRS', '').split(':') if x and os.path.exists(f'{x}/{key}.json')]
        if mode == 'ds' and FC:   # static objects from the latest fixed final_class (d35 W351), people/dynamic from the window
            st = [o for o in json.load(open(FC[0]))['objects'] if o.get('kind') not in ('human', 'dynamic')]
            s['objects'] = st + [o for o in s['objects'] if o.get('kind') in ('human', 'dynamic')]
        for o in s['objects']:
            cat = str(o.get('category')).split('__#')[0]
            if o.get('kind') in ('human', 'dynamic') or cat in NOSOLID or o.get('wearer'): continue
            for p in o.get('parts') or []:
                if 'center' not in p or 'size' not in p: continue
                R = np.array(p.get('R', np.eye(3))); V = (CORN * np.array(p['size'])) @ R.T + np.array(p['center'])
                rs.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(BOXF.astype(np.uint32))); gid.append(o['id']); boxes.append((R, np.array(p['center']), np.array(p['size']) / 2))
        if not gid: continue
        for fr in s['frames'][::5]:
            T = np.array(fr['c2w']); K = np.array(fr['K']); c = T[:3, 3]
            if any(np.all(np.abs((c - bc) @ R) < h - .02) for R, bc, h in boxes): continue
            u, v = np.meshgrid((np.arange(80) + .5) * 8, (np.arange(60) + .5) * 8)
            d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3); dn = d / np.linalg.norm(d, axis=1, keepdims=True)
            dw = dn @ T[:3, :3].T; rays = o3d.core.Tensor(np.hstack([np.repeat(c[None], len(dw), 0), dw]).astype(np.float32))
            a = rs.cast_rays(rays); b = rm.cast_rays(rays)
            ds = a['t_hit'].numpy(); dm = b['t_hit'].numpy(); g = a['geometry_ids'].numpy()
            wrong = (ds < NEAR) & np.isfinite(dm) & (dm > ds + GAP)
            fr_ = wrong.mean()
            if fr_ >= FRAC:
                ids, cn = np.unique(g[wrong], return_counts=True); top = gid[int(ids[np.argmax(cn)])]
                hits.append(dict(win=win, t=round(fr['t'], 2), frac=round(float(fr_), 2), id=top, near=round(float(np.median(ds[wrong])), 2), ref=round(float(np.median(dm[wrong])), 2)))
    # runs
    hits.sort(key=lambda h: h['t']); runs = []
    for h in hits:
        if runs and h['t'] - runs[-1]['t1'] <= 1.0 and h['id'] == runs[-1]['id']: runs[-1]['t1'] = h['t']; runs[-1]['n'] += 1; runs[-1]['frac'] = max(runs[-1]['frac'], h['frac'])
        else: runs.append(dict(key=key, id=h['id'], win=h['win'], t0=h['t'], t1=h['t'], n=1, frac=h['frac'], near=h['near'], ref=h['ref']))
    runs = [r for r in runs if r['n'] >= 2]; res += runs; print(key, 'runs', len(runs), flush=True)
json.dump(res, open(out, 'w'), indent=0)

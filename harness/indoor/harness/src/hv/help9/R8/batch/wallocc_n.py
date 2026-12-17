import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_HV = _v2b_os.environ["V2B_HV"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
# wallocc_n.py = d40/wallocc40.py (W391, logic unchanged) with the ds scene from env WO_SCENE and the R1b runs from env WO_RUNS (R8 batch).
# wallocc39.py KEY OUT.json : W391 lens-blocked check for R1b wall runs. For every strict R1b run frame of a wall, take the wrong rays (solid < .6 m, sensor
#  mesh >= .5 m further) that hit this wall and measure the PHOTO in those 8x8 cells: sharpness (mean |Laplacian| on gray), edge density (Canny),
#  brightness, colour std. A lens covered by hair / a hand / a wall right in front gives dark or blurry, texture-less cells -> the photo agrees "something
#  is close", so the reference mesh behind the wall should not be trusted there.
import json, sys, os, glob, numpy as np, open3d as o3d, cv2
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
key, out = sys.argv[1:3]; MODE = sys.argv[3] if len(sys.argv) > 3 else 'ds'   # gold: scene = pp10 gold help teacher cell of the run window, runs = d37 r1b/gold_KEY.json
WK = (V2B_PROJ + '/data/indoor_v30/nymeria_work'); H9 = (V2B_HV + '/help9')
WALL = {'wall', 'railing', 'partition', 'half_wall', 'column', 'pier', 'stairs', 'staircase', 'glass', 'shower_glass'}
NOSOLID = {'floor', 'ceiling', 'rug', 'ground', 'carpet', 'window', 'curtain', 'picture', 'mirror', 'clock', 'display', 'tv', 'screen', 'human_forearm', 'human_hand',
           'phone', 'person', 'lamp', 'foundation', 'terrain', 'sidewalk', 'plant', 'potted_plant', 'tree', 'shrub', 'door'}
BOXF = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
CORN = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])
s = json.load(open(os.environ["WO_SCENE"])) if MODE == "ds" else None
runs = [r for r in json.load(open(os.environ["WO_RUNS"] if MODE == "ds" else f'{H9}/d37/r1b/gold_{key}.json')) if r['key'] == key and r['frac'] >= .4 and r['ref'] - r['near'] >= 1.0 and r['n'] >= 3]
frames = {}
for w in glob.glob(f'{os.environ["V2B_HV"]}/e18w/{key}_*_*/scene.json'):
    if not w.split('/')[-2].rsplit('_', 2)[1].isdigit(): continue
    for f in json.load(open(w))['frames']: frames[round(f['t'], 2)] = f
FT = np.array(sorted(frames))
M = np.load(f'{WK}/segs/{key}/mesh_crop.npz'); rm = o3d.t.geometry.RaycastingScene(); rm.add_triangles(o3d.core.Tensor(M['V'].astype(np.float32)), o3d.core.Tensor(M['F'].astype(np.uint32)))
def build(s):
    allp = []
    for o in s['objects']:
        cat = str(o.get('category')).split('__#')[0]
        if o.get('kind') in ('human', 'dynamic') or cat in NOSOLID or o.get('wearer'): continue
        for i, p in enumerate(o.get('parts') or []):
            if 'center' in p and 'size' in p: allp.append((o['id'], cat, p))
    rs = o3d.t.geometry.RaycastingScene()
    for _, _, p in allp:
        R = np.array(p.get('R', np.eye(3))); V = (CORN * np.array(p['size'])) @ R.T + np.array(p['center'])
        rs.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(BOXF.astype(np.uint32)))
    return s, allp, rs
CACHE = {}
def scene_for(r):
    k = 'ds' if MODE == 'ds' else r['win']
    if k not in CACHE:
        CACHE[k] = build(s if MODE == 'ds' else json.load(open(gold_help_cell(json.load(open(f"{H9}/pp10/{r['win']}/p27/row.json"))['cells']))))
    return CACHE[k]
def photo_feats(img, cells):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (3, 3), 0), cv2.CV_32F))
    ed = cv2.Canny(img, 60, 150) > 0; hsv = img.astype(np.float32)
    m = np.zeros((60, 80), bool); m.flat[cells] = True; mm = cv2.resize(m.astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST) > 0
    def f(mask): return dict(lap=float(lap[mask].mean()), edge=float(ed[mask].mean()), bright=float(g[mask].mean()), cstd=float(hsv[mask].std(0).mean()))
    return f(mm), f(np.ones_like(mm))
res = []
for r in runs:
    sc, allp, rs = scene_for(r)
    o = next((x for x in sc['objects'] if x['id'] == r['id']), None)
    if o is None: continue
    cat = str(o.get('category')).split('__#')[0]
    iswall = cat in WALL or any(w in cat for w in ('wall', 'shell', 'pier', 'glass', 'jamb')) or any(w in r['id'] for w in ('wall', 'pier', 'jamb', 'cheek', 'return', 'closure'))
    for t in FT[(FT >= r['t0'] - .01) & (FT <= r['t1'] + .01)]:
        fr = frames[t]; T = np.array(json.loads(fr['c2w']) if isinstance(fr['c2w'], str) else fr['c2w']); K = np.array(fr['K']); c = T[:3, 3]
        u, v = np.meshgrid((np.arange(80) + .5) * 8, (np.arange(60) + .5) * 8)
        d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3); d /= np.linalg.norm(d, axis=1, keepdims=True)
        dw = d @ T[:3, :3].T; rays = o3d.core.Tensor(np.hstack([np.repeat(c[None], len(dw), 0), dw]).astype(np.float32))
        a = rs.cast_rays(rays); ds = a['t_hit'].numpy(); gid = a['geometry_ids'].numpy(); dm = rm.cast_rays(rays)['t_hit'].numpy()
        wr = (ds < .6) & np.isfinite(dm) & (dm > ds + .5)
        mine = np.array([wr[j] and allp[int(gid[j])][0] == r['id'] for j in range(len(wr))])
        cells = np.nonzero(mine)[0]
        if len(cells) < 20: continue
        img = cv2.imread(fr['image'])
        if img is None: continue
        fm, fa = photo_feats(img, cells)
        res.append(dict(key=key, id=r['id'], wall=bool(iswall), t=float(t), n=int(len(cells)), image=fr['image'], m=fm, a=fa))
json.dump(res, open(out, 'w'), indent=0); print(len(res), 'frames')

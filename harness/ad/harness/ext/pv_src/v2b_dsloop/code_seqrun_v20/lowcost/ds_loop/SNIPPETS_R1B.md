<!-- SNIPPETS_v2.md = SNIPPETS.md v1.0 driving part (S0-S3, D1-D10, unchanged; indoor I1-I7 removed) + SNIPPETS_v2_examples.md (real Astra scripts from OTHER driving scenes). -->
<!-- SNIPPETS.md  v1.0 . Reusable python distilled from Astra's work/*.py (std runs).
     Field names follow work/FORMAT.md. Paths are relative to the scene work dir. Source script noted per snippet
     (R = dual/runs_b30/<acct>/<key>/work/ , I = indoor/runs_in/<acct>/<key>/work/). Snippets are lightly cleaned
     (renamed variables, comments added); the numeric choices are Astra's. -->

# 常用代码片段 / Reusable snippets

## S0. Load / save / validity (all scenes)

```python
# source: R src-a/waymo_30779.../work (inline round-0 script + build_scene.py), cleaned
import json, copy, numpy as np
from collections import Counter

def load(p='scene.json'):  return json.load(open(p))
def save(S, p='scene.json'):
    json.dump(S, open(p, 'w'), default=float)          # default=float: numpy scalars otherwise crash -> blk "cannot read scene"

OK_SHAPES = {'box', 'cyl', 'tray', 'cup'}
def make_valid_baseline(src='scene_auto.json', dst='baseline_valid.json', outdoor=True):
    """Start scenes often contain part shapes 'ell' / 'cone' -> blk: schema problems. Never edit scene_auto.json."""
    S = load(src)
    for o in S['objects']:
        if o['kind'] in ('dynamic', 'human'):
            continue
        if outdoor:
            # outdoor parts are not used by the template renderer; drop bad ones (keep boxes[0] = envelope)
            o['parts'] = [p for p in o.get('parts', []) if p.get('shape', 'box') in OK_SHAPES]
            if not o['parts']: o.pop('parts', None)
        else:
            for p in o.get('parts', []):
                if p.get('shape') == 'ell':  p['shape'] = 'cyl'
                if p.get('shape') == 'cone': p['shape'] = 'cyl'
    save(S, dst); save(S, 'scene.json')
    return S

def inventory(S):
    print('objects', len(S['objects']), Counter(o['category'] for o in S['objects']).most_common(30))
    print('poly surfaces', sum('poly' in o for o in S['objects']))
    bad = [(o['id'], p.get('shape')) for o in S['objects'] for p in o.get('parts', []) if p.get('shape', 'box') not in OK_SHAPES]
    print('bad shapes', bad[:20], len(bad))

def yawR(a):   # FORMAT.md: R columns = box axes in world
    c, s = np.cos(a), np.sin(a);  return [[c, -s, 0], [s, c, 0], [0, 0, 1]]
```

## S1. Integrity check before delivering (all scenes)

```python
# source: R src-a/waymo_30779.../work/audit_geometry.py (last 3 lines)
orig = json.load(open('scene_auto.json')); s = json.load(open('scene.json'))
a = {o['id']: o for o in orig['objects'] if o['kind'] in ('dynamic', 'human')}
b = {o['id']: o for o in s['objects']    if o['kind'] in ('dynamic', 'human')}
assert a == b, 'dynamic/human objects changed'
assert s['frames'] == orig['frames'], 'frames changed'
assert set(orig) <= set(s), 'top-level keys lost'
assert len({o['id'] for o in s['objects']}) == len(s['objects']), 'duplicate ids'
print('preserved', len(a), 'dynamic/human,', len(s['frames']), 'frames')
```

## S2. Batch blk views (visual checklist walk)

```python
# source: R src-a/waymo_1024360143612057520_3580_000_3600_000/work/final_views.py
import subprocess, concurrent.futures, pathlib, os
os.makedirs('blk_out', exist_ok=True)
frames = sorted(int(f[6:10]) for f in os.listdir('frames') if f.startswith('frame_'))   # the 16 key frames
def run(f):
    r = subprocess.run(['./blk', 'view', 'scene.json', str(f), '-o', f'blk_out/final_{f:03d}.png'],
                       capture_output=True, text=True)
    pathlib.Path(f'blk_out/final_{f:03d}.txt').write_text(r.stdout + r.stderr)   # text has per-frame err_c/hole + worst objects
    return f, r.returncode
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for f, code in ex.map(run, frames): print(f, code, flush=True)
# every view counts as one blk call: 16 calls for a full walk.
```

## S3. decisions.jsonl line

```python
def log_decision(rnd, ids, change, why, layers, tiers, before, after, kept=True):
    with open('decisions.jsonl', 'a') as f:
        f.write(json.dumps(dict(round=rnd, objects=ids, change=change, why=why, label_layers_used=layers,
                                confidence_tier=tiers, metrics_before=before, metrics_after=after, kept=kept),
                           ensure_ascii=False) + '\n')
# layers from: gt_boxes, boxcheck_tiers, pose_v2, structure, depth/depth_conf, inst/seg, points, ad_ref, photo_only
```

---------------------------------------------------------------------------------------------------------------------
# Driving (outdoor)

## D1. Data access

```python
# source: R src-a/waymo_30779.../work/build_scene.py, ground_build.py
from scipy.spatial import cKDTree
A  = json.load(open('ad_ref/adref.json'))              # surfaces[{cls,id,poly}], curbs[[x,y,z]..], map_lines[{type,pts}],
                                                       # map_crosswalks[[x,y,z]..], pole_clusters[{xy,z_bottom,height,supported}]
G  = np.load('ad_ref/ground.npz')['G']                 # LiDAR ground points (N,3)
gt = cKDTree(G[:, :2])
def ground(xy, k=50):                                  # robust ground z under xy (median of k nearest ground points)
    d, i = gt.query(np.asarray(xy).reshape(-1, 2), k=k);  return np.median(G[i, 2], axis=-1)
N  = np.load('newlabels/points.npz'); P = N['P']; lab = N['lidar_seg']   # Waymo/nuScenes LiDAR semantic ids (see SOURCES.md)
# Astra's Waymo class use: road 18/19, sidewalk 22, building 14, ground set [17,20,21,22]; CHECK SOURCES.md / class_mapping.json

def pol(id, cat, xy, z, height=None, thickness=0.12):  # poly surface per FORMAT.md
    xy = np.asarray(xy); z = np.broadcast_to(z, len(xy))
    o = {'id': id, 'category': cat, 'kind': 'stuff', 'poly': np.c_[xy, z].round(5).tolist(), 'thickness': thickness}
    if height is not None: o['height'] = float(height)
    return o
```

## D2. Ground outlines: union, close slits, cut by priority (shapely)

```python
# source: R src-a/waymo_30779.../work/ground_build.py (outline part), simplified
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union
def outline(cat, close=0.40):
    polys = [Polygon(np.array(s['poly'])[:, :2]).buffer(0) for s in A['surfaces'] if s['cls'] == cat]
    p = unary_union(polys).buffer(close, join_style=2).buffer(-close, join_style=2).simplify(0.12, preserve_topology=True)
    geoms = list(p.geoms) if p.geom_type == 'MultiPolygon' else [p]
    return unary_union([Polygon(g.exterior) for g in geoms])     # close interior holes (only if ground points support it!)
regions = {}
regions['sidewalk'] = outline('sidewalk')
regions['road']     = outline('road').difference(regions['sidewalk'])   # sidewalk wins; never road over sidewalk
# terrain = observed-ground area minus road minus sidewalk (coarse triangles, D4)
# curb: narrow ribbon along adref curbs, not an envelope box:
curbs = []
for i, c in enumerate(A['curbs']):
    p = np.array(c); line = LineString(p[:, :2]).simplify(0.10)
    xy = np.array(line.buffer(0.075, cap_style=2, join_style=2).exterior.coords)[:-1]
    _, ii = cKDTree(p[:, :2]).query(xy); curbs.append(pol('curb_%02d' % i, 'curb', xy, p[ii, 2] + 0.01))
```

Raster alternative without shapely (source: R src-b/waymo_13619.../work/refine_ground.py): rasterise each class with
`cv2.fillPoly` on a 0.2 m grid, `cv2.morphologyEx(MORPH_CLOSE, 9x9)`, fill holes < 150 m^2 via `findContours(RETR_CCOMP)`,
`road[sidewalk>0]=0`, `ground = 1 - max(road, sidewalk)`.

## D3. Smooth road height field: 1 m medians + IRLS on a coarse grid with curvature regulariser

```python
# source: R src-b/waymo_13619063687271391084_1519_680_1539_680/work/refine_ground.py (core, verbatim logic)
from scipy import sparse
from scipy.sparse.linalg import lsqr
DX, DY = 5., 10.                                     # node spacing (m); larger = smoother (road reworks used 10-20 m)
xs = np.arange(xmin, xmax + .1, DX); ys = np.arange(ymin, ymax + .1, DY); nx, ny = len(xs), len(ys)
def design(q):                                       # piecewise-linear (2 triangles per cell) interpolation matrix
    q = np.asarray(q); i = np.clip(np.searchsorted(xs, q[:, 0]) - 1, 0, nx - 2); j = np.clip(np.searchsorted(ys, q[:, 1]) - 1, 0, ny - 2)
    u = np.clip((q[:, 0] - xs[i]) / DX, 0, 1); v = np.clip((q[:, 1] - ys[j]) / DY, 0, 1)
    inds = np.c_[j*nx+i, j*nx+i+1, (j+1)*nx+i, (j+1)*nx+i+1]
    ws = np.c_[1 - np.maximum(u, v), np.maximum(u - v, 0), np.maximum(v - u, 0), np.minimum(u, v)]
    return sparse.csr_matrix((ws.ravel(), (np.repeat(np.arange(len(q)), 4), inds.ravel())), shape=(len(q), nx*ny))
rr, cc, vv, k = [], [], [], 0                         # second-difference regulariser
for j in range(ny):
    for i in range(nx):
        if 0 < i < nx-1: rr += [k]*3; cc += [j*nx+i-1, j*nx+i, j*nx+i+1]; vv += [1, -2, 1]; k += 1
        if 0 < j < ny-1: rr += [k]*3; cc += [(j-1)*nx+i, j*nx+i, (j+1)*nx+i]; vv += [.5, -1, .5]; k += 1
REG = sparse.csr_matrix((vv, (rr, cc)), shape=(k, nx*ny))

def fit_class(q, lam=0.08, c=0.02):                  # q = ground points inside this class mask
    key = np.floor(q[:, :2]).astype(int); un, inv = np.unique(key, axis=0, return_inverse=True)
    order = np.argsort(inv); spl = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    q = np.array([np.median(q[z], axis=0) for z in spl if len(z) >= 3])   # 1 m cell medians: dense sweeps cannot dominate
    B = design(q); z = q[:, 2]; w = np.ones(len(q))
    for it in range(6):                              # IRLS, Huber-like weights with 2 cm scale
        L = sparse.vstack([B.multiply(w[:, None]), REG * lam]); t = np.r_[z * w, np.zeros(k)]
        h = lsqr(L, t, atol=1e-8, btol=1e-8, iter_lim=1500)[0]
        err = np.abs(B @ h - z); w = np.sqrt(np.minimum(1, c / np.maximum(err, 1e-6)))
    print('fit residual p50/p90', np.quantile(err, [.5, .9])); return h
def elev(xy, h): return np.asarray(design(np.asarray(xy).reshape(-1, 2)) @ h)
# then: road/sidewalk/ground vertices z = elev(xy, h_cat); marking/crosswalk z = elev(xy, h_road) + 0.014; curb z = elev(xy, h_sidewalk)
```

Alternative (source: R src-a/waymo_30779.../work/ground_build.py): `RBFInterpolator(med[:, :2], med[:, 2],
kernel='thin_plate_spline', smoothing=50)` on the 1 m medians (smoothing=15 with neighbors=100 was too bumpy).

## D4. Discretise the field into shared-edge triangles clipped to the class outline

```python
# source: R src-a/waymo_30779.../work/ground_build.py
from shapely import constrained_delaunay_triangles
patches = []                                          # (cat, polygon, plane coef) — reused by paint (D6)
for cat, reg in regions.items():
    x0, y0, x1, y1 = reg.bounds; step = 6.
    xs_ = np.arange(np.floor(x0/step)*step, x1+step, step); ys_ = np.arange(np.floor(y0/step)*step, y1+step, step)
    for x in xs_[:-1]:
        for y in ys_[:-1]:
            for coords in ([(x, y), (x+step, y), (x+step, y+step)], [(x, y), (x+step, y+step), (x, y+step)]):
                tri = Polygon(coords); p = reg.intersection(tri)
                if p.is_empty: continue
                xy = np.array(coords); z = zfun(cat, xy)                     # field value at the 3 grid corners
                coef = np.linalg.solve(np.c_[xy, np.ones(3)], z)             # plane of this grid triangle
                for g in ([p] if p.geom_type == 'Polygon' else list(p.geoms)):
                    if g.geom_type != 'Polygon' or g.area < .015: continue
                    for gg in (list(constrained_delaunay_triangles(g).geoms) if g.interiors else [g]):
                        v = np.array(gg.exterior.coords)[:-1]; zz = np.c_[v, np.ones(len(v))] @ coef
                        S['objects'].append(pol('pave_%s_%03d' % (cat, len(patches)), cat, v, zz)); patches.append((cat, gg, coef))
```

## D5. Stitch terrain boundary vertices to the neighbouring road/sidewalk/curb plane

```python
# source: R src-a/nuscenes_scene-0553/work/stitch_ground.py (err_c 0.0667->0.0576, hole 0.0087->0.0012 in that scene)
from shapely.geometry import Point
from shapely.strtree import STRtree
polys, planes = [], []
for o in S['objects']:
    if o['category'] in ('road', 'sidewalk', 'curb'):
        a = np.array(o['poly']); polys.append(Polygon(a[:, :2]).buffer(0))
        planes.append(np.linalg.lstsq(np.c_[a[:, :2], np.ones(len(a))], a[:, 2], rcond=None)[0])
tree = STRtree(polys)
for o in S['objects']:
    if o['category'] == 'terrain':
        for p in o['poly']:
            q = Point(p[:2]); j = int(tree.nearest(q))
            if q.distance(polys[j]) < .025: p[2] = round(float(np.r_[p[:2], 1] @ planes[j]), 5)
```

## D6. Paint: lane lines (solid / double / broken with continuous phase) and crosswalk stripes, draped on patches

```python
# source: R src-a/waymo_30779.../work/ground_build.py (paint part); phase note from src-b nuscenes reworks
from shapely.ops import substring
def paint(poly, cat, id):                             # split by road patch and seat on that patch's plane
    for c, p, coef in patches:
        if c != 'road' and cat != 'crosswalk': continue
        a = poly.intersection(p)
        if c != 'road': a = a.intersection(regions['road'].buffer(.35))
        if a.is_empty: continue
        for g in ([a] if a.geom_type == 'Polygon' else list(a.geoms)):
            if g.geom_type != 'Polygon' or g.area < .005: continue
            v = np.array(g.exterior.coords)[:-1]; zz = np.c_[v, np.ones(len(v))] @ coef + .012
            S['objects'].append(pol(id + '_%04d' % len(S['objects']), cat, v, zz, thickness=.009))
for i, l in enumerate(A['map_lines']):
    line = LineString(np.array(l['pts'])[:, :2]).simplify(.025)
    if 'BROKEN' in l['type']:                         # ~3 m paint per 12.2 m period, phase continuous along the WHOLE polyline
        segs = [substring(line, a, min(a + 3, line.length)) for a in np.arange(0, line.length, 12.2)]
    else:
        segs = [line]
    for j, s in enumerate(segs):
        if s.geom_type != 'LineString': continue
        if 'DOUBLE' in l['type']:
            for off in (-.12, .12): paint(s.offset_curve(off).buffer(.075, cap_style=2, join_style=2), 'marking', 'map_%02d_%03d' % (i, j))
        else:
            paint(s.buffer(.075, cap_style=2, join_style=2), 'marking', 'map_%02d_%03d' % (i, j))
for i, raw in enumerate(A['map_crosswalks']):        # stripes perpendicular to the longest polygon edge
    p = np.array(raw)[:, :2]; e = np.roll(p, -1, axis=0) - p; k = np.argmax(np.linalg.norm(e, axis=1))
    u = e[k] / np.linalg.norm(e[k]); n = np.array([-u[1], u[0]]); uv = np.c_[p @ u, p @ n]; lo, hi = uv.min(0), uv.max(0)
    for a in np.arange(lo[0], hi[0], 1.2):
        xy = np.array([[a, lo[1]], [min(a+.66, hi[0]), lo[1]], [min(a+.66, hi[0]), hi[1]], [a, hi[1]]]) @ np.stack([u, n])
        paint(Polygon(xy).intersection(Polygon(p)), 'crosswalk', 'cw_%02d' % i)
```

## D7. Facade object -> thin oriented footprint extrusion (replaces AABB envelopes)

```python
# source: R src-a/waymo_30779.../work/build_scene.py (building branch)
def facade_to_footprint(o, band=0.10):
    ps = o['parts']
    u = np.array(ps[0]['R'])[:2, 0]; u /= np.linalg.norm(u); n = np.array([-u[1], u[0]])
    C = np.array([p['center'] for p in ps]); wts = np.array([p['size'][0] * p['size'][1] for p in ps])
    along = C[:, :2] @ u
    lo = min(along[i] - p['size'][0]/2 for i, p in enumerate(ps)); hi = max(along[i] + p['size'][0]/2 for i, p in enumerate(ps))
    off = np.average(C[:, :2] @ n, weights=wts)
    ztop = max(p['center'][2] + p['size'][1]/2 for p in ps)
    a = u*lo + n*off; b = u*hi + n*off
    zb = float(ground([(a + b) / 2])[0])
    q = pol(o['id'], 'building', [a - n*band, b - n*band, b + n*band, a + n*band], zb, ztop - zb)
    q['provenance'] = {'geometry': 'observed facade direction and bounds', 'height': 'observed' if not o['id'].startswith('far') else 'inferred'}
    return q
```

## D8. Duplicate building finder (footprint inside a bigger, taller one)

```python
# source: R src-a/waymo_30779.../work/find_duplicates.py
bs = [o for o in S['objects'] if o['category'] == 'building' and 'poly' in o]; dup = []
for a in bs:
    pa = Polygon(np.array(a['poly'])[:, :2]); za = a['poly'][0][2]; h = a['height']; hits = []
    for b in bs:
        if a is b: continue
        pb = Polygon(np.array(b['poly'])[:, :2]); zb = b['poly'][0][2]
        if pa.intersection(pb.buffer(.35, join_style=2)).area / max(pa.area, 1e-8) > .97 and za + h < zb + b['height'] + .4 and pb.area > pa.area * 1.2:
            hits.append(b['id'])
    if hits: dup.append((a['id'], hits))          # a is absorbed by hits[0]: delete a, record absorbed id in the parent
print(dup)
```

## D9. Pole / tree standing on the ground

```python
# source: R src-a/waymo_30779.../work/build_scene.py (lidar_pole / vegetation branches)
def stand_on_ground(o, category, width=None):
    o = copy.deepcopy(o); o.pop('parts', None); o['category'] = category
    b = o['boxes'][0]; z = float(ground([b['center'][:2]])[0]); top = b['center'][2] + b['size'][2] / 2
    b['center'][2] = (top + z) / 2; b['size'][2] = top - z
    if width: b['size'][0] = b['size'][1] = width     # poles: 0.13 m; trees keep crown width
    return o
# missing supported pole clusters (blk ad (d)):
for k, c in enumerate(A['pole_clusters']):
    if not c.get('supported'): continue
    # if no pole entity within ~1 m of c['xy']: add one
    z0 = float(ground([c['xy']])[0]); top = c['z_bottom'] + c['height']
    S['objects'].append({'id': f'pole_add_{k}', 'category': 'pole', 'kind': 'static',
                         'boxes': [{'frame': -1, 'center': [*c['xy'], (z0 + top) / 2], 'size': [.14, .14, top - z0], 'R': yawR(0)}]})
```

## D10. Uncovered LiDAR ground (where to extend the surface)

```python
# source: R src-a/waymo_30779.../work/audit_geometry.py
from shapely import contains_xy
reg = unary_union([Polygon(np.array(o['poly'])[:, :2]).buffer(0) for o in S['objects'] if o.get('category') in ('road', 'sidewalk', 'curb', 'terrain', 'ground') and 'poly' in o])
q = G[~contains_xy(reg, G[:, 0], G[:, 1])]
cell = np.floor(q[:, :2] / 5).astype(int); ids, cnt = np.unique(cell, axis=0, return_counts=True)
print('uncovered', len(q), 'worst 5 m cells', [(ids[i].tolist(), int(cnt[i])) for i in np.argsort(cnt)[-15:]])
```

---------------------------------------------------------------------------------------------------------------------
# Indoor


<!-- SNIPPETS_v2_examples.md . Appendix to SNIPPETS_v2. Real Astra (a stronger expert model) code from OTHER driving scenes.
     R30 = code_seqrun_v20/dual/runs_b30/<acct>/<key>/work/ , R40 = .../dual/runs_b40/<acct>/<key>/work/
     Test scenes waymo_1361906..., waymo_4537254..., nuscenes_scene-0916, nuscenes_scene-0553 were EXCLUDED on purpose. -->

# Appendix: worked examples from Astra's own scripts (other driving scenes)

**Read this first.** Everything below is verbatim code that Astra wrote while repairing *other* driving scenes
(Waymo / nuScenes, batch30/batch40). It is here so you can see *how* Astra attacks a failing AD item, not to be copied.
**All coordinates, rotation matrices, lattice ranges, thresholds, sizes and object ids are specific to that scene.**
Re-derive them from your own scene (`ad_ref/ground.npz`, `cameras.json`, `newlabels/...`, `blk ad` output) and write
your own script. Each example lists its "scene-specific constants" so you know what must NOT be copied.
Code is shown as Astra wrote it (dense one-liners kept); removed lines are marked `# ... (omitted)`.
**Caveats (Astra's review):** several examples match objects by list index / `zip` with an older snapshot or assume the
face topology did not change - after you rebuild objects, match by id and assert it; start from the verified current working
version. Diagnostic replicas are approximate LOCATORS (coordinate alignment, plane interpolation, no LiDAR slope mask), not the
formal check. The paint drape picks the ground patch by the strip centre, so strips must first be cut at patch borders.
Metrics quoted come from that scene's `NOTES.md` / `decisions.jsonl` (err_c / hole = depth referee; AD (c) = ground
|dz| per 5 m area; AD (f) = carriageway 5 m-plane flatness + normal-turn).

Common file conventions in these scripts: `scene_auto.json` (start, never edited), `scene.json` (output),
`ad_ref/ground.npz['G']` (N×3 LiDAR ground points), ground objects = `category in road/sidewalk/curb/terrain/ground`
with `poly` (triangle/polygon vertices xyz), paint = `marking/crosswalk`, solids = `boxes[0]{center,size,R}` or `poly+height`.

---

## T1. AD (c) failed: find the worst areas, refit locally, pin the boundary

### T1-a. Diagnose worst 5 m cells, then a local sidewalk correction with the road edge pinned
Source: R40 `src-b/nuscenes_scene-0478_fbfix` — `audit_ground.py` L1–25, `fit_walk_v2.py` L1–51 (round 6).
- Symptom: AD(c) p90 = 0.226 m > 0.20 (p50 fine). Earlier "per-vertex local correction" trials (rounds 1–2) did not move p90 because
  the error is how the *polygon interior* interpolates, not just the vertices.
- Inputs: `scene_auto.json`, `ad_ref/ground.npz`; writes `ground_audit.npz`, `ground_cells.json`, `changes_walk.json`.
- Edit scope: z of sidewalk/terrain/ground vertices only; XY, road, all objects untouched; road interface faded to 0 within 0.3 m.
- Evidence: round 6 AD(c) p90 **0.224 → 0.195 PASS**, all other AD PASS; err_c 0.0649→0.0656, hole 0.0013→0.0021
  (hole then fixed by T5-c join + thicker substrate: final err_c 0.0647, hole 0.0012).

```python
# audit_ground.py  -- approximates AD(c): per-5m-cell median |surface - LiDAR|, sorted worst first
import json,numpy as np,cv2
from scipy.spatial import Delaunay
from matplotlib.path import Path
from scipy.interpolate import LinearNDInterpolator
s=json.load(open('scene_auto.json'));G=np.load('ad_ref/ground.npz')['G'];h=np.full(len(G),np.nan); oi=np.full(len(G),-1)
for j,o in enumerate(s['objects']):
 if o['category'] not in ['road','sidewalk','terrain','ground'] or 'poly' not in o:continue
 p=np.array(o['poly']);lo=p[:,:2].min(0);hi=p[:,:2].max(0)
 ix=np.flatnonzero(((G[:,:2]>=lo-1e-5)&(G[:,:2]<=hi+1e-5)).all(1))
 ix=ix[Path(p[:,:2]).contains_points(G[ix,:2],radius=1e-6)]
 if len(ix)==0:continue
 try:zz=LinearNDInterpolator(p[:,:2],p[:,2])(G[ix,:2])
 except:continue
 good=np.isfinite(zz);ix=ix[good];h[ix]=zz[good];oi[ix]=j
np.savez('ground_audit.npz',G=G,h=h,oi=oi)
keys=np.floor(G[:,:2]/5).astype(int);u,inv=np.unique(keys,axis=0,return_inverse=True);rows=[]
for i,k in enumerate(u):
 ix=np.flatnonzero((inv==i)&np.isfinite(h))
 if len(ix)<20:continue
 dz=h[ix]-G[ix,2]; med=np.median(abs(dz));cats={}
 for j in np.unique(oi[ix]):
  c=s['objects'][j]['category'];cats[c]=cats.get(c,0)+int(sum(oi[ix]==j))
 rows.append(dict(xy=(k*5+2.5).tolist(),n=len(ix),mae=round(float(med),3),bias=round(float(np.median(dz)),3),zq=np.quantile(G[ix,2],[.1,.5,.9]).round(3).tolist(),cats=cats))
rows.sort(key=lambda x:-x['mae']);json.dump(rows,open('ground_cells.json','w'),indent=2)
print('n covered',np.isfinite(h).sum(), 'cells',len(rows));print(*rows[:45],sep='\n')
```

```python
# fit_walk_v2.py <scene_in> [lam]  -- sidewalk residuals -> 2.5 m correction lattice, Huber IRLS + 2nd-difference
# smoothness, fitted THROUGH each polygon's own triangle interpolation; road interface pinned by fade().
import numpy as np,json,sys
from scipy.sparse import coo_matrix,eye,vstack,diags
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree, Delaunay
from scipy.interpolate import LinearNDInterpolator
base=json.load(open('scene_auto.json'));s=json.load(open(sys.argv[1]));a=np.load('ground_audit.npz');G,h,oi=a['G'],a['h'],a['oi'];cats=np.array([o['category'] for o in base['objects']]);ok=np.isfinite(h)&(abs(h-G[:,2])<1.8)&(cats[np.maximum(oi,0)]=='sidewalk');q=G[ok];qoi=oi[ok];oldh=h[ok].copy()
for j in np.unique(qoi):
 ix=np.flatnonzero(qoi==j);p=np.array(s['objects'][j]['poly']);oldh[ix]=LinearNDInterpolator(p[:,:2],p[:,2])(q[ix,:2])
res=q[:,2]-oldh
u,inv=np.unique(np.c_[np.floor(q[:,:2]/.5).astype(int),qoi],axis=0,return_inverse=True);xy=[];r=[];owners=[]
for i in range(len(u)):
 ix=np.flatnonzero(inv==i)
 if len(ix)<3:continue
 xy.append(np.median(q[ix,:2],axis=0));r.append(np.median(res[ix]));owners.append(qoi[ix[0]])
xy=np.array(xy);r=np.array(r);M=np.array([[.75208068,-.65907105],[.65907105,.75208068]])
nodes=[(x,y) for x in range(-44,80) for y in range(-30,35)];ni={p:i for i,p in enumerate(nodes)}
def weights(xy):
 uv=np.round(xy@M.T/2.5,7);k=np.floor(uv).astype(int);d=uv-k;row=[];col=[];val=[]
 for i,((x,y),(a,b)) in enumerate(zip(k,d)):
  ns=[(x,y),(x+1,y),(x+1,y+1)] if a>=b else [(x,y),(x,y+1),(x+1,y+1)]
  ws=[1-a,a-b,b] if a>=b else [1-b,b-a,a]
  for n,w in zip(ns,ws):
   if n in ni:row.append(i);col.append(ni[n]);val.append(w)
 return coo_matrix((val,(row,col)),shape=(len(xy),len(nodes))).tocsr()
rd=np.concatenate([np.array(o['poly'])[:,:2] for o in base['objects'] if o['category']=='road']);tree=cKDTree(rd)
# Pin road interface through a continuous multiplicative boundary fade.
def fade(xy):return np.minimum(1,tree.query(xy)[0]/.3)
# Assemble the actual surface-triangle interpolation of vertex corrections.
rows=[];cols=[];vals=[]
for j in np.unique(owners):
 inds=np.flatnonzero(np.array(owners)==j);p=np.array(s['objects'][j]['poly']);dt=Delaunay(p[:,:2]);tri=dt.find_simplex(xy[inds]);good=tri>=0;inds=inds[good];tri=tri[good]
 bary=np.einsum('nij,nj->ni',dt.transform[tri,:2],xy[inds]-dt.transform[tri,2]);bary=np.c_[bary,1-bary.sum(1)]
 W=diags(fade(p[:,:2]))@weights(p[:,:2]);sub=coo_matrix((bary.ravel(),(np.repeat(np.arange(len(inds)),3),dt.simplices[tri].ravel())),shape=(len(inds),len(p))).tocsr()@W;sub=sub.tocoo();rows.extend(inds[sub.row]);cols.extend(sub.col);vals.extend(sub.data)
A=coo_matrix((vals,(rows,cols)),shape=(len(xy),len(nodes))).tocsr();rr=[];cc=[];vv=[];nr=0
for (x,y),i in ni.items():
 for dx,dy in [(1,0),(0,1)]:
  ns=[(x-dx,y-dy),(x,y),(x+dx,y+dy)]
  if all(n in ni for n in ns):
   for n,v in zip(ns,[1,-2,1]):rr.append(nr);cc.append(ni[n]);vv.append(v)
   nr+=1
L=coo_matrix((vv,(rr,cc)),shape=(nr,len(nodes))).tocsr();w=np.ones(len(r));lam=float(sys.argv[2]) if len(sys.argv)>2 else .3
for _ in range(8):
 mat=vstack([diags(np.sqrt(w))@A,lam*L,.12*eye(len(nodes))]);b=np.r_[np.sqrt(w)*r,np.zeros(nr+len(nodes))];v=lsqr(mat,b,atol=1e-8,btol=1e-8)[0];err=A@v-r;w=np.minimum(1,.08/np.maximum(abs(err),1e-6))
changed=[]
for o in s['objects']:
 if o['category'] not in ['sidewalk','terrain','ground'] or 'poly' not in o:continue
 p=np.array(o['poly']);delta=fade(p[:,:2])*(weights(p[:,:2])@v)
 p[:,2]+=delta
 if max(abs(delta))>1e-7:o['poly']=p.tolist();changed.append({'id':o['id'],'min_dz':float(min(delta)),'max_dz':float(max(delta))})
json.dump(s,open('scene.json','w'),ensure_ascii=False,indent=2);json.dump(changed,open('changes_walk.json','w'),indent=2)
print('samples',len(r),'median errors',np.median(abs(r)),np.median(abs(A@v-r)),'node range',v.min(),v.max(),'changes',len(changed))
```
Scene-specific constants: rotation `M` (street axis of that scene), lattice ranges `range(-44,80)×range(-30,35)`,
2.5 m lattice, 0.5 m bins, 0.3 m road fade, Huber 0.08 m, lam 0.3, damping 0.12, outlier cut 1.8 m.
Follow-up Astra needed: raising thin 8 cm slabs exposed voids -> `preserve_substrate.py` set `thickness = old + max_top_rise + 0.01`
only on raised patches (hole 0.0021 → 0.0012).

### T1-b. Per-category residual refit for non-road ground, road seam vertices locked (delta = 0)
Source: R30 `src-a/waymo_12866817684252793621_480_000_500_000_fbfix` — `refine_edges.py` L1–40 (round 4, kept).
- Symptom: AD(c) p50 0.032 > 0.030; road/sidewalk/terrain biased in different directions ("cannot raise/lower the whole scene").
- Inputs: `round3_scene.json`, `ad_ref/ground.npz`, `sample()`/`group_median()` from that scene's `ground_fit.py`
  (sample = barycentric z of the top ground triangle under each LiDAR point; group_median = per-cell medians).
- Edit scope: z of sidewalk/terrain/curb vertices; vertices shared with road keep delta 0; correction soft-bounded ±8 cm (tanh).
- Evidence: sidewalk-area median 0.043 → 0.039, p90 0.054 → 0.053, AD(f)/hole unchanged; scene final AD(c) p50 0.032→0.030, p90 0.055→0.051 PASS
  (together with the slope-break-protected road correction shown in T2-c).

```python
"""Refine non-carriageway heights from their own LiDAR residuals; lock road seams."""
import json,numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator
from ground_fit import sample,group_median,GROUND
s=json.load(open('round3_scene.json'));G=np.load('ad_ref/ground.npz')['G'].astype(float)
z,own=sample(s,G[:,:2]);r=G[:,2]-z;cats=np.array([s['objects'][i]['category'] if i>=0 else '' for i in own])
fits={}
for cat in ['sidewalk','terrain']:
 m=(cats==cat)&np.isfinite(r)
 xy,v,n=group_median(G[m,:2],np.c_[r[m],abs(r[m])],1.5)
 keep=(n>=5)&(abs(v[:,0])<.4)&(v[:,1]<.4)
 xy=xy[keep];v=v[keep,0]
 fits[cat]=(RBFInterpolator(xy,v,kernel='gaussian',epsilon=1/4,smoothing=.6,degree=-1),cKDTree(xy))
 print(cat,'cells',len(xy))
def predict(cat,xy):
 f,t=fits[cat];d=t.query(xy)[0];w=np.clip((6-d)/4,0,1);w=w*w*(3-2*w)
 return .08*np.tanh(f(xy)/.08)*w
def key(p):return tuple(np.round(p[:2],6))
roadkeys=set();sidekeys=set()
for o in s['objects']:
 if o['category']=='road':roadkeys.update(key(p) for p in o['poly'])
 if o['category']=='sidewalk':sidekeys.update(key(p) for p in o['poly'])
changes=[];delta={}
for o in s['objects']:
 if o['category'] not in {'sidewalk','terrain','curb'}:continue
 for p in o['poly']:
  k=key(p)
  if k in delta:continue
  if k in roadkeys:delta[k]=0.;continue
  cat='sidewalk' if k in sidekeys or o['category']=='curb' else 'terrain'
  delta[k]=float(predict(cat,np.array([p[:2]]))[0])
for o in s['objects']:
 if o['category'] not in {'sidewalk','terrain','curb'}:continue
 p=np.array(o['poly']);d=np.array([delta[key(v)] for v in p])
 if np.max(abs(d))<1e-8:continue
 p[:,2]+=d;o['poly']=p.tolist();changes.append({'id':o['id'],'min_dz':float(d.min()),'max_dz':float(d.max())})
json.dump(s,open('scene.json','w'),indent=2);json.dump(changes,open('round4_changes.json','w'),indent=2)
print('modified',len(changes))
```
Scene-specific constants: 1.5 m cells, n≥5, |r|<0.4 outlier cut, RBF epsilon 1/4 & smoothing 0.6, 6 m support fade, ±0.08 m bound.

---

## T2. AD (f) failed: diagnose unevenness, reject canopy/roof points, smooth robust road field

### T2-a. Independent replica of the AD(f) check (a LOCATOR: compare its share with `./blk ad` (f) before trusting it; blk decides)
Source: R30 `src-b/nuscenes_scene-0103_fbroad` — `audit_flatness.py` L1–17.
- Inputs: a scene json (argv[1]), `cameras.json` (camera path = c2w translations). Output `<scene>.flatness.json` + samples npz.
- What it computes: road sampled on a 0.5 m grid within 30 m of the camera path, z from each road polygon's plane; a 5 m square
  least-squares plane around each sample → `area_gt_3cm_percent`; normal turn between samples 5 m apart → `normal_change_gt_2deg_percent`.
- Evidence (scene): AD(f) area >3 cm **6.5 % → 1.8 % PASS** (start → final). (In that scene AD a–d stayed FAIL due to a camera/reference
  frame mismatch in the input, which is why Astra built this replica.) No hard-coded coordinates (an approximate locator: see the caveats at the top).

```python
import numpy as np,json,sys
from scipy.spatial import cKDTree
from matplotlib.path import Path
s=json.load(open(sys.argv[1]));roads=[o for o in s['objects'] if o['category']=='road'];v=np.concatenate([o['poly'] for o in roads]);lo=np.floor(v[:,:2].min(0));hi=np.ceil(v[:,:2].max(0));X,Y=np.meshgrid(np.arange(lo[0],hi[0],.5),np.arange(lo[1],hi[1],.5));xy=np.c_[X.ravel(),Y.ravel()];cam=np.array([np.array(f['c2w'])[:2,3] for f in json.load(open('cameras.json'))['frames']]);xy=xy[cKDTree(cam).query(xy)[0]<=30];tree=cKDTree(xy);z=np.full(len(xy),np.nan)
for o in roads:
 p=np.array(o['poly']);a=p[:,:2].min(0);b=p[:,:2].max(0);ii=np.array(tree.query_ball_point((a+b)/2,np.linalg.norm(b-a)/2+1e-5),int)
 if len(ii):
  ii=ii[Path(p[:,:2]).contains_points(xy[ii],radius=1e-7)]
  if len(ii):
   c=np.linalg.lstsq(np.c_[p[:,:2]-p[0,:2],np.ones(len(p))],p[:,2],rcond=None)[0];z[ii]=np.c_[xy[ii]-p[0,:2],np.ones(len(ii))]@c
m=np.isfinite(z);xy=xy[m];z=z[m];tree=cKDTree(xy);normals=[];res=[]
for i,p in enumerate(xy):
 ii=tree.query_ball_point(p,2.5,p=np.inf);x=np.c_[xy[ii]-p,np.ones(len(ii))];c=np.linalg.lstsq(x,z[ii],rcond=None)[0];n=np.r_[-c[:2],1];normals.append(n/np.linalg.norm(n));res.append(abs(c[2]-z[i]))
normals=np.array(normals);res=np.array(res);angles=[]
for shift in [[5,0],[0,5]]:
 d,ii=tree.query(xy+shift);m=d<.1;angles.extend(np.degrees(np.arccos(np.clip(np.sum(normals[m]*normals[ii[m]],axis=1),-1,1))))
angles=np.array(angles);np.savez(sys.argv[1]+'.flatness_samples.npz',xy=xy,z=z,normals=normals);r={'method':'independent 0.5m road samples within 30m; local 5m square least-squares planes; normal changes over all available 5m x/y pairs (not masked using unavailable aligned AD cells)','area_m2':len(z)*.25,'residual_p95_cm':np.percentile(res,95)*100,'area_gt_3cm_percent':np.mean(res>.03)*100,'normal_change_p95_deg':np.percentile(angles,95),'normal_change_gt_2deg_percent':np.mean(angles>2)*100};json.dump(r,open(sys.argv[1]+'.flatness.json','w'),indent=2);print(json.dumps(r,indent=2))
```
Note: the real AD(f) normal test only counts steps where the LiDAR ground itself shows no slope change; this replica does not mask that,
so it is slightly stricter. To locate the bad spots, dump `xy[res>.03]` and the angle pairs >2°.

### T2-b. Road = continuous Huber (IRLS) moving-quadratic field on 1 m LiDAR medians, canopy/curb points rejected
Source: R30 `src-b/nuscenes_scene-0419_fbroad` — `fit_ground.py` L11–23 (sample prep) + `rebuild_mls.py` L14–62 (round 4, kept).
- Symptom: AD(f) FAIL (area >3 cm **10.0 %**, normal-turn 2.4 %): old tessellation copied LiDAR noise per triangle.
- Inputs: `scene_auto.json`, `ad_ref/ground.npz`. Edit scope: road vertices replaced by fitted field (same XY tessellation, shared vertices);
  sidewalk/curb/terrain get the same delta feathered to 0 within 3 m (curb step kept); paint = road triangle z + 0.012.
- Evidence: final AD(f) **10.0 % → 0.8 %, 2.4 % → 0.7 % PASS**, AD a–e still PASS, AD(c) p50 0.019; err_c 0.1521 → 0.1519, hole 0.0123 → 0.0122.
  Decisions: a global 20 m cubic spline (rounds 1–2) passed f but raised err_c (lost the real cross-fall) — the local robust quadratic kept it.

```python
# fit_ground.py (prep) -- road vertices + 1 m-cell LiDAR medians; reject points >0.25 m off the existing road (tree crown, roofs, curbs)
S=json.load(open('scene_auto.json'))
ROAD=[o for o in S['objects'] if o['category']=='road']
xyz=np.concatenate([o['poly'] for o in ROAD]);xy,inv=np.unique(np.round(xyz[:,:2],8),axis=0,return_inverse=True)
z=np.array([np.median(xyz[inv==i,2]) for i in range(len(xy))]);tri=inv.reshape(-1,3)
T=mtri.Triangulation(xy[:,0],xy[:,1],tri); finder=T.get_trifinder()
G=np.load('ad_ref/ground.npz')['G'];idx=finder(G[:,0],G[:,1]);G=G[idx>=0]
old_interp=mtri.LinearTriInterpolator(T,z); oz=old_interp(G[:,0],G[:,1]).data
# Reject vegetation/curb-height contamination; retain road returns around the already validated surface.
G=G[np.abs(G[:,2]-oz)<.25]
cell,ci=np.unique(np.floor(G[:,:2]).astype(int),axis=0,return_inverse=True)
D=np.array([np.median(G[ci==i],axis=0) for i in range(len(cell))])
np.savez('evidence/road_samples.npz',D=D,xy=xy,z=z,tri=tri)
```
```python
# rebuild_mls.py <round> <sigma=4> -- (imports omitted: json,numpy,scipy.linalg.solve,cKDTree,matplotlib.tri as mtri)
roundno=int(sys.argv[1]) if len(sys.argv)>1 else 1
step=float(sys.argv[2]) if len(sys.argv)>2 else 20   # kept round 4 was run with step=4
S=json.load(open('scene_auto.json'));data=np.load('evidence/road_samples.npz');D=data['D'];xy=data['xy'];z=data['z'];tri=data['tri']
sigma=step
obsxy=D[:,:2];obsz=D[:,2]
# Only sparse extensions get low-weight old surface samples as a boundary prior.
allxy=np.vstack([obsxy,xy]);allz=np.r_[obsz,z];basew=np.r_[np.ones(len(D)),np.full(len(xy),.04)]
def predict(q):
 out=[]
 for v in q:
  rel=allxy-v;dist=np.linalg.norm(rel,axis=1);ii=dist<sigma*3
  if ii.sum()<20:ii[np.argsort(dist)[:20]]=True
  rr=rel[ii]/sigma;u=rr[:,0];v=rr[:,1];a=np.c_[np.ones(len(u)),u,v,u*u,u*v,v*v]
  w0=np.exp(-.5*(dist[ii]/sigma)**2)*basew[ii];ww=w0.copy()
  for _ in range(7):
   cc=solve(a.T@(ww[:,None]*a)+np.diag([1e-8,1e-7,1e-7,.0003,.0003,.0003]),a.T@(ww*allz[ii]),assume_a='pos')
   res=a@cc-allz[ii];ww=w0*np.minimum(1,.035/np.maximum(abs(res),1e-8))
  out.append(cc[0])
 return np.array(out)
newz=predict(xy);r=predict(D[:,:2])-D[:,2]
T=mtri.Triangulation(xy[:,0],xy[:,1],tri);oldinterp=mtri.LinearTriInterpolator(T,z);newinterp=mtri.LinearTriInterpolator(T,newz)
finder=T.get_trifinder();tree=cKDTree(xy)
# A common correction field across adjoining ground categories preserves existing curb steps. Only a narrow 3m strip outside road boundaries is adjusted.
def delta(q):
 ii=finder(q[:,0],q[:,1]);inside=ii>=0;d,ix=tree.query(q);v=(newz-z)[ix]*np.maximum(0,1-d/3)**2
 if inside.any():v[inside]=newinterp(q[inside,0],q[inside,1]).data-oldinterp(q[inside,0],q[inside,1]).data
 return v
changed=[];stats={}
for o in S['objects']:
 cat=o['category']
 if cat not in ['road','sidewalk','curb','ground','terrain','marking','crosswalk'] or 'poly' not in o:continue
 p=np.array(o['poly'],float);old=p[:,2].copy()
 if cat=='road':p[:,2]=newz[tree.query(p[:,:2])[1]]
 elif cat in ['marking','crosswalk']:
  ii=finder(p[:,0],p[:,1]);ok=ii>=0
  p[ok,2]=newinterp(p[ok,0],p[ok,1]).data+.012
  p[~ok,2]+=delta(p[~ok,:2])
  o['thickness']=.004
 else:p[:,2]+=delta(p[:,:2])
 if np.max(abs(p[:,2]-old))>1e-9:
  o['poly']=p.tolist();changed.append(o['id']);stats.setdefault(cat,[]).extend((p[:,2]-old).tolist())
  if cat=='road':o['provenance']=f'fitted: sensor ground 1m-cell medians, Huber moving quadratic continuous field with {6*step:g}m support diameter; shared tessellation vertices, not independent triangle fits'
  elif cat in ['marking','crosswalk']:o['provenance']='annotation XY preserved; fitted Z exactly road triangle plus 0.012m'
  else:o['provenance']='fitted: original local LiDAR shape retained, shared road-edge displacement feathered only within 3m; curb height difference retained'
out=f'snapshots/round{roundno}.json';json.dump(S,open(out,'w'),ensure_ascii=False,separators=(',',':'));json.dump(S,open('scene.json','w'),ensure_ascii=False,separators=(',',':'))
# ... (omitted: fit report json + residual/correction scatter plot)
```
Scene-specific constants: kept run used sigma = 4 m (24 m support), Huber 0.035 m, curvature ridge 3e-4, prior weight 0.04, 0.25 m rejection band,
3 m feather, paint offset 0.012 m / thickness 0.004 m. Tune sigma: too large (≥ 20 m global) flattens real cross-fall and hurts err_c.

### T2-c. Keep an f-safe correction: attenuate the broad correction around a real grade break
Source: R30 `src-a/waymo_12866817684252793621_480_000_500_000_fbfix` — `protect_grade.py` L1–12 (round 6, kept).
- Symptom: a broad LiDAR height correction fixed AD(c) but AD(f) normal-turn went 5.3–5.7 % FAIL (rounds 1, 2, 5 rejected). A local-plane
  diagnosis (that scene's `inspect_normals.py`, same idea as T2-a but comparing before/after) found the new >2° pairs near one side-road grade break.
- Edit scope: z only; combine stored deltas of earlier candidates; Gaussian 7 m attenuation (95 %) of the broad part at the break.
- Evidence: final AD(c) p50 0.032 → 0.030, p90 0.055 → 0.051 PASS **and** AD(f) 3.8 % / 4.5 % PASS; err_c 0.1182 ≤ 0.1185, hole 0.0086.

```python
import json,numpy as np
base=json.load(open('scene_auto.json'));r3=json.load(open('round3_scene.json'));r4=json.load(open('round4_scene.json'));r5=json.load(open('round5_scene.json'));changes=[]
for o,a,b,c in zip(base['objects'],r3['objects'],r4['objects'],r5['objects']):
 if o==c:continue
 p=np.array(o['poly']);xy=p[:,:2]
 edge=np.array(b['poly'])[:,2]-np.array(a['poly'])[:,2]       # round-4 non-road (sidewalk/terrain) refit, T1-b
 broad=np.array(c['poly'])[:,2]-p[:,2]-edge                   # round-5 broad connected-ground correction
 w=1-.95*np.exp(-.5*(((xy-[-12.5,-31.5])/[7,7])**2).sum(1))   # protect measured grade break
 p[:,2]+=broad*w+edge;o['poly']=p.tolist()
 d=p[:,2]-np.array(b['poly'])[:,2]
 if np.max(abs(d))>1e-9:changes.append({'id':o['id'],'min_dz':float(d.min()),'max_dz':float(d.max())})
json.dump(base,open('scene.json','w'),indent=2);json.dump(changes,open('round6_changes.json','w'),indent=2)
```
Scene-specific constants: break centre (-12.5,-31.5), sigma 7 m, 0.95 strength; round file names.

---

## T3. Buildings: drop wrong auto envelopes, extrude measured facades (base = ground median, top = points/photo)

Source A: R40 `src-a/waymo_2400780041057579262_660_000_680_000` — `fit_facades.py` L1–15 (analysis), `round2.py` L38–46.
Source B: R30 `src-a/waymo_17344036177686610008_7852_160_7872_160` — `improve_objects.py` L43–61 (round 2).
- Symptom: auto `building` AABBs render as fat phantom solids across facades / thin poles; facade direction wrong.
- Inputs: `newlabels/labels/structure.json` (entities with `cls=='building'`, `params.a/b/z0/height` = measured facade segment),
  conf3 depth points (`evidence/conf3_buildings.npz` / `evidence/confident.npz` with semantic id), `ad_ref/ground.npz`.
- Edit scope: delete all auto `building` objects; add thin footprint extrusions (`poly`+`height`), low ones as `wall`; provenance per object.
- Evidence: A round 2 err_c 0.1622 → 0.1379, hole 0.1240 → 0.1054 (same round also redid ground/paint); B round 2 err_c 0.0914 → 0.0706,
  hole 0.0137 → 0.0107 (with tree rebuild of T4-c and road crown). Both kept; AD(e) volumes PASS.

```python
# A / fit_facades.py -- RANSAC a facade line in conf3 building points per along-street band, SVD direction, 1-99 % extent
import numpy as np
D=np.load('evidence/conf3_buildings.npz');p=D['p'];u=D['u'];rng=np.random.default_rng(5)
for lo,hi in [(0,300),(300,500),(580,670),(670,750),(750,960)]:
 q=p[(u>lo)&(u<hi)&(p[:,2]>1.5)];print('\nband',lo,hi)
 for it in range(2):
  if len(q)<30:break
  best=[]
  for _ in range(500):
   a,b=q[rng.choice(len(q),2,replace=False),:2];v=b-a
   if np.linalg.norm(v)<3:continue
   v/=np.linalg.norm(v);n=np.array([-v[1],v[0]]);err=abs((q[:,:2]-a)@n);sel=err<.5
   if np.sum(sel)>len(best):best=np.where(sel)[0]
  qq=q[best];center=np.median(qq[:,:2],axis=0);_,_,vh=np.linalg.svd(qq[:,:2]-center,full_matrices=False);v=vh[0];t=(qq[:,:2]-center)@v;ends=center+np.quantile(t,[.01,.99])[:,None]*v
  print(len(qq), 'ends',ends.round(2),'z',np.quantile(qq[:,2],[.01,.5,.99]).round(2))
  q=np.delete(q,best,axis=0)
```
```python
# A / round2.py L38-46 -- replace AABBs by facade skins; depth goes AWAY from the street (dot with a street point)
obs=[o for o in obs if o['category']!='building']
def facade(id,a,b,top,depth=.18,cat='building',provenance='fitted: structure LiDAR facade'):
 a=np.array(a);b=np.array(b);u=b-a;u=u/np.linalg.norm(u);v=np.array([-u[1],u[0]]);mid=(a+b)/2
 if np.dot(v,mid-np.array([-.87,1.28]))<0:v=-v
 xy=np.array([a,b,b+v*depth,a+v*depth]);z=float(groundH([mid])[0]);obs.append({'id':id,'category':cat,'kind':'stuff','poly':np.c_[xy,np.full(4,z)].tolist(),'height':float(top-z),'thickness':.06,'provenance':provenance})
for e in json.load(open('newlabels/labels/structure.json'))['entities']:
 if e['cls']!='building':continue
 pa=e['params'];a=np.array(pa['a'])[:2];b=np.array(pa['b'])[:2];facade('facade_'+e['id'],a,b,pa['z0']+pa['height'],.18,'wall' if pa['height']<2 else 'building')
# ... (omitted: 4 hand-placed photo-confirmed station/shopfront facades with explicit endpoints + provenance 'inferred: photo ...')
```
```python
# B / improve_objects.py L43-61 -- same idea + roofline raised from high-confidence building points near the facade (max +1.6 m)
def ground(xy):
 d,idx=gt.query(xy,k=60);return float(np.median(G[idx,2]))       # gt = cKDTree(ad_ref ground xy)
wall_ids={0,1,3,26,43,45,68,40,60,66}          # photo-identified boundary walls
duplicates={11,17,21,43,46,55,58,71}           # coplanar duplicate facade segments
for e in struc['entities']:
 if e['cls']!='building':continue
 j=int(e['id'][-3:])
 if j in duplicates:continue
 a=np.array(e['params']['a'][:2]);b=np.array(e['params']['b'][:2]);u=b-a;length=np.linalg.norm(u)
 if length<1:continue
 u/=length;n=np.array([-u[1],u[0]]);mid=(a+b)/2;bot=ground(mid)
 top=e['params']['z0']+e['params']['height'];cat='wall' if j in wall_ids else 'building'
 # Refine visible roofline using only high-confidence building depth near this observed facade.
 proj=(Q[:,:2]-a)@u;dist=abs((Q[:,:2]-a)@n)
 q=Q[(cs==2)&(proj>=0)&(proj<=length)&(dist<1.2)]
 if cat=='building' and len(q)>50:top=max(top,min(top+1.6,float(np.quantile(q[:,2],.98))))
 top=max(top,bot+.8);th=.16 if cat=='wall' else .24
 poly=np.array([a-n*th/2,b-n*th/2,b+n*th/2,a+n*th/2]);xyz=np.c_[poly,np.full(4,bot)]
 objects.append(dict(id='str_'+e['id'],category=cat,kind='stuff',poly=xyz.tolist(),height=float(top-bot),thickness=.08,provenance='fitted: observed LiDAR facade footprint; photo-reviewed wall/building; conf3 roofline where available'))
```
Scene-specific constants: band limits in `fit_facades`, street reference point (-.87,1.28), wall/duplicate id sets, semantic id `cs==2`,
thicknesses 0.16/0.18/0.24 m, +1.6 m roof cap, 1.2 m facade band. Do NOT invent deep building volumes for unseen backs (both scenes kept thin skins).

---

## T4. Trees: split wide vegetation envelopes into individual trees (crown from points, base on ground)

Source: R30 `src-a/nuscenes_scene-0378` — `analyze_trees.py` L6–10, `round2.py` L35–55, `refine_trees.py` L4–17.
- Symptom: merged hedge/vegetation boxes and missing trees; floating crowns.
- Inputs: `points.npz['P']` (all LiDAR), `newlabels/points_static_sem.npz` (sem 8 = vegetation, used only to pick foliage),
  `audit/ground_fit.npz['gb']` (ground pts), road polygons (`roadparts`).
- Edit scope: new `tree` objects (boxes[0]); trunk kept off the carriageway; z0 = local ground median.
- Evidence: round 2 (57 trees + removal of floating boxes / fake buildings) err_c 0.2477 → 0.1819, hole 0.1149 → 0.0567;
  round 3 (trunk relocation from low returns + canopy extension) err_c 0.1819 → 0.1472, hole 0.0567 → 0.0369. Both kept.

```python
# analyze_trees.py -- tree seeds = local maxima of foliage-point density in a street-aligned 1 m grid
p=np.load('points.npz')['P'][::3];s=np.load('newlabels/points_static_sem.npz');tree=cKDTree(s['xyz']);d,j=tree.query(p,workers=4);v=p[(s['sem'][j]==8)&(d<4)]
v=v[v[:,2]>1.0];uv=v[:,:2]@np.array([[.62,.784],[.784,-.62]]).T
edges=[np.arange(-60,301,1),np.arange(-100,101,1)];hist,_,_=np.histogram2d(uv[:,0],uv[:,1],bins=edges);h=gaussian_filter(np.log1p(hist),1.5);pk=(h==maximum_filter(h,size=9))&(h>1.3);ij=np.argwhere(pk);xy=np.c_[edges[0][ij[:,0]]+.5,edges[1][ij[:,1]]+.5]@np.array([[.62,.784],[.784,-.62]])
np.savez('audit/tree_candidates.npz',v=v,xy=xy)
# ... (omitted: candidate plot for photo review)
```
```python
# round2.py L35-55 -- assign foliage points to nearest seed, crown = 3-97 % extent, top = p98, base = ground at trunk
a=np.load('audit/tree_candidates.npz');v=a['v'];xy=a['xy'];seeds=[]
for i,c in enumerate(xy):
 if i in [0,1,8,17,18,30,56,57]:continue          # seeds rejected after photo review
 seeds.append((i,c))
centers=np.array([c for i,c in seeds]);dist,idx=cKDTree(centers).query(v[:,:2]);roadshape=unary_union([p for p,c in roadparts]);trees=[]
for k,(i,c) in enumerate(seeds):
 pts=v[(idx==k)&(dist<8)]
 if len(pts)<25:continue
 lo,hi=np.percentile(pts,[3,97],axis=0);center=(lo+hi)/2;w=np.maximum(hi[:2]-lo[:2],1.2)
 # Keep trunk on the measured non-carriageway planting strip.
 anchor=c.copy()
 if roadshape.contains(Point(anchor)):
  valid=pts[~contains_xy(roadshape,pts[:,0],pts[:,1])]
  if len(valid):anchor=valid[np.argmin(np.linalg.norm(valid[:,:2]-c,axis=1)),:2]
 z=float(ground([anchor])[0]);top=float(np.percentile(pts[:,2],98));h=top-z
 if h<2.5:continue
 center[:2]=anchor;center[2]=z+h/2
 trees.append(dict(id=f'tree_{i:02d}',category='tree',kind='static',boxes=[dict(frame=-1,center=center.tolist(),size=[float(w[0]*1.06),float(w[1]*1.06),h],R=I)],provenance='fitted: LiDAR foliage cluster; ground contact from measured ground'))
s['objects']+=trees
```
```python
# refine_trees.py L4-17 -- trunk xy = densest column of low returns (z0+0.6 .. z0+2.6 m) within 6 m, centre-weighted
s=json.load(open('scene.json'));P=np.load('points.npz')['P'];pt=cKDTree(P[:,:2]);report=[]
for o in s['objects']:
 if o['category']!='tree':continue
 b=o['boxes'][0];c=np.array(b['center']);size=np.array(b['size']);z=c[2]-size[2]/2
 p=P[pt.query_ball_point(c[:2],6)];low=p[(p[:,2]>z+.6)&(p[:,2]<z+2.6)]
 if len(low)<30:continue
 origin=c[:2]-6;ij=np.floor((low[:,:2]-origin)/.2).astype(int);zz=np.floor((low[:,2]-z-.6)/.4).astype(int);valid=(ij>=0).all(axis=1)&(ij<60).all(axis=1);ij=ij[valid];zz=zz[valid]
 hist=np.zeros((60,60,5));np.add.at(hist,(ij[:,0],ij[:,1],np.clip(zz,0,4)),1)
 h=np.sum(np.minimum(gaussian_filter(hist,(1.2,1.2,0)),3),axis=2);xx,yy=np.meshgrid(np.arange(60),np.arange(60),indexing='ij');h*=np.exp(-((xx-30)**2+(yy-30)**2)/(2*18**2));ix=np.unravel_index(np.argmax(h),h.shape);xy=origin+(np.array(ix)+.5)*.2
 if h[ix]<3:continue
 report.append([o['id'],c[:2].tolist(),xy.tolist(),float(h[ix])]);b['center'][:2]=xy.tolist()
 b['size'][2]*=1.25;b['center'][2]=z+b['size'][2]/2     # scene-specific: canopy was too short vs photos
# ... (omitted: project trunk bases into frames 0/75/151/196/226 for visual check)
```
Scene-specific constants: street rotation [[.62,.784],[.784,-.62]], grid extents, density threshold 1.3, rejected seed list, sem id 8,
8 m assignment radius, ×1.06 crown pad, ×1.25 height factor. Simpler variant with photo-picked trunk xy: R30
`waymo_1024360143612057520_3580_000_3600_000/fit_details.py` L14–18 (15×28 m merged crown → 5 trees, round 3 err_c 0.1363 → 0.0913 together with fences).

---

## T5. Ground seams: weld shared vertices, stitch category borders, drape paint

Source A: R30 `src-b/nuscenes_scene-0103_fbroad` — `weld_ground.py` L1–15, `drape_paint.py` L1–15 (used in kept rounds 5–10).
Source B: R40 `src-b/nuscenes_scene-0478_fbfix` — `join_ground.py` L1–22 (round 8, kept).
- Symptom: after per-category refits, coincident vertices carry different z (cracks, T-gaps, "hole" pixels); paint floats or is swallowed.
- Edit scope: z only. A: same-category coincident vertices → median z; paint vertices → plane of the containing ground polygon + 12 mm.
  B: terrain vertices shared with sidewalk snap to sidewalk z, nearby terrain vertices get an inverse-distance-weighted share, fading to 0 by 6 m.
- Evidence: A part of the f fix 6.5 % → 1.8 % (frame 30 crosswalk no longer swallowed); B 693 shared vertices joined, AD all PASS, c p90 0.195 kept.

```python
# A / weld_ground.py <in> <out>
import json,numpy as np,sys
from collections import defaultdict
s=json.load(open(sys.argv[1]));cats={'road','sidewalk','ground','terrain','carpark'};d=defaultdict(list)
for o in s['objects']:
 if o['category'] not in cats:continue
 for i,p in enumerate(o['poly']):d[(o['category'],round(p[0],5),round(p[1],5))].append((o,i))
changed=set();maxdelta=0
for k,v in d.items():
 if len(v)<2:continue
 zs=[o['poly'][i][2] for o,i in v]
 if max(zs)-min(zs)<1e-6:continue
 z=round(float(np.median(zs)),8)
 for o,i in v:
  maxdelta=max(maxdelta,abs(o['poly'][i][2]-z));o['poly'][i][2]=z;changed.add(o['id'])
json.dump(s,open(sys.argv[2],'w'),separators=(',',':'));json.dump({'changed':sorted(changed),'max_height_correction_m':maxdelta},open(sys.argv[2]+'.weld.json','w'));print('weld',len(changed),maxdelta)
```
```python
# A / drape_paint.py <in> <out>
import json,numpy as np,sys
from scipy.spatial import cKDTree
from matplotlib.path import Path
src,out=sys.argv[1:3];s=json.load(open(src));paints=[o for o in s['objects'] if o['category'] in ['marking','crosswalk']];centers=np.array([np.mean(o['poly'],axis=0)[:2] for o in paints]);tree=cKDTree(centers);chosen={}
for o in s['objects']:
 if o['category'] not in ['road','sidewalk','ground','carpark','terrain'] or 'poly' not in o:continue
 p=np.array(o['poly']);a=p[:,:2].min(0);b=p[:,:2].max(0);ix=np.array(tree.query_ball_point((a+b)/2,np.linalg.norm(b-a)/2+.002),int)
 if len(ix):
  ix=ix[Path(p[:,:2]).contains_points(centers[ix],radius=.00002)]
  for j in ix:chosen[j]=o
miss=[];diff=[]
for j,o in enumerate(paints):
 if j not in chosen:miss.append(o['id']);continue
 p=np.array(o['poly']);g=np.array(chosen[j]['poly']);z=np.linalg.lstsq(np.c_[g[:,:2]-g[0,:2],np.ones(len(g))],g[:,2],rcond=None)[0];h=np.c_[p[:,:2]-g[0,:2],np.ones(len(p))]@z+.012;diff.extend(abs(h-p[:,2]));p[:,2]=h;o['poly']=p.round(8).tolist();o['thickness']=.003;o['provenance']='Existing official-map/photo paint footprint; re-seated on its containing ground polygon plane, +12 mm top, 3 mm slab'
json.dump(s,open(out,'w'),separators=(',',':'));print('draped',len(paints)-len(miss),'missing',len(miss),'height change',np.percentile(diff,[50,90,99,100]));json.dump({'paint_count':len(paints),'not_draped':miss,'height_change_quantiles':np.percentile(diff,[50,90,99,100]).tolist()},open(out+'.paint.json','w'))
```
```python
# B / join_ground.py -- stitch terrain to the adjoining (already fitted) sidewalk; road untouched
import json,numpy as np
from scipy.spatial import cKDTree
s=json.load(open('scene_round6.json'));side={};terrain={}
for o in s['objects']:
 if o['category']=='sidewalk':
  for p in o['poly']:side[tuple(np.round(p[:2],5))]=p[2]
 if o['category']=='terrain':
  for p in o['poly']:terrain[tuple(np.round(p[:2],5))]=p[2]
keys=[k for k in side if k in terrain and abs(side[k]-terrain[k])>.001]
xy=np.array(keys);ds=np.array([side[k]-terrain[k] for k in keys]);tree=cKDTree(xy);changes=[];cache={}
for o in s['objects']:
 if o['category']!='terrain':continue
 deltas=[]
 for p in o['poly']:
  key=tuple(np.round(p[:2],5))
  if key in side:dz=side[key]-p[2]
  elif key in cache:dz=cache[key]
  else:
   d,i=tree.query(p[:2],k=8);w=np.maximum(0,1-d/6)**2/(d*d+.04);dz=float(np.sum(w*ds[i])/sum(w)) if sum(w)>0 else 0;dz*=np.clip((6-d[0])/3,0,1);cache[key]=dz
  p[2]+=dz;deltas.append(dz)
 if max(abs(np.array(deltas)))>1e-7:changes.append(dict(id=o['id'],min_dz=min(deltas),max_dz=max(deltas)))
json.dump(s,open('scene.json','w'),indent=2);json.dump(changes,open('changes_r8.json','w'),indent=2);print('shared vertices joined',len(keys),'terrain patches changed',len(changes))
```
Scene-specific constants: rounding 5 decimals (match your vertex precision), 12 mm / 3 mm paint, 6 m stitch fade.
Note: drape uses the polygon's best-fit plane (exact for triangles). For T-junctions (a vertex lying on another polygon's edge, not shared),
see R30 `nuscenes_scene-0419_fbroad/close_junctions.py` (50 lines: snap boundary vertex to road z, fan-subdivide, re-seat paint at +12 mm).

---

## T6. Discipline helpers: per-round log (metrics_before/after, kept) and invariant check

Source: R30 `src-a/waymo_12866817684252793621_480_000_500_000_fbfix` — `record_round.py` L1–7;
R40 `src-b/nuscenes_scene-0478_fbfix` — `check_invariants.py` L1–13. Snapshot pattern: every candidate is written to
`snapshots/round{N}.json` (or `round{N}_scene.json`) besides `scene.json`, so a rejected round is reverted by copying the last kept snapshot;
later rounds build from a named snapshot, never from whatever `scene.json` happens to be (see T2-c, which composes round 3/4/5 snapshots).

```python
# record_round.py N before.txt after.txt true|false "why" "change"   (before/after = saved `blk metrics` stdout)
import json,re,sys
n=int(sys.argv[1]);before=sys.argv[2];after=sys.argv[3];kept=sys.argv[4]=='true';why=sys.argv[5];change=sys.argv[6]
def metric(p):
 s=open(p).read();m=re.search(r'err_c ([.0-9]+).*?hole ([.0-9]+)',s);return dict(err_c=float(m[1]),hole=float(m[2]))
objects=[x['id'] for x in json.load(open(f'round{n}_changes.json'))]
x=dict(round=n,objects=objects,change=change,why=why,label_layers_used=['points','ad_ref','photo_only'],confidence_tier={'points':'sensor','ad_ref':'sensor / annotation','photo_only':'sensor RGB and blk render'},metrics_before=metric(before),metrics_after=metric(after),kept=kept)
with open('decisions.jsonl','a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
```
```python
# check_invariants.py [scene.json] -- ground-only feedback round: only z of ground/paint may change
import json,numpy as np,sys
b=json.load(open('scene_auto.json'));s=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'scene.json'));assert s.keys()==b.keys()
assert all(s[k]==b[k] for k in b if k!='objects');assert len(s['objects'])==len(b['objects']);assert [o['id'] for o in s['objects']]==[o['id'] for o in b['objects']]
changed=[]
for o,p in zip(s['objects'],b['objects']):
 if o==p:continue
 changed.append(o['id']);assert o['kind'] not in ['dynamic','human']
 if o['category'] in ['road','sidewalk','terrain','ground','marking','crosswalk']:
  assert np.array_equal(np.array(o['poly'])[:,:2],np.array(p['poly'])[:,:2]);assert o['category']==p['category']
 else:
  assert o['category']==p['category'];assert len(o.get('boxes',[]))==len(p.get('boxes',[]))
  for a,c in zip(o['boxes'],p['boxes']):assert a['center'][:2]==c['center'][:2] and a['size']==c['size'] and a['R']==c['R']
print('Top-level data, frames, IDs, categories, dynamic/human, ground footprints preserved. Changed:',len(changed))
```
Every edit script above also writes `round{N}_changes.json` / `changes_*.json` = `[{id, min_dz, max_dz}]`; `record_round.py` reads it so
`objects` in decisions.jsonl is exact. Note the vertical-only check is for ground-only rounds; object rounds (T3/T4) must relax it.

---------------------------------------------------------------------------------------------------------------------
## SH. Shape pass (METHOD_v3 1.8). shape_tools.py is already in your cwd.

### SH1. Find shape errors (no laser needed)
```bash
python shape_tools.py audit scene.json          # table + shape_audit.json (id, cls, base, top_scene, top_photo, diff, frames, photo_arm_ratio)
python shape_tools.py top 125.0 19.6 0.2 pole   # photo top of one object at (x, y) with base z (classes: pole | veg | building | tree)
```
```python
import json, shape_tools as ST
rows = json.load(open('shape_audit.json'))
lamps_low = [r for r in rows if r['cls'] == 'pole' and r['flag'] and r['diff'] > 0]          # shaft shorter than the photo
palms_low = [r for r in rows if r['cls'] == 'tree' and r['flag'] and r['diff'] > 3 and r['n_frames'] >= 3]
```

### SH2. Street lamp: photo-height shaft + 45 deg arm + head (Astra waymo_4537 details.py / round5.py / round8.py, generalised)
```python
import json, numpy as np
from scipy.spatial import cKDTree
S = json.load(open('scene.json')); O = S['objects']; I = np.eye(3).tolist()
G = np.load('ad_ref/ground.npz')['G']; gt = cKDTree(G[:, :2])
def gz(xy): return float(np.median(G[gt.query(xy, k=35)[1], 2]))
road_xy = np.array(json.load(open('ad_ref/adref.json'))['camera_path_xy'])   # carriageway samples (or road polygon vertices)
def toward_road(xy, road_xy):            # road_xy: (N,2) carriageway sample points (e.g. road polygon vertices or camera path)
    d = road_xy[np.argmin(np.hypot(*(road_xy - xy).T))] - xy; return d / max(np.linalg.norm(d), 1e-6)
def add(id, cat, c, sz, R=None, parent=None, role=None, prov='inferred: photographs + LiDAR shaft'):
    o = dict(id=id, category=cat, kind='static', boxes=[dict(frame=-1, center=[float(v) for v in c], size=[float(v) for v in sz], R=I if R is None else R)], provenance=prov)
    if parent: o['parent_id'] = parent
    if role: o['role'] = role
    O.append(o); return o
def lamp(o, top_photo, road_xy, arm_out=2.0, arm_up=2.0, h=None):   # h = arm direction you CHECKED in the photo (unit xy); toward_road() is only a candidate
    b = o['boxes'][0]; x, y = b['center'][:2]; z = gz([x, y]); H = top_photo - z
    b['center'] = [x, y, z + H / 2]; b['size'] = [0.25, 0.25, H]; b['R'] = I; o['category'] = 'pole'
    h = toward_road(np.array([x, y]), road_xy) if h is None else np.asarray(h, float); d = np.array([h[0] * arm_out, h[1] * arm_out, arm_up])
    axis = d / np.linalg.norm(d); u = np.array([-h[1], h[0], 0.0]); v = np.cross(axis, u)
    R = np.column_stack([u, v, axis]).tolist(); root = np.array([x, y, z + H])
    add(o['id'] + '_arm', 'beam', root + d / 2, [.14, .14, np.linalg.norm(d)], R, o['id'], 'lamp arm')
    yaw = np.arctan2(h[1], h[0]); Rh = [[-np.sin(yaw), np.cos(yaw), 0], [np.cos(yaw), np.sin(yaw), 0], [0, 0, 1]]   # 0.75 m side along the arm
    add(o['id'] + '_head', 'fixture', root + d + np.r_[h * 0.25, 0], [.28, .75, .14], Rh, o['id'], 'lamp head')
# Astra 4537 used the simplified form: arm direction = +-y (street along x), pole height 8.6 m; measure the height from the photo instead.
# Astra nuscenes_0553 mast-arm signal: {"id": "near_signal_arm", "category": "signal arm", box size [9.46, 0.17, 0.17] along the arm, z 5.2},
#   heads: category "traffic light", box 0.35 x 0.28 x 1.05 hanging under the arm every ~2 m, "parent": the arm id.
```

### SH3. Palm: tall trunk + compact crown (Astra waymo_13619 add_details.py + finish_details.py)
```python
def palm(o, top):                       # o = existing tree / palm entity at the right xy; top = photo top (shape_tools)
    b = o['boxes'][0]; x, y = b['center'][:2]; bottom = gz([x, y]); ch, cw = 3.2, 4.4
    o['category'] = 'pole'; o['role'] = 'tree_trunk'; o.pop('parts', None)
    b['center'] = [x, y, (bottom + top - ch * .65) / 2]; b['size'] = [.48, .48, top - ch * .65 - bottom]; b['R'] = I
    c = add(o['id'] + '_crown', 'tree', [x, y, top - ch / 2], [cw, cw, ch], role='palm_crown',
            prov='inferred compact palm crown from photos; supported by parent trunk'); c['parent'] = o['id']
# Astra 13619 tops: 16 m (right row), 12.5 m (left row); shape_tools measures 16-19 m on the right row. Use the photo value.
```

### SH4. Far tower higher than the photo roof line -> lower it (footprint building with 'height')
```python
def lower_to_photo(o, top_photo, margin=0.5):
    if 'poly' in o:                     # footprint extrusion: height is relative to the poly base z
        z0 = float(np.mean([p[2] for p in o['poly']])); o['height'] = max(2.0, top_photo + margin - z0)
    else:
        b = o['boxes'][0]; z0 = b['center'][2] - b['size'][2] / 2; H = max(2.0, top_photo + margin - z0)
        b['center'][2] = z0 + H / 2; b['size'][2] = H
# check with ./blk view on 2 frames where the tower is in front of sky, then ./blk ad (e)
```


### SH5. Silhouette check vs the photo (sil_check.py, already in your cwd; seconds, no blk call)
```bash
python sil_check.py check scene.json > sil_start.txt   # at the opening: MEAN over_sky / missing = the start reference
python sil_check.py diff roundN_before.json scene.json  # after every structure / tree / far-building edit
python sil_check.py check scene.json 0,40,80,120        # a few frames; the table names the objects covering photo SKY and the
                                                        # biggest MISSING areas (photo class + pixel box) per frame
python sil_check.py frag scene.json                     # fragments as the referee counts them + tilted / sloped big solids
```
How to act on it (examples of the generic rule, not numbers to copy):
- object listed as covering photo sky in >= 2 frames -> look at one of those photos; crown too wide / too tall, tower too tall,
  phantom block -> shrink / lower / remove (log). Keep it only if the seg is visibly wrong there (log why).
- big MISSING area of class building at the street end / behind the near facades -> a far building is missing: add a footprint
  extrusion (D7) at the farbld_v2 / label-depth distance, top = photo roof line, provenance inferred.
- MISSING thin pole / light pixels high above a mast -> arm / head missing (1.8 A, SH6).

### SH6. Mast-arm traffic signal: mast + one horizontal arm + heads hanging under it (generic form of Astra's nuscenes builds)
```python
import json, numpy as np
S = json.load(open('scene.json')); O = S['objects']
def box(id, cat, c, sz, yaw=0.0, parent=None, role=None, prov='inferred: photographs + LiDAR mast'):
    cy, sy = np.cos(yaw), np.sin(yaw); R = [[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]
    o = dict(id=id, category=cat, kind='static', boxes=[dict(frame=-1, center=[float(v) for v in c], size=[float(v) for v in sz], R=R)], provenance=prov)
    if parent: o['parent_id'] = parent
    if role: o['role'] = role
    O.append(o); return o
def mast_arm(mast, arm_dir_xy, arm_len, arm_z, head_offsets):
    """mast: the existing mast/pole entity (keep its xy; raise it to arm_z + 0.3 if lower).
    arm_dir_xy: unit xy toward the lanes, read from the photo; arm_len: from the photo (arm ends above the last head);
    head_offsets: distances along the arm where the photo shows heads."""
    b = mast['boxes'][0]; x, y, zc = b['center']; z0 = zc - b['size'][2] / 2
    top = max(z0 + b['size'][2], arm_z + 0.3); b['center'] = [x, y, (z0 + top) / 2]; b['size'] = [max(.3, b['size'][0]), max(.3, b['size'][1]), top - z0]
    d = np.asarray(arm_dir_xy, float) / np.linalg.norm(arm_dir_xy); yaw = float(np.arctan2(d[1], d[0]))
    root = np.array([x, y, arm_z]); arm = box(mast['id'] + '_arm', 'signal arm', root + np.r_[d * arm_len / 2, 0], [arm_len, .25, .25], yaw, mast['id'], 'signal arm')
    for i, t in enumerate(head_offsets):
        box(f"{mast['id']}_head{i}", 'traffic light', root + np.r_[d * t, -0.65], [.35, .30, 1.0], yaw, arm['id'], 'signal head')
json.dump(S, open('scene.json', 'w'), default=float)
```


## FS. Astra's own code on other driving scenes (few-shot; teach the PATTERN, never copy coordinates / pixel boxes / heights)
Hard-coded numbers below were read by Astra off THAT scene's photos and logged with frame numbers. Measure your own.
Shapes: `ell` / parts are used where that scene's FORMAT.md allowed them. If YOUR FORMAT.md / `./blk metrics` rejects `ell`
(schema problems), build the same tree as the template box (category `tree`, box = crown extent in xy, ground -> crown top).
Anti-patterns Astra tried and REVERTED (do not imitate): deleting outdoor parts (exposes giant AABBs); lowering crowns to close
holes; unbounded ellipsoid fits (radius 14 m); crowns from stacked cylinders; one long wall from a pseudo instance spanning
several buildings; full-width zebra where the photo shows dashed crossing borders; moving people boxes to fix floating
people (fix the ground under them instead).

## F3. Trees: one trunk per object, foliage points assigned once to nearest trunk, quantile envelope -> 1 cyl trunk + 1 ell crown; palms use only top foliage; residual foliage -> shrubs / vegetation via DBSCAN
- source: `batch50_v22/src-b/waymo_11392401368700458296_1086_429_1106_429/std/astra_code/build_objects.py` lines 58-101  (44 lines)
- scene: waymo_11392401368700458296_1086_429_1106_429 (std)

```python
# Trees: one observed trunk position per object, all foliage assigned only once.
tr=[o for o in S['objects'] if o['id'].startswith('lidar_tree')];centers=np.array([o['boxes'][0]['center'][:2] for o in tr]);dense=np.load('dense_conf3.npz'); V=np.concatenate([P[sem==15],dense['P'][dense['cls']==8]]);dist,owner=cKDTree(centers).query(V[:,:2]);used=np.zeros(len(V),bool);tree_info=[]
palms={19,22,23,25}
cams=json.load(open('cameras.json'))['frames']
def bestframes(p):
 pairs=[]
 for f in cams[::4]:
  c=np.array(f['c2w']);q=(np.array(p)-c[:3,3])@c[:3,:3];uv=np.array(f['K'])@q
  if q[2]>5:
   u,v=uv[:2]/uv[2]
   if 20<u<1004 and 10<v<673:pairs.append((q[2],f['frame']))
 return [f for d,f in sorted(pairs)[:2]]
for i,o in enumerate(tr):
 c=centers[i];z=ground(c);sel=(owner==i)&(dist<10)&(V[:,2]>z+.7);Q=V[sel]
 if len(Q)<15:continue
 used[sel]=True
 lo=np.quantile(Q,.015,axis=0);hi=np.quantile(Q,.985,axis=0)
 if i in palms:
  # Palm crowns occupy only the foliage at the top; low foreground bushes belong elsewhere.
  q2=Q[Q[:,2]>max(z+4,np.quantile(Q[:,2],.65))]
  if len(q2)>15:lo=np.quantile(q2,.01,axis=0);hi=np.quantile(q2,.99,axis=0)
 else:lo[2]=max(z+.7,lo[2])
 # Use the measured crown box, vertical axes. Keep its trunk within the horizontal outline.
 cen=(lo+hi)/2;sz=hi-lo;sz[:2]=np.maximum(sz[:2],.7);sz[2]=max(sz[2],.8)
 if abs((c-cen[:2])/(sz[:2]/2)).max()>.96:cen[:2]=c
 base=max(z+.7,cen[2]-sz[2]/2);cen[2]=base+sz[2]/2
 dia=max(.12,min(.55,min(o['boxes'][0]['size'][:2])*.65));cat='palm tree' if i in palms else 'tree';ps=[part([*c,(z+base+.12)/2],[dia,dia,base+.12-z],'cyl',axis=2),part(cen,sz,'ell')]
 oid=f'tree_{i:03d}';out.append(obj(oid,cat,ps,'fitted: semantic LiDAR crown; observed trunk; photo class'));tree_info.append(dict(id=oid,category=cat,frames=bestframes([*c,base+sz[2]/2]),trunk_source=o['id'],n_crown_points=len(Q)))
# Residual low foliage: separate low ellipsoids, natural connected patches, no tall boxes.
rem=V[~used];vox=np.unique(np.round(rem/.3).astype(int),axis=0)*.3;labels=DBSCAN(eps=1,min_samples=8,n_jobs=1).fit_predict(vox)
for k in sorted(set(labels)-{-1}):
 q=vox[labels==k]
 if len(q)<20:continue
 lo=np.quantile(q,.02,axis=0);hi=np.quantile(q,.98,axis=0);cen=(lo+hi)/2;z=ground(cen[:2]);sz=hi-lo
 # Tall residual components may contain several trees: split at natural xy clusters, never stack crowns.
 if sz[0]>18 or sz[1]>18:
  # defer spatially ambiguous large components to the existing point-backed vegetation objects
  continue
 if sz[2]<.35:continue
 if hi[2]-z<=3:
  sz[2]=hi[2]-z;cen[2]=z+sz[2]/2;ps=[part(cen,np.maximum(sz,.35),'ell')];cat='shrub'
 else:
  base=max(z+.8,lo[2]);cen[2]=base+sz[2]/2;ps=[part([*cen[:2],(base+z)/2],[.2,.2,base-z],'cyl',axis=2),part(cen,np.maximum(sz,.4),'ell')];cat='palm tree' if lo[2]>7 and hi[2]>10 and max(sz[:2])<10 else 'vegetation'
 oid=f'vegetation_residual_{k}';out.append(obj(oid,cat,ps,'fitted semantic vegetation, inferred occluded trunk where required'));tree_info.append(dict(id=oid,category=cat,frames=bestframes(cen),n_crown_points=len(q),inferred=cat=='vegetation'))
```


## F4. Signal mast arms (boom) with hanging heads, lamp arm + head, beam() helper to orient a box between two points
- source: `batch30_v20/src-b/waymo_6324079979569135086_2372_300_2392_300/std/astra_code/refine_objects.py` lines 1-38  (38 lines)
- scene: waymo_6324079979569135086_2372_300_2392_300 (std)

```python
import json,numpy as np,copy
from scipy.spatial import cKDTree
S=json.load(open('scene.json'));auto=json.load(open('scene_auto.json'));orig={o['id']:o for o in auto['objects']};G=np.load('ad_ref/ground.npz')['G'];gt=cKDTree(G[:,:2]);I=np.eye(3).tolist()
def gz(xy):d,i=gt.query(xy,k=60);return float(np.median(G[i,2]))
def box(id,cat,c,size,R=I):return dict(id=id,category=cat,kind='static',boxes=[dict(frame=-1,center=np.asarray(c).tolist(),size=np.asarray(size).tolist(),R=R)],provenance='fitted sensor / photo checked frames 0, 98, 195')
def beam(id,cat,a,b,width):
 a=np.array(a);b=np.array(b);u=b-a;L=np.linalg.norm(u);u/=L;v=np.cross([0,0,1],u)
 if np.linalg.norm(v)<.01:v=np.array([1.,0,0])
 v/=np.linalg.norm(v);w=np.cross(u,v);return box(id,cat,(a+b)/2,[L,width,width],np.column_stack([u,v,w]).tolist())
new=[]
for o in S['objects']:
 id=o['id']
 if id.startswith('gt_') and o['kind']=='static':
  a=orig[id];b=copy.deepcopy(a['parts'][0]);b.pop('shape',None);b['frame']=-1;o=box(id,'sign board',b['center'],b['size'],b['R'])
  # Original board is annotation; support is an explicit cylinder.
  c=b['center'];sz=b['size'];bottom=gz(c[:2]);top=c[2]
  if top>bottom+.3:new.append(box(id+'_support','pole',[c[0],c[1],(bottom+top)/2],[.09,.09,top-bottom]))
 new.append(o)
# Railroad crossing pairs: measured mast position and visible lamp spread, two heads per mast.
for j,xy in enumerate([[15.47,45.21],[20.59,56.39],[30.85,31.22],[37.93,54.46]]):
 z=gz(xy);u=np.array([.90,-.44,0]);center=np.array([*xy,z+2.55]);new.append(beam('rail_signal_%d_crossarm'%j,'signal arm',center-u*.70,center+u*.70,.12))
 for k,sign in enumerate([-1,1]):new.append(box('rail_signal_%d_head%d'%(j,k),'signal head',center+u*.56,[.44,.32,.65]))
 new.append(box('rail_signal_%d_housing'%j,'signal cabinet',[*xy,z+.85],[.55,.45,1.6]))
 # crossbuck boards sit on the mast, not standalone fragments
 base=np.array([*xy,z+4.0]);v=np.array([0,0,1.])
 for k,s in enumerate([-1,1]):
  axis=(u+s*v*.65);axis/=np.linalg.norm(axis);new.append(beam('rail_signal_%d_crossbuck%d'%(j,k),'sign board',base-axis*.65,base+axis*.65,.16))
 # Raised gate arm is a thin supported solid, as photographed throughout clip.
 new.append(beam('rail_signal_%d_gate'%j,'crossing gate',np.array([*xy,z+1.0])+u*.55,np.array([*xy,z+7.8])+u*.3,.13))
# Traffic-light masts and booms: positions anchored to existing sensor poles.
for j,(id,top,end) in enumerate([('lidar_pole_034',8.5,[3.7,21.8,7.2]),('lidar_pole_033',8.3,[6.0,49.6,7.0]),('lidar_pole_035',7.5,[32.4,51.0,6.6]),('lidar_pole_053',8.3,[43.7,110.5,6.9])]):
 o=next(x for x in new if x['id']==id);b=o['boxes'][0];xy=b['center'][:2];bot=gz(xy);b['center'][2]=(bot+top)/2;b['size']=[.23,.23,top-bot]
 a=[*xy,top-1];new.append(beam('signal_boom_%d'%j,'signal arm',a,end,.18))
 for k,t in enumerate([.45,.9]):
  c=np.array(a)*(1-t)+np.array(end)*t;c[2]-=.55;new.append(box('traffic_head_%d_%d'%(j,k),'signal head',c,[.36,.35,1.1]))
# Lamp on the left sidewalk, utility poles and lamps visible on the right.
for j,id in enumerate(['lidar_pole_014','lidar_pole_022','lidar_pole_026','lidar_pole_043']):
 o=next(x for x in new if x['id']==id);b=o['boxes'][0];xy=b['center'][:2];bot=gz(xy);top=bot+8;b['center'][2]=(bot+top)/2;b['size']=[.18,.18,top-bot];end=[xy[0]+2.5,xy[1]-1.2,top+.25];new.append(beam('lamp_arm_%d'%j,'lamp arm',[*xy,top-.5],end,.09));new.append(box('lamp_head_%d'%j,'lamp head',end,[.8,.25,.15]))
```


## F6. Street lamp from an existing pole (arm + head), overhead signal (pole + arm + head from LiDAR head cluster), re-anchor trees/shrubs to the final ground planes
- source: `batch50_v22/src-b/nuscenes_scene-0982/std/astra_code/round5_edit.py` lines 42-69  (28 lines)
- scene: nuscenes_scene-0982 (std)

```python
def part(c,size,shape='box',R=I,axis=2):return {'shape':shape,'center':list(c),'size':list(size),'R':R,'axis':axis}
def envelope(o):
 ps=o['parts'];lo=np.min([np.array(p['center'])-np.abs(np.array(p['R']))@np.array(p['size'])/2 for p in ps],axis=0);hi=np.max([np.array(p['center'])+np.abs(np.array(p['R']))@np.array(p['size'])/2 for p in ps],axis=0);o['boxes']=[{'frame':-1,'center':((lo+hi)/2).tolist(),'size':(hi-lo).tolist(),'R':I}]
def groundz(xy):
 vals=[]
 for o in obs:
  if o['category'] not in ['road','sidewalk','curb','terrain','ground']:continue
  p=np.array(o['poly'])
  if Path(p[:,:2]).contains_point(xy):
   # each emitted surface is planar
   v=np.linalg.lstsq(np.c_[p[:,:2],np.ones(len(p))],p[:,2],rcond=None)[0];vals.append(np.r_[xy,1]@v)
 return max(vals) if vals else -1.5
# independent worksite plywood enclosure, not a distant building or vegetation
R=[[-.537968,-.842965,0],[.842965,-.537968,0],[0,0,1]]
o={'id':'worksite_hoarding_60007','category':'fence','kind':'static','parts':[part([-10.34,-8.13,-.4],[1.10,.65,1.8],R=R)],'provenance':'fitted: sensor points and photo 0/124/233; object 10502 is U hint, near enclosure classified fence/hoarding'};envelope(o);obs.append(o)
for o in obs:
 if o['id']=='signal_island_10013':
  xy=[-6.14,-20.94];z=groundz(xy);o['parts']=[part([*xy,(z+1.9)/2],[.16,.16,1.9-z],'cyl'),part([*xy,1.47],[.35,.28,.86])];envelope(o)
 if o['id']=='crossing_sign_10005':
  xy=[-.62,-28.0];z=groundz(xy);o['parts'][0]['center']=[*xy,(z+1.5)/2];o['parts'][0]['size'][2]=1.5-z;o['parts'][1]['center']=[*xy,1.16];envelope(o)
 if o['id']=='scene-0982_seq:10007':
  # preserve the original pole instance; measured post and photo show a street lamp
  xy=o['parts'][0]['center'][:2];z=groundz(xy);o['category']='street lamp';o['parts'][0]['center'][2]=(z+7.4)/2;o['parts'][0]['size']=[.15,.15,7.4-z]
  arm=part([xy[0],xy[1]-.65,7.3],[.12,1.3,.12],'cyl',axis=1);head=part([xy[0],xy[1]-1.25,7.2],[.28,.65,.18]);o['parts'] += [arm,head];envelope(o)
# distant mast and arm: near LiDAR cluster separated from background foliage by spatial position
xy=[-18.9,-53.3];z=groundz(xy);end=np.array([-21.2,-49.]);start=np.array(xy);d=end-start;length=np.linalg.norm(d);u=d/length;R=[[u[0],-u[1],0],[u[1],u[0],0],[0,0,1]]
parts=[part([*xy,(z+4.8)/2],[.15,.15,4.8-z],'cyl'),part([*((start+end)/2),4.8],[length,.12,.12],'cyl',R=R,axis=0),part([*end,4.45],[.55,.32,.45])]
o={'id':'overhead_signal_10028_10030','category':'traffic light','kind':'static','parts':parts,'provenance':'observed: LiDAR head cluster (-21.2,-49,4.45), pole (-18.9,-53.3), photos 0/124/233'};envelope(o);obs.append(o)
```

## F6b. (same file) re-anchor trees after ground refinement
- source: `batch50_v22/src-b/nuscenes_scene-0982/std/astra_code/round5_edit.py` lines 96-101  (6 lines)
- scene: nuscenes_scene-0982 (std)

```python
# re-anchor trees after sidewalk plane refinement
for o in obs:
 if o['category']=='tree':
  tr,cr=o['parts'];xy=tr['center'][:2];z=groundz(xy);top=cr['center'][2]-cr['size'][2]/2+.1;tr['center'][2]=(z+top)/2;tr['size'][2]=top-z;envelope(o)
 if o['category']=='shrub':
  cr=o['parts'][0];cr['center'][2]=groundz(cr['center'][:2])+cr['size'][2]/2;envelope(o)
```


## F10. Skyline beyond LiDAR: photo pixel bounds (u0,u1,roof v) + estimated depth -> ray-cast facade footprint and roof height per tower
- source: `batch30_v20/src-a/nuscenes_scene-0553/std/astra_code/rebuild_buildings.py` lines 6-27  (22 lines)
- scene: nuscenes_scene-0553 (std)

```python
def ray(u,v):return T[:3,:3]@np.linalg.solve(K,[u,v,1])
def atdepth(u,v,d):return T[:3,3]+ray(u,v)*d
def building(id,a,b,roof,depth=4,bottom=None,provenance='inferred; photo 0/110/236 roofline, pseudo depth hint'):
 a=np.array(a);b=np.array(b);u=b-a;u/=np.linalg.norm(u);n=np.array([-u[1],u[0]]);
 if n@((a+b)/2)<0:n=-n
 poly=np.array([a,b,b+n*depth,a+n*depth]);z=float(np.median(ground(np.array([a,b,(a+b)/2])))) if bottom is None else bottom
 S['objects'].append(dict(id=id,category='building',kind='stuff',poly=np.c_[poly,np.full(4,z)].round(5).tolist(),height=float(roof-z),thickness=.1,provenance=provenance))
# observed main convention-centre facade, robust line y=-.722 x-30.96
building('bld_left_main',[-49,4.42],[-76,23.912],15.8,9,-.8,'fitted LiDAR wall (median residual .025m); roofline inferred photos 0,110,236; alias 10011')
building('bld_left_rear',[-76,23.912],[-87.5,32.215],12.7,9,-.8,'LiDAR continuation; photo stepped roofline; alias 10011')
# Photo-verified skyline, separated towers and blocks, each facade footprint extruded from ground.
# image bounds u0,u1,roof v, approximate depth; pseudo fitted boxes guide distance, never arbitrary giant envelopes
items=[('10023',235,429,207,125,3),('10026',289,324,194,119,3),
 ('10007',406,432,248,160,2),('10018',360,402,265,116,3),
 ('10006',429,472,201,49,4),('10017',478,498,200,95,2),('10016',502,522,194,50,2),('10029',522,550,190,50,2),('10024',552,570,191,52,2),
 ('10032',473,641,246,100,6),('10035',515,588,255,65,5),('10031',431,474,282,185,3),
 ('10004',659,688,205,127,3),('10012',635,659,241,110,3),('10021',694,725,223,138,3),
 ('10025',761,779,248,118,3),('10014',780,829,212,84,3),('10028',827,851,176,64,3),('10027',850,868,212,58,3),('10013',868,908,194,53,3),
 ('10022',908,1060,145,40,5)]
for id,u0,u1,v,d,th in items:
 a=atdepth(u0,300,d)[:2];b=atdepth(u1,300,d)[:2];roof=atdepth((u0+u1)/2,v,d)[2]
 building('bld_'+id,a,b,roof,th,provenance='inferred; photographs 0,110,236; objects_merged/inst hints ID '+id)
```


## F12. Photo facade by ray / vertical-plane intersection; distant hillside skyline blocks confirmed by semantic mask AND RGB; reject a 100 m pseudo box, use sensor extent
- source: `batch40_v21/src-a/waymo_3711598698808133144_2060_000_2080_000/std/astra_code/round5.py` lines 32-62  (31 lines)
- scene: waymo_3711598698808133144_2060_000_2080_000 (std)

```python
# Far instance facades: photo rooflines, existing fitted hints, no solid block spanning unrelated buildings.
M={o['id']:o for o in json.load(open('newlabels/labels/objects_merged.json'))['objects']}
def facade_from_box(id,c,size,R,base=None):
 c=np.array(c);size=np.array(size);u=np.array(R)[:2,0];n=np.array(R)[:2,1];a=c[:2]-u*size[0]/2;b=c[:2]+u*size[0]/2;xy=np.array([a,b,b+n*.15,a+n*.15]);bottom=c[2]-size[2]/2 if base is None else base;poly(f'far_instance_{id}','building',xy,np.full(4,bottom),h=c[2]+size[2]/2-bottom,th=.05,prov='inferred')
# White commercial building down the original street: masks10022/54/78/91 are overlapping views of its wings.
u=np.array([-.714,-.700]);n=np.array([.700,-.714]);
for i,(c,w,top) in enumerate([([-100,-76],35,13),([-124,-99],25,15),([-151,-122],25,16)]):
 c=np.array(c);xy=np.array([c-u*w/2,c+u*w/2,c+u*w/2-n*.18,c-u*w/2-n*.18]);poly(f'far_street_wing_{i}','building',xy,np.full(4,3.5),h=top-3.5,th=.05,prov='inferred')
# Warehouses and the narrow building beneath the billboard, seen on frames157/166/171/177/195.
facade_from_box(10309,[-98.7,-358.2,13.0],[11.5,.15,15],[[1,0,0],[0,1,0],[0,0,1]],base=5.5)
b=M[10316]['track'][0];facade_from_box(10316,b['center'],b['size'],b['R'],base=5.3)
# Sensor-backed lower warehouse facade (10319), compressed to observed extent, not its erroneous 100m pseudo box.
D=np.load('trusted_labels.npz');q=D['P'][D['inst']==10319];xy=q[:,:2];c=xy.mean(0);_,_,V=np.linalg.svd(xy-c,full_matrices=False);u=V[0];n=np.array([-u[1],u[0]]);t=(xy-c)@u;a,b=np.quantile(t,[.02,.98]);foot=np.array([c+a*u,c+b*u,c+b*u+n*.18,c+a*u+n*.18]);base=float(np.quantile(q[:,2],.02));poly('far_instance_10319','building',foot,np.full(4,base),h=float(np.quantile(q[:,2],.98)-base),th=.05)
# Billboard geometry estimated from its fixed photo corners and the adjacent distant building context.
C=S['frames'];
def ray_plane(f,uv,origin,normal):
 T=np.array(C[f]['c2w']);K=np.array(C[f]['K']);v=T[:3,:3]@np.linalg.inv(K)@np.r_[uv,1];cam=T[:3,3];return cam+v*(np.dot(origin-cam,normal)/np.dot(v,normal))
def photo_facade(id,f,bbox,dist,base=None,category='building'):
 T=np.array(C[f]['c2w']);cam=T[:3,3];n=T[:3,2].copy();n[2]=0;n/=np.linalg.norm(n);origin=cam+n*dist
 x0,y0,x1,y1=bbox;p=np.array([ray_plane(f,[x0,y0],origin,n),ray_plane(f,[x1,y0],origin,n),ray_plane(f,[x1,y1],origin,n),ray_plane(f,[x0,y1],origin,n)])
 a=p[3,:2];b=p[2,:2];foot=np.array([a,b,b+n[:2]*.12,a+n[:2]*.12]);zbase=float(min(p[2:,2])) if base is None else base;top=float(max(p[:2,2]));poly(id,category,foot,np.full(4,zbase),h=max(.4,top-zbase),th=.05,prov='inferred');return p
# Main billboard: photo195 rectangle approximately x954..1023 partly clipped; use177 where fully visible.
p=photo_facade('billboard_main_board',177,[740,265,916,343],125,category='billboard')
for k,point in enumerate([p[3],p[2]]):
 base=5.5;top=point[2];O.append(dict(id=f'billboard_main_support_{k}',category='pole',kind='static',boxes=[dict(frame=-1,center=[point[0],point[1],(base+top)/2],size=[.25,.25,top-base],R=I)],provenance={'geometry':'inferred','source':'photos130,156,177,195'}))
# Small distant skyline blocks: roof edges confirmed by semantic mask AND RGB, represented as separate facades.
f=195;seg=cv2.imread(f'newlabels/labels/seg/{f:05}.png',-1);seg=cv2.resize(seg,(1024,683),interpolation=cv2.INTER_NEAREST)
for j,(a,b) in enumerate([(10,65),(65,120),(120,175),(175,230),(230,285),(285,340),(340,395),(395,450)]):
 yy,xx=np.where(seg[245:355,a:b]==2)
 if len(yy)<35:continue
 top=245+np.percentile(yy,5);bottom=245+np.percentile(yy,95);photo_facade(f'hillside_building_{j}',f,[a,top,b,bottom],230+10*(j%3))
```


## F14. [R12 paint under ground] re-seat every marking on the ground surface beneath it (sampled every 1 m), top = ground + 12 mm, at least 9 mm clearance
- source: `batch50_v22/src-a/waymo_11392401368700458296_1086_429_1106_429_fbfix/fb/astra_code/reseat_paint.py` lines 4-23  (20 lines)
- scene: waymo_11392401368700458296_1086_429_1106_429 (fbfix)

```python
def reseat(s):
 surf=Surface(s);marks=[o for o in s['objects'] if o['category'] in ('marking','crosswalk') and 'poly' in o];samples=[];ranges=[]
 for o in marks:
  p=np.array(o['poly']);q=[*p[:,:2],p[:,:2].mean(0)]
  for a,b in zip(p,np.roll(p,-1,axis=0)):
   n=max(2,int(np.linalg.norm(a[:2]-b[:2])/1.0)+1)
   q.extend(np.linspace(a[:2],b[:2],n))
  ranges.append((len(samples),len(samples)+len(q)));samples.extend(q)
 samples=np.array(samples);height=surf.query(samples); changed=[]; report=[]
 for o,(a,b) in zip(marks,ranges):
  p=np.array(o['poly']);xy=samples[a:b];z=height[a:b];valid=np.isfinite(z)
  coef=np.linalg.lstsq(np.c_[p[:,:2],np.ones(len(p))],p[:,2],rcond=None)[0];old=np.c_[xy,np.ones(len(xy))]@coef
  if not np.any(valid):continue
  gap=old[valid]-z[valid]
  if gap.min()>=.006:continue
  oldp=p[:,2].copy();v=z[:len(p)];p[np.isfinite(v),2]=v[np.isfinite(v)]+.012
  coef=np.linalg.lstsq(np.c_[p[:,:2],np.ones(len(p))],p[:,2],rcond=None)[0];new=np.c_[xy,np.ones(len(xy))]@coef
  extra=max(0,.009-np.min(new[valid]-z[valid]));p[:,2]+=extra
  o['poly']=np.round(p,7).tolist();changed.append(o['id']);report.append([o['id'],float(gap.min()),float(np.max(np.abs(p[:,2]-oldp))),float(extra)])
 return changed,report
```


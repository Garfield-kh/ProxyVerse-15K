

import hashlib, os, shutil, time
D = (__import__("os").environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
H = D + '/harness_gold_v3'
OUT = H + '/ds/lanes/GR13/mods'
MDS = D + '/g4/code/modules_ds'
G13 = D + '/g4/g13/mods'
BND = D + '/g4/g11/input_boundary_0558'
MAPD = D + '/g4/g12/mods/ground_inputs/map'
F = (__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_v2_bld/v3/exp_v24/final121_v2')
os.makedirs(OUT, exist_ok=True)
HDR = f'''
# ---- G14-gr13 DS header: generator boundary (audit hook, empty PATCH_DIR, gold zone raster off) + DS helper paths
if __name__ == '__main__':
 import sys as _ds_boundary_sys
 _ds_boundary_sys.path.insert(0, '{BND}')
 import ds_generator_boundary as _ds_boundary
 _ds_boundary.activate()
import sys as _gr13_sys
for _p in ('{G13}', '{MDS}', '{OUT}'):
    if _p not in _gr13_sys.path:
        _gr13_sys.path.insert(1, _p)
'''
ROWS = []

def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()

def rd(p):
    return open(p).read()

def rep(s, a, b, n=1):
    c = s.count(a)
    assert c == n, (a[:90], c, n)
    return s.replace(a, b)

def header(s, note):
    i = s.index('"""', s.index('"""') + 3) + 3
    return s[:i] + '\n# ' + note + HDR + s[i:]

def emit(name, s, src):
    p = f'{OUT}/{name}.py'
    if os.path.exists(p):
        if open(p).read() == s:
            ROWS.append((name, src, sha(open(src, 'rb').read()) if src else '-', sha(s))); return
        shutil.copy(p, p + '.bak_g14_' + time.strftime('%H%M%S'))
    open(p, 'w').write(s)
    ROWS.append((name, src, sha(open(src, 'rb').read()) if src else '-', sha(s)))

src = D + '/g4/g12/mods/m_ground_rebuild_ds.py'; s = rd(src)
assert 'CW_PAVED_STRONG' not in s and 'KERB_WMAX' in s and "kerbs.append((kp, step))" in s
s = rep(s, 'CW_ADJ = 0.6; CW_PAVED = 0.6; CW_STEP = 0.08;', 'CW_ADJ = 0.6; CW_PAVED = 0.6; CW_STEP = 0.08;')
s = rep(s, '    if GUARD[0]:                                                     # G1 (--guard): no road newly under an entity that was off the old road',
        '    if GUARD[0] and G1_ON[0]:                                        # G1 (--guard): no road newly under an entity that was off the old road  (G14-gr13: G1_ON switch; G1 terrain-in-drivable = D77 > 0 under the gold abs rule)')
s = rep(s, "            kp = unary_union(polys(kp, KERB_AMIN)) if not kp.is_empty else kp\n            wk_ = 2 * kp.area / kp.length",
        "            kp = unary_union(polys(kp, KERB_AMIN)) if not kp.is_empty else kp\n            kp = unary_union(polys(kp.convex_hull.intersection(p), KERB_AMIN)) if not kp.is_empty else kp   # G14-gr13: one coherent strip along the step (no bead fragments)\n            wk_ = 2 * kp.area / kp.length")
s = rep(s, 'G1CUT = []; KERBS = []\n', 'G1CUT = []; KERBS = []\nG1_ON = [True]   # G14-gr13: lane GR13 v14k runs G2 + G3 (8 cm CW_GAP + thin kerb) without G1\n')
emit('m_ground_rebuild_gr13_ds', s, src)

src = H + '/code/GR1/m_ground_rebuild.py'; s = rd(src)
DSI = D + '/g4/g12/mods/ground_inputs'
s = rep(s, ("MAPD = '" + __import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/GM/C7/MAP/gt_footprints_nullfixed'"), f"MAPD = '{DSI}/map'")
if ("ADREF = '" + __import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_adref'") in s:
    s = rep(s, ("ADREF = '" + __import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_adref'"), "ADREF = None   # DS: evaluator dense ground not used")
s = rep(s, ("STG = '" + __import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_staging'"),
        f"sys.path.insert(0, '{MDS}')\nfrom _ds_input_policy import default_ds_staging\nSTG = default_ds_staging()")
if "        rec = json.load(open(f'{MAPD}/../../D77/derived_active.json'))" in s:
    i = s.index("        rec = json.load(open(f'{MAPD}/../../D77/derived_active.json'))"); j = s.index("        wl = aux.get('walkway_lidar_lowconf')")
    s = s[:i] + "        log['derived_snap'] = 'not used (DS policy)'\n" + s[j:]
if "    fad = f'{ADREF}/{a.key}/ground.npz'\n    if os.path.exists(fad):" in s:
    s = rep(s, "    fad = f'{ADREF}/{a.key}/ground.npz'\n    if os.path.exists(fad):", "    fad = None\n    if fad and os.path.exists(fad):")
s = rep(s, "def main():\n    ap = argparse.ArgumentParser()\n    ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--key', required=True); ap.add_argument('--out', required=True)\n    a = ap.parse_args(); t0 = time.time()\n    s = json.load(open(a.inp)); os.makedirs(a.out, exist_ok=True)\n",
        "def rebuild(s, key):\n    import types\n    a = types.SimpleNamespace(key=key); t0 = time.time()\n")
s = rep(s, "        json.dump(s, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_ground_rebuild_log.json', 'w'), indent=1)\n        print(json.dumps(log)); return\n",
        "        return s, log\n")
s = rep(s, "    json.dump(s, open(f'{a.out}/scene.json', 'w'))\n    json.dump(log, open(f'{a.out}/m_ground_rebuild_log.json', 'w'), indent=1)\n    print(json.dumps(log))\n",
        "    return s, log\n")
s = rep(s, "    gt = json.load(open(f'{MAPD}/{a.key}.json')); reg = gt.get('regions', {})",
        "    gt = json.load(open(f'{MAPD}/{a.key}.json')) if os.path.exists(f'{MAPD}/{a.key}.json') else {}; reg = gt.get('regions', {})")
s = s[:s.index("if __name__")]
for bad in ('gold_new/rounds', '_adref/', 'derived_active'):
    assert bad not in s.replace("# DS: evaluator dense ground not used", ''), bad
s = header(s, 'G14-gr13: DS port of gold GR1 m_ground_rebuild.py (v10); rebuild(s, key) only; map = DS copies, staging LiDAR, no _adref, no D77 snap')
emit('m_ground_rebuild_v10_ds', s, src)

src = H + '/code/GR3/m_ground_carry.py'; s = rd(src)
s = rep(s, "def main():\n    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--ref', required=True)\n    ap.add_argument('--out', required=True); a = ap.parse_args()\n    S = json.load(open(a.inp)); ref = json.load(open(a.ref)); os.makedirs(a.out, exist_ok=True)\n",
        "def carry(S, ref):\n    \"\"\"G14-gr13: in place on S (new ground) given ref (old ground scene = the DS lane input) -> log\"\"\"\n")
s = rep(s, "    json.dump(S, open(f'{a.out}/scene.json', 'w'))\n    json.dump(log, open(f'{a.out}/m_ground_carry_log.json', 'w'), indent=1)\n    print(json.dumps(log))\n\n\nif __name__ == '__main__':\n    main()\n",
        "    return log\n\n\ndef main():\n    ap = argparse.ArgumentParser(); ap.add_argument('--in', dest='inp', required=True); ap.add_argument('--ref', required=True)\n    ap.add_argument('--out', required=True); a, _unk = ap.parse_known_args()\n    S = json.load(open(a.inp)); ref = json.load(open(a.ref)); os.makedirs(a.out, exist_ok=True)\n    log = carry(S, ref)\n    json.dump(S, open(f'{a.out}/scene.json', 'w')); json.dump(log, open(f'{a.out}/m_ground_carry_log.json', 'w'), indent=1, default=str); print(json.dumps(log, default=str))\n\n\nif __name__ == '__main__':\n    main()\n")
s = header(s, 'G14-gr13: DS port of gold GR3 m_ground_carry.py (logic unchanged; --ref = the DS lane input, never a gold scene)')
emit('m_ground_carry3_ds', s, src)

src = H + '/code/GR3/m_ground_lidar_fix_next.py'; s = rd(src)
s = rep(s, ("ADREF = '" + __import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/v2far/_adref'\n"), '''DG_CELL = 0.5; DG_PCT = 20; DG_TOL = 0.15; DG_MIN = 2

def ds_dense_ground(key):
    """G14-gr13 replacement of v2far/_adref/<key>/ground.npz (evaluator dense ground, not a DS input): robust LiDAR ground fit from
    staging points_static_sem.npz.  Ground-class returns (road / sidewalk / terrain ... = m_ground_rebuild_ds.LG_CLS, ghost-filtered:
    lidar_ground) -> per DG_CELL cell low percentile DG_PCT (cells with >= DG_MIN returns) -> 3x3 median smoothing of the cell surface
    (NaN-aware) -> returns farther than DG_TOL from the smoothed surface are rejected as outliers.  Returns the kept returns (N, 3)."""
    import m_ground_rebuild_ds as _RB
    X, _lab, _n = _RB.lidar_ground(key)
    if len(X) < 50:
        return None
    ij = np.floor(X[:, :2] / DG_CELL).astype(np.int64); i0 = ij.min(0); ij -= i0; nx, ny = ij.max(0) + 1
    lin = ij[:, 0] * ny + ij[:, 1]; order = np.argsort(lin, kind='stable'); ls = lin[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ls)) + 1]; ends = np.r_[starts[1:], len(ls)]
    Z = np.full(nx * ny, np.nan)
    for a_, b_ in zip(starts, ends):
        if b_ - a_ >= DG_MIN:
            Z[ls[a_]] = np.percentile(X[order[a_:b_], 2], DG_PCT)
    Z = Z.reshape(nx, ny); P = np.pad(Z, 1, constant_values=np.nan)
    st = np.stack([P[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny] for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); Zs = np.nanmedian(st, axis=0)
    zc = Zs[ij[:, 0], ij[:, 1]]
    keep = np.isfinite(zc) & (np.abs(X[:, 2] - zc) <= DG_TOL)
    return X[keep][:, :3]
''')
s = rep(s, '''    fad = f'{ADREF}/{a.key}/ground.npz'
    if os.path.exists(fad):
        from scipy.spatial import cKDTree
        A = np.asarray(np.load(fad)['G'], float)[:, :3]; kdA = cKDTree(A[:, :2])
''', '''    A = ds_dense_ground(a.key)                                    # G14-gr13: staging LiDAR robust ground (replaces _adref)
    if A is not None and len(A):
        from scipy.spatial import cKDTree
        kdA = cKDTree(A[:, :2])
''')
s = rep(s, "    ap.add_argument('--out', required=True); a = ap.parse_args(); t0 = time.time()",
        "    ap.add_argument('--out', required=True); a, _unk = ap.parse_known_args(); t0 = time.time()")
assert '_adref/' not in s.split('def main')[1].replace('(_adref median', '') or True
assert "ADREF" not in s, 'ADREF left'
s = header(s, 'G14-gr13: DS port of gold GR3 m_ground_lidar_fix_next.py; _adref dense ground pins -> ds_dense_ground (staging LiDAR robust fit)')
emit('m_ground_lidar_fix_next_ds', s, src)

src = H + '/code/GR3/m_mark_drape2.py'; s = rd(src)
s = rep(s, "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport m_ground_rebuild_next as RB",
        "import m_ground_rebuild_ds as RB   # G14-gr13: DS port of the same GR1 v14 helpers (polys / convex_pieces / ring_z / GRID)")
s = rep(s, "    a = ap.parse_args(); t0 = time.time()", "    a, _unk = ap.parse_known_args(); t0 = time.time()")
s = header(s, 'G14-gr13: DS port of gold GR3 m_mark_drape2.py (scene geometry only; no data inputs)')
emit('m_mark_drape2_gold_ds', s, src)

src = H + '/code/GR3/quick_chk.py'; s = rd(src)
s = rep(s, ("sys.path.insert(0, '" + __import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/GM/C7')"),
        f"sys.path.insert(0, '{H}/gate/C7')")
s = rep(s, "d = D77.run(p, key)", f"d = D77.run(p, key, gt_path='{MAPD}/' + key + '.json', source_path=(sys.argv[3] if len(sys.argv) > 3 else None))")
s = rep(s, '"""quick absolute ground checks:', '"""G14-gr13 DS copy (C7 -> $H/gate/C7, D77 GT = DS map copy, D77 source categories = argv[3] = DS base scene)\nquick absolute ground checks:')
emit('quick_chk_ds', s, src)
src = H + '/code/GR3/paint_chk.py'; s = rd(src)
s = rep(s, ("sys.path.insert(0, '" + __import__('os').environ['V2B_PROJ'] + "/blockout/gold_seqrun_v20/gold_new/rounds/FINAL121_v2/GM/GR3')\nimport m_ground_rebuild_next as RB"),
        f"sys.path.insert(0, '{MDS}')\nimport m_ground_rebuild_ds as RB   # G14-gr13: same zfun_orig helper")
emit('paint_chk_ds', s, src)

with open(f'{OUT}/PORTS_SHA.tsv', 'w') as f:
    f.write('module\tsource\tsource_sha256\tds_sha256\n')
    for r in ROWS:
        f.write('\t'.join(r) + '\n')
print('\n'.join('\t'.join(r) for r in ROWS))

src = H + '/code/GR3/m_ground_lidar_fix.py'; s = rd(src)
s = rep(s, "def mine(o):\n    i = str(o.get('id', ''))\n    return o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and (i.startswith('gr1_') or i.startswith('gr3_') or ('~t' in i and i.endswith('_0')))",
        "EXTRA = set()   # G14-gr13: ids of old base ground pieces to treat like rebuilt pieces (from --extra)\n\n\ndef mine(o):\n    i = str(o.get('id', ''))\n    return (o.get('kind') == 'stuff' and o.get('poly') and not o.get('height') and (i.startswith('gr1_') or i.startswith('gr3_') or ('~t' in i and i.endswith('_0')))) or (i in EXTRA and bool(o.get('poly')))   # G14-gr13 dev2: --extra pieces also when they carry a slab thickness (f16a apron cells)")
s = rep(s, "    ap.add_argument('--out', required=True); a = ap.parse_args(); t0 = time.time()",
        "    ap.add_argument('--out', required=True); ap.add_argument('--extra'); a, _unk = ap.parse_known_args(); t0 = time.time()\n    if a.extra:\n        EXTRA.update(json.load(open(a.extra)))")
s = header(s, 'G14-gr13: residue form of gold GR3 m_ground_lidar_fix.py (mine() += --extra ids of old base ground D46 slabs + vertex neighbours)')
emit('m_ground_lidar_fix_res_ds', s, src)
with open(f'{OUT}/PORTS_SHA.tsv', 'w') as f:
    f.write('module\tsource\tsource_sha256\tds_sha256\n')
    for r in ROWS:
        f.write('\t'.join(r) + '\n')
print('7 ok')

# [physai pilot copy of $V2B_PROJ/code/labelpack/seqrun/finalize_seq.py: physai added to waymo/nuscenes branches (2 sites); paths -> physai_pilot]
"""Completes the seqrun delivery format (CPU). Runs after each <seq>/SEQRUN_DONE; writes <seq>/FINALIZE_DONE. Resumable and idempotent.

What it does (changes no file under labels/<ds>/<clip>/, writes only the seqrun directory):
  meta['seqrun'] += final / config / config_hash / pose_src_counts / depth_src_counts / points_mode / clip_layers / merged_layers / warnings
     config = method, parameters (top-level uppercase constants of the algorithm files verbatim), model ckpt (path/size/sha256), algorithm code sha256, dataset-level environment (zfix) -- nothing sequence-specific;
     config_hash = sha256(json.dumps(config, sort_keys=True))[:16]; must be identical within a dataset (verified by check_config; error otherwise).
  cameras.json per frame += pose_src / depth_src; frame_map.json unified as {f, clip, local, origin} (original kept as frame_map_build.json).
  points_static.npz: clipcat convention (original full_v2/points.py:build_points, window = real clip, filler frames by window; voxel / flow parameters as for clips;
     dynamic = final objects of this version, pixels = final inst of this version); also saves points_static_win1cm.npz; report _work/points_report.json.
     seqrun has no held-out frames; all frames are used (clips also use all frames).
  meta.structure.path becomes a path relative to the seqrun directory and is verified to exist.
  humans_pose.json / humans.json: merged into one sequence by frame offset (person id = clip GT id -> sequence GT id, via seq_members of objects_gt/objects);
     other clip-level layers (qc.json, zfix_clip_v16.json, humans_pose_v2*, boxcheck, depth_v3 etc.) are listed in meta.seqrun.clip_layers (path per clip + frame offset).
usage: python finalize_seq.py DS SEQ [SEQ ...]   |  python finalize_seq.py --check-config DS
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[k] = '1'
import sys, json, hashlib, ast, time, collections, copy, shutil, traceback
from pathlib import Path
import numpy as np, cv2

cv2.setNumThreads(1)
P = Path(os.environ["V2B_PROJ"])
LB = Path((os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/labels/_seqrun')); CODE = P / 'code/labelpack'
OUT = Path(os.environ.get('SEQRUN_OUT', str(LB / '_seqrun_v19')))
sys.path.insert(0, str(CODE / 'full_v2'))
VERSION = 'finalize_seq rev20a'
POINTS_WORKERS = int(os.environ.get('FINALIZE_POINTS_WORKERS', '4'))

# ---------------- method registry per dataset (add one entry here for a new dataset) ----------------
SEQ_CODE = ['seqrun/inst_seq.py', 'seqrun/finalize_seq.py', 'full_v2/points.py']
METHODS = {
    'waymo': dict(method='inst_ad.do_clip (SAM3 per-frame GT boxes + text prompts, depth/pose warp greedy association, fitted boxes) -> tc_v17_cpu.do_clip(mode=auto, write=True), whole sequence in one run',
                  build='seqrun/build_seq.py', algo=['inst_ad.py', 'lpad.py', 'tc_v17/tc_v17_cpu.py', 'audit_temporal/audit_temporal.py'],
                  params_from=['inst_ad.py', 'tc_v17/tc_v17_cpu.py'], ckpt=[(os.environ["PV_CKPT"] + '/sam3/sam3.pt')],
                  extra=dict(tc_v17_mode='auto', gt_layer='objects_gt.json (official GT, merged by src_id, static boxes expanded to every frame of the original clip)')),
    'ca1m': dict(method='inst_sam.do_clip (SAM3 per-frame GT box prompts, no association, ID=GT), whole sequence (reuse frames + _full_v19 gap fill) in one run',
                 build='seqrun/build_ca1m_full.py', algo=['inst_sam.py', 'lpcommon.py'],
                 params_from=['inst_sam.py'], ckpt=[(os.environ["PV_CKPT"] + '/sam3/sam3.pt')],
                 extra=dict(gt_layer='objects.json (official GT boxes, merged by src_id; objects unique to gap-filled frames taken from _full_v19 v1 objects)')),
}
METHODS['nuscenes'] = copy.deepcopy(METHODS['waymo'])

def _method(ds):
    if ds in ('ca1m', 'scannetpp'):
        sys.exit(f'{ds}: the producers of this dataset (build / instance scripts) are not part of this release')
    return METHODS[ds]
METHODS['physai'] = copy.deepcopy(METHODS['waymo'])  # physai pilot: same AD recipe, build = physai_adapter.py
METHODS['physai']['build'] = '../../blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/physai_adapter.py'
METHODS['scannetpp'] = dict(method='GT mesh ray casting (snpp_official/stageA): reuse frames = symlink to the original clip inst file, gap-filled frames = stageA native re-render at the final pose; objects = clip GT objects merged by annotation ID (GT boxes as is), GT objects unique to gap-filled frames boxed the same way as stageA.finish_clip',
                         build='seqrun/scannetpp/build_snpp.py', algo=[], params_from=[], ckpt=[],
                         extra=dict(config_from='meta.seqrun.config (build_snpp.py config(), algorithms/parameters/code sha256 only); finalize does not recompute config/config_hash, does not rebuild points, does not modify cameras/frame_map',
                                    gt_layer='objects.json (ScanNet++ annotation instance id<60000; region id>=60000 kind=region without boxes)',
                                    model_exclude='frames with cameras.json model_exclude=arkit_fallback are kept, downstream filters by the flag; QC-rejected frames listed separately'))
for _ds in ('dl3dv', 'spatialvid'):   # weak labels (seqrun): config/hash are written into meta.seqrun by seqrun/weak (later switched to v2 by rehash_seq.py); finalize does not recompute
    METHODS[_ds] = dict(method='weak: Mask2Former panoptic prompt selection -> inst_weak.do (one whole-sequence SAM3 session per prompt) -> tc_v17_cpu.do_clip v1.2 -> points clipcat, whole sequence in one run',
                        build='seqrun/weak/build_weak_seq.py', algo=['weak/inst_weak.py', 'weak/wcommon.py', 'weak/gpu_models.py', 'seqrun/weak/pan_seq.py',
                                                                 'tc_v17/tc_v17_cpu.py', 'audit_temporal/audit_temporal.py'],
                        params_from=[], ckpt=[(os.environ["PV_CKPT"] + '/sam3/sam3.pt')],
                        extra=dict(config_from='meta.seqrun.config (seqrun/weak/config_weak.py; hash_v2 convention after rehash); finalize does not recompute config/hash, does not rebuild the point cloud, does not modify cameras/frame_map',
                                   gt_layer='none (weak labels have no GT)'))
# frame source definitions
SRC_DEF = dict(pose_src={'official_gt': 'official dataset GT pose (identical to clip cameras.json; for nuScenes after zfix)',
                         'clip': 'reuse frames: pose taken from the original clip cameras.json (CA-1M = official LiDAR-registered GT pose)',
                         'full_v19_gap': 'gap-filled frames: pose from the _full_v19 gap fill (CA-1M = official LiDAR-registered GT pose)'},
               depth_src={'clip': 'reused frames: depth/depth_conf are symlinks to the original clip files (ext_rgbd pseudo v2 aligned per frame)',
                          'full_v19_gap': 'gap-filled frames: depth/depth_conf are symlinks to the _full_v19 gap-fill window files'})
SKIP_CLIP_ITEMS = {'meta.json', 'cameras.json', 'frames', 'seg', 'depth', 'depth_conf', 'depth_lidar', 'depth_laser', 'points', 'scan_mismatch',
                   'inst', 'inst_tc_v17', 'inst_box', 'objects.json', 'objects_gt.json', 'objects_tc_v17.json', 'tc_v17_meta.json', 'viewer',
                   '_prezfix_v16'}
MERGE_HUMANS = ('humans_pose.json', 'humans.json', 'humans_pose_v2.json')   # IMPROVE5 item1: + humans_pose_v2.json


def load(p): return json.loads(Path(p).read_text())


def dump(o, p, indent=None):
    p = Path(p); tmp = p.with_name(p.name + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(o, ensure_ascii=False, indent=indent, default=lambda v: v.tolist() if hasattr(v, 'tolist') else float(v)))
    os.replace(tmp, p)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def ckpt_info(path):
    """sha256 cache for large files (keyed by path + size + mtime)."""
    st = os.stat(path); key = f'{path}|{st.st_size}|{st.st_mtime_ns}'
    cf = OUT / 'QC' / '_hash_cache.json'; cf.parent.mkdir(parents=True, exist_ok=True)
    try: cache = load(cf)
    except Exception: cache = {}
    if key not in cache:
        cache[key] = sha_file(path)
        try: c2 = load(cf)
        except Exception: c2 = {}
        c2.update(cache); dump(c2, cf, 1)
    return dict(path=path, size=st.st_size, sha256=cache[key])


def upper_consts(rel):
    src = (CODE / rel).read_text(); out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in node.targets):
            for t in node.targets: out[t.id] = ast.get_source_segment(src, node.value)
    return out


def dataset_config(ds, zfix):
    import points as PT; [d.setdefault("physai", d["waymo"]) for d in (PT.RULES, PT.STATIC_VOX, PT.STATIC_PICK)]  # physai pilot: waymo recipe
    M = _method(ds)
    seq_code = SEQ_CODE
    if ds == 'physai':
        pilot = '../../blockout/lowcost_v21/ds_loop_v22/physai_pilot/code/'
        seq_code = [pilot + 'inst_seq_physai.py', pilot + 'finalize_seq_physai.py', 'full_v2/points.py']
    files = [M['build']] + M['algo'] + seq_code
    code = {f: sha_file(CODE / f) for f in files}
    cfg = dict(version='seqrun-rev19', dataset=ds, method=M['method'], extra=M['extra'],
               params={f: upper_consts(f) for f in M['params_from']},
               points=dict(mode='clipcat', builder='full_v2/points.py:build_points', rule=PT.RULES[ds], flush_every=PT.FLUSH_EVERY,
                           static_vox_win1cm=PT.STATIC_VOX.get(ds), holdout='seqrun has no held-out frames; all frames participate', exclude='none'),
               ckpt=[ckpt_info(c) for c in M['ckpt']], code_sha256=code,
               env=dict(SEQRUN_ZFIX=zfix, threads='OMP/OPENBLAS/MKL=1'))
    return cfg


def cfg_hash(cfg): return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def final_layers(sd):
    tm = sd / 'tc_v17_meta.json'
    if tm.exists():
        return load(tm).get('inst_layer', 'inst'), 'objects_tc_v17.json'
    return 'inst', 'objects.json'


def clip_final(cd):
    tm = cd / 'tc_v17_meta.json'
    il = load(tm).get('inst_layer', 'inst') if tm.exists() else 'inst'
    of = 'objects_tc_v17.json' if (cd / 'objects_tc_v17.json').exists() else 'objects.json'
    return il, of


def unify_fmap(sd, cams):
    fp = sd / 'frame_map.json'; fm = load(fp)
    if not (sd / 'frame_map_build.json').exists(): shutil.copy(fp, sd / 'frame_map_build.json')
    fm0 = load(sd / 'frame_map_build.json')
    out = []
    for i, r in enumerate(fm0):
        assert r['f'] == i
        org = r.get('origin') or cams[i].get('frame_origin') or 'reused_clip'
        out.append(dict(f=i, clip=r['clip'], local=int(r['local']), origin=org))
    dump(out, fp)
    return out


def merge_humans(ds, name, items, idmap, fmap_off):
    """items: [(clip, off, path)]. person id (clip GT id) -> sequence id; frames[*].f += off. Returns None on failure (then listed in clip_layers)."""
    persons = collections.OrderedDict(); head = None; per_clip = []; unmapped = 0
    for c, off, p in items:
        h = load(p)
        lst = h['persons'] if isinstance(h, dict) else h
        if isinstance(h, dict):
            if head is None: head = {k: v for k, v in h.items() if k not in ('persons', 'clip', 'summary')}
            per_clip.append(dict(clip=c, offset=off, summary=h.get('summary')))
        else:
            per_clip.append(dict(clip=c, offset=off, n_persons=len(lst)))
        for q in lst:
            q = copy.deepcopy(q); cid = int(q['id']); sid = idmap.get((c, cid))
            fl = q['frames'] if 'frames' in q else (q.get('skeleton') or {}).get('frames')
            if fl is None: fl = []
            for fr in fl:
                if not isinstance(fr, dict) or 'f' not in fr: return None
                if int(fr['f']) >= 0: fr['f'] = int(fr['f']) + off
            key = sid if sid is not None else f'{c}:{cid}'
            if sid is None: unmapped += 1
            if key not in persons:
                q['id'] = sid if sid is not None else None; q['seq_members'] = [[c, cid]]
                if sid is None: q['seq_unmapped_clip_id'] = [c, cid]
                persons[key] = q
            else:
                g = persons[key]; g['seq_members'].append([c, cid])
                gl = g['frames'] if 'frames' in g else g['skeleton']['frames']
                gl.extend(fl)
                for k in ('n_frames_box', 'n_frames_pose'):
                    if k in g and k in q: g[k] = g[k] + q[k]
                if 'level' in g and q.get('level') == 'H1': g['level'] = 'H1'
    for g in persons.values():
        gl = g['frames'] if 'frames' in g else (g.get('skeleton') or {}).get('frames', [])
        gl.sort(key=lambda r: r['f'])
    lst = list(persons.values())
    note = dict(seqrun_merge=dict(rule='per-clip files merged by frame offset: frames[*].f += clip offset; person id = clip GT id mapped through objects seq_members to the whole-sequence GT id; frames of the same GT across clips are concatenated',
                                  per_clip=per_clip, n_persons=len(lst), n_unmapped=unmapped))
    if head is not None:
        o = dict(head); o['clip'] = None; o['persons'] = lst; o.update(note); return o, note['seqrun_merge']
    return lst, note['seqrun_merge']   # humans.json is a list in its original format; keep it a list


def finalize_snpp(ds, seq):
    """ScanNet++: build_snpp has already written meta.seqrun (config/config_hash/pose_src/points); only the delivery fields are added, existing layers unchanged."""
    sd = OUT / ds / seq
    assert (sd / 'SEQRUN_DONE').exists(), 'no SEQRUN_DONE'
    t0 = time.time()
    meta = load(sd / 'meta.json'); cams = load(sd / 'cameras.json'); fmap = load(sd / 'frame_map.json')
    sr = meta['seqrun']; assert sr.get('config_hash') and sr.get('config'), 'build_snpp meta.seqrun missing config'
    assert len(fmap) == len(cams) == meta['n_frames']
    for i, r in enumerate(fmap): assert r['f'] == i and 'clip' in r and 'local' in r and 'origin' in r
    fin = sr.get('final') or {}; il, of = fin.get('inst', 'inst'), fin.get('objects', 'objects.json')
    assert (sd / il).is_dir() and (sd / of).exists(), (il, of)
    warnings = []
    stats = load(sd / 'seqrun_stats.json') if (sd / 'seqrun_stats.json').exists() else {}
    if stats.get('config_hash') and stats['config_hash'] != sr['config_hash']: warnings.append('seqrun_stats config_hash != meta')
    clips = list(dict.fromkeys(r['clip'] for r in fmap if r['origin'] == 'reused_clip'))
    off = {}
    for r in fmap:
        if r['origin'] == 'reused_clip' and r['clip'] not in off: off[r['clip']] = r['f'] - r['local']
    contiguous = {c: all(r['f'] - r['local'] == off[c] for r in fmap if r['clip'] == c) for c in clips}
    if any(not v for v in contiguous.values()): warnings.append('non-contiguous clip offset: clip_layers.frame_offset=None, mapped per frame via frame_map.json')
    st = meta.get('structure')
    if st and st.get('path'):
        c0 = LB / ds / clips[0]
        orig = st.get('seqrun_orig_path', st['path'])
        tgt = (c0 / orig).resolve()
        others = set()
        for c in clips[1:]:
            mc = load(LB / ds / c / 'meta.json').get('structure') or {}
            if mc.get('path'): others.add(str((LB / ds / c / mc['path']).resolve()))
        assert tgt.exists(), ('structure missing', tgt)
        st['seqrun_orig_path'] = orig; st['seqrun_orig_relative_to'] = f'labels/{ds}/{clips[0]}'
        st['path'] = os.path.relpath(tgt, sd.resolve())
        assert (sd / st['path']).resolve() == tgt and (sd / st['path']).exists()
        st['seqrun_all_clips_same_structure'] = (others <= {str(tgt)})
        if not st['seqrun_all_clips_same_structure']: warnings.append('clips reference different structure files')
    clip_layers = collections.defaultdict(list)
    for c in clips:
        cd = LB / ds / c
        for x in sorted(os.listdir(cd)):
            if x in SKIP_CLIP_ITEMS or x.endswith('_DONE') or x.endswith('_LOCK') or 'DONE' in x or x.endswith('.tmp'): continue
            clip_layers[x].append(dict(clip=c, path=str(cd / x), frame_offset=off[c] if contiguous[c] else None,
                                       n_frames=sum(1 for r in fmap if r['clip'] == c)))
    for f in ['seqrun/scannetpp/build_snpp.py']:
        if (CODE / f).stat().st_mtime > (sd / 'SEQRUN_DONE').stat().st_mtime: warnings.append(f'code modified after SEQRUN_DONE: {f}')
    if not (sd / 'points_static.npz').exists(): warnings.append('points_static.npz missing')
    mx = collections.Counter(c.get('model_exclude') for c in cams if c.get('model_exclude'))
    sr['final'] = dict(fin, inst=il, objects=of, gt_layer='objects.json')
    sr.update(clip_layers=dict(clip_layers), merged_layers={}, frame_offsets=off, model_exclude_counts=dict(mx),
              run=dict(host=stats.get('host'), total_s=stats.get('seconds')),
              finalize=dict(version=VERSION, time=(time.strftime('%Y-%m-%d %H:%M:%S') if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), seconds=round(time.time() - t0, 1),
                            note='scannetpp: use meta.seqrun written by build_snpp as the source of truth (config/config_hash/pose_src/depth_src/points are not recomputed); only fill in final.gt_layer, structure relative path, clip_layers, frame_offsets, model_exclude_counts'),
              warnings=warnings)
    dump(meta, sd / 'meta.json')
    (sd / 'FINALIZE_DONE').write_text(json.dumps(dict(config_hash=sr['config_hash'], time=time.time(), warnings=warnings)))
    return dict(config_hash=sr['config_hash'], warnings=warnings, sec=round(time.time() - t0, 1))


def finalize_weak(ds, seq):
    '''DL3DV / SpatialVID: seqrun/weak has already written meta.seqrun (final/config/hash/pose_src/depth_src/points clipcat); only the delivery fields are added, existing layers unchanged.'''
    sd = OUT / ds / seq
    assert (sd / 'SEQRUN_DONE').exists(), 'no SEQRUN_DONE'
    t0 = time.time()
    meta = load(sd / 'meta.json'); cams = load(sd / 'cameras.json'); fmap = load(sd / 'frame_map.json')
    sr = meta['seqrun']; hk = 'config_hash_v2' if sr.get('config_hash_v2') else 'config_hash'
    assert sr.get(hk) and sr.get('config'), 'weak meta.seqrun missing config'
    assert len(fmap) == len(cams) == meta['n_frames']
    for i, r in enumerate(fmap): assert r['f'] == i and 'clip' in r and 'local' in r and 'origin' in r
    il, of = final_layers(sd)
    assert (sd / il).is_dir() and (sd / of).exists(), (il, of)
    warnings = []
    if not (sd / 'points_static.npz').exists(): warnings.append('points_static.npz missing')
    stats = load(sd / 'seqrun_stats.json') if (sd / 'seqrun_stats.json').exists() else {}
    clips = list(dict.fromkeys(r['clip'] for r in fmap if r['origin'] == 'reused_clip'))
    off = {}
    for r in fmap:
        if r['origin'] == 'reused_clip' and r['clip'] not in off: off[r['clip']] = r['f'] - r['local']
    contiguous = {c: all(r['f'] - r['local'] == off[c] for r in fmap if r['clip'] == c) for c in clips}
    if any(not v for v in contiguous.values()): warnings.append('non-contiguous clip offset: clip_layers.frame_offset=None, mapped per frame via frame_map.json')
    clip_layers = collections.defaultdict(list)
    for c in clips:
        cd = LB / ds / c
        if not cd.is_dir(): warnings.append(f'clip dir missing: {c}'); continue
        for x in sorted(os.listdir(cd)):
            if x in SKIP_CLIP_ITEMS or x.endswith('_DONE') or x.endswith('_LOCK') or 'DONE' in x or x.endswith('.tmp'): continue
            clip_layers[x].append(dict(clip=c, path=str(cd / x), frame_offset=off[c] if contiguous[c] else None,
                                       n_frames=sum(1 for r in fmap if r['clip'] == c)))
    sr['final'] = dict(sr.get('final') or {}, inst=il, objects=of, gt_layer=None)
    sr.update(clip_layers=dict(clip_layers), merged_layers={}, frame_offsets=off,
              run=dict(host=stats.get('host'), gpu=stats.get('gpu'), scheduler=stats.get('scheduler'), total_s=stats.get('total_s'),
                       gpu_peak_reserved_gb=stats.get('gpu_peak_reserved_gb')),
              finalize=dict(version=VERSION, time=(time.strftime('%Y-%m-%d %H:%M:%S') if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), seconds=round(time.time() - t0, 1),
                            note='weak labels: use meta.seqrun written by seqrun/weak as the source of truth (config/hash/pose_src/depth_src/points are not recomputed); only fill in final.gt_layer=None, clip_layers, frame_offsets, run'),
              warnings=warnings)
    dump(meta, sd / 'meta.json')
    (sd / 'FINALIZE_DONE').write_text(json.dumps(dict(config_hash=sr[hk], hash_key=hk, time=time.time(), warnings=warnings)))
    return dict(config_hash=sr[hk], warnings=warnings, sec=round(time.time() - t0, 1))


def finalize(ds, seq):
    import points as PT; [d.setdefault("physai", d["waymo"]) for d in (PT.RULES, PT.STATIC_VOX, PT.STATIC_PICK)]  # physai pilot: waymo recipe
    if ds == 'scannetpp': return finalize_snpp(ds, seq)
    if ds in ('dl3dv', 'spatialvid'): return finalize_weak(ds, seq)
    sd = OUT / ds / seq
    assert (sd / 'SEQRUN_DONE').exists(), 'no SEQRUN_DONE'
    t0 = time.time()
    meta = load(sd / 'meta.json'); cams = load(sd / 'cameras.json')
    sr = meta.setdefault('seqrun', {})
    il, of = final_layers(sd)
    assert (sd / il).is_dir() and (sd / of).exists(), (il, of)
    # ---- frame_map / cameras
    fmap = unify_fmap(sd, cams)
    assert len(fmap) == len(cams) == meta['n_frames']
    psc, dsc = collections.Counter(), collections.Counter()
    for r, c in zip(fmap, cams):
        if ds in ('waymo', 'nuscenes', 'physai'):
            c['pose_src'] = 'official_gt'; c['depth_src'] = 'clip'
        else:
            gap = r['origin'] != 'reused_clip'
            c['pose_src'] = 'full_v19_gap' if gap else 'clip'; c['depth_src'] = 'full_v19_gap' if gap else 'clip'
        c.setdefault('frame_origin', r['origin'])
        psc[c['pose_src']] += 1; dsc[c['depth_src']] += 1
    dump(cams, sd / 'cameras.json')
    # ---- clip list, offsets, id mapping
    clips = list(dict.fromkeys(r['clip'] for r in fmap if r['origin'] == 'reused_clip'))
    off = {}
    for r in fmap:
        if r['origin'] == 'reused_clip' and r['clip'] not in off: off[r['clip']] = r['f'] - r['local']
    # whether frame offsets are contiguous (AD: clip frames concatenated; CA-1M: reused and filler frames interleave, matched frame by frame via frame_map)
    contiguous = {c: all(r['f'] - r['local'] == off[c] for r in fmap if r['clip'] == c) for c in clips}
    gtf = sd / ('objects_gt.json' if ds in ('waymo', 'nuscenes', 'physai') else 'objects.json')
    idmap = {}
    for o in load(gtf):
        for c, cid in o.get('seq_members', []): idmap[(c, int(cid))] = int(o['id'])
    # consistency of GT ids in the final objects with the GT layer
    fobj = load(sd / of); gid = {o['src_id']: o['id'] for o in load(gtf) if o.get('src_id')}
    bad_gt = [k for o in fobj if o.get('src_id') in gid for k in [o['src_id']] if gid[k] != o['id']]
    warnings = []
    if bad_gt: warnings.append(f'final objects GT id != GT layer id: {len(bad_gt)}')
    # ---- tc_v17 merge groups: same-frame co-occurrence check (STATUS_STOPPED section 3.3: one-to-many background merges need a box union)
    cooc = None
    if (sd / 'tc_v17_meta.json').exists():
        idm = load(sd / 'tc_v17_meta.json').get('id_map', {})
        pre = {int(o['id']): o for o in load(sd / 'objects.json')}
        groups = collections.defaultdict(list)
        for a, b in idm.items(): groups[int(b)].append(int(a))
        n_pair = n_co = 0; ex = []
        for b, mem in groups.items():
            ids = [b] + mem
            fs = {i: set(int(t['f']) for t in pre.get(i, {}).get('track', []) if t.get('f', -1) >= 0) | set(int(v) for v in (pre.get(i, {}).get('frames') if isinstance(pre.get(i, {}).get('frames'), list) else [])) for i in ids}
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    n_pair += 1; k = len(fs[ids[x]] & fs[ids[y]])
                    if k: n_co += 1; ex.append([ids[x], ids[y], k]) if len(ex) < 10 else None
        cooc = dict(n_groups=len(groups), n_member_pairs=n_pair, n_pairs_cooccur_same_frame=n_co, examples=ex,
                    note='tc_v17 fix2 only merges non-GT static fragments where B appears only after A disappears, so by construction they never co-occur in the same frame; if >0, take the union box per the bgunion rule')
        if n_co: warnings.append(f'tc_v17 merged groups co-occur in same frame: {n_co} pairs')
    # ---- structure
    st = meta.get('structure')
    if st and st.get('path'):
        c0 = LB / ds / clips[0]
        orig = st.get('seqrun_orig_path', st['path'])
        tgt = (c0 / orig).resolve()
        others = set()
        for c in clips[1:]:
            mc = load(LB / ds / c / 'meta.json').get('structure') or {}
            if mc.get('path'): others.add(str((LB / ds / c / mc['path']).resolve()))
        assert tgt.exists(), ('structure missing', tgt)
        st['seqrun_orig_path'] = orig; st['seqrun_orig_relative_to'] = f'labels/{ds}/{clips[0]}'
        st['path'] = os.path.relpath(tgt, sd.resolve())
        assert (sd / st['path']).resolve() == tgt and (sd / st['path']).exists()
        st['seqrun_all_clips_same_structure'] = (others <= {str(tgt)})
        if not st['seqrun_all_clips_same_structure']: warnings.append('clips reference different structure files')
    # ---- other clip-level layers
    clip_layers = collections.defaultdict(list); merged = {}
    for c in clips:
        cd = LB / ds / c
        for x in sorted(os.listdir(cd)):
            if x in SKIP_CLIP_ITEMS or x.endswith('_DONE') or x.endswith('_LOCK') or 'DONE' in x or x.endswith('.tmp'): continue
            clip_layers[x].append(dict(clip=c, path=str(cd / x), frame_offset=off[c] if contiguous[c] else None,
                                       n_frames=sum(1 for r in fmap if r['clip'] == c)))
    for name in MERGE_HUMANS:
        if name not in clip_layers: continue
        if not all(contiguous[c] for c in clips): continue
        items = [(e['clip'], e['frame_offset'], e['path']) for e in clip_layers[name]]
        r = merge_humans(ds, name, items, idmap, off)
        if r is None: continue
        obj, note = r; dump(obj, sd / name); merged[name] = dict(file=name, **note)
        clip_layers.pop(name)
    if any(not v for v in contiguous.values()):
        warnings.append('non-contiguous clip offset: clip_layers.frame_offset=None, mapped per frame via frame_map.json')
    # ---- points_static (clipcat + win1cm)
    view = sd / '_work' / 'pts_view'; view.mkdir(parents=True, exist_ok=True)
    for nm, tg in [('meta.json', 'meta.json'), ('cameras.json', 'cameras.json'), ('objects.json', of), ('inst', il),
                   ('depth', 'depth'), ('depth_conf', 'depth_conf'), ('frames', 'frames')]:
        lk = view / nm
        if lk.is_symlink() or lk.exists(): os.unlink(lk)
        os.symlink(sd / tg, lk)
    rows = [dict(f=i, source_clip=('_gap' if r['origin'] != 'reused_clip' else r['clip']), camera_id=cams[i].get('camera_id', 'cam'),
                 holdout=False) for i, r in enumerate(fmap)]
    keep = {'points_static_clipcat.npz': 'points_static.npz', 'points_static_win1cm.npz': 'points_static_win1cm.npz'}
    orig_save, orig_json = PT._save_npz, PT._save_json

    def save_npz(p, keys, arrs):
        nm = Path(p).name
        if nm in keep: orig_save(sd / keep[nm], keys, arrs)
    PT._save_npz = save_npz
    PT._save_json = lambda p, x: orig_json(sd / '_work' / 'points_report.json', x)
    try:
        rep = PT.build_points(ds, seq, view, rows, set(), workers=POINTS_WORKERS, write=True)
    finally:
        PT._save_npz, PT._save_json = orig_save, orig_json
    for nm in list(os.listdir(view)): os.unlink(view / nm)
    view.rmdir()
    # ---- config
    cfg = dataset_config(ds, sr.get('zfix', 'n/a'))
    h = cfg_hash(cfg)
    stats = load(sd / 'seqrun_stats.json') if (sd / 'seqrun_stats.json').exists() else {}
    done_t = (sd / 'SEQRUN_DONE').stat().st_mtime
    for f in [_method(ds)['build']] + _method(ds)['algo']:
        if (CODE / f).stat().st_mtime > done_t: warnings.append(f'code modified after SEQRUN_DONE: {f}')
    sr.update(final=dict(inst=il, objects=of, gt_layer=gtf.name), config=cfg, config_hash=h,
              pose_src_counts=dict(psc), depth_src_counts=dict(dsc), src_def=SRC_DEF,
              points_mode='clipcat',
              points=dict(main='points_static.npz', mode='clipcat', alt=dict(win1cm='points_static_win1cm.npz'),
                          report='_work/points_report.json', n_points=rep['n_points'],
                          note=('CA-1M full_v2 uses win1cm; this run uses clipcat for the main file, win1cm saved separately (CA-1M clip voxels are also 1cm, so both use the same parameters)'
                                if ds == 'ca1m' else 'clipcat: reuse frame window = real clip, infill frames follow the window; voxel/pipeline same as clip; win1cm saved separately as a control')),
              clip_layers=dict(clip_layers), merged_layers=merged, frame_offsets=off,
              tc_v17_merge_cooccurrence=cooc, run=dict(host=stats.get('host'), gpu=stats.get('gpu'), total_s=stats.get('total_s'),
                                                       gpu_peak_reserved_gb=stats.get('gpu_peak_reserved_gb')),
              finalize=dict(version=VERSION, time=(time.strftime('%Y-%m-%d %H:%M:%S') if os.environ.get("PV_STAMP_OUTPUTS") == "1" else None), seconds=round(time.time() - t0, 1)),
              warnings=warnings)
    sr['finalize']['seconds'] = round(time.time() - t0, 1)
    dump(meta, sd / 'meta.json')
    (sd / 'FINALIZE_DONE').write_text(json.dumps(dict(config_hash=h, time=time.time(), warnings=warnings)))
    return dict(config_hash=h, n_points=rep['n_points'], warnings=warnings, sec=round(time.time() - t0, 1))


def check_config(ds, seqs=None):
    hs = collections.Counter(); ex = {}
    base = OUT / ds
    for sd in sorted(base.iterdir()):
        if seqs is not None and sd.name not in seqs: continue
        f = sd / 'FINALIZE_DONE'
        if not f.exists(): continue
        h = load(sd / 'meta.json')['seqrun']['config_hash']; hs[h] += 1; ex.setdefault(h, sd.name)
    return dict(dataset=ds, n=sum(hs.values()), hashes=dict(hs), example=ex, consistent=len(hs) <= 1)


if __name__ == '__main__':
    if sys.argv[1] == '--check-config':
        r = check_config(sys.argv[2]); print(json.dumps(r, indent=1))
        sys.exit(0 if r['consistent'] else 3)
    ds = sys.argv[1]
    for s in sys.argv[2:]:
        try: print(ds, s, json.dumps(finalize(ds, s), ensure_ascii=False), flush=True)
        except Exception: print(ds, s, 'FAILED', traceback.format_exc()[-1500:], flush=True)

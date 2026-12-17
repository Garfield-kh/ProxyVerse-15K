

import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[k] = '1'
import sys, json, fcntl, hashlib, shutil, time, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finalize_seq as F

NAME = 'humans_pose_v2.json'
VERSION = 'merge_humans_v2 rev20a'
OUT = F.OUT; LB = F.LB
IMP = OUT / 'IMPROVE5'
LOCK = IMP / 'meta.lock'
BK = IMP / '_backup_v1'
MANIFEST = BK / 'MANIFEST_item1.tsv'
EDITS = IMP / 'item1' / 'meta_edits.jsonl'

def seq_offsets(sd):

    fmap = F.load(sd / 'frame_map.json')
    clips = list(dict.fromkeys(r['clip'] for r in fmap if r['origin'] == 'reused_clip'))
    off = {}
    for r in fmap:
        if r['origin'] == 'reused_clip' and r['clip'] not in off: off[r['clip']] = r['f'] - r['local']
    contiguous = {c: all(r['f'] - r['local'] == off[c] for r in fmap if r['clip'] == c) for c in clips}
    nfr = {c: sum(1 for r in fmap if r['clip'] == c) for c in clips}
    return clips, off, contiguous, nfr

def seq_idmap(ds, sd):

    gtf = sd / ('objects_gt.json' if ds in ('waymo', 'nuscenes') else 'objects.json')
    idmap = {}
    for o in F.load(gtf):
        for c, cid in o.get('seq_members', []): idmap[(c, int(cid))] = int(o['id'])
    return idmap

def build_items(ds, sd, meta):

    clips, off, contiguous, nfr = seq_offsets(sd)
    reg = {e['clip']: e for e in (meta.get('seqrun', {}).get('clip_layers') or {}).get(NAME, [])}
    items, src = [], {}
    for c in clips:
        p = LB / ds / c / NAME
        if c in reg:
            e = reg[c]
            assert Path(e['path']).resolve() == p.resolve(), (e['path'], p)
            assert e['frame_offset'] == off[c], (c, e['frame_offset'], off[c])
            items.append((c, e['frame_offset'], e['path'])); src[c] = 'clip_layers'
        elif p.exists():
            items.append((c, off[c], str(p))); src[c] = 'new_clip_file'
    v1 = [c for c in clips if (LB / ds / c / 'humans_pose.json').exists()]
    cov = dict(n_clips=len(clips), n_clips_v1=len(v1), n_clips_v2=len(items),
               clips_v1_without_v2=[c for c in v1 if c not in src], item_src=src)
    return items, off, contiguous, cov

def merge_seq(ds, seq):

    sd = OUT / ds / seq
    meta = F.load(sd / 'meta.json')
    items, off, contiguous, cov = build_items(ds, sd, meta)
    if not items: return None, cov, 'no clip humans_pose_v2.json'
    if not all(contiguous.values()): return None, cov, 'non-contiguous clip offsets'
    r = F.merge_humans(ds, NAME, items, seq_idmap(ds, sd), off)
    if r is None: return None, cov, 'merge_humans returned None (frame format)'
    return r, cov, None

def _sha(p): return F.sha_file(p)

def backup_meta_once(ds, seq, sd):

    rel = Path(ds) / seq / 'meta.json'
    done = set()
    if MANIFEST.exists():
        done = {l.split('\t')[0] for l in MANIFEST.read_text().splitlines() if l.strip()}
    src = str(sd / 'meta.json')
    if src in done: return
    dst = BK / rel
    if dst.exists(): dst = dst.with_name('meta.json.item1')
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    with open(MANIFEST, 'a') as fh: fh.write(f'{src}\t{dst}\t{_sha(dst)}\n')

def write_seq(ds, seq):
    sd = OUT / ds / seq
    r, cov, why = merge_seq(ds, seq)
    if r is None: return dict(status='skip', reason=why, **{k: v for k, v in cov.items() if k != 'item_src'})
    obj, note = r
    obj['seqrun_merge']['by'] = VERSION
    obj['seqrun_merge']['coverage'] = cov
    F.dump(obj, sd / NAME)
    LOCK.parent.mkdir(parents=True, exist_ok=True); EDITS.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, 'a+') as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            backup_meta_once(ds, seq, sd)
            meta = F.load(sd / 'meta.json'); sr = meta.setdefault('seqrun', {})
            cl = sr.setdefault('clip_layers', {}); ml = sr.setdefault('merged_layers', {})
            old_cl = cl.pop(NAME, None)
            prev_ml = ml.get(NAME)
            ent = {k: v for k, v in note.items() if k != 'coverage'}
            ent.update(file=NAME, coverage={k: v for k, v in cov.items() if k != 'item_src'}, time=time.strftime('%Y-%m-%d %H:%M:%S'))
            ml[NAME] = ent
            F.dump(meta, sd / 'meta.json')
            with open(EDITS, 'a') as fh:
                fh.write(json.dumps(dict(ds=ds, seq=seq, time=time.time(), removed_clip_layers=old_cl, prev_merged=prev_ml,
                                         had_clip_layers_entry=old_cl is not None), ensure_ascii=False) + '\n')
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)
    return dict(status='ok', n_persons=note['n_persons'], n_unmapped=note['n_unmapped'], n_clips_v2=cov['n_clips_v2'],
                n_clips_v1=cov['n_clips_v1'])

def all_seqs(ds):
    return sorted(p.name for p in (OUT / ds).iterdir() if (p / 'FINALIZE_DONE').exists())

if __name__ == '__main__':
    if sys.argv[1] == '--all':
        ds = sys.argv[2]; seqs = all_seqs(ds)
    else:
        ds = sys.argv[1]; seqs = sys.argv[2:]
    for s in seqs:
        try: print(ds, s, json.dumps(write_seq(ds, s), ensure_ascii=False), flush=True)
        except Exception: print(ds, s, 'FAILED', traceback.format_exc()[-1500:], flush=True)

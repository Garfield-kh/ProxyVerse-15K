import json, os, shutil, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqpack as SP
P = SP.P
SEQ = SP.SEQ
OUT = os.environ['V2B_PROJ'] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/_staging'
VROOT = os.environ['V2B_PROJ'] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot/_vseq'

def build_full(key, vroot):
    ds, seq = key.split('_', 1)
    S = f'{SEQ}/{ds}/{seq}'
    name = f'{seq}_seq'
    V = f'{vroot}/{key}/{name}'
    if os.path.exists(f'{V}/VSEQ_DONE'):
        return (V, SP.jl(f'{V}/vseq_report.json'))
    os.makedirs(V, exist_ok=True)
    scams = json.load(open(f'{S}/cameras.json'))
    n = len(scams)
    if all(('src_ts' in c for c in scams)):
        t0 = float(scams[0]['src_ts'])
        ts = [(float(c['src_ts']) - t0) * 1e-06 for c in scams]
        trule = 'src_ts'
    else:
        ts = []
        off = 0.0
        last = None
        for c in scams:
            t = float(c.get('t', 0)) + off
            if last is not None and t <= last:
                off = last - float(c.get('t', 0)) + 0.1
                t = float(c.get('t', 0)) + off
            ts.append(t)
            last = t
        trule = 'clip offset'
    assert all((b > a for a, b in zip(ts, ts[1:]))), 'non-monotonic t'
    json.dump([dict(c, t=t) for c, t in zip(scams, ts)], open(f'{V}/cameras.json', 'w'))
    nlay = {}
    for lay in SP.FRAME_LAYERS:
        src = f'{S}/{lay}'
        if not os.path.isdir(src):
            continue
        os.makedirs(f'{V}/{lay}', exist_ok=True)
        k = 0
        ext = '.npz' if lay == 'points' else '.jpg' if lay == 'frames' else '.png'
        for f in range(n):
            p = f'{src}/{f:05d}{ext}'
            if os.path.lexists(p):
                d = f'{V}/{lay}/{f:05d}{ext}'
                if not os.path.lexists(d):
                    os.symlink(p, d)
                k += 1
        nlay[lay] = k
    m = json.load(open(f'{S}/meta.json'))
    st = m.get('structure')
    if isinstance(st, dict) and st.get('path'):
        st = dict(st)
        st['path'] = os.path.normpath(os.path.join(S, st['path']))
        m['structure'] = st
        assert os.path.exists(st['path']), st['path']
    m['n_frames'] = n
    m['clip'] = name
    m['seqfull_v20'] = dict(note='gold_seqrun_v20 step2: the whole seqrun as ONE virtual clip, frame i = seqrun frame i', seqrun_dir=S, t_rule=trule)
    json.dump(m, open(f'{V}/meta.json', 'w'))
    for fn in ('tc_v17_meta.json', 'inst_stats.json', 'qc_seqrun.json', 'humans.json'):
        if os.path.exists(f'{S}/{fn}'):
            shutil.copy(f'{S}/{fn}', f'{V}/{fn}')
    rep = dict(key=key, seqrun=S, n_frames=n, t_rule=trule, layers=nlay, objects={})
    for fn in ('objects.json', 'objects_tc_v17.json', 'objects_gt.json'):
        p = f'{S}/{fn}'
        if not os.path.exists(p):
            continue
        J = json.load(open(p))
        Lo = J if isinstance(J, list) else J.get('objects', [])
        out = []
        collapsed = 0
        for o in Lo:
            o = dict(o)
            tr = list(o.get('track', []) or [])
            if o.get('static') and len(tr) > 1 and all(((b.get('f', -1) or 0) >= 0 for b in tr)) and all((np.allclose(b['center'], tr[0]['center']) and np.allclose(b['size'], tr[0]['size']) and np.allclose(b['R'], tr[0]['R']) for b in tr)):
                tr = [dict(tr[0], f=-1)]
                collapsed += 1
            o['track'] = tr
            out.append(o)
        json.dump(out if isinstance(J, list) else dict(J, objects=out), open(f'{V}/{fn}', 'w'))
        rep['objects'][fn] = dict(n=len(out), static_collapsed=collapsed)
    if ds == 'nuscenes':
        assert (m.get('structure') or {}).get('z_corrected') is True, 'seqrun nuScenes must be z-corrected'
        json.dump(dict(version='zfix-v16b-clip', clip=name, note='gold_seqrun_v20 step2 format stub: the seqrun labels are already zfix-corrected (meta.structure.z_corrected=True, meta.seqrun.zfix=post); no per-frame transform is carried or applied'), open(f'{V}/zfix_clip_v16.json', 'w'))
    rep['humans_pose_v2'] = 'none (seqrun has no pose_v2 layer)'
    json.dump(rep, open(f'{V}/vseq_report.json', 'w'), indent=1)
    open(f'{V}/VSEQ_DONE', 'w').write(time.strftime('%F %T'))
    return (V, rep)

def bridge(key, n):
    b = f'{OUT}/{key}/bridge'
    os.makedirs(b, exist_ok=True)
    json.dump(dict(kind='identity', T_pkg_to_scene=np.eye(4).tolist(), key=key, old_frames=n, package_frames=n, note="gold_seqrun_v20 step2: scene.json / blk / init are built in the seqrun package's own coordinates and frames (no older gold scene exists); package world == scene world, frame i == frame i"), open(f'{b}/LABELS_TO_SCENE.json', 'w'), indent=1)
    json.dump(dict(note='scene frame index (blk, scene.json, frames/frame_XXXX.jpg) -> package frame index (newlabels/): identity', map={str(i): i for i in range(n)}), open(f'{b}/FRAME_MAP.json', 'w'))
if __name__ == '__main__':
    for key in sys.argv[1:]:
        ds = key.split('_')[0]
        t0 = time.time()
        if not os.path.exists(f'{OUT}/{key}/MANIFEST.json'):
            V, rep = build_full(key, VROOT)
            print('vseq', json.dumps(rep)[:500], flush=True)
            pk = SP.SeqPack(key, OUT, V, SP.OBJ_LAYER[ds])
            pk.run()
        F = json.load(open(f'{OUT}/{key}/referee/frames.json'))
        bridge(key, len(F['frames']))
        json.dump(dict(key=key, secs=round(time.time() - t0, 1), objects_layer=SP.OBJ_LAYER[ds], n_frames=len(F['frames'])), open(f'{OUT}/{key}/PACK_v20.json', 'w'))
        print('packed', key, len(F['frames']), round(time.time() - t0, 1), flush=True)

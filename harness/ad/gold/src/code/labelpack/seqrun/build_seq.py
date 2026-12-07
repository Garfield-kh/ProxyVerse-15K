

import json, os, sys, glob, copy
from pathlib import Path

P = Path((__import__("os").environ["V2B_PROJ"]))
LB = P / 'labels'
OUT = Path(os.environ.get('SEQRUN_OUT', str(LB / '_seqrun_pilot_v19')))
LAYERS = {'waymo': [('frames', '.jpg'), ('seg', '.png'), ('depth', '.png'), ('depth_conf', '.png'), ('depth_lidar', '.png')],
          'nuscenes': [('frames', '.jpg'), ('seg', '.png'), ('depth', '.png'), ('depth_conf', '.png'), ('depth_lidar', '.png')],

          'ca1m': [('frames', '.jpg'), ('inst_box', '.png'), ('depth_laser', '.png'), ('depth', '.png'), ('depth_conf', '.png')],
          'scannetpp': [('frames', '.jpg'), ('depth', '.png'), ('depth_conf', '.png')]}

def load(p): return json.loads(Path(p).read_text())
def dump(o, p):
    tmp = str(p) + '.tmp'; Path(tmp).write_text(json.dumps(o)); os.replace(tmp, p)

def clips_of(ds, seq):
    cs = sorted(p for p in (LB / ds).glob(seq + '_c*') if (p / 'meta.json').exists() and (p / 'cameras.json').exists())
    return cs

ZFIX = os.environ.get('SEQRUN_ZFIX', 'pre')

def pick(c, name):

    if ZFIX == 'post': return c / name
    z = c / '_prezfix_v16' / name
    return z if z.exists() else c / name

def build(ds, seq):
    cs = clips_of(ds, seq)
    assert cs, f'no clips {ds} {seq}'
    od = OUT / ds / seq; od.mkdir(parents=True, exist_ok=True)
    if ZFIX == 'post' and ds in ('waymo', 'nuscenes') and ('points', '.npz') not in LAYERS[ds]: LAYERS[ds].append(('points', '.npz'))
    if ZFIX == 'post' and ds == 'ca1m' and ('points', '.npz') not in LAYERS[ds]: LAYERS[ds].append(('points', '.npz'))
    for lay, _ in LAYERS[ds]: (od / lay).mkdir(exist_ok=True)
    cams, fmap, offs = [], [], []
    gt_by_src, gt_list, idmap = {}, [], {}
    for ci, c in enumerate(cs):
        cc = load(pick(c, 'cameras.json')); off = len(cams); offs.append(off)
        for li, cam in enumerate(cc):
            i = off + li
            for lay, suf in LAYERS[ds]:
                if lay == 'inst_box': continue
                s = c / lay / f'{li:05d}{suf}'
                t = od / lay / f'{i:05d}{suf}'
                if s.exists() and not t.exists() and not t.is_symlink(): os.symlink(s, t)
            cam = dict(cam); cam['seq_src_clip'] = c.name; cam['seq_src_frame'] = li
            cams.append(cam); fmap.append(dict(f=i, clip=c.name, clip_index=ci, local=li))
        nF = len(cc)
        objfile = 'objects_gt.json' if ds in ('waymo', 'nuscenes') else 'objects.json'
        for o in load(pick(c, objfile)):
            key = o.get('src_id') if o.get('src_id') is not None else f'{c.name}:{o["id"]}'
            rows = []
            for r in o.get('track', []):
                r = dict(r)
                if r['f'] == -1:
                    if ds in ('waymo', 'nuscenes'):
                        for li in range(nF): rows.append(dict(r, f=off + li, seq_static_from=c.name))
                    else:
                        rows.append(r)
                else:
                    r['f'] = r['f'] + off; rows.append(r)
            if key not in gt_by_src:
                g = copy.deepcopy(o); g['id'] = len(gt_list) + 1; g['seq_members'] = []; g['track'] = []
                for k in ('inst_conf', 'inst_conf_mean'): g.pop(k, None)
                gt_by_src[key] = g; gt_list.append(g)
            g = gt_by_src[key]; g['seq_members'].append([c.name, o['id']]); idmap[(c.name, int(o['id']))] = g['id']
            if ds in ('waymo', 'nuscenes'):
                g['track'] += rows
            elif not g['track']:
                g['track'] = rows
    if ds == 'ca1m':
        import numpy as np, cv2
        for r in fmap:
            t = od / 'inst_box' / f'{r["f"]:05d}.png'
            if t.exists(): continue
            A = cv2.imread(str(LB / ds / r['clip'] / 'inst_box' / f'{r["local"]:05d}.png'), cv2.IMREAD_UNCHANGED)
            lut = np.arange(65536, dtype=np.uint16)
            for (cn, a), b in idmap.items():
                if cn == r['clip']: lut[a] = b
            cv2.imwrite(str(t), lut[A])
    for g in gt_list:
        if ds in ('waymo', 'nuscenes'):
            g['track'] = sorted(g['track'], key=lambda r: r['f'])
            if g.get('static') and any('seq_static_from' in r for r in g['track']):
                g['seq_static_expanded'] = True
    m0 = load(pick(cs[0], 'meta.json'))
    meta = dict(m0); meta['clip'] = seq + '_seq'; meta['n_frames'] = len(cams)
    meta['window'] = dict(full_sequence=True, source_clips=[c.name for c in cs], clip_offsets=offs,
                          note='seqrun v19：clip 输入逐帧软链拼接；关联/后处理整条一次跑')
    meta['seqrun'] = dict(version='seqrun-v19', zfix=ZFIX,
                          inputs=('nuScenes 用 _prezfix_v16 相机/框（clip inst 当时的输入）' if ZFIX == 'pre' else 'nuScenes 用 zfix 后相机/框/点云（交付坐标系）') if ds == 'nuscenes' else 'clip 原文件',
                          reused_layers='frames/seg/depth/depth_conf/depth_lidar/points 为 clip 原文件软链（GT 位姿 + 逐帧 LiDAR 对齐，与 clip 切分无关，不重跑）',
                          rerun_layers='inst / objects（逐帧分割 + 整条关联 + 整条 tc_v17 后处理 + 整条联合拟合框）')
    if ds == 'nuscenes' and ZFIX == 'pre':
        cz = []
        for c in cs: cz += load(c / 'cameras.json')
        assert len(cz) == len(cams); dump(cz, od / 'cameras_postzfix.json')
    dump(meta, od / 'meta.json'); dump(cams, od / 'cameras.json'); dump(fmap, od / 'frame_map.json')
    if ds in ('waymo', 'nuscenes'): dump(gt_list, od / 'objects_gt.json')
    else: dump(gt_list, od / 'objects.json')
    (od / 'BUILD_DONE').write_text(json.dumps(dict(n_frames=len(cams), n_clips=len(cs), n_gt=len(gt_list), boundaries=offs[1:])))
    return len(cams), len(cs), len(gt_list)

if __name__ == '__main__':
    ds = sys.argv[1]
    for s in sys.argv[2:]:
        print(ds, s, build(ds, s), flush=True)

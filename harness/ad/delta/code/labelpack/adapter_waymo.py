import os, sys, time, traceback
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lpad import *
RAW = f'{P}/data/waymo'
CLS = {'vehicle': 'vehicle', 'pedestrian': 'pedestrian', 'cyclist': 'cyclist', 'sign': 'sign'}

def do(seg):
    t0 = time.time()
    src = f'{P}/data/_unused/gt_blockout/waymo/{seg}'
    L0 = jload(f'{src}/scene_L0.json')
    off = np.array(L0['world_origin_offset'], float)
    W, H = (L0['width'], L0['height'])
    dk = L0['distortion_ignored']
    dist = np.array([dk[k] for k in ('k1', 'k2', 'p1', 'p2', 'k3')])
    frames = L0['frames']
    ts = [int(os.path.basename(f['image'])[:-4]) for f in frames]
    K = np.array(frames[0]['K'], float)
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K, (W, H), cv2.CV_32FC1)
    pidx = pseudo_index('waymo', seg)
    pc = PseudoCache()
    Lz = np.load(f'{RAW}/_lidar_pts/{seg}.npz')
    lfr, lts = (Lz['fr'], Lz['ts'])
    o = np.argsort(lfr, kind='stable')
    lxyz, llab, linten, lret = (Lz['xyz'][o], Lz['lab'][o], Lz['inten'][o], Lz['ret'][o])
    st_ = np.searchsorted(lfr[o], np.arange(len(lts) + 1))
    objs_all = [ob for ob in L0['objects'] if ob['kind'] != 'stuff']
    w2c_all = [np.linalg.inv(np.array(f['c2w'], float)) for f in frames]
    rng = np.random.default_rng(0)
    dw = 512
    dh = int(round(H * 512 / W))
    Kd = K * (512 / W)
    Kd[2, 2] = 1
    clips = split_clips(len(frames))
    outs = []
    for ci, idx in enumerate(clips):
        clip = f'{seg}_c{ci}'
        out = f'{LB}/waymo/{clip}'
        if os.path.exists(f'{out}/STAGE_A_DONE'):
            outs.append(clip)
            continue
        for sub in ('frames', 'points', 'depth', 'depth_conf', 'depth_lidar', 'seg'):
            os.makedirs(f'{out}/{sub}', exist_ok=True)
        a = idx[0]
        cams = []
        dstats = []
        pose_dev = []
        npts = []
        nopseudo = 0
        for li, gi in enumerate(idx):
            f = frames[gi]
            im = cv2.imread(f'{RAW}/_frames/{seg}/FRONT/{ts[gi]}.jpg')
            und = cv2.remap(im, m1, m2, cv2.INTER_LINEAR)
            cv2.imwrite(f'{out}/frames/{li:05d}.jpg', und, [cv2.IMWRITE_JPEG_QUALITY, 92])
            sg = cv2.imread(f'{src}/seg/{gi:04d}.png', cv2.IMREAD_UNCHANGED)
            sg = cv2.remap(sg, m1, m2, cv2.INTER_NEAREST, borderValue=255)
            cv2.imwrite(f'{out}/seg/{li:05d}.png', cv2.resize(sg, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST))
            c2w = np.array(f['c2w'], float)
            cams.append(dict(t=round(f['t'] - frames[a]['t'], 6), K=K.tolist(), c2w=c2w.tolist(), src_ts=ts[gi], src_frame=gi))
            j = int(np.argmin(np.abs(lts - ts[gi])))
            s0, s1 = (st_[j], st_[j + 1])
            sel = np.arange(s0, s1)
            if len(sel) > 200000:
                sel = np.sort(rng.choice(sel, 200000, replace=False))
            npts.append(save_points(f'{out}/points/{li:05d}.npz', lxyz[sel] - off, np.round(c2w[:3, 3]), inten=linten[sel].astype(np.float16), lab=llab[sel], ret=lret[sel], lidar_dt_us=np.array(int(lts[j] - ts[gi]))))
            if ts[gi] in pidx:
                z = pc.get(*pidx[ts[gi]])
                pose_dev.append(float(np.abs(z['c2w'][:3, 3] - off - c2w[:3, 3]).max()) + float(np.abs(z['c2w'][:3, :3] - c2w[:3, :3]).max()))
                d, cf, s = merge_depth(z['depth'], z['conf'], z['lidar'])
                write_depth(f'{out}/depth/{li:05d}.png', d)
                cv2.imwrite(f'{out}/depth_conf/{li:05d}.png', cf)
                write_depth(f'{out}/depth_lidar/{li:05d}.png', z['lidar'].astype(np.float32))
                dstats.append(s)
                Kd = z['K']
                dh, dw = z['depth'].shape
            else:
                nopseudo += 1
                dstats.append(None)
        for li, s in enumerate(dstats):
            if s is None:
                for sub in ('depth', 'depth_lidar'):
                    cv2.imwrite(f'{out}/{sub}/{li:05d}.png', np.zeros((dh, dw), np.uint16))
                cv2.imwrite(f'{out}/depth_conf/{li:05d}.png', np.zeros((dh, dw), np.uint8))
        jdump(cams, f'{out}/cameras.json')
        objs = []
        fl = {gi: li for li, gi in enumerate(idx)}
        for ob in objs_all:
            if ob['kind'] == 'static':
                b = ob['boxes'][0]
                cor = box_corners(b['center'], b['size'], b['R'])
                if not any((in_view(cor, w2c_all[gi], K, W, H) for gi in idx[::3])):
                    continue
                tr = [dict(f=-1, center=b['center'], size=b['size'], R=b['R'], key=True, interp=False)]
            else:
                tr = [dict(f=fl[b['frame']], center=b['center'], size=b['size'], R=b['R'], key=True, interp=False) for b in ob['boxes'] if b['frame'] in fl]
                if not tr or not any((in_view(box_corners(t['center'], t['size'], t['R']), w2c_all[idx[t['f']]], K, W, H) for t in tr)):
                    continue
            cc = np.array([t['center'] for t in tr])
            objs.append(dict(id=len(objs) + 1, src_id=ob['id'], cls=CLS[ob['category']], cls_src='gt', cls_conf=1.0, box_src='gt', static=ob['kind'] == 'static', kind=ob['kind'], moving=bool(len(cc) > 1 and np.linalg.norm(cc[-1] - cc[0]) > 1.0), track=tr))
        jdump(objs, f'{out}/objects_gt.json')
        ok = [s for s in dstats if s]
        hist = np.sum([s['hist'] for s in ok], 0) if ok else np.zeros(5)
        a3 = [s['absrel_conf3'] for s in ok if s['absrel_conf3'] is not None]
        aa = [s['absrel_all'] for s in ok if s['absrel_all'] is not None]
        from collections import Counter
        meta = dict(dataset='waymo', clip=clip, seq=seg, src=src, fps=L0['fps'], W=W, H=H, n_frames=len(idx), window=dict(clip_index=ci, n_clips=len(clips), src_frames=[idx[0], idx[-1] + 1], seq_frames=len(frames)), world_origin_offset=off.tolist(), world='Waymo world shifted to the first vehicle pose, as in conv_waymo; z up, meters', undistort=f'cv2.initUndistortRectifyMap(K, dist={dk}, newK=K), same as external pseudo_v2', depth_scale=DEPTH_SCALE, depth_res_scale=round(dw / W, 6), depth_hw=[dh, dw], K_depth=Kd.tolist(), inst_res_scale=0.5, seg_res_scale=0.5, seg_classes=CS, seg_model='nvidia/segformer-b5-finetuned-cityscapes-1024-1024 (flip TTA); undistorted converter seg/', points_format='xyz_cm int16 + origin, world coordinates; inten f16, lab(propagated Waymo lidar_segmentation), ret', license='Waymo Open Dataset License (non-commercial)', ego_human=False, n_objects=len(objs), cls_count=dict(Counter((o['cls'] for o in objs))))
        jdump(meta, f'{out}/meta.json')
        jdump(dict(frames_without_pseudo=nopseudo, pose_dev_pseudo_vs_conv_max=round(max(pose_dev), 6) if pose_dev else None, depth_conf_frac={str(k): round(float(hist[k] / max(hist.sum(), 1)), 4) for k in range(5)}, pseudo_vs_lidar_absrel_conf3=round(float(np.mean(a3)), 4) if a3 else None, pseudo_vs_lidar_absrel_all=round(float(np.mean(aa)), 4) if aa else None, lidar_px_per_frame=round(float(np.mean([s['n_lidar'] for s in ok])), 1) if ok else 0, lidar_agree_frac=round(float(np.sum([s['n_agree'] for s in ok]) / max(np.sum([s['n_lidar'] for s in ok]), 1)), 4), points_per_frame=dict(mean=int(np.mean(npts)), min=int(np.min(npts))), runtime_s=round(time.time() - t0, 1)), f'{out}/adapter_qc.json')
        open(f'{out}/STAGE_A_DONE', 'w').write('1')
        outs.append(clip)
    print(seg, outs, f'{time.time() - t0:.0f}s', flush=True)
if __name__ == '__main__':
    for s in sys.argv[1:]:
        try:
            do(s)
        except Exception:
            print(s, 'FAILED', traceback.format_exc()[-1500:], flush=True)
            os.makedirs(f'{LB}/waymo/_failed', exist_ok=True)
            open(f'{LB}/waymo/_failed/{s}.txt', 'w').write(traceback.format_exc())

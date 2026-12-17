import os, pickle, sys, time, traceback
from collections import Counter
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lpad import *
RAW = f'{P}/data/nuscenes/trainval'

def q2R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

def slerp(q0, q1, a):
    q0, q1 = (np.asarray(q0, float), np.asarray(q1, float))
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = (-q1, -d)
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)

def TT(q, t):
    M = np.eye(4)
    M[:3, :3] = q2R(q)
    M[:3, 3] = t
    return M

def kind_of(name):
    return 'human' if name.startswith('human.pedestrian') else 'static' if name.startswith(('movable_object', 'static_object')) else 'dynamic'

def do(scene):
    t0 = time.time()
    X = pickle.load(open(f'{LBS}/_nus_index/{scene}.pkl', 'rb'))
    src = f'{P}/data/_unused/gt_blockout/nuscenes/{scene}'
    cams = X['cams']
    lids = X['lids']
    lt = np.array([l['ts'] for l in lids])
    W, H = (cams[0]['W'], cams[0]['H'])
    c2ws = [TT(c['ego_q'], c['ego_t']) @ TT(c['cs_q'], c['cs_t']) for c in cams]
    off = np.round(c2ws[0][:3, 3], 3)
    for M in c2ws:
        M[:3, 3] -= off
    ts = np.array([c['ts'] for c in cams])
    w2cs = [np.linalg.inv(M) for M in c2ws]
    Ks = [np.array(c['K'], float) for c in cams]
    fps = round(1000000.0 / np.median(np.diff(ts)), 3)
    pidx = pseudo_index('nuscenes', scene)
    pc = PseudoCache()
    nseg = len(os.listdir(f'{src}/seg'))
    tracks = {}
    for it, A in X['anns'].items():
        bx = A['boxes']
        at = np.array([b['ts'] for b in bx])
        tr = np.array([b['t'] for b in bx]) - off
        sz = np.array([[b['s'][1], b['s'][0], b['s'][2]] for b in bx])
        qs = np.array([b['q'] for b in bx])
        smp = {b['sample'] for b in bx}
        tol = 50000
        rows = {}
        for i in np.where((ts >= at[0] - tol) & (ts <= at[-1] + tol))[0]:
            if len(at) == 1:
                c, s_, q = (tr[0], sz[0], qs[0])
            else:
                j = int(np.clip(np.searchsorted(at, ts[i], side='right') - 1, 0, len(at) - 2))
                al = float(np.clip((ts[i] - at[j]) / (at[j + 1] - at[j]), 0, 1))
                c = (1 - al) * tr[j] + al * tr[j + 1]
                s_ = (1 - al) * sz[j] + al * sz[j + 1]
                q = slerp(qs[j], qs[j + 1], al)
            key = bool(cams[i]['key'] and cams[i]['sample'] in smp)
            k_near = int(np.argmin(np.abs(at - ts[i])))
            rows[int(i)] = dict(center=np.round(c, 4).tolist(), size=np.round(s_, 4).tolist(), R=np.round(q2R(q), 6).tolist(), key=key, interp=not key, dt_key_ms=round(float(np.min(np.abs(at - ts[i]))) / 1000, 1), attr=bx[k_near]['attr'], vis=bx[k_near]['vis'], npts=bx[k_near]['npts'])
        if rows:
            tracks[it] = (A['cls'], rows)
    clips = split_clips(len(cams))
    outs = []
    rng = np.random.default_rng(0)
    for ci, idx in enumerate(clips):
        clip = f'{scene}_c{ci}'
        out = f'{LB}/nuscenes/{clip}'
        if os.path.exists(f'{out}/STAGE_A_DONE'):
            outs.append(clip)
            continue
        for sub in ('frames', 'points', 'depth', 'depth_conf', 'depth_lidar', 'seg'):
            os.makedirs(f'{out}/{sub}', exist_ok=True)
        a = idx[0]
        cj = []
        dstats = []
        pose_dev = []
        npts = []
        nopseudo = 0
        dw = 512
        dh = int(round(H * 512 / W))
        Kd = Ks[a] * (512 / W)
        Kd[2, 2] = 1
        for li, gi in enumerate(idx):
            c = cams[gi]
            im = cv2.imread(f"{RAW}/{c['file']}")
            cv2.imwrite(f'{out}/frames/{li:05d}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            sp = f'{src}/seg/{gi:04d}.png'
            sg = cv2.imread(sp, cv2.IMREAD_UNCHANGED) if gi < nseg and os.path.exists(sp) else np.full((H, W), 255, np.uint8)
            cv2.imwrite(f'{out}/seg/{li:05d}.png', cv2.resize(sg, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST))
            cj.append(dict(t=round((c['ts'] - cams[a]['ts']) / 1000000.0, 6), K=Ks[gi].tolist(), c2w=c2ws[gi].tolist(), src_ts=int(c['ts']), src_frame=gi, keyframe=bool(c['key'])))
            l = lids[int(np.argmin(np.abs(lt - c['ts'])))]
            p = np.fromfile(f"{RAW}/{l['file']}", dtype=np.float32).reshape(-1, 5)
            p = p[np.linalg.norm(p[:, :2], axis=1) > 2.5]
            Twl = TT(l['ego_q'], l['ego_t']) @ TT(l['cs_q'], l['cs_t'])
            xyz = p[:, :3].astype(np.float64) @ Twl[:3, :3].T + Twl[:3, 3] - off
            npts.append(save_points(f'{out}/points/{li:05d}.npz', xyz, np.round(c2ws[gi][:3, 3]), inten=p[:, 3].astype(np.float16), ring=p[:, 4].astype(np.int8), lidar_dt_us=np.array(int(l['ts'] - c['ts']))))
            if int(c['ts']) in pidx:
                z = pc.get(*pidx[int(c['ts'])])
                pose_dev.append(float(np.abs(z['c2w'][:3, 3] - off - c2ws[gi][:3, 3]).max()) + float(np.abs(z['c2w'][:3, :3] - c2ws[gi][:3, :3]).max()))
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
        jdump(cj, f'{out}/cameras.json')
        objs = []
        fl = {gi: li for li, gi in enumerate(idx)}
        for it, (name, rows) in tracks.items():
            tr = [dict(f=fl[gi], **r) for gi, r in sorted(rows.items()) if gi in fl]
            if not tr or not any((in_view(box_corners(t['center'], t['size'], t['R']), w2cs[idx[t['f']]], Ks[idx[t['f']]], W, H) for t in tr)):
                continue
            cc = np.array([t['center'] for t in tr])
            kd = kind_of(name)
            mv = any(('moving' in x or 'with_rider' in x for t in tr for x in t['attr']))
            objs.append(dict(id=len(objs) + 1, src_id=it, cls=name, cls_src='gt', cls_conf=1.0, box_src='gt', kind=kd, static=kd == 'static', moving=bool(mv or (len(cc) > 1 and np.linalg.norm(cc[-1] - cc[0]) > 1.0)), n_key=sum((t['key'] for t in tr)), track=tr))
        jdump(objs, f'{out}/objects_gt.json')
        ok = [s for s in dstats if s]
        hist = np.sum([s['hist'] for s in ok], 0) if ok else np.zeros(5)
        a3 = [s['absrel_conf3'] for s in ok if s['absrel_conf3'] is not None]
        aa = [s['absrel_all'] for s in ok if s['absrel_all'] is not None]
        meta = dict(dataset='nuscenes', clip=clip, seq=scene, src=src, fps=fps, W=W, H=H, n_frames=len(idx), window=dict(clip_index=ci, n_clips=len(clips), src_frames=[idx[0], idx[-1] + 1], seq_frames=len(cams)), world_origin_offset=off.tolist(), world='nuScenes global coordinates (original ego_pose, no zfix) shifted to first camera position; z up, meters', undistort='none (nuScenes images already undistorted)', depth_scale=DEPTH_SCALE, depth_res_scale=round(dw / W, 6), depth_hw=[dh, dw], K_depth=np.asarray(Kd).tolist(), inst_res_scale=0.5, seg_res_scale=0.5, seg_classes=CS, seg_model='nvidia/segformer-b5-finetuned-cityscapes-1024-1024 (flip TTA); converter seg/', points_format='xyz_cm int16 + origin, world coordinates; inten f16, ring; nearest LIDAR_TOP sweep (20 Hz), lidar_dt_us=lidar-camera time offset', license='nuScenes (CC BY-NC-SA 4.0, non-commercial)', ego_human=False, keyframes=[li for li, gi in enumerate(idx) if cams[gi]['key']], n_objects=len(objs), cls_count=dict(Counter((o['cls'] for o in objs))))
        jdump(meta, f'{out}/meta.json')
        jdump(dict(frames_without_pseudo=nopseudo, pose_dev_pseudo_vs_ours_max=round(max(pose_dev), 6) if pose_dev else None, depth_conf_frac={str(k): round(float(hist[k] / max(hist.sum(), 1)), 4) for k in range(5)}, pseudo_vs_lidar_absrel_conf3=round(float(np.mean(a3)), 4) if a3 else None, pseudo_vs_lidar_absrel_all=round(float(np.mean(aa)), 4) if aa else None, lidar_px_per_frame=round(float(np.mean([s['n_lidar'] for s in ok])), 1) if ok else 0, lidar_agree_frac=round(float(np.sum([s['n_agree'] for s in ok]) / max(np.sum([s['n_lidar'] for s in ok]), 1)), 4), points_per_frame=dict(mean=int(np.mean(npts)), min=int(np.min(npts))), seg_frames=nseg, cam_frames=len(cams), runtime_s=round(time.time() - t0, 1)), f'{out}/adapter_qc.json')
        open(f'{out}/STAGE_A_DONE', 'w').write('1')
        outs.append(clip)
    print(scene, outs, f'{time.time() - t0:.0f}s', flush=True)
if __name__ == '__main__':
    for s in sys.argv[1:]:
        try:
            do(s)
        except Exception:
            print(s, 'FAILED', traceback.format_exc()[-1500:], flush=True)
            os.makedirs(f'{LB}/nuscenes/_failed', exist_ok=True)
            open(f'{LB}/nuscenes/_failed/{s}.txt', 'w').write(traceback.format_exc())

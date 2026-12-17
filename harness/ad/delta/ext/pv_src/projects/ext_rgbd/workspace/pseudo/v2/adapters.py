"""Dataset adapters for the LiDAR route. Each adapter lists sequences and yields, per sequence, frames as dicts:
  img   : path to the source image (any format PIL reads), or an np.uint8 HxWx3 array (e.g. after undistortion)
  K     : 3x3 pinhole intrinsics at source resolution (distortion already removed if any)
  c2w   : 4x4 camera-to-world, OpenCV axes (x right, y down, z forward), metres
  pts   : callable -> (M,3) LiDAR points of the sweep closest in time, in the SAME world frame (metres)
  t     : timestamp (int, microseconds or frame index)
plus seq-level fps (for choosing multi-view neighbours)."""
import glob, gzip, json, os, pickle
from pathlib import Path
import numpy as np

RAW = Path((os.environ["V2B_PROJ"] + '/data'))   # v2b cleanup: data/raw split into data/<ds> and data/_unused/<ds>
INDOOR = Path((os.environ["PV_EXT"] + '/ext_rgbd/data/indoor_raw'))


def quat2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def T(q, t):
    M = np.eye(4); M[:3, :3] = quat2R(q); M[:3, 3] = t; return M


class PandaSet:
    name, fps = 'pandaset', 10

    def seqs(self):
        P = RAW / '_unused/pandaset/pandaset'
        return sorted(p.name for p in P.iterdir() if (p / 'lidar').exists() and (p / 'camera/front_camera').exists())

    def frames(self, s):
        import pandas as pd
        cam = RAW / '_unused/pandaset/pandaset' / s / 'camera/front_camera'
        poses = json.load(open(cam / 'poses.json')); kk = json.load(open(cam / 'intrinsics.json'))
        K = np.array([[kk['fx'], 0, kk['cx']], [0, kk['fy'], kk['cy']], [0, 0, 1]])
        out = []
        for i, p in enumerate(poses):
            c2w = T([p['heading'][k] for k in 'wxyz'], [p['position'][k] for k in 'xyz'])
            lp = RAW / '_unused/pandaset/pandaset' / s / 'lidar' / f'{i:02d}.pkl.gz'
            out.append(dict(img=str(cam / f'{i:02d}.jpg'), K=K, c2w=c2w, t=i,
                            pts=(lambda lp=lp: pd.read_pickle(lp)[['x', 'y', 'z']].values.astype(np.float64))))
        return out


class DDAD:
    name, fps = 'ddad', 10

    def seqs(self):
        return sorted(p.name for p in (RAW / '_unused/ddad/ddad_train_val').iterdir() if p.is_dir())

    def frames(self, s):
        D = RAW / '_unused/ddad/ddad_train_val' / s
        sc = json.load(open(glob.glob(str(D / 'scene_*.json'))[0])); data = {d['key']: d for d in sc['data']}
        cal = json.load(open(glob.glob(str(D / 'calibration/*.json'))[0]))
        k = cal['intrinsics'][cal['names'].index('CAMERA_01')]
        K = np.array([[k['fx'], 0, k['cx']], [0, k['fy'], k['cy']], [0, 0, 1]])
        pose = lambda p: T([p['rotation'][a] for a in ('qw', 'qx', 'qy', 'qz')], [p['translation'][a] for a in 'xyz'])
        out = []
        from datetime import datetime
        tus = lambda x: int(datetime.fromisoformat(x['id']['timestamp'].replace('Z', '+')).timestamp() * 1e6)
        for smp in sorted(sc['samples'], key=tus):
            cam = lid = None
            for key in smp['datum_keys']:
                d = data[key]
                if d['id']['name'] == 'CAMERA_01': cam = d['datum']['image']
                if d['id']['name'] == 'LIDAR': lid = d['datum']['point_cloud']
            if not (cam and lid):
                continue
            Tl = pose(lid['pose'])
            f = D / lid['filename']
            out.append(dict(img=str(D / cam['filename']), K=K, c2w=pose(cam['pose']), t=tus(smp),
                            pts=(lambda f=f, Tl=Tl: (np.load(f)['data'][:, :3].astype(np.float64) @ Tl[:3, :3].T + Tl[:3, 3]))))
        return out


class Waymo:
    """FRONT camera; images undistorted (k1,k2,p1,p2,k3) with the same K; LiDAR = all 5 lasers from _lidar_pts (world frame)."""
    name, fps = 'waymo', 10
    CV2WAYMO = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)

    def seqs(self):
        return sorted(p.stem for p in (RAW / 'waymo/_lidar_pts').glob('*.npz') if (RAW / 'waymo/_frames' / p.stem / 'FRONT').exists())

    def frames(self, s):
        import pandas as pd, cv2
        W = RAW / 'waymo'
        cal = pd.read_parquet(W / 'camera_calibration' / f'{s}.parquet'); cal = cal[cal['key.camera_name'] == 1].iloc[0]
        g = lambda k: float(cal[f'[CameraCalibrationComponent].intrinsic.{k}'])
        K = np.array([[g('f_u'), 0, g('c_u')], [0, g('f_v'), g('c_v')], [0, 0, 1]])
        dist = np.array([g('k1'), g('k2'), g('p1'), g('p2'), g('k3')])
        v_from_c = np.asarray(cal['[CameraCalibrationComponent].extrinsic.transform'], float).reshape(4, 4)
        ci = pd.read_parquet(W / 'camera_image' / f'{s}.parquet', columns=['key.camera_name', 'key.frame_timestamp_micros', '[CameraImageComponent].pose.transform'])
        ci = ci[ci['key.camera_name'] == 1].sort_values('key.frame_timestamp_micros')
        img_pose = {int(t): np.asarray(p, float).reshape(4, 4) for t, p in zip(ci['key.frame_timestamp_micros'], ci['[CameraImageComponent].pose.transform'])}
        z = np.load(W / '_lidar_pts' / f'{s}.npz')
        fr, xyz, lts = z['fr'], z['xyz'], z['ts']
        o = np.argsort(fr, kind='stable'); fr, xyz = fr[o], xyz[o]
        st = np.searchsorted(fr, np.arange(len(lts) + 1))
        out = []
        for f in sorted((W / '_frames' / s / 'FRONT').glob('*.jpg')):
            t = int(f.stem)
            if t not in img_pose:
                continue
            j = int(np.argmin(np.abs(lts - t)))
            c2w = img_pose[t] @ v_from_c @ self.CV2WAYMO

            def img(f=f):
                im = cv2.imread(str(f))[:, :, ::-1]
                return cv2.undistort(im, K, dist)
            out.append(dict(img=img, K=K, c2w=c2w, t=t, pts=(lambda j=j: xyz[st[j]:st[j + 1]])))
        return out


class NuScenes:
    """CAM_FRONT at full rate (samples + sweeps, ~12 Hz); LiDAR = nearest LIDAR_TOP sweep (20 Hz) moved to world with its ego pose."""
    name, fps = 'nuscenes', 12
    _db = None

    def _load(self):
        if NuScenes._db is None:
            m = RAW / 'nuscenes/trainval/v1.0-trainval'; J = lambda n: json.load(open(m / f'{n}.json'))
            db = dict(scenes={s['name']: s for s in J('scene')}, cs={c['token']: c for c in J('calibrated_sensor')},
                      ep={e['token']: e for e in J('ego_pose')})
            sens = {s['token']: s['channel'] for s in J('sensor')}
            s2scene = {s['token']: s['scene_token'] for s in J('sample')}
            by = {}
            for r in J('sample_data'):
                ch = sens[db['cs'][r['calibrated_sensor_token']]['sensor_token']]
                if ch in ('CAM_FRONT', 'LIDAR_TOP'):
                    by.setdefault((s2scene[r['sample_token']], ch), []).append(r)
            db['by'] = by; NuScenes._db = db
        return NuScenes._db

    def seqs(self):
        return sorted(self._load()['scenes'])

    def frames(self, s):
        db = self._load(); N = RAW / 'nuscenes/trainval'; st = db['scenes'][s]['token']
        cams = sorted(db['by'][(st, 'CAM_FRONT')], key=lambda r: r['timestamp'])
        lids = sorted(db['by'][(st, 'LIDAR_TOP')], key=lambda r: r['timestamp']); lt = np.array([r['timestamp'] for r in lids])
        ep, cs = db['ep'], db['cs']
        TT = lambda d: T(d['rotation'], d['translation'])
        out = []
        for c in cams:
            if not (N / c['filename']).exists():
                continue
            l = lids[int(np.argmin(np.abs(lt - c['timestamp'])))]
            Twl = TT(ep[l['ego_pose_token']]) @ TT(cs[l['calibrated_sensor_token']])
            f = N / l['filename']
            out.append(dict(img=str(N / c['filename']), K=np.array(cs[c['calibrated_sensor_token']]['camera_intrinsic']),
                            c2w=TT(ep[c['ego_pose_token']]) @ TT(cs[c['calibrated_sensor_token']]), t=int(c['timestamp']),
                            pts=(lambda f=f, Twl=Twl: np.fromfile(f, dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64) @ Twl[:3, :3].T + Twl[:3, 3])))
        return out


ADAPTERS = {a.name: a for a in (PandaSet, DDAD, Waymo, NuScenes)}


class CA1M:
    """Apple CA-1M captures (tar): wide RGB 1024x768; poses = gt/RT.json (camera-to-world, refined); depth anchor =
    laser-scanner rendered gt/depth.png (512x384, gt/depth/K.json) back-projected to world (not the iPad LiDAR)."""
    name, fps = 'ca1m', 10
    TARS = [RAW / 'ca1m/val', Path((os.environ["PV_EXT"] + '/ext_rgbd/data/gt100_raw/ca1m'))]

    def seqs(self):
        out = {}
        for d in self.TARS:
            for t in sorted(d.glob('*.tar')):
                out.setdefault(t.stem.split('-')[-1], str(t))
        self._paths = out
        return sorted(out)

    def frames(self, s):
        import io, tarfile
        if not hasattr(self, '_paths'):
            self.seqs()
        tf = tarfile.open(self._paths[s]); names = tf.getnames(); root = names[0].split('/')[0]
        stamps = sorted({n.split('/')[1].split('.')[0] for n in names if n.endswith('.wide/image.png')})
        rd = lambda p: tf.extractfile(f'{root}/{p}').read()
        out, size0 = [], None
        for st in stamps:
            b = f'{st}.'
            try:
                K = np.array(json.loads(rd(b + 'gt/image/K.json'))); RT = np.array(json.loads(rd(b + 'gt/RT.json')))
                Kd = np.array(json.loads(rd(b + 'gt/depth/K.json')))
            except KeyError:
                continue

            def img(b=b):
                return np.array(Image.open(io.BytesIO(rd(b + 'wide/image.png'))).convert('RGB'))

            def pts(b=b, Kd=Kd, RT=RT):
                d = np.array(Image.open(io.BytesIO(rd(b + 'gt/depth.png')))).astype(np.float32) / 1000.
                v, u = np.nonzero(d > 0.1); z = d[v, u]
                p = np.stack([(u + .5 - Kd[0, 2]) / Kd[0, 0] * z, (v + .5 - Kd[1, 2]) / Kd[1, 1] * z, z], 1)
                return p @ RT[:3, :3].T + RT[:3, 3]
            sz = json.loads(rd(b.rstrip('.') + '._wide/image/size')) if f'{root}/{st}._wide/image/size' in names else None
            out.append(dict(img=img, K=K, c2w=RT, t=int(st), pts=pts, size=tuple(sz) if sz else None))
        return out


class ARKitScenes:
    """3DOD subset as downloaded: lowres_wide RGB 256x192 + lowres_depth (iPad LiDAR, mm) + per-frame .pincam + lowres_wide.traj.
    traj line: t, axis-angle(3), translation(3) = world-to-camera (ARKitScenes convention) -> inverted here."""
    name, fps = 'arkitscenes', 10
    ROOTS = [RAW / '_unused/arkitscenes', INDOOR / 'arkitscenes']  # second = zips we extracted ourselves (v2b raw left untouched)

    def seqs(self):
        self._dir = {}
        for r in self.ROOTS:
            for p in sorted(r.iterdir()) if r.exists() else []:
                if (p / p.name / f'{p.name}_frames' / 'lowres_depth').exists():
                    self._dir.setdefault(p.name, p / p.name / f'{p.name}_frames')
        return sorted(self._dir)

    def frames(self, s):
        import cv2
        if not hasattr(self, '_dir'):
            self.seqs()
        D = self._dir[s]
        tr = np.loadtxt(D / 'lowres_wide.traj')
        if tr.ndim == 1:
            tr = tr[None]
        w2c = {}
        for r in tr:
            M = np.eye(4); M[:3, :3] = cv2.Rodrigues(r[1:4])[0]; M[:3, 3] = r[4:7]; w2c[round(r[0], 3)] = M
        keys = np.array(sorted(w2c))
        out = []
        for f in sorted((D / 'lowres_wide').glob('*.png')):
            ts = float(f.stem.split('_')[1]); k = keys[np.argmin(np.abs(keys - ts))]
            if abs(k - ts) > 0.05:
                continue
            w, h, fx, fy, cx, cy = np.loadtxt(D / 'lowres_wide_intrinsics' / (f.stem + '.pincam'))
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); c2w = np.linalg.inv(w2c[k])

            def pts(f=f, K=K, c2w=c2w):
                d = np.array(Image.open(D / 'lowres_depth' / f.name)).astype(np.float32) / 1000.
                v, u = np.nonzero(d > 0.1); z = d[v, u]
                p = np.stack([(u + .5 - K[0, 2]) / K[0, 0] * z, (v + .5 - K[1, 2]) / K[1, 1] * z, z], 1)
                return p @ c2w[:3, :3].T + c2w[:3, 3]
            out.append(dict(img=str(f), K=K, c2w=c2w, t=int(ts * 1000), pts=pts))
        return out


class ScanNetPP:
    """ScanNet++ processed release (scannetpp_hf tars, extracted to INDOOR/scannetpp): undistorted images/, depth/ = depth
    rendered from the laser-scan mesh (uint16 mm, same size as the image), scene_{iphone,dslr}_metadata.npz with
    trajectories = camera-to-world (OpenCV, metres; checked by reprojection: 0.04% median error) and intrinsics.
    Two sequences per scene: <scene>_iphone (video, every 10th frame of 60 fps -> 6 fps) and <scene>_dslr (photo walk).
    The mesh depth bleeds at thin foreground edges (VGGT-Omega appendix B); the LiDAR-contradiction rule only marks
    such pixels conf 1, the label itself is still the model median."""
    name = 'scannetpp'
    R = INDOOR / 'scannetpp'
    fps = 6

    def seqs(self):
        out = []
        for d in sorted(self.R.iterdir()) if self.R.exists() else []:
            if (d / '.ok').exists():
                out += [f'{d.name}_{k}' for k in ('iphone', 'dslr') if (d / f'scene_{k}_metadata.npz').exists()]
        return out

    def frames(self, s):
        sc, kind = s.rsplit('_', 1); D = self.R / sc
        self.fps = 6 if kind == 'iphone' else 4
        z = np.load(D / f'scene_{kind}_metadata.npz')
        out = []
        for i, (n, T, K) in enumerate(zip(z['images'], z['trajectories'], z['intrinsics'])):
            stem = str(n).rsplit('.', 1)[0]
            f, fd = D / 'images' / f'{stem}.jpg', D / 'depth' / f'{stem}.png'
            if not (f.exists() and fd.exists()) or not np.isfinite(T).all():
                continue
            t = int(stem.split('_')[1]) * 1000 // 60 if kind == 'iphone' else i * 250

            def pts(fd=fd, K=K, T=T):
                d = np.array(Image.open(fd)).astype(np.float32) / 1000.
                v, u = np.nonzero(d > 0.1); z_ = d[v, u]
                p = np.stack([(u + .5 - K[0, 2]) / K[0, 0] * z_, (v + .5 - K[1, 2]) / K[1, 1] * z_, z_], 1)
                return p @ T[:3, :3].T + T[:3, 3]
            with Image.open(f) as im:
                size = im.size
            out.append(dict(img=str(f), K=K, c2w=T, t=t, pts=pts, size=size))
        return out


from PIL import Image
ADAPTERS.update({a.name: a for a in (CA1M, ARKitScenes, ScanNetPP)})

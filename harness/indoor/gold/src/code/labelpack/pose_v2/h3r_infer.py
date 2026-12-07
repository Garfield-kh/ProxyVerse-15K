

import os, sys, argparse, time, json
import numpy as np, torch, cv2, roma
import torch.nn.functional as F

H3 = (__import__("os").environ["V2B_PROJ"] + '/gitclone/Human3R')
P = (__import__("os").environ["V2B_PROJ"])
OUT = os.environ.get('POSE_V2_OUT', f'{P}/labels/_pose_v2_v16') + '/h3r_raw'
os.chdir(H3); sys.path.insert(0, H3)
import types
for _m in ('pyrender',):
    sys.modules.setdefault(_m, types.ModuleType(_m))
from add_ckpt_path import add_path_to_dust3r
CK = f'{P}/ckpt/human3r/human3r_896L.pth'
add_path_to_dust3r(f'{H3}/src/x.pth')
from src.dust3r.inference import inference_recurrent_lighter
from src.dust3r.model import ARCroco3DStereo
from src.dust3r.utils.image import ImgNorm
from src.dust3r.utils.camera import pose_encoding_to_camera
from src.dust3r.post_process import estimate_focal_knowing_depth
from src.dust3r.utils import SMPL_Layer
from dust3r.utils.geometry import get_camera_parameters
SMPLX_TO_SMPL24 = list(range(22)) + [28, 43]
SIZE = 512

def load_views(d, img_res):
    fs = sorted(os.listdir(f'{d}/frames'))
    views, geo = [], None
    K_mhmr = get_camera_parameters(img_res, device='cpu')
    for i, fn in enumerate(fs):
        im = cv2.imread(f'{d}/frames/{fn}')[:, :, ::-1]
        H1, W1 = im.shape[:2]
        s = SIZE / max(W1, H1)
        W, H = round(W1 * s), round(H1 * s)
        cx, cy = W // 2, H // 2
        hw, hh = ((2 * cx) // 16) * 8, ((2 * cy) // 16) * 8
        x0, y0 = cx - hw, cy - hh
        small = cv2.resize(np.ascontiguousarray(im), (W, H), interpolation=cv2.INTER_LANCZOS4)[y0:y0 + 2 * hh, x0:x0 + 2 * hw]

        ox0, oy0, ow, oh = x0 / s, y0 / s, 2 * hw / s, 2 * hh / s
        sc = img_res / max(2 * hw, 2 * hh)
        nw, nh = int(2 * hw * sc), int(2 * hh * sc)
        M = np.array([[nw / ow, 0, -ox0 * nw / ow], [0, nh / oh, -oy0 * nh / oh]], np.float32)
        big = cv2.warpAffine(np.ascontiguousarray(im), M, (nw, nh), flags=cv2.INTER_AREA)
        pad = np.full((img_res, img_res, 3), 0, np.uint8)
        pt, pl = (img_res - nh) // 2, (img_res - nw) // 2
        bt = ImgNorm(big)
        bigt = torch.full((3, img_res, img_res), -1.0); bigt[:, pt:pt + nh, pl:pl + nw] = bt
        views.append({"img": ImgNorm(small)[None], "ray_map": torch.full((1, 6, 2 * hh, 2 * hw), torch.nan),
                      "true_shape": torch.from_numpy(np.int32([[2 * hh, 2 * hw]])), "idx": i, "instance": str(i),
                      "camera_pose": torch.eye(4)[None], "img_mask": torch.tensor(True)[None],
                      "ray_mask": torch.tensor(False)[None], "update": torch.tensor(True)[None],
                      "reset": torch.tensor(False)[None], "img_mhmr": bigt[None], "K_mhmr": K_mhmr})
        geo = dict(W1=W1, H1=H1, s=s, x0=x0, y0=y0, w=2 * hw, h=2 * hh)
    return views, geo

def run(model, ds, clip, layer):
    d = f'{P}/labels/{ds}/{clip}'
    views, geo = load_views(d, model.mhmr_img_res)
    t0 = time.time()
    with torch.no_grad():
        out, _ = inference_recurrent_lighter(views, model, 'cuda', verbose=False, use_ttt3r=True)
    pred = out['pred']
    poses = torch.cat([pose_encoding_to_camera(p['camera_pose'].clone()).cpu() for p in pred], 0)
    pself = torch.cat([p['pts3d_in_self_view'].cpu() for p in pred], 0)
    B, H, W, _ = pself.shape
    pp = torch.tensor([W // 2, H // 2]).float().repeat(B, 1)
    focal = estimate_focal_knowing_depth(pself, pp, focal_mode='weiszfeld')
    conf = torch.cat([p['conf_self'].cpu() for p in pred], 0)
    dep = F.avg_pool2d(pself[..., 2][:, None], 2)[:, 0].numpy().astype(np.float16)
    cf = F.avg_pool2d(conf[:, None], 2)[:, 0].numpy().astype(np.float16)
    rec = {k: [] for k in ('f', 'pid', 'score', 'rotvec', 'shape', 'transl', 'j24_cam', 'loc', 'expression')}
    for f, p in enumerate(pred):
        if 'smpl_shape' not in p or p['smpl_shape'].shape[1] == 0:
            continue
        sh = p['smpl_shape'][0].cpu().float(); rv = roma.rotmat_to_rotvec(p['smpl_rotmat'][0].cpu().float())
        tr = p['smpl_transl'][0].cpu().float(); n = sh.shape[0]
        ex = p.get('smpl_expression', [None])[0]
        ex = ex.cpu().float() if ex is not None else None
        K = torch.eye(3)[None].repeat(n, 1, 1); K[:, 0, 0] = K[:, 1, 1] = focal[f]; K[:, :2, 2] = pp[f]
        with torch.no_grad():
            o = layer(rv, sh, tr, None, None, K=K, expression=ex)
        ids = p.get('smpl_id', None)
        ids = ids[0].cpu().numpy() if ids is not None else -np.ones(n)
        sc = p.get('smpl_scores', None)
        loc = p.get('smpl_loc', None)
        for k in range(n):
            rec['f'].append(f); rec['pid'].append(int(ids[k]))
            rec['score'].append(float('nan')); rec['rotvec'].append(rv[k].numpy()); rec['shape'].append(sh[k].numpy())
            rec['transl'].append(tr[k].numpy()); rec['j24_cam'].append(o['smpl_j3d'][k][SMPLX_TO_SMPL24].numpy())
            rec['loc'].append(loc[0][k].cpu().numpy() if loc is not None and loc[0].shape[0] == n else np.full(2, np.nan))
            rec['expression'].append(ex[k].numpy() if ex is not None else np.zeros(10, np.float32))
    os.makedirs(f'{OUT}/{ds}', exist_ok=True)
    o = f'{OUT}/{ds}/{clip}.npz'
    np.savez(o + '.tmp.npz', **{k: np.array(v) for k, v in rec.items()}, c2w=poses.numpy(), focal=focal.numpy(),
             pp=pp.numpy(), depth_half=dep, conf_half=cf, geo=json.dumps(geo), hw=np.array([H, W]))
    os.replace(o + '.tmp.npz', o)
    return B, len(rec['f']), time.time() - t0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--list', required=True)
    a = ap.parse_args()
    items = [l.split() for l in open(a.list) if l.strip()]
    model = ARCroco3DStereo.from_pretrained(CK).to('cuda').eval()
    layer = SMPL_Layer(type='smplx', gender='neutral', num_betas=10, kid=False, person_center='head')
    for ds, clip in items:
        if os.path.exists(f'{OUT}/{ds}/{clip}.npz'):
            continue
        try:
            B, n, t = run(model, ds, clip, layer)
            print(ds, clip, 'frames', B, 'person-frames', n, f'{t:.0f}s', flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print('FAIL', ds, clip, e, flush=True)
        torch.cuda.empty_cache()
    print('H3R DONE', flush=True)

if __name__ == '__main__':
    main()

"""GPU stage: per sequence run semantic masks + DA3-Giant + VGGT-Omega + Pi3X + MoGe-2.
All depths resized to the working resolution (long side 512). usage: run_models.py WORKER_ID N_WORKERS"""
import glob, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image

SEQ = Path((os.environ["PV_EXT"] + '/ext_rgbd/data/seqs'))
CK = Path(os.environ["PV_EXT"])
WORK_LONG = 512
DYN = [0, 1, 19, 20, 21, 22, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64]
SKY = 27
dev = 'cuda'


def work_hw(w, h):
    s = WORK_LONG / max(w, h); return round(h * s), round(w * s)


def rs(x, hw, mode='bilinear'):
    """x: (N,H,W) np -> (N,h,w)"""
    t = torch.from_numpy(np.ascontiguousarray(x)).float()[:, None]
    return F.interpolate(t, size=hw, mode=mode, **({} if mode == 'nearest' else {'align_corners': False}))[:, 0].numpy()


class Models:
    def __init__(self):
        from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor
        p = CK / 'ext_v2b/ckpt/m2f_mapillary'
        self.m2f_proc = AutoImageProcessor.from_pretrained(p)
        self.m2f = Mask2FormerForUniversalSegmentation.from_pretrained(p).to(dev).eval().half()
        from depth_anything_3.api import DepthAnything3
        self.da3 = DepthAnything3.from_pretrained(str(CK / 'ext_depth/ckpt/DA3-GIANT-1.1')).to(dev).eval()
        from vggt_omega.models import VGGTOmega
        self.vo = VGGTOmega().to(dev).eval()
        self.vo.load_state_dict(torch.load(CK / 'ext_v2b/ckpt/vggt_omega/vggt_omega_1b_512.pt', map_location='cpu', weights_only=True))
        sys.path.insert(0, str(CK / 'ext_rgbd/gitclone/Pi3'))
        from pi3.models.pi3x import Pi3X
        self.pi3 = Pi3X.from_pretrained(str(CK / 'ext_rgbd/ckpt/pi3x')).to(dev).eval()
        from moge.model.v2 import MoGeModel
        self.moge = MoGeModel.from_pretrained(str(CK / 'ext_v2b/ckpt/moge2/model.pt')).to(dev).eval()

    @torch.no_grad()
    def masks(self, ims, hw):
        out = []
        for im in ims:
            inp = self.m2f_proc(images=im, return_tensors='pt').to(dev)
            o = self.m2f(pixel_values=inp['pixel_values'].half())
            seg = self.m2f_proc.post_process_semantic_segmentation(o, target_sizes=[hw])[0].cpu().numpy()
            out.append(seg)
        seg = np.stack(out).astype(np.uint8)
        return np.isin(seg, DYN), seg == SKY, seg

    @torch.no_grad()
    def run_da3(self, paths, hw):
        p = self.da3.inference(paths, process_res=504)
        ext = p.extrinsics  # w2c (N,3,4) or (N,4,4)
        if ext.shape[-2] == 3:
            ext = np.concatenate([ext, np.tile([[[0, 0, 0, 1]]], (len(ext), 1, 1))], 1)
        K = p.intrinsics.copy(); dh, dw = p.depth.shape[1:]
        K[:, 0] *= hw[1] / dw; K[:, 1] *= hw[0] / dh
        return dict(depth=rs(p.depth, hw), conf=rs(p.conf, hw) if p.conf is not None else None,
                    c2w=np.linalg.inv(ext), K=K)

    @torch.no_grad()
    def run_vo(self, paths, hw):
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera
        imgs = load_and_preprocess_images(paths, image_resolution=512).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pr = self.vo(imgs)
        ext, K = encoding_to_camera(pr['pose_enc'].float(), pr['images'].shape[-2:])
        d = pr['depth'][0, ..., 0].float().cpu().numpy(); dh, dw = d.shape[1:]
        K = K[0].cpu().numpy().copy(); K[:, 0] *= hw[1] / dw; K[:, 1] *= hw[0] / dh
        ext = ext[0].cpu().numpy(); ext = np.concatenate([ext, np.tile([[[0, 0, 0, 1]]], (len(ext), 1, 1))], 1)
        return dict(depth=rs(d, hw), conf=rs(pr['depth_conf'][0].float().cpu().numpy(), hw), c2w=np.linalg.inv(ext), K=K)

    @torch.no_grad()
    def run_pi3(self, ims, hw):
        W, H = ims[0].size; s = (255000 / (W * H)) ** .5
        w14, h14 = max(14, round(W * s / 14) * 14), max(14, round(H * s / 14) * 14)
        x = torch.stack([torch.from_numpy(np.array(im.resize((w14, h14), Image.BICUBIC))).permute(2, 0, 1) for im in ims]).float().div(255).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            r = self.pi3(x[None])
        lp = r['local_points'][0].float()
        d = lp[..., 2].cpu().numpy()
        conf = torch.sigmoid(r['conf'][0, ..., 0].float()).cpu().numpy()
        return dict(depth=rs(d, hw), conf=rs(conf, hw), c2w=r['camera_poses'][0].float().cpu().numpy(), K=None)

    @torch.no_grad()
    def run_moge(self, ims, hw):
        ds, Ks = [], []
        for im in ims:
            x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255).to(dev)
            o = self.moge.infer(x)
            d = o['depth'].float().cpu().numpy(); d[~np.isfinite(d)] = 0
            ds.append(d)
            k = o['intrinsics'].float().cpu().numpy().copy(); k[0] *= hw[1]; k[1] *= hw[0]; Ks.append(k)
        return dict(depth=rs(np.stack(ds), hw), conf=None, c2w=None, K=np.stack(Ks))


def main(wid, nw):
    seqs = sorted(p for p in SEQ.iterdir() if (p / 'meta.json').exists())
    seqs = [p for i, p in enumerate(seqs) if i % nw == wid]
    M = Models()
    for sd in seqs:
        out = sd / 'preds.npz'
        if out.exists():
            continue
        t0 = time.time()
        try:
            paths = sorted(str(p) for p in (sd / 'images').glob('*.jpg'))
            ims = [Image.open(p).convert('RGB') for p in paths]
            hw = work_hw(*ims[0].size)
            dyn, sky, seg = M.masks(ims, hw)
            res = {'dyn': dyn, 'sky': sky}
            for name, fn, arg in [('da3', M.run_da3, paths), ('vo', M.run_vo, paths), ('pi3', M.run_pi3, ims), ('moge', M.run_moge, ims)]:
                r = fn(arg, hw)
                for k, v in r.items():
                    if v is not None:
                        res[f'{name}_{k}'] = v.astype(np.float32)
            np.savez_compressed(str(out) + '.tmp.npz', **res)
            os.replace(str(out) + '.tmp.npz', out)
            print(sd.name, 'ok', round(time.time() - t0, 1), 's', flush=True)
        except Exception:
            print(sd.name, 'FAILED', traceback.format_exc(), flush=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))

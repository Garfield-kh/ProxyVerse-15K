"""Optional control-only crop: an index entry with ctl_crop=[top,bottom,left,right] (fractions of the control video size) has its
control video cropped by this amount first, then goes through the usual crop -> resize of common.read_video. Used for clips whose
proxy rendering has one padded row more than the camera image (e.g. 1024x684 proxy vs 1024x683 frames: ctl_crop=[0, 1/684, 0, 0]).
Entries without ctl_crop are read exactly as before. Usage: import ctl_crop; ctl_crop.install(common)
"""
import numpy as np, cv2

_ORIG = {}


def crop_ctl_frames(a, cc):
    """a: [F,H,W,C]; cc: [t,b,l,r] as fractions of the control height/width."""
    H, W = a.shape[1:3]
    t, b, l, r = round(cc[0] * H), round(cc[1] * H), round(cc[2] * W), round(cc[3] * W)
    return a[:, t:H - b, l:W - r]


def make_read_video(common):
    orig = _ORIG.setdefault(id(common), common.read_video)

    def read_video(path, idxs, out_wh, e=None, cell=None):
        cc = e.get("ctl_crop") if e else None
        if not cc or path != (e.get("ctl") or e.get("d43")):
            return orig(path, idxs, out_wh, e, cell)
        import decord
        a = decord.VideoReader(path, num_threads=1).get_batch(list(idxs)).asnumpy()
        if cell:
            H, W = a.shape[1:3]; a = a[:, round(cell[1] * H):round(cell[3] * H), round(cell[0] * W):round(cell[2] * W)]
        a = common._crop(crop_ctl_frames(a, cc), e)
        if (a.shape[2], a.shape[1]) != out_wh:
            a = np.stack([cv2.resize(x, out_wh, interpolation=cv2.INTER_AREA) for x in a])
        return a
    read_video._ctl_crop_installed = True
    return read_video


def install(common):
    """Replace common.read_video (idempotent). Returns True when active."""
    if getattr(common.read_video, "_ctl_crop_installed", False):
        return True
    common.read_video = make_read_video(common)
    return True

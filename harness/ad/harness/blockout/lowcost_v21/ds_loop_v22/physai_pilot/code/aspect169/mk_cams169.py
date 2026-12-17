"""aspect80 (task 2, option a): re-undistort the front_wide f-theta frames to a 16:9 pinhole view, display only.
  python mk_cams80.py KEY [KEY ...]
Same optical axis / same c2w / same frame list as raw/<KEY>/cams.json (physai_a0.py); only K + crop change:
  f = 960 / tan(40 deg)  (horizontal FOV 80 deg at 1920 wide);
  valid rows = same rule as physai_a0 (central 80 % band valid fisheye and not ego mask, contiguous around the axis);
  valid height >= 1080 -> 1920 x 1080 window, bottom row = lowest valid row (keeps the near road, trims sky);
  valid height <  1080 -> full valid height, width = height * 16 / 9 centred (narrower than 80 deg).
Output $PP/aspect80/<KEY>/: frames/%05d.jpg (1024 x 576), cams169.json {width, height, hfov_eff_deg, frames:[{K, c2w}]} at 1024 x 576.
Nothing in raw/, _staging/ or any scene is touched; err_c / gates are not computed here."""
import sys, os, json, numpy as np, pandas as pd, cv2
PP = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
CAM = "camera_front_wide_120fov"; OW, OH = 1024, 576


def one(key):
    m0 = json.load(open(f"{PP}/raw/{key}/meta0.json")); d = m0["src"]; cid = m0["clip_uuid"]
    cams0 = json.load(open(f"{PP}/raw/{key}/cams.json"))
    intr = pd.read_parquet(f"{d}/calibration/camera_intrinsics.offline.parquet").xs(cid, level=0).loc[CAM]
    p = json.loads(intr.model_parameters); W0, H0 = p["resolution"]; pp = np.array(p["principal_point"])
    a2p = np.polynomial.Polynomial(p["angle_to_pixeldist_poly"]); c, dd, e = p["linear_cde"]; A = np.array([[c, dd], [e, 1.0]])
    mask = cv2.imdecode(np.frombuffer(intr.ego_mask_image_png, np.uint8), cv2.IMREAD_GRAYSCALE) > 0
    f = (1920 / 2) / np.tan(np.radians(47.25))

    def proj(U, V):
        X = np.stack([U / f, V / f, np.ones_like(U)], -1); th = np.arccos(1 / np.linalg.norm(X, axis=-1)); r = a2p(th)
        dirn = X[..., :2] / np.maximum(np.linalg.norm(X[..., :2], axis=-1), 1e-9)[..., None]
        return th, (r[..., None] * dirn) @ A.T + pp
    rows = np.arange(-2000, 2000); cols = np.linspace(-1920 / 2 * 0.8, 1920 / 2 * 0.8, 64)
    U, V = np.meshgrid(cols, rows); th, uv = proj(U, V)
    inb = (th < p["max_angle"]) & (uv[..., 0] >= 0) & (uv[..., 0] < W0 - 1) & (uv[..., 1] >= 0) & (uv[..., 1] < H0 - 1)
    ui = np.clip(uv[..., 0].astype(int), 0, W0 - 1); vi = np.clip(uv[..., 1].astype(int), 0, H0 - 1)
    good = (inb & ~mask[vi, ui]).all(1); i0 = np.where(rows == 0)[0][0]; a = b = i0
    while a - 1 >= 0 and good[a - 1]: a -= 1
    while b + 1 < len(rows) and good[b + 1]: b += 1
    top, bot = int(rows[a]), int(rows[b]); Hv = bot - top + 1
    if Hv >= 1080:
        W, H = 1920, 1080; top = bot - 1079; left = -960
    else:
        H = Hv - Hv % 2; W = int(round(H * 16 / 9)); W -= W % 2; left = -W // 2
    # source pixel maps for the W x H window (pixel (x,y) -> ray (left + x, top + y) / f)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64) + left, np.arange(H, dtype=np.float64) + top)
    _, uvm = proj(uu, vv); uvm = uvm.astype(np.float32); m1, m2 = uvm[..., 0].copy(), uvm[..., 1].copy()
    s = OW / W; K = [[f * s, 0, -left * s], [0, f * s, -top * s], [0, 0, 1.0]]
    out = f"{PP}/aspect169/{key}"; os.makedirs(f"{out}/frames", exist_ok=True)
    want = {c_["src_frame"]: i for i, c_ in enumerate(cams0)}
    dec = cv2.VideoCapture(f"{d}/{cid}.{CAM}.mp4"); fi = 0; done = 0
    while done < len(want):
        ok, img = dec.read()
        if not ok: break
        if fi in want:
            und = cv2.remap(img, m1, m2, cv2.INTER_LINEAR); und = cv2.resize(und, (OW, OH), interpolation=cv2.INTER_AREA)
            cv2.imwrite(f"{out}/frames/{want[fi]:05d}.jpg", und, [cv2.IMWRITE_JPEG_QUALITY, 92]); done += 1
        fi += 1
    dec.release(); assert done == len(want), (key, done, len(want))
    hfov = 2 * np.degrees(np.arctan(W / 2 / f)); vfov = np.degrees(np.arctan(-top / f) + np.arctan((top + H) / f))
    json.dump(dict(key=key, width=OW, height=OH, src_window=dict(W=W, H=H, left=left, top=top, f=f, valid_rows=[int(rows[a]), bot]),
                   hfov_eff_deg=round(hfov, 1), vfov_deg=round(vfov, 1), rig=("ppy~540" if abs(pp[1] - 540) < 40 else "ppy~750"),
                   frames=[dict(frame=i, K=K, c2w=c_["c2w"], t=c_["t"]) for i, c_ in enumerate(cams0)]), open(f"{out}/cams169.json", "w"))
    print(key, "window", W, H, "hfov", round(hfov, 1), "vfov", round(vfov, 1), flush=True)


for k in sys.argv[1:]: one(k)

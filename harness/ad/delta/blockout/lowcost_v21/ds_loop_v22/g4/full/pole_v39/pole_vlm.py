#!/usr/bin/env python3
"""pole_vlm.py SCENE OUT.jsonl [--crops DIR] [--dist 40] [--max 40]
Targeted question (pole_v39): what kind of pole is each pole / traffic light in the photo.
Project a box "from the pole base up to 7.5 m, 5 m to each side" onto the 2 clearest front-view frames, mark the pole with a red box, ask Qwen a 1-of-7 choice.
The production path uses Qwen only (qwen3.8 gateway)."""
import json, os, sys, argparse, base64, math, urllib.request
from concurrent.futures import ThreadPoolExecutor as E
import numpy as np, cv2
EP = os.environ.get('VLM_EP', (__import__("os").environ.get('V2B_QWEN_BASE', '<unset:V2B_QWEN_BASE>') + '/v1/chat/completions'))
MODEL = os.environ.get('VLM_MODEL', 'qwen3.8'); PAR = int(os.environ.get('VLM_PAR', '8'))
XK = dict(chat_template_kwargs={'enable_thinking': False}) if 'qwen3.8' in MODEL else {}
Q = ("The narrow red box marks where a vertical pole should stand next to a road. "
     "Look at the TOP of this pole. Which is it? Answer with exactly one word:\n"
     "mast_arm = a long horizontal arm (longer than about 3 m) goes from the top of the pole out over the road; traffic lights or signs usually hang from it\n"
     "lights_on_pole = traffic signal heads are mounted directly on the vertical pole, no long arm\n"
     "street_lamp = a street light: lamp head on a short arm or on top of the pole\n"
     "sign_pole = a post carrying a road sign panel\n"
     "plain_pole = a bare pole or utility pole with no arm, lamp, sign or signal\n"
     "not_pole = the red box does not contain a pole standing on the ground (only sky, tree, building, or the pole is outside the box)\n"
     "unclear = too dark, too small, blocked\n"
     "One word only.")
OPT = ('mast_arm', 'lights_on_pole', 'street_lamp', 'sign_pole', 'plain_pole', 'not_pole', 'unclear')
QD = ("In this photo, the pole in the red box has a long horizontal arm over the road. "
      "Does the arm extend to the LEFT or to the RIGHT of the pole in the image? One word: left, right, or unclear.")
OD = ('left', 'right', 'unclear')
QSIG = ("Look at the long horizontal arm on top of the pole in the red box. Do TRAFFIC SIGNAL LIGHTS (boxes with red/yellow/green lamps) hang from this arm? "
        "A street lamp (one light fixture at the end of a curved arm) does NOT count. One word: signals, lamp_only, or unclear.")
OSIG = ('signals', 'lamp_only', 'unclear')
CATS = ('pole', 'traffic light', 'traffic_light')

def b64(im): return base64.b64encode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()
def call(ims, q, opts):
    C = [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64(im)}} for im in ims]
    b = dict(model=MODEL, **XK, messages=[{'role': 'user', 'content': C + [{'type': 'text', 'text': q}]}], max_tokens=8, temperature=0)
    r = json.load(urllib.request.urlopen(urllib.request.Request(EP, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=180))
    t = r['choices'][0]['message']['content'].strip().lower().strip('.').replace('-', '_').replace(' ', '_')
    return (t if t in opts else 'unclear'), t   # exact match, no prefix match

def pole_geom(o):
    c = [p for p in o['parts'] if p.get('shape') == 'cyl']
    p = c[0] if c else o['parts'][0]
    ctr = np.asarray(p['center'], float); h = float(p['size'][2])
    return ctr[:2], ctr[2] - h / 2, ctr[2] + h / 2

def project(Fr, X, W, H):
    w2c = np.linalg.inv(np.asarray(Fr['c2w'], float)); Y = X @ w2c[:3, :3].T + w2c[:3, 3]
    if (Y[:, 2] < 1.5).any(): return None
    K = np.asarray(Fr['K'], float); u = K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2]; v = K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]
    return u, v, Y[:, 2].mean()

def best_frames(S, xy, z0, k=2):
    W, H = S['width'], S['height']; out = []
    # pole line (base to 7.5 m) + 5 m to each side at the top, so the arm is inside the crop
    top = z0 + 11.0
    cand = []
    for i, Fr in enumerate(S['frames']):
        cam = np.asarray(Fr['c2w'], float)[:3, :3]
        rgt = cam[:, 0].copy(); rgt[2] = 0; n = np.linalg.norm(rgt)
        if n < 1e-6: continue
        rgt /= n
        base = np.array([xy[0], xy[1], z0]); topp = np.array([xy[0], xy[1], top])
        X = np.array([base, topp, topp + 5 * rgt, topp - 5 * rgt, base + 5 * rgt, base - 5 * rgt])
        w2c = np.linalg.inv(np.asarray(Fr['c2w'], float)); Y = X @ w2c[:3, :3].T + w2c[:3, 3]
        if Y[0, 2] < 3 or Y[1, 2] < 3: continue
        Y[:, 2] = np.maximum(Y[:, 2], 1.0)
        K = np.asarray(Fr['K'], float); u = K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2]; v = K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]; d = Y[0, 2]
        if d > 45: continue
        hp = v[0] - v[1]
        if hp < 120 or hp > 1400: continue
        if u[0] < 0.04 * W or u[0] > 0.96 * W or v[1] > 0.45 * H: continue
        cen = abs(u[0] - W / 2) / (W / 2)
        cand.append((hp * (1 - .5 * cen), i, (u, v)))
    cand.sort(reverse=True, key=lambda t: t[0])
    for s, i, uv in cand:
        if all(abs(i - j) >= 12 for _, j, _ in out): out.append((s, i, uv))
        if len(out) == k: break
    return out

def crop(img, uv):
    u, v = uv[0], uv[1]; H, W = img.shape[:2]
    x0 = int(max(u[2:].min(), 0)); x1 = int(min(u[2:].max(), W)); y0 = int(max(v[1] - 0.15 * (v[0] - v[1]), 0)); y1 = int(min(v[0] + 10, H))
    im = img.copy(); pw = max(int(0.06 * (v[0] - v[1])), 4)
    cv2.rectangle(im, (int(u[0]) - pw, int(v[1])), (int(u[0]) + pw, int(v[0])), (0, 0, 255), 2)
    im = im[y0:y1, x0:x1]
    if im.size == 0: return None
    s = 512 / max(im.shape[:2]); im = cv2.resize(im, (max(int(im.shape[1] * s), 8), max(int(im.shape[0] * s), 8)))
    return im

def boxes_to_parts(o):
    """Static pole in v03_replay format (no parts, has boxes with frame=-1) -> one vertical cyl part; returns None if not in this format."""
    if o.get('parts') or 'boxes' not in o: return None
    import ast
    b = o['boxes']
    try: b = ast.literal_eval(b) if isinstance(b, str) else b
    except Exception: return None
    st = [x for x in (b or []) if isinstance(x, dict) and x.get('frame') == -1 and x.get('center') is not None and x.get('size') is not None]
    if len(st) != 1: return None
    x = st[0]; s = [float(v) for v in x['size']]
    R = x.get('R') or [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    return [dict(shape='cyl', center=[float(v) for v in x['center']], size=[max(s[0], s[1])] * 2 + [s[2]], R=R, axis=2, role='pole', rgb=[0.3, 0.3, 0.32])]

def main():
    a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('out'); a.add_argument('--crops', default='')
    a.add_argument('--dist', type=float, default=40); a.add_argument('--max', type=int, default=40); A = a.parse_args()
    S = json.load(open(A.scene)); T = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S['frames']])
    P = []
    for o in S['objects']:
        if o.get('category') not in CATS: continue
        if not o.get('parts'):
            bp = boxes_to_parts(o)   # about 11% of nus poles are in boxes format and were skipped before
            if not bp: continue
            o = dict(o, parts=bp)
        xy, z0, z1 = pole_geom(o); d = np.linalg.norm(T[:, :2] - xy, axis=1).min()
        if d < A.dist: P.append((d, o, xy, z0, z1))
    P.sort(key=lambda t: t[0]); P = P[:A.max]
    if A.crops: os.makedirs(A.crops, exist_ok=True)
    def job(t):
        d, o, xy, z0, z1 = t
        F = best_frames(S, xy, z0)
        if not F: return dict(id=o['id'], cat=o['category'], ans='no_view', d=round(d, 1))
        ims = []
        for _, i, uv in F:
            img = cv2.imread(S['frames'][i]['image']); c = crop(img, uv) if img is not None else None
            if c is not None: ims.append((i, c))
        if not ims: return dict(id=o['id'], cat=o['category'], ans='no_view', d=round(d, 1))
        per = [call([c], Q, OPT) for _, c in ims]
        A1 = [a for a, _ in per]; raw = '|'.join(t for _, t in per)
        ans = A1[0] if len(set(A1)) == 1 else ('unclear' if len(ims) > 1 else A1[0])
        if len(ims) == 1 and ans == 'mast_arm': ans = 'mast_arm_1view'
        r = dict(id=o['id'], cat=o['category'], ans=ans, raw=raw, per=A1, frames=[i for i, _ in ims], d=round(d, 1), xy=[round(x, 2) for x in xy], z0=round(z0, 2), h=round(z1 - z0, 2))
        if ans == 'mast_arm':
            sig = [call([c], QSIG, OSIG)[0] for _, c in ims]; r['sig'] = sig
            tl = o['category'] in ('traffic light', 'traffic_light')
            # not "all signals": that (r2) is too conservative; [lamp_only,signals] in 10963/11060 and the LiDAR traffic-light arm in 11048 were checked visually and are correct
            ok = ('signals' in sig) or tl
            if not ok: ans = r['ans'] = 'street_lamp' if 'lamp_only' in sig else 'unclear'
        if ans == 'mast_arm':
            dirs = [call([c], QD, OD)[0] for _, c in ims]; r['arm_lr'] = dirs
        if A.crops:
            for i, c in ims: cv2.imwrite(f"{A.crops}/{o['id']}_f{i}_{ans}.jpg", c)
        return r
    with E(PAR) as ex: R = list(ex.map(job, P))
    with open(A.out + '.new', 'w') as f:
        for r in R: f.write(json.dumps(r) + '\n')
    os.replace(A.out + '.new', A.out)
    import collections; print(A.scene.split('/')[-2], len(R), collections.Counter((r['cat'], r['ans']) for r in R).most_common())

if __name__ == '__main__': main()

#!/usr/bin/env python3
"""car_vlm.py SCENE OUT.jsonl [--crops DIR]
Targeted question (car_v40 C01): for vehicles in v6 that use the generic vehicle template "vehicle" (two stacked boxes + wheels, no windows, often seen as "stacked blocks"),
which vehicle type is it in the photo. Project the vehicle box onto the 2 clearest frames (real frame numbers >= 8 apart; skip frames where nearer objects occlude > 30%), mark the vehicle with a red box, ask Qwen a 1-of-N choice; counts only if both agree.
Only handles vehicle_tmpl.template == 'vehicle' with how in size_generic / undetermined_generic (construction vehicles, class_generic, are not touched).
The production path uses Qwen only (qwen3.8 gateway)."""
import json, os, sys, argparse, base64, ast, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor as E
import numpy as np, cv2, hashlib
EP = os.environ.get('VLM_EP', (__import__("os").environ.get('V2B_QWEN_BASE', '<unset:V2B_QWEN_BASE>') + '/v1/chat/completions'))
MODEL = os.environ.get('VLM_MODEL', 'qwen3.8'); PAR = int(os.environ.get('VLM_PAR', '6'))
XK = dict(chat_template_kwargs={'enable_thinking': False}) if 'qwen3.8' in MODEL else {}
Q = ("The red rectangle marks one road vehicle in a street photo. What kind of vehicle is inside the red rectangle? "
     "Answer with exactly one word from this list:\n"
     "sedan = ordinary passenger car with a separate trunk\n"
     "hatchback = small passenger car, short rear, no separate trunk\n"
     "suv = sport utility vehicle / crossover / jeep\n"
     "minivan = passenger minivan / MPV (one-box passenger car with sliding doors)\n"
     "van = delivery van / cargo van / tall panel van\n"
     "pickup = pickup truck with an open cargo bed\n"
     "box_truck = truck with a cab and a closed box / container / tank / flatbed on the same chassis\n"
     "semi_truck = tractor unit pulling a long semi-trailer\n"
     "bus = bus or coach\n"
     "trailer = a trailer without its own cab\n"
     "construction = excavator, crane, loader, forklift or other construction machine\n"
     "not_vehicle = the red rectangle does not contain a vehicle\n"
     "unclear = too small, too dark, mostly hidden, or the rectangle covers several different things\n"
     "One word only.")
OPT = ('sedan', 'hatchback', 'suv', 'minivan', 'van', 'pickup', 'box_truck', 'semi_truck', 'bus', 'trailer', 'construction', 'not_vehicle', 'unclear')
L = lambda x: ast.literal_eval(x) if isinstance(x, str) else (x or [])

def b64(im): return base64.b64encode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()
def call(ims, q, opts):
    C = [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64(im)}} for im in ims]
    b = dict(model=MODEL, **XK, messages=[{'role': 'user', 'content': C + [{'type': 'text', 'text': q}]}], max_tokens=8, temperature=0)
    r = json.load(urllib.request.urlopen(urllib.request.Request(EP, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=180))
    t = r['choices'][0]['message']['content'].strip().lower().strip('.').replace('-', '_').replace(' ', '_')
    return (t if t in opts else 'unclear'), t

def corners(b):
    R = np.array(b['R'], float); c = np.array(b['center'], float); s = np.array(b['size'], float) / 2
    return np.array([c + R @ (s * [i, j, k]) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])

THIN = ("tree", "palm", "pole", "sign", "light", "lamp", "street")

GROUND = ("road", "terrain", "sidewalk", "marking", "crosswalk", "curb", "ground", "parking", "lane", "grass", "water")

def proj_bb(Fr, b, W, H, near=1.0, clip=False):
    """Projected box -> (x0,x1,y0,y1,mean depth,nearest depth); with clip=True only corners with depth > 0.3 are used (keeps the visible part when an occluder is cut by the near plane)"""
    X = corners(b); w2c = np.linalg.inv(np.asarray(Fr['c2w'], float)); Y = X @ w2c[:3, :3].T + w2c[:3, 3]
    if clip:
        Y = Y[Y[:, 2] > 0.3]
        if len(Y) == 0: return None
    elif (Y[:, 2] < near).any(): return None
    K = np.asarray(Fr['K'], float); u = K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2]; v = K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]
    if clip and len(Y) < 8:   # cut by the near plane: the projection extends outside the image, conservatively expand to the image border
        u = np.concatenate([u, [0 if u.mean() < W / 2 else W]]); v = np.concatenate([v, [H]])
    return u.min(), u.max(), v.min(), v.max(), float(Y[:, 2].mean()), float(Y[:, 2].min())

def occluders(S, tid):
    """v3: boxed stuff such as walls/buildings also counts as occluders; only ground classes, polygon surfaces and thin tall objects are excluded"""
    out = []
    for o in S['objects']:
        if o is tid or 'poly' in o: continue
        c = str(o.get('category', '')).lower()
        if any(t in c for t in THIN) or any(t in c for t in GROUND): continue
        bx = L(o.get('boxes'))
        if not bx or max(bx[0]['size']) < 0.8: continue
        out.append({b['frame']: b for b in bx})
    return out

def best_frames(S, o, k=2, gap=8):
    """v2: skip frames where a nearer object's projection covers > 30% of the target box; the two frames' real frame numbers must be >= gap apart."""
    W, H = S['width'], S['height']; bx = L(o['boxes']); bm = {b['frame']: b for b in bx}; cand = []; OC = occluders(S, o)
    for i, Fr in enumerate(S['frames']):
        b = bm.get(Fr['frame'], bm.get(-1))
        if b is None: continue
        d = float(np.linalg.norm(np.array(b['center']) - np.asarray(Fr['c2w'], float)[:3, 3]))
        if d > 45: continue
        pb = proj_bb(Fr, b, W, H)
        if pb is None: continue
        x0, x1, y0, y1, zt, _ = pb
        area = (x1 - x0) * (y1 - y0)
        ix = max(0, min(x1, W) - max(x0, 0)) * max(0, min(y1, H) - max(y0, 0))
        if area < 40 * 40 or ix / area < 0.6: continue
        occ = 0.0
        for om in OC:
            ob = om.get(Fr['frame'], om.get(-1))
            if ob is None: continue
            q = proj_bb(Fr, ob, W, H, clip=True)
            if q is None or q[5] > zt - 0.5: continue          # an occluder is in front only if its nearest corner is at least 0.5 m closer than the target center
            occ += max(0, min(x1, q[1]) - max(x0, q[0])) * max(0, min(y1, q[3]) - max(y0, q[2]))
        if occ / max(ix, 1) > 0.3: continue
        cand.append((min(ix, 0.35 * W * H), Fr['frame'], i, (x0, x1, y0, y1)))
    cand.sort(reverse=True, key=lambda t: t[0]); out = []
    for s, f, i, bb in cand:
        if all(abs(f - g) >= gap for _, g, _, _ in out): out.append((s, f, i, bb))
        if len(out) == k: break
    return [(s, i, bb) for s, f, i, bb in out]

def crop(img, bb):
    H, W = img.shape[:2]; x0, x1, y0, y1 = bb; mw, mh = 0.35 * (x1 - x0) + 20, 0.35 * (y1 - y0) + 20
    im = img.copy(); cv2.rectangle(im, (int(max(x0, 0)), int(max(y0, 0))), (int(min(x1, W - 1)), int(min(y1, H - 1))), (0, 0, 255), 2)
    im = im[int(max(y0 - mh, 0)):int(min(y1 + mh, H)), int(max(x0 - mw, 0)):int(min(x1 + mw, W))]
    if im.size == 0: return None
    s = 512 / max(im.shape[:2]); return cv2.resize(im, (max(int(im.shape[1] * s), 8), max(int(im.shape[0] * s), 8)))

def fp_box(o):
    return hashlib.sha1(json.dumps(L(o['boxes']), sort_keys=True).encode()).hexdigest()[:16]

def targets(S):
    for o in S['objects']:
        t = o.get('vehicle_tmpl') or {}
        if t.get('template') == 'vehicle' and str(t.get('how', '')).startswith(('size_generic', 'undetermined_generic')):
            yield o

def main():
    a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('out'); a.add_argument('--crops', default=''); A = a.parse_args()
    S = json.load(open(A.scene)); P = list(targets(S))
    if A.crops: os.makedirs(A.crops, exist_ok=True)
    def job(o):
        oid = str(o['id']); F = best_frames(S, o)
        base = dict(id=oid, scene=os.path.realpath(A.scene), box_fp=fp_box(o), gap=8, cat=o.get('category'), src_cls=(o.get('vehicle_tmpl') or {}).get('src_cls'), size=(o.get('vehicle_tmpl') or {}).get('size_ref'))
        if not F: return dict(base, ans='no_view')
        ims = []
        for _, i, bb in F:
            img = cv2.imread(S['frames'][i]['image']); c = crop(img, bb) if img is not None else None
            if c is not None: ims.append((S['frames'][i]['frame'], c))
        if len(ims) < 2: return dict(base, ans='one_view', frames=[i for i, _ in ims])
        per = [call([c], Q, OPT) for _, c in ims]; A1 = [x for x, _ in per]
        ans = A1[0] if len(set(A1)) == 1 else 'disagree'
        if A.crops:
            for i, c in ims: cv2.imwrite(f"{A.crops}/{oid.replace(':', '_')}_f{i}_{ans}.jpg", c)
        return dict(base, ans=ans, per=A1, raw='|'.join(t for _, t in per), frames=[i for i, _ in ims])
    with E(PAR) as ex: R = list(ex.map(job, P))
    with open(A.out + '.new', 'w') as f:
        for r in R: f.write(json.dumps(r) + '\n')
    os.replace(A.out + '.new', A.out)
    print(A.scene.split('/')[-2], len(R), collections.Counter(r['ans'] for r in R).most_common())

if __name__ == '__main__': main()

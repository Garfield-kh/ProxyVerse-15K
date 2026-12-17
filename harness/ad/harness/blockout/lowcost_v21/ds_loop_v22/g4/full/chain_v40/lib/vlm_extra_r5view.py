#!/usr/bin/env python3
"""vlm_extra.py SCENE KEY DET.json OUT.jsonl [--crops DIR] (extra_v40, targeted Qwen questions, read-only)
One closed question per candidate class, asked once on each of two different photos (frame gap >= 10); counts only when both agree:
 bld  : rule-prefiltered "extra building" units (det rows: sup+thru>=150, thru>=3*sup, photo building fraction < 0.25) -> building / no_building / unclear
 cut  : r4 lower-only candidates (skycut); only the "new top to original top" part is projected, asked building / no_building
 sbox : STREET_BOX v1 white boxes (src=street_box_v1) -> 13-way choice
Frame choice: all 8 unit corners in front of the camera, >= 70% of the bounding box inside the image, box height >= 40 px, distance <= 60 m;
occlusion: > 50% of box pixels with fused depth more than 2 m nearer than the unit's near face -> frame not used (blocked by a vehicle / tree).
The production path uses only Qwen (qwen3.8 gateway), no checker model."""
import json, os, sys, argparse, base64, urllib.request, glob
from concurrent.futures import ThreadPoolExecutor as E
import numpy as np, cv2
EP = os.environ.get('VLM_EP', ((__import__("os").environ.get('V2B_QWEN_BASE', '<unset:V2B_QWEN_BASE>') + '/v1/chat/completions'))); MODEL = os.environ.get('VLM_MODEL', 'qwen3.8'); PAR = int(os.environ.get('VLM_PAR', '6'))
ST = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far/_staging/')
QB = ("This is a photo taken from a car on a street. Look ONLY inside the red rectangle. "
      "Is most of the red rectangle filled by a BUILDING (a house, shop, office, warehouse, or other roofed building wall)? "
      "Answer exactly one word:\nbuilding = a building wall fills most of the red rectangle (it may be partly behind trees)\n"
      "no_building = the rectangle mostly shows trees, bushes, grass, hill, open ground, parking lot, water, sky, a fence or a low wall, with no building\n"
      "unclear = too dark, too blurry, or blocked by a vehicle\nOne word only.")
OB = ('building', 'no_building', 'unclear')
QS = ("This is a photo taken from a car on a street. What object stands inside the red rectangle? Answer exactly one word:\n"
      "car = a parked car, van or pickup\nbus_truck = a bus, truck, trailer or construction vehicle\npalm = a palm tree\ntree = a tree or bush (not palm)\n"
      "pole_sign = a pole, traffic light, street lamp or road sign\nperson = people\nshelter = a bus shelter, kiosk, booth or small hut\n"
      "cabinet = a utility box, electrical cabinet, trash bin, mailbox or vending machine\nbarrier = a fence, railing, low wall, concrete barrier or planter\n"
      "building = part of a building wall or entrance\nnothing = empty ground or sidewalk, no object\nother = some other object\nunclear = too dark, blurry or blocked\nOne word only.")
OS_ = ('car', 'bus_truck', 'palm', 'tree', 'pole_sign', 'person', 'shelter', 'cabinet', 'barrier', 'building', 'nothing', 'other', 'unclear')
QP = ("This is a photo taken from a car on a street. Look inside the red rectangle. Which describes it best? Answer exactly one word:\n"
      "board = a large sign board, monument sign, billboard or display panel whose panel reaches down near the ground (wider than about 0.5 m)\n"
      "pole = only a thin pole or post (traffic light pole, lamp post, sign post with a small sign near the top)\n"
      "unclear = cannot tell\nOne word only.")
OP = ('board', 'pole', 'unclear')
XK = dict(chat_template_kwargs={'enable_thinking': False}) if 'qwen3.8' in MODEL else {}

def b64(im): return base64.b64encode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()
def call(im, q, opts):
    b = dict(model=MODEL, **XK, messages=[{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64(im)}}, {'type': 'text', 'text': q}]}], max_tokens=8, temperature=0)
    for t in range(3):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(EP, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=180)); break
        except Exception as e:
            if t == 2: return 'unclear', 'ERR:' + str(e)[:60]
    t = r['choices'][0]['message']['content'].strip().lower().strip('.').replace('-', '_').replace(' ', '_')
    return (t if t in opts else 'unclear'), t

def corners_of(o, uid, pidx=None):
    ps = o.get('parts') or []
    if not ps and isinstance(o.get('boxes'), list) and not o.get('poly'):
        ps = [b for b in o['boxes'] if isinstance(b, dict) and b.get('frame') == -1 and b.get('center') is not None]
    if pidx is not None: ps = [ps[pidx]]
    C = []
    if o.get('poly') and not ps:
        q = np.asarray(o['poly'], float); zt = q[:, 2].max() + float(o.get('height') or 0)
        for x in q: C += [[x[0], x[1], x[2]], [x[0], x[1], zt]]
        return np.array(C)
    for p in ps:
        c = np.asarray(p['center'], float); s = np.asarray(p['size'], float) / 2; R = np.asarray(p.get('R') or np.eye(3), float)
        C.append(c + (np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s) @ R.T)
    return np.vstack(C) if C else None

def frames_for(S, key, X, k=2, gap=10, dmax=60):
    W, H = S['width'], S['height']; cand = []
    st = ST + key + '/materials'
    for i in range(0, len(S['frames']), 2):
        Fr = S['frames'][i]; w2c = np.linalg.inv(np.asarray(Fr['c2w'], float)); Y = X @ w2c[:3, :3].T + w2c[:3, 3]
        if (Y[:, 2] < 1.0).any(): continue
        d = Y[:, 2].min()
        if d > dmax: continue
        K = np.asarray(Fr['K'], float); u = K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2]; v = K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]
        x0, x1, y0, y1 = u.min(), u.max(), v.min(), v.max()
        a = (x1 - x0) * (y1 - y0)
        if a <= 0: continue
        ia = max(0, min(x1, W) - max(x0, 0)) * max(0, min(y1, H) - max(y0, 0))
        if ia / a < 0.7 or (min(y1, H) - max(y0, 0)) < 40: continue
        # occlusion: fused depth
        dp = f'{st}/labels/depth/{i:05d}.png'; occ = 0.0   # chain_v40 r5view: view selection reverted to r5 (relaxed r5)
        if os.path.exists(dp):
            q = cv2.imread(dp, -1); h, w = q.shape; sx, sy = w / W, h / H
            sub = q[int(max(y0, 0) * sy):int(min(y1, H) * sy) + 1, int(max(x0, 0) * sx):int(min(x1, W) * sx) + 1]
            if sub.size: occ = float(((sub > 0) & (sub * DSC < d - 2)).mean())
        if occ > 0.5: continue
        cen = abs((x0 + x1) / 2 - W / 2) / (W / 2)
        cand.append(((ia ** 0.5) * (1 - 0.4 * cen) * (1 - occ), i, (x0, y0, x1, y1)))
    cand.sort(reverse=True); out = []
    P = lambda j: np.asarray(S['frames'][j]['c2w'], float)[:3, 3]
    for s, i, bb in cand:   # the two views need camera positions >= 3 m apart (avoid two near-identical images while parked)
        if all(abs(i - j) >= gap for _, j, _ in out): out.append((s, i, bb))   # chain_v40 r5view: cameras >= 3 m apart not required
        if len(out) == k: break
    return out

def crop(img, bb):
    H, W = img.shape[:2]; x0, y0, x1, y1 = bb; w, h = x1 - x0, y1 - y0; m = max(w, h) * 0.6 + 30
    im = img.copy(); cv2.rectangle(im, (int(max(x0, 0)), int(max(y0, 0))), (int(min(x1, W - 1)), int(min(y1, H - 1))), (0, 0, 255), 2)
    X0, Y0, X1, Y1 = int(max(x0 - m, 0)), int(max(y0 - m, 0)), int(min(x1 + m, W)), int(min(y1 + m, H))
    im = im[Y0:Y1, X0:X1]
    if im.size == 0: return None
    s = 640 / max(im.shape[:2]); return cv2.resize(im, (max(int(im.shape[1] * s), 8), max(int(im.shape[0] * s), 8)))

def bld_candidate(r):
    s = r['seg']; B = s.get('building', 0) + s.get('wall', 0); NB = sum(s.get(k, 0) for k in ('veg', 'terrain', 'sky', 'road', 'sidewalk'))
    return str(r['cat']).lower() in ('building', 'house') and r['sup'] + r['thru'] >= 150 and r['thru'] >= 3 * r['sup'] and B + NB >= 200 and B / (B + NB) < 0.25

def skycut(r):
    """r3/r4 lower-only (building units failing the E1 photo building fraction pre-filter but with SUP+THRU>=150, THRU>=3*SUP): per layer v=SUP-sky, prefix-sum maximum is the new top;
    sky votes above the new top >=100 and >=3x SUP, new top >=3 m, lowered by at least max(2 m, 20%) -> returns the new top (relative to zb), else None."""
    if bld_candidate(r) or str(r['cat']).lower() not in ('building', 'house') or r['sup'] + r['thru'] < 150 or r['thru'] < 3 * r['sup']: return None
    Ls = np.array(r['Lsup'], float); Lk = np.array(r.get('Lsky') or [0] * len(Ls), float); cs = np.cumsum(Ls - Lk)
    if not len(cs) or cs.max() <= 0: return None
    zt = float(int(np.argmax(cs)) + 1); h = r['h']
    if zt >= 3 and h - zt >= max(2.0, 0.2 * h) and Lk[int(zt):].sum() >= 100 and Lk[int(zt):].sum() >= 3 * Ls[int(zt):].sum(): return zt   # chain_v40 r5view
    return None

def cut_region_ok(Ls, Lt, i0, max_unknown=0.3):
    """Per-layer verification of the area to cut (layers from i0 up to the last layer with evidence): fraction of no-evidence layers (SUP+counter < 3) <= 30%, and no layer has SUP > counter-evidence."""
    Ls = np.asarray(Ls, float)[i0:]; Lt = np.asarray(Lt, float)[i0:]
    ev = Ls + Lt
    if not len(ev) or ev.max() <= 0: return False
    last = int(np.flatnonzero(ev >= 3).max()) + 1 if (ev >= 3).any() else 0
    Ls, Lt, ev = Ls[:last], Lt[:last], ev[:last]
    if not len(ev): return False
    return float((ev < 3).mean()) <= max_unknown and not bool(((Ls > Lt) & (Ls >= 3)).any())

DSC = 0.004
def main():
    global DSC
    a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('key'); a.add_argument('det'); a.add_argument('out'); a.add_argument('--crops', default=''); A = a.parse_args()
    import hashlib
    S = json.load(open(A.scene)); DD = json.load(open(A.det)); R = DD['rows']; OB_ = {o['id']: o for o in S['objects']}
    SHA = hashlib.sha256(open(A.scene, 'rb').read()).hexdigest()
    if DD.get('scene_sha') != SHA or DD.get('key') != A.key: raise SystemExit('det is for another scene/key')
    if os.path.realpath(A.out) in (os.path.realpath(A.scene), os.path.realpath(A.det)): raise SystemExit('refuse: output == input')
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/lib')
    import fp_lib; DSC = fp_lib.depth_scale(ST + A.key + '/materials')
    jobs = []
    for r in R:
        o = OB_.get(r['id'])
        if o is None: continue
        if o.get('src') == 'street_box_v1' and r['dtraj'] <= 45: jobs.append(('sbox', r, o))
        elif bld_candidate(r): jobs.append(('bld', r, o))
        elif skycut(r) is not None: jobs.append(('cut', r, o))
    if A.crops: os.makedirs(A.crops, exist_ok=True)
    def job(t):
        mode, r, o = t; X = corners_of(o, r['uid'], r.get('pidx'))
        if mode == 'cut' and X is not None:   # ask only about the "upper part to cut": new top to original top
            X = X.copy(); z0 = r['zb'] + skycut(r); X[:, 2] = np.where(X[:, 2] < z0, z0, X[:, 2])
        base = dict(uid=r['uid'], pidx=r.get('pidx'), id=r['id'], mode=mode, scene_sha=SHA, cut_top=(round(r['zb'] + skycut(r), 2) if mode == 'cut' else None))
        if X is None: return dict(base, ans='no_view')
        Fs = frames_for(S, A.key, X)
        ims = []
        for _, i, bb in Fs:
            img = cv2.imread(S['frames'][i]['image']); c = crop(img, bb) if img is not None else None
            if c is not None: ims.append((i, c))
        if not ims: return dict(base, ans='no_view')
        q, opts = (QB, OB) if mode in ('bld', 'cut') else (QS, OS_)
        per = [call(c, q, opts) for _, c in ims]; A1 = [p for p, _ in per]
        ans = A1[0] if len(ims) == 2 and A1[0] == A1[1] else ('one_view' if len(ims) == 1 else 'disagree')
        extra = {}
        if mode == 'sbox' and ans == 'pole_sign':
            pp = [call(c, QP, OP)[0] for _, c in ims]; extra['pole_kind'] = pp[0] if pp[0] == pp[1] else 'disagree'; extra['pole_per'] = pp
        if A.crops:
            for (i, c), p in zip(ims, A1): cv2.imwrite(f"{A.crops}/{A.key[:24]}_{r['uid'].replace('#','_').replace(':','_')[:40]}_f{i}_{p}.jpg", c)
        return dict(base, **extra, ans=ans, per=A1, raw='|'.join(t for _, t in per), frames=[i for i, _ in ims], scene=os.path.realpath(A.scene))
    with E(PAR) as ex: out = list(ex.map(job, jobs))
    with open(A.out + '.new', 'w') as f:
        for r in out: f.write(json.dumps(r) + '\n')
    os.replace(A.out + '.new', A.out)
    import collections; print(A.key, len(out), collections.Counter((r['mode'], r['ans']) for r in out).most_common())

if __name__ == '__main__': main()

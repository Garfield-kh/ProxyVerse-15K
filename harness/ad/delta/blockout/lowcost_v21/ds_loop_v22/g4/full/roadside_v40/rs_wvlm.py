# -*- coding: utf-8 -*-
"""rs_wvlm.py KEY SCENE OUT.json [--crops DIR] - targeted Qwen small questions for cone/barrel/lane-divider types (roadside_v40 R2 Waymo LiDAR candidates + R1b nuScenes ground-truth cones/barrels), v3.
11 candidates per LiDAR semantic: project to the 2 clearest frames (depth 4-25 m, >=8 frames apart), crop with a red box, and choose 1 of 6 per image.
Merge (v3, #5/#6): if any view answers other/barricade -> skip; if valid answers agree -> use it; if valid answers conflict -> use the strict majority of "consistent candidates" in the same segment and height bucket (one vote per object, >=2 votes, strict majority) and it must be in this candidate's answer set, otherwise skip;
No view/all unclear -> follow the same-segment majority only if it is very strong (>=3 votes and >=80%), otherwise Waymo=size_rule, nuScenes=skip.
The production path uses only Qwen (qwen3.8 gateway), no checker model."""
import json, os, sys, argparse, base64, urllib.request, collections, hashlib
from concurrent.futures import ThreadPoolExecutor as E
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rs_fix

EP = os.environ.get('VLM_EP', (__import__("os").environ.get('V2B_QWEN_BASE', '<unset:V2B_QWEN_BASE>') + '/v1/chat/completions'))
MODEL = os.environ.get('VLM_MODEL', 'qwen3.8'); PAR = int(os.environ.get('VLM_PAR', '8'))
XK = dict(chat_template_kwargs={'enable_thinking': False})
Q = ("The red box marks one roadside traffic-control object standing on the ground. What is it? Answer with exactly one word:\n"
     "cone = a traffic cone (pointed top)\n"
     "drum = a construction barrel / drum (round, wide, orange and white bands)\n"
     "panel = a narrow vertical striped board or tall striped post on a small base (channelizer, delineator, vertical panel), maybe with a light on top\n"
     "barricade = a horizontal barrier: sawhorse with legs, A-frame, water-filled or concrete barrier\n"
     "other = something else (pole, sign, bush, person, vehicle) or nothing\n"
     "unclear = too small, too dark or blocked\n"
     "One word only.")
OPT = ('cone', 'drum', 'panel', 'barricade', 'other', 'unclear')
VALID = ('cone', 'drum', 'panel')


def b64(im):
    return base64.b64encode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()


def call(im):
    """Retry network/parse errors 2 times; on final failure return ('error', msg), do not treat as unclear"""
    C = [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64(im)}}, {'type': 'text', 'text': Q}]
    b = dict(model=MODEL, **XK, messages=[{'role': 'user', 'content': C}], max_tokens=8, temperature=0)
    err = ''
    for k in range(3):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(EP, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=180))
            t = r['choices'][0]['message']['content'].strip().lower().strip('.').replace(' ', '_')
            return (t if t in OPT else 'unclear'), t
        except Exception as e:
            err = repr(e)[:200]
    return 'error', err


def views(S, q, k=2):
    W, H = S['width'], S['height']
    m = np.array(q['m']); g = q['ground']; top = g + max(q['h'], 0.9)
    cand = []
    for i, Fr in enumerate(S['frames']):
        c2w = np.asarray(Fr['c2w'], float); w2c = np.linalg.inv(c2w)
        rgt = c2w[:3, 0].copy(); rgt[2] = 0; nr = np.linalg.norm(rgt)
        if nr < 1e-6:
            continue
        rgt /= nr
        X = np.array([[m[0], m[1], g], [m[0], m[1], top]])
        X = np.vstack([X, X[0] + 0.45 * rgt, X[0] - 0.45 * rgt])
        Y = X @ w2c[:3, :3].T + w2c[:3, 3]
        if (Y[:, 2] < 4).any() or Y[0, 2] > 25:
            continue
        K = np.asarray(Fr['K'], float)
        u = K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2]; v = K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]
        hp = v[0] - v[1]
        if hp < 30 or u[0] < 0.05 * W or u[0] > 0.95 * W or v[1] < 0 or v[0] > H:
            continue
        cand.append((hp, i, (u, v)))
    cand.sort(key=lambda t: -t[0])
    out = []
    for s, i, uv in cand:
        if all(abs(i - j) >= 8 for _, j, _ in out):
            out.append((s, i, uv))
        if len(out) == k:
            break
    return out


def crop(img, uv):
    u, v = uv; H, W = img.shape[:2]
    hp = v[0] - v[1]; hw = max(abs(u[2] - u[3]) / 2, 0.25 * hp)
    im = img.copy()
    cv2.rectangle(im, (int(u[0] - hw), int(v[1] - 0.1 * hp)), (int(u[0] + hw), int(v[0] + 0.05 * hp)), (0, 0, 255), 2)
    x0 = int(max(u[0] - 4 * hw, 0)); x1 = int(min(u[0] + 4 * hw, W))
    y0 = int(max(v[1] - 1.2 * hp, 0)); y1 = int(min(v[0] + 0.6 * hp, H))
    im = im[y0:y1, x0:x1]
    if im.size == 0 or min(im.shape[:2]) < 16:
        return None
    s = 448 / max(im.shape[:2]); return cv2.resize(im, (max(int(im.shape[1] * s), 8), max(int(im.shape[0] * s), 8)))


def main():
    a = argparse.ArgumentParser(); a.add_argument('key'); a.add_argument('scene'); a.add_argument('out')
    a.add_argument('--crops', default=''); A = a.parse_args()
    if os.path.realpath(A.out) == os.path.realpath(A.scene) or os.path.realpath(A.out + '.new') == os.path.realpath(A.scene):
        sys.exit('refuse: out == scene')
    raw = open(A.scene, 'rb').read(); S = json.loads(raw); scene_sha1 = hashlib.sha1(raw).hexdigest(); rep = {}   #
    src = rs_fix.src_hashes(A.key)
    if A.key.startswith('waymo_'):
        cands = rs_fix.r2_candidates(S, A.key, rep)
    else:
        cands = rs_fix.r1b_candidates(S, A.key, rs_fix.gt_index(A.key))
    if A.crops:
        os.makedirs(A.crops, exist_ok=True)

    def job(q):
        F = views(S, q)
        per = []; fr = []
        for _, i, uv in F:
            img = cv2.imread(S['frames'][i]['image'])
            c = crop(img, uv) if img is not None else None
            if c is None:
                continue
            an, raw = call(c); per.append(an); fr.append(i)
            if A.crops:
                cv2.imwrite(f"{A.crops}/{A.key[:20]}_{q['oid'][-10:]}_f{i}_{an}.jpg", c)
        return dict(q=q, per=per, frames=fr)
    with E(PAR) as ex:
        R = list(ex.map(job, cands))
    band = lambda h: 'low' if h < 1.0 else 'high'
    NEG = ('other', 'barricade')
    agree = {}
    for r in R:
        v = [x for x in r['per'] if x in VALID]
        if v and len(set(v)) == 1 and not any(x in NEG or x == 'error' for x in r['per']):
            agree[r['q']['oid']] = v[0]
    votes = {b: collections.Counter(agree[r['q']['oid']] for r in R if r['q']['oid'] in agree and band(r['q']['h']) == b)
             for b in ('low', 'high')}

    def majority(b, exclude=None, strong=False):
        c = votes[b].copy()
        if exclude:
            c[exclude] -= 1
        tot = sum(v for v in c.values() if v > 0)
        if not tot:
            return None
        (t1, n1), = c.most_common(1)
        n2 = sorted(c.values())[-2] if len(c) > 1 else 0
        if strong:
            return t1 if (n1 >= 3 and n1 >= 0.8 * tot) else None
        return t1 if (n1 >= 2 and 2 * n1 > tot) else None   # strictly majority
    res = {}
    for r in R:
        q = r['q']; b = band(q['h']); per = r['per']
        v = [x for x in per if x in VALID]; neg = [x for x in per if x in NEG]
        if 'error' in per:
            t, why = 'skip', 'request_failed'
        elif neg:
            t, why = 'skip', ('view_conflict' if v else 'qwen_negative')
        elif v and len(set(v)) == 1:
            t, why = v[0], ('agree' if len(v) >= 2 else 'single_view')
        elif v:
            mj = majority(b)
            t, why = (mj, 'conflict->scene_majority') if mj in set(v) else ('skip', 'conflict_unresolved')
        else:
            mj = majority(b, strong=True)
            if mj:
                t, why = mj, 'no_view->strong_majority'
            else:
                t, why = ('size_rule' if A.key.startswith('waymo_') else 'skip'), 'no_view'
        res[q['oid']] = dict(type=t, why=why, per=per, frames=r['frames'], h=round(q['h'], 3),
                             geo=rs_fix.geo_of(q))
    if rs_fix.src_hashes(A.key) != src or hashlib.sha1(open(A.scene, 'rb').read()).hexdigest() != scene_sha1:
        sys.exit('refuse: scene or source data changed during qwen run')
    out = dict(key=A.key, scene=os.path.realpath(A.scene), scene_sha1=scene_sha1, src=src, algo=rs_fix.ALGO,
               votes={b: dict(c) for b, c in votes.items()}, res=res)
    if os.path.lexists(A.out + '.new'):
        sys.exit(f'refuse: {A.out}.new exists')
    with open(A.out + '.new', 'x') as f:
        json.dump(out, f, indent=1)
    os.replace(A.out + '.new', A.out)
    print(A.key, len(R), out['votes'], collections.Counter(v['type'] for v in res.values()), collections.Counter(v['why'] for v in res.values()))


if __name__ == '__main__':
    main()

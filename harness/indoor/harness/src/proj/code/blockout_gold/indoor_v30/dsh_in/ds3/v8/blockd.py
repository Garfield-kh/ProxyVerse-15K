import sys, os, re, json, base64, urllib.request as U, numpy as np, cv2
X = os.environ['X']
sys.path.insert(0, X)
sys.path.insert(0, X + '/v6')
import eye3, gone5
SKIP = re.compile('floor|ground|ceiling|rug|carpet|mat$|window|glass|mirror|railing|rail$|curtain|blind|stair|step|door|human|person|lamp|light|fan|baseboard|beam')
QW = os.environ['V2B_QWEN_BASE'].rstrip('/') + '/v1'
K, S, O = sys.argv[1:4]
ONLY = set(filter(None, os.environ.get('ONLY', '').split(',')))
E = eye3.Eye(K)
sc = json.load(open(S))
W = open(O, 'w')
n = 0
calls = 0

def ask(fr, r, cat, d):
    global calls
    im = cv2.imread(f'{E.pk}/frames_all/{fr:05d}.jpg')
    cv2.rectangle(im, (r[0], r[1]), (r[2], r[3]), (0, 255, 0), 2)
    b = base64.b64encode(cv2.imencode('.jpg', im, [1, 85])[1]).decode()
    q = f"""Photo from a head-worn camera in a home. A rough 3D model claims a solid {cat} fills the green rectangle, only about {d:.1f} m from the camera. Ignore the wearer's hands, arms and phone. Is that true in the photo? JSON only: {{"close_surface":"yes|no|unclear","what":"1-4 words, what you really see inside the rectangle"}}  yes = a wall, door or piece of furniture really stands that close and fills most of the rectangle. no = you look past that place: you see a room, floor or things farther away."""
    body = dict(model='qwen3.8', temperature=0, max_tokens=60, chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role='user', content=[dict(type='image_url', image_url=dict(url='data:image/jpeg;base64,' + b)), dict(type='text', text=q)])])
    for _ in range(3):
        try:
            t = json.load(U.urlopen(U.Request(QW + '/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=120))['choices'][0]['message']['content']
            calls += 1
            return json.loads(re.search('\\{.*\\}', t, re.S)[0])
        except Exception:
            pass
    return dict(close_surface='unclear', what='no answer')
for o in sc['objects']:
    c = str(o.get('category')).split('__#')[0].lower()
    if ONLY and str(o['id']) not in ONLY:
        continue
    if o.get('kind') in ('human', 'dynamic') or (not ONLY and SKIP.search(c)) or (SKIP.search(str(o['id']).lower().replace('_l0_', '').replace('_l1_', '')) and 'wall' not in c):
        continue
    So = eye3.solids(o)
    if not So:
        continue
    ins = np.zeros(len(E.pos), bool)
    for ce, h, R in So:
        p = (E.pos - ce) @ R
        ins |= (np.abs(p) < np.maximum(h - 0.03, 0)).all(1)
    Y = eye3.corners(o)
    dm = np.min([np.linalg.norm((E.pos - ce) @ R - np.clip((E.pos - ce) @ R, -h, h), axis=1) for ce, h, R in So], axis=0)
    cand = []
    for i in np.nonzero((dm < 0.6) & (~ins if not ONLY else True))[0]:
        r = E.rect_in(int(i), Y)
        if r is None:
            continue
        a0, b0, a1, b1 = (max(r[0], 0), max(r[1], 0), min(r[2], E.W - 1), min(r[3], E.H - 1))
        ar = (a1 - a0) * (b1 - b0) / (E.W * E.H)
        if ar >= (0.1 if ONLY else 0.25):
            cand.append((ar, int(i), [int(a0), int(b0), int(a1), int(b1)]))
    pick = []
    for ar, i, r in sorted(cand, key=lambda x: -x[0]):
        if all((abs(E.F[i].get('t', 0) - E.F[j].get('t', 0)) >= 1.5 for _, j, _ in pick)):
            pick.append((ar, i, r))
        if len(pick) >= 3:
            break
    if not ins.sum() >= 2 and (not pick):
        continue
    A = [dict(t=round(float(E.F[i].get('t', 0)), 1), **ask(int(E.F[i]['frame']), r, c, float(dm[i]))) for ar, i, r in pick]
    no = sum((a.get('close_surface') == 'no' for a in A))
    yes = sum((a.get('close_surface') == 'yes' for a in A))
    walked = int(ins.sum())
    hit = no >= 1 and yes == 0 if ONLY else walked >= 2 or (no >= 2 and yes == 0)
    if ONLY and float(dm.min()) > 0.35:
        continue
    if not hit and (not A):
        continue
    r_ = dict(id=str(o['id']), cat=c, hit=bool(hit), walked=walked, no=no, yes=yes, A=A, t_in=[round(float(E.F[i].get('t', 0)), 1) for i in np.nonzero(ins)[0][:3]], size=np.round(Y.max(0) - Y.min(0), 2).tolist())
    if hit:
        Q = gone5.pts(o, eye3, 5)
        Q = Q[::max(1, len(Q) // 1000)]
        G = [v for v in gone5.scan(E, Q, 4, 4.5) if v['blk'] < 0.5]
        r_.update(on_all=round(float(np.mean([v['on'] for v in G])), 2) if G else None, n_all=len(G))
        n += 1
    W.write(json.dumps(r_, ensure_ascii=False) + '\n')
    W.flush()
print(K, 'hits', n, 'of', len(sc['objects']), 'qwen', calls)

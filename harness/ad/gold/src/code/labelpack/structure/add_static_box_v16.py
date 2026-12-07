

import argparse, json, os
import numpy as np
L = (__import__("os").environ["V2B_PROJ"] + '/labels/nuscenes')

def jdump(o, p):
    tmp = p + '.tmp_sb_v16'
    with open(tmp, 'w') as f:
        json.dump(o, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)

def sbox(o):
    tr = [t for t in o['track'] if t['f'] >= 0]
    if o.get('box_src') != 'gt' or o.get('moving', True) or len(tr) < 2:
        return None
    C = np.array([t['center'] for t in tr]); S = np.array([t['size'] for t in tr])
    yaw = np.array([np.arctan2(t['R'][1][0], t['R'][0][0]) for t in tr])
    y0 = yaw[len(yaw) // 2]
    dy = (yaw - y0 + np.pi) % (2 * np.pi) - np.pi
    y = float(y0 + np.median(dy))
    R = [[np.cos(y), -np.sin(y), 0.0], [np.sin(y), np.cos(y), 0.0], [0.0, 0.0, 1.0]]
    return dict(center=np.round(np.median(C, 0), 4).tolist(), size=np.round(np.median(S, 0), 4).tolist(), R=np.round(R, 6).tolist(),
                n_rows=len(tr), z_span_rows=round(float(np.ptp(C[:, 2])), 4), xy_span_rows=round(float(np.ptp(C[:, :2], 0).max()), 4),
                frozen_in_global=None, src='median of z-corrected GT track rows (zfix-v16b); optional, rows unchanged')

def one(clip):
    d = f'{L}/{clip}'
    if not os.path.exists(f'{d}/ZFIX_CLIP_V16_DONE'):
        return clip, 'not_corrected'
    old = {o['id']: o for o in json.load(open(f'{d}/_prezfix_v16/objects_gt.json'))}
    n = 0
    for fn in ('objects_gt.json', 'objects.json'):
        O = json.load(open(f'{d}/{fn}'))
        for o in O:
            b = sbox(o)
            if b is None:
                o.pop('static_box_zfix_v16', None); continue
            if o['id'] in old:
                zo = [t['center'][2] for t in old[o['id']]['track'] if t['f'] >= 0]
                b['frozen_in_global'] = bool(np.ptp(zo) < 0.02)
            o['static_box_zfix_v16'] = b; n += fn == 'objects_gt.json'
        jdump(O, f'{d}/{fn}')
    return clip, n

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('clips', nargs='*'); ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    clips = a.clips or sorted(c for c in os.listdir(L) if c.startswith('scene-'))
    from multiprocessing import Pool
    tot = 0
    with Pool(a.jobs) as pool:
        for c, r in pool.imap_unordered(one, clips):
            tot += r if isinstance(r, int) else 0
            if not isinstance(r, int):
                print(c, r, flush=True)
    print('static boxes added', tot, 'clips', len(clips), flush=True)

#!/usr/bin/env python
"""d12b2.py (TREE-REBUILD2, D12b v2 = directive item 2).  Wrapper around the D12 veg 'env' rule of m_fill_ds.env_flags (frozen
eval code untouched; same instances, same LiDAR terms, same DS margin).  Principle: the LiDAR evidence check only judges geometry
inside the region the LiDAR could observe.
  observable = seen through by the LiDAR (lidar_obs.LidarObs: >= 2 returns beyond the sample along the ray from an ego origin,
  inside the range and the upper FOV cone, Waymo +2.4 deg / 75 m, nuScenes +10 deg / 50 m; occlusion counts as not observed).
  TOP:  samples in the crown core (r <= 0.3 crown/2) between the LiDAR bound and the model top; the D12 top flag stands only if
        >= 50 % of them were observed empty.  Otherwise (above the ceiling cone / occluded) the bound is the camera evidence (camtop.CamTop: trunk-projected identity, pose range, censored lower bounds):
          uncensored frames exist : top <= g + max(p75 of uncensored, lb) + 1.0
          censored only           : top <= g + lb + max(3, 0.5 lb)          (same form as the LiDAR margin)
          no camera evidence (n < 3) -> stays flagged (reason top_nocam)
          trunk in view of < 3 frames (r 5-90 m): unobservable by both sensors -> not judged (counted as 'unobs')
  WIDTH: D12 width flag (crown > 1.6 x LiDAR p3-p97 width) stands only if >= 50 % of a ring of samples between the LiDAR bound
        and the model crown edge (12 azimuths x 0.55/0.7/0.85 of the height) were observed empty; otherwise the bound is
        max(1.6 x LiDAR width, 1.2 x camera silhouette width) (camera evidence required).
CLI: d12b2.py LABEL KEY SCENE -> JSON line: D12 / D12b counts, residual with reasons."""
import json, os, sys
import numpy as np
D = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22')
sys.path.insert(0, D + '/harness_gold_v3/ds/fill'); sys.path.insert(0, D + '/g4/treecrown')
import m_fill_ds as F
import camtop as CT
import lidar_obs as LO
PAD, W_K, OBS_FRAC = 1.0, 1.2, 0.5


def env_flags_b2(S, C, key, ct=None, lo_=None, detail=False):
    if D + '/code' not in sys.path:
        sys.path.insert(0, D + '/code')
    import obj_cmp as OC
    isw = key.startswith('waymo')
    items = []
    for o in S['objects']:
        c = str(o.get('category', ''))
        if o.get('kind') == 'dynamic' or OC.SKIP_RE.search(c):
            continue
        pp = OC.obj_pts(o)
        if pp is not None:
            items.append(dict(id=o.get('id'), cat=c, lo=pp.min(0), hi=pp.max(0)))
    cams = np.array([np.asarray(f['c2w'], float)[:3, 3] for f in S.get('frames', []) if 'c2w' in f])
    out, det = [], []
    for t in OC.near(F.trees_noskip(OC, items), cams):
        idx = C.kP().query_ball_point(t['xy'], t['crown'] / 2 + 1.0)
        if len(idx) < 30:
            continue
        idx = np.asarray(idx); z = C.P[idx, 2]; g = float(C.ground(np.asarray(t['xy'], float))[0])
        if (z > g + 2.0).sum() < 30:
            continue
        e97 = float(np.percentile(z, 97)); pts = C.P[idx][z > g + 2.0, :2]
        lw = float(max(np.percentile(pts[:, 0], 97) - np.percentile(pts[:, 0], 3), np.percentile(pts[:, 1], 97) - np.percentile(pts[:, 1], 3)))
        btop = e97 + max(3.0, 0.5 * max(e97 - g, 0.0)) - 1.0; bw = 1.6 * max(lw, 0.5)
        f_top, f_w = t['top'] > btop, t['crown'] > bw
        if not (f_top or f_w):
            continue
        ceil = CT.lidar_ceiling(S, t['xy'], isw)
        ct = ct or CT.CamTop(key, C); lo_ = lo_ or LO.LidarObs(S, C, key)
        xy = np.asarray(t['xy'], float); h = t['top'] - g
        # TOP region: crown core (r <= 0.3 crown) between the LiDAR bound and the model top
        zz = np.arange(max(btop, g + 2.0) + 0.3, t['top'] - 0.2, 0.6); aa = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        rc = 0.3 * t['crown'] / 2
        Xt = np.array([[xy[0] + rc * np.cos(a), xy[1] + rc * np.sin(a), z] for z in zz for a in aa] + [[xy[0], xy[1], z] for z in zz]) if len(zz) else np.zeros((0, 3))
        et = float(lo_.empty(Xt).mean()) if len(Xt) else 0.0
        above = et < OBS_FRAC                      # crown top region not seen through by the LiDAR -> camera bound
        cv = ct.tree(t['xy'], t['crown'], hmid=0.6 * (t['top'] - g), g=g)
        why, unobs = [], []; ew = None
        if f_top:
            if not above:
                why.append('top_lidar')
            elif cv.get('n_view', 0) < CT.N_MIN:
                unobs.append('top')            # above the LiDAR ceiling and in view of < 3 frames: nothing observes it, not judged
            elif not cv.get('ok'):
                why.append('top_nocam')
            else:
                if cv['n_unc']:
                    b = g + max(cv['p75_unc'], cv['lb'] if cv['lb'] is not None else -1e9) + PAD
                else:
                    b = g + cv['lb'] + max(3.0, 0.5 * cv['lb'])
                if t['top'] > b:
                    why.append('top_cam')
        if f_w:
            rr = 0.5 * (bw / 2 + t['crown'] / 2); aa = np.linspace(0, 2 * np.pi, 12, endpoint=False)
            Xw = np.array([[xy[0] + rr * np.cos(a), xy[1] + rr * np.sin(a), g + f_ * h] for f_ in (0.55, 0.7, 0.85) for a in aa])
            ew = float(lo_.empty(Xw).mean())
            sparse = ew < OBS_FRAC                 # outer crown ring not seen through -> camera bound
            if not sparse:
                why.append('w_lidar')
            elif cv.get('n_view', 0) < CT.N_MIN:
                unobs.append('width')
            elif not (cv.get('ok') and cv.get('cam_w')):
                why.append('w_nocam')
            elif t['crown'] > max(bw, W_K * cv['cam_w']):
                why.append('w_cam')
        if why:
            out.append(tuple(t['ids']))
        det.append(dict(ids=list(map(str, t['ids']))[:4], d12b=bool(why), why_b=why, unobs=unobs, d12=('top ' if f_top else '') + ('width' if f_w else ''),
                        top=round(t['top'] - g, 1), lid_top=round(e97 - g, 1), ceil=round(ceil - g, 1), obs_top=round(et, 2), obs_w=round(ew, 2) if f_w else None, crown=round(t['crown'], 1),
                        lw=round(lw, 1), nl=int(len(pts)), cam=cv))
    return (out, det) if detail else out


def main():
    lab, key, path = sys.argv[1:4]
    S = json.load(open(path)); C = F.MP.Ctx(S, key)
    out, det = env_flags_b2(S, C, key, detail=True)
    from collections import Counter
    res = [x for x in det if x['d12b']]
    print(json.dumps(dict(label=lab, key=key, D12=len(det), D12b=len(out), d12_why=dict(Counter(x['d12'] for x in det)),
                          d12b_why=dict(Counter(w for x in res for w in x['why_b'])),
                          cam_ok=sum(1 for x in det if x['cam'].get('ok')), unobs=sum(1 for x in det if x['unobs'] and not x['d12b']), resid=res[:8]), default=str), flush=True)


if __name__ == '__main__':
    main()

"""L4b wearer's hands (local_p1, g round; example adt_deco132 t=37.8 s: the wearer's hand in the photo is missing in every version).
ADT's MPS hand_tracking folders are EMPTY in the release (mps/artifacts/hand_tracking has no files for the 5 dev sequences), so the hands are
estimated from the photos, not taken from GT:
  1. per frame the Mask2Former COCO 'person' segments (base/obj_work/pan.npz) that enter the picture through the bottom / left / right border
     (>= 12 px of border, >= 0.4 % of the image) and are not covered by another person of the human layer (projected L4 boxes) = wearer arms.
  2. entry point e (mean border pixel), tip t (mask pixel farthest from e); apparent forearm width at 30 % of e->t and palm width at 85 % ->
     depth = f * 0.075 m / forearm px, f * 0.085 m / palm px (clipped 0.15-0.70 m, tip not nearer than the entry, both in front of the scene
     depth there: mesh / GT depth - 3 cm).
  3. 3-D forearm axis from the two back-projected points; one dynamic object per side (left / right of the entry), per-frame box along the axis
     with two local parts (forearm 0.26 x 0.07 x 0.07, palm 0.10 x 0.09 x 0.03 at the tip, gold-template style boxes); temporal: median over
     5 frames of e / t, a side is shown only where it is detected in >= 3 of the 5 frames (no flicker).
Output: <key>/l4_hands.json {"objects": [...], "report": ...}; p1_l7 appends it to the human layer.  usage: python p1_hands.py SID"""
import sys, os, json, numpy as np, cv2
from tcommon import *

FORE_W, PALM_W, DMIN, DMAX = 0.075, 0.085, 0.15, 0.70
LP = [dict(shape="box", center=[-0.05, 0, 0], size=[0.26, 0.07, 0.07], R=np.eye(3).tolist(), role="forearm"),
      dict(shape="box", center=[0.13, 0, 0], size=[0.10, 0.09, 0.03], R=np.eye(3).tolist(), role="palm")]
LSZ = [0.36, 0.09, 0.07]


def width_at(m, e, t, frac):
    p = e + frac * (t - e); d = (t - e) / (np.linalg.norm(t - e) + 1e-9); n = np.array([-d[1], d[0]])
    s = np.arange(-200, 201); q = np.round(p[None] + s[:, None] * n[None]).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < m.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < m.shape[0])
    v = np.zeros(len(s), bool); v[ok] = m[q[ok, 1], q[ok, 0]]
    if not v[200]: return 0
    a = b = 200
    while a - 1 >= 0 and v[a - 1]: a -= 1
    while b + 1 < len(v) and v[b + 1]: b += 1
    return b - a + 1


def detect(sid):
    cm = cams(sid); N = len(cm["frames"]); W, H = cm["width"], cm["height"]
    pan = np.load(f"{sd(sid)}/obj_work/pan.npz")["pan"]; segs = jload(f"{sd(sid)}/obj_work/pan_segments.json")
    D = np.load(f"{sd(sid)}/obj_work/mesh_depth.npz")["d"]
    hum = jload(f"{od(sid)}/l4_humans.json")["objects"] if os.path.exists(f"{od(sid)}/l4_humans.json") else []
    det = {"L": {}, "R": {}}
    for f in range(N):
        ids = [s_["id"] for s_ in segs[f] if s_["label"] == 0]
        if not ids: continue
        K = np.array(cm["frames"][f]["K"]); c2w = np.array(cm["frames"][f]["c2w"]); w2c = np.linalg.inv(c2w)
        other = np.zeros((H, W), bool)
        for h in hum:              # other people of the human layer (their projected boxes)
            for b in h.get("boxes", []):
                if b.get("frame") != f: continue
                c = np.asarray(b["center"], float); s = np.asarray(b["size"], float)
                P = c + np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)]) * s; pc = P @ w2c[:3, :3].T + w2c[:3, 3]
                if (pc[:, 2] > 0.1).all():
                    u = pc[:, 0] / pc[:, 2] * K[0, 0] + K[0, 2]; v = pc[:, 1] / pc[:, 2] * K[1, 1] + K[1, 2]
                    other[max(0, int(v.min())):max(0, int(v.max())), max(0, int(u.min())):max(0, int(u.max()))] = True
        found = []
        for sid_ in ids:
            m0 = pan[f] == sid_; n_, lb = cv2.connectedComponents(m0.astype(np.uint8))
            for q in range(1, n_):
                m = lb == q
                if m.sum() < 0.004 * W * H or (m & other).sum() > 0.5 * m.sum(): continue
                bd = np.concatenate([np.c_[np.nonzero(m[H - 1])[0], np.full(m[H - 1].sum(), H - 1)],
                                     np.c_[np.zeros(m[H // 3:, 0].sum()), np.nonzero(m[H // 3:, 0])[0] + H // 3],
                                     np.c_[np.full(m[H // 3:, W - 1].sum(), W - 1), np.nonzero(m[H // 3:, W - 1])[0] + H // 3]])
                if len(bd) < 12: continue
                e = bd.mean(0); yx = np.argwhere(m); pts = yx[:, ::-1].astype(float); t = pts[np.argmax(((pts - e) ** 2).sum(1))]
                if np.linalg.norm(t - e) < 25: continue
                wf, wp = width_at(m, e, t, 0.3), width_at(m, e, t, 0.85)
                if wf < 4 or wp < 4: continue
                de = np.clip(K[0, 0] * FORE_W / wf, DMIN, DMAX); dt = np.clip(K[0, 0] * PALM_W / wp, de, DMAX)
                def cap(p, d):
                    u, v = int(np.clip(p[0], 0, W - 1)), int(np.clip(p[1], 0, H - 1)); ds = float(D[f][v, u])
                    return min(d, ds - 0.03) if ds > 0.2 else d
                de, dt = cap(e, de), cap(t, dt)
                if dt < DMIN or de < DMIN: continue
                bp = lambda p, d: c2w[:3, :3] @ (np.array([(p[0] - K[0, 2]) / K[0, 0], (p[1] - K[1, 2]) / K[1, 1], 1.0]) * d) + c2w[:3, 3]
                found.append(("L" if e[0] < W / 2 else "R", m.sum(), bp(e, de), bp(t, dt)))
        for side in "LR":
            c = [x for x in found if x[0] == side]
            if c: x = max(c, key=lambda x: x[1]); det[side][f] = (x[2], x[3])
    return det, N


def smooth(det, N, win=2, need=3):
    out = {}
    for side, d in det.items():
        o = {}
        for f in range(N):
            ks = [k for k in range(f - win, f + win + 1) if k in d]
            if len(ks) < need or f not in d and not (f - 1 in d and f + 1 in d): continue
            E = np.median([d[k][0] for k in ks], 0); T_ = np.median([d[k][1] for k in ks], 0); o[f] = (E, T_)
        out[side] = o
    return out


def objects(sm):
    objs = []
    for side, o in sm.items():
        if not o: continue
        boxes = []
        for f, (E, T_) in sorted(o.items()):
            ax = T_ - E; L = np.linalg.norm(ax)
            if L < 0.05: continue
            x = ax / L; up = np.array([0, 0, 1.0]); y = np.cross(up, x); y = y / (np.linalg.norm(y) + 1e-9) if np.linalg.norm(y) > 1e-3 else np.array([0, 1.0, 0])
            z = np.cross(x, y); R = np.c_[x, y, z]; c = T_ - x * (LSZ[0] / 2 - 0.0)        # the palm ends at the tip
            boxes.append(dict(frame=int(f), center=np.round(c, 4).tolist(), size=LSZ, R=np.round(R, 5).tolist()))
        if boxes:
            objs.append(dict(id=f"wearer_hand_{side}", category="hand", kind="dynamic", layer="human", boxes=boxes, lparts=LP, lparts_size=LSZ,
                             provenance=dict(src="est:m2f_person_mask+apparent_width_depth", note="ADT MPS hand_tracking empty in the release"),
                             notes=dict(frames=len(boxes))))
    return objs


def main(sid):
    det, N = detect(sid); sm = smooth(det, N); objs = objects(sm)
    rep = dict(raw={k: len(v) for k, v in det.items()}, shown={k: len(v) for k, v in sm.items()}, n_frames=N)
    jdump(dict(objects=objs, report=rep, src="estimated (photo person mask + apparent width depth)"), f"{od(sid)}/l4_hands.json")
    print(sid, "hands", rep, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

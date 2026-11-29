"""Score candidate segments of PandaSet and Argoverse 2 (CPU only; pick segments by hand from the json / a contact sheet).
  --mode person : daytime brightness + pedestrians visible in the front camera (3-40 m), AV2 val only
                  fields: bright, top (mean of the upper third), ped_frames, ped_ids, ped_near (< 20 m), ped_mean
  --mode vehicle: ego speed (mean / min / max over the segment), heading change, daytime brightness; AV2 val + train
                  fields: v_mean, v_min, v_max, turn_deg, bright (AV2 also dur)
usage: python select_segments.py --mode person|vehicle --out select.json [--pandaset_root DIR] [--av2_root DIR] [--workers 24]"""
import sys, os, json, glob, argparse
from multiprocessing import Pool
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adapters import pandaset as PSA, av2 as AVA
from adapters.common import project

ROOT = {}


# ---------------------------------------------------------------- person mode
def ps_ped(seq):
    try:
        imgs, c2w, K, T, (W, H) = PSA.cams(seq, ROOT["ps"])
        im = cv2.imread(imgs[len(imgs) // 2]); br = float(im.mean()); top = float(im[:H // 3].mean())
        npf = []; uu = set(); near = 0
        for i in range(0, len(imgs), 4):
            bs = [b for b in PSA.boxes(seq, i, ROOT["ps"]) if b["label"] == "Pedestrian" and b["sensor"] != 1]
            if not bs: npf.append(0); continue
            P = np.array([b["center"] for b in bs]); uv, z, ok = project(P, c2w[i], K, W, H, 3, 40)
            npf.append(int(ok.sum())); uu |= {b["uuid"] for b, o in zip(bs, ok) if o}; near += int((ok & (z < 20)).sum())
        return dict(ds="pandaset", seg=seq, n=len(imgs), bright=br, top=top, ped_frames=sum(1 for x in npf if x), ped_ids=len(uu), ped_near=near, ped_mean=float(np.mean(npf)))
    except Exception as e:
        return dict(ds="pandaset", seg=seq, err=str(e)[:200])


def av_ped(log):
    try:
        imgs, c2w, K, dist, t, (W, H), ts = AVA.cams(log, "val", r=ROOT["av"])
        im = cv2.imread(imgs[len(imgs) // 2]); br = float(im.mean()); top = float(im[:H // 3].mean())
        A = AVA.boxes(log, "val", ROOT["av"]); A = A[A.category == "PEDESTRIAN"]; lt = np.unique(A.timestamp_ns.values)
        npf = []; uu = set(); near = 0
        for k in range(0, len(lt), 4):
            tt = lt[k]; a = A[A.timestamp_ns == tt]; ego = AVA.pose_at(log, tt, "val", ROOT["av"])
            j = int(np.argmin(np.abs(ts - tt)))
            P = np.stack([a.tx_m.values, a.ty_m.values, a.tz_m.values], 1) @ ego[:3, :3].T + ego[:3, 3]
            uv, z, ok = project(P, c2w[j], K, W, H, 3, 40)
            npf.append(int(ok.sum())); uu |= set(a.track_uuid.values[ok]); near += int((ok & (z < 20)).sum())
        return dict(ds="av2", seg=log, n=len(imgs), bright=br, top=top, ped_frames=sum(1 for x in npf if x), ped_ids=len(uu), ped_near=near, ped_mean=float(np.mean(npf)) if npf else 0)
    except Exception as e:
        return dict(ds="av2", seg=log, err=str(e)[:200])


# ---------------------------------------------------------------- vehicle mode
def ps_veh(seq):
    try:
        imgs, c2w, K, T, _ = PSA.cams(seq, ROOT["ps"]); P = c2w[:, :3, 3]
        v = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1) / np.maximum(np.diff(T), 1e-3)
        im = cv2.imread(imgs[len(imgs) // 2]); h = c2w[:, :3, 2]; yaw = np.unwrap(np.arctan2(h[:, 1], h[:, 0]))
        return dict(ds="pandaset", seg=seq, n=len(imgs), v_mean=float(v.mean()), v_min=float(v.min()), v_max=float(v.max()), turn_deg=float(np.degrees(abs(yaw[-1] - yaw[0]))), bright=float(im.mean()))
    except Exception as e: return dict(ds="pandaset", seg=seq, err=str(e)[:200])


def av_veh(a):
    split, log = a
    try:
        import pandas as pd
        AV = AVA.root(ROOT["av"])
        P = pd.read_feather(f"{AV}/{split}/{log}/city_SE3_egovehicle.feather").sort_values("timestamp_ns")
        t = P.timestamp_ns.values / 1e9; X = P[["tx_m", "ty_m"]].values
        k = max(1, int(round(0.5 / np.median(np.diff(t)))))
        v = np.linalg.norm(X[k:] - X[:-k], axis=1) / (t[k:] - t[:-k])
        imgs = sorted(glob.glob(f"{AV}/{split}/{log}/sensors/cameras/ring_front_center/*.jpg"))
        im = cv2.imread(imgs[len(imgs) // 2]); q = P[["qw", "qx", "qy", "qz"]].values
        yaw = np.unwrap([np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) for w, x, y, z in q])
        return dict(ds="av2", split=split, seg=log, n=len(imgs) // 2, v_mean=float(v.mean()), v_min=float(v.min()), v_max=float(v.max()), turn_deg=float(np.degrees(abs(yaw[-1] - yaw[0]))), bright=float(im.mean()), dur=float(t[-1] - t[0]))
    except Exception as e: return dict(ds="av2", seg=log, err=str(e)[:200])


def _init(ps, av):
    ROOT["ps"] = ps; ROOT["av"] = av


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["person", "vehicle"], required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pandaset_root", default=None); ap.add_argument("--av2_root", default=None); ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args(); _init(a.pandaset_root, a.av2_root)
    seqs = PSA.list_segments(a.pandaset_root)
    with Pool(a.workers, initializer=_init, initargs=(a.pandaset_root, a.av2_root)) as p:
        if a.mode == "person":
            R = p.map(ps_ped, seqs) + p.map(av_ped, AVA.list_segments("val", a.av2_root))
        else:
            av = [("val", l) for l in AVA.list_segments("val", a.av2_root)] + [("train", l) for l in AVA.list_segments("train", a.av2_root)]
            R = p.map(ps_veh, seqs) + p.map(av_veh, av)
    json.dump(R, open(a.out, "w"), indent=0); print("SELECT_DONE", len(R))

#!/usr/bin/env python
"""run every (or selected) detector on one scene -> JSON.  python probe.py --scene PATH --out OUT.json [--det a,b] [--ref auto|none|PATH] [--nosky]"""
import argparse, json, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reglib as RL
import detectors as DT


def run(scene, dets=None, ref="auto", nosky=False, refctx=None, key=None):
    t0 = time.time()
    key = key or RL.key_of(scene)
    if refctx is None and ref != "none":
        rp = RL.gold_path(key) if ref == "auto" else ref
        if rp and os.path.exists(rp) and os.path.abspath(rp) != os.path.abspath(scene):
            refctx = RL.Ctx(rp, key=key)
    if refctx is not None:
        ctx = RL.Ctx(scene, frames=refctx.frames, grid=refctx.grid, key=key, Z=refctx.Z)
    else:
        ctx = RL.Ctx(scene, key=key)
    res = dict(scene=scene, key=key, ref=getattr(refctx, "path", None), sha=RL.sha16(scene), det={})
    for name, fn in DT.DETECTORS.items():
        if dets and name not in dets:
            continue
        if nosky and name == "sky_below_horizon":
            continue
        t1 = time.time()
        try:
            r = fn(ctx, ref=refctx)
        except Exception as e:
            r = dict(n=None, error=repr(e), tb=traceback.format_exc()[-1500:])
        r["t"] = round(time.time() - t1, 1)
        res["det"][name] = r
    res["t"] = round(time.time() - t0, 1)
    return res, ctx, refctx


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--det", default=""); ap.add_argument("--ref", default="auto"); ap.add_argument("--nosky", action="store_true"); ap.add_argument("--key", default="")
    a = ap.parse_args()
    r, _, _ = run(a.scene, [d for d in a.det.split(",") if d], a.ref, a.nosky, key=a.key or None)
    if a.det and os.path.exists(a.out):
        try:
            old = json.load(open(a.out))
            if old.get("sha") == r["sha"]:
                old["det"].update(r["det"]); r = old
        except Exception:
            pass
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(r, open(a.out, "w"), indent=1, default=float)
    print(a.scene[-70:], " ".join(f"{k}={v.get('n')}" for k, v in r["det"].items()), r["t"], "s", flush=True)

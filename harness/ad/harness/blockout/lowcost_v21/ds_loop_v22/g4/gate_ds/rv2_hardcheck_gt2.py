# GATE-DS GT2: versioned copy of rv2_hardcheck_ng.py; mat = GT2_MATROOT/<k>/mat for every key (mk_mat_gt2b.sh: public+LiDAR footprint zone).
#!/usr/bin/env python
# NG (non-gold key support, VAL64): versioned copy of $V2B_PROJ/code/blockout_gold/gold_v2_bld/v3/exp_v24/review_v2/rv2_hardcheck.py. Only change: env path overrides for keys absent from the gold-built dirs
#   (DS_KEYROOT/<k>/inputs.json, DS_MATROOT/<k>/mat). Gold121 keys / overrides unset -> identical behaviour to the original.
"""review_v2 hard checks for one (key, tag, scene.json): bldkit.metrics (thin3/fins/floating/tilted/frag/over) with the key's own mat
(final121/<key>/mat) + traj replay events (if that version is in traj_replay_v24) -> per-entity flags + world positions.
  python rv2_hardcheck.py KEY TAG SCENE OUT.json [--traj-version SNAP17|G2|FP3|FP2r10|teacher]"""
import json, os, sys, subprocess, argparse
import numpy as np
V2B_PROJ_ROOT = os.environ["V2B_PROJ"]
P = os.environ["V2B_PROJ"]; GB = f"{P}/blockout/gold_seqrun_v20/gold_v2_bld"
PY = os.environ.get("PV_PY_MAIN", sys.executable)
ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("tag"); ap.add_argument("scene"); ap.add_argument("out"); ap.add_argument("--traj-version", default="")
a = ap.parse_args()
M = f"{os.environ.get('GT2_MATROOT', V2B_PROJ_ROOT + '/blockout/lowcost_v21/ds_loop_v22/g4/gate_ds/mat_fp')}/{a.key}/mat"   # GT2: DS-built mat for EVERY key; never final121 gold mat
if not os.path.isdir(M): raise SystemExit("GT2 no DS mat " + M)
code = f"import sys,json;sys.path.insert(0,'{M}');import bldkit as B;m=B.metrics(B.jl('{a.scene}'));print('@@'+json.dumps(m,default=float))"
r = subprocess.run([PY, "-c", code], cwd=M, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES=""))
km = {}
for l in r.stdout.splitlines():
    if l.startswith("@@"):
        km = json.loads(l[2:])
lists = km.get("lists") or {}
S = json.load(open(a.scene)); byid = {str(o.get("id")): o for o in S["objects"]}


def ent_box(o):
    pts = []
    for b in (o.get("parts") or o.get("boxes") or []):
        if "center" not in b or "size" not in b:
            continue
        c = np.asarray(b["center"], float); sz = np.abs(np.asarray(b["size"], float)); R = np.asarray(b.get("R", np.eye(3)), float)
        pts += [c + R @ (sz * np.array([i, j, k]) / 2) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    if "poly" in o:
        Pq = np.asarray(o["poly"], float); pts += list(Pq); pts += list(Pq + np.array([0, 0, float(o.get("height") or 0)]))
    if not pts:
        return None
    pts = np.array(pts); return dict(lo=pts.min(0).round(2).tolist(), hi=pts.max(0).round(2).tolist())


def part_center(o, pname):
    for b in (o.get("parts") or []):
        if b.get("name") == pname and "center" in b:
            return np.round(b["center"], 2).tolist()
    return None


flags = {}
for kind in ("thin3", "fins", "floating", "tilted", "frag", "over"):
    for row in lists.get(kind) or []:
        oid = str(row.get("id")); f = flags.setdefault(oid, dict(id=oid, flags=[], spots=[]))
        f["flags"].append(dict(kind=kind, **{k: v for k, v in row.items() if k != "id"}))
        pc = part_center(byid.get(oid, {}), row.get("part")) if row.get("part") else None
        if pc:
            f["spots"].append(dict(kind=kind, xyz=pc))
if a.traj_version:
    t = json.load(open(f"{GB}/traj_replay_v24/per_key/{a.key}.json"))["versions"].get(a.traj_version) or {}
    agg = {}
    for e in t.get("events") or []:
        if not e.get("strict") or e["cat"] == "pedestrian":
            continue
        g = agg.setdefault(e["bld"], dict(n=0, m3=0.0, cats=set(), frames=[]))
        g["n"] += 1; g["m3"] += e["ov_m3"]; g["cats"].add(e["cat"]); g["frames"].append(e["frame"])
    for oid, g in agg.items():
        f = flags.setdefault(str(oid), dict(id=str(oid), flags=[], spots=[]))
        f["flags"].append(dict(kind="traj", n_frames=g["n"], m3=round(g["m3"], 1), cats=sorted(g["cats"]), f0=min(g["frames"]), f1=max(g["frames"])))
for oid, f in flags.items():
    o = byid.get(oid)
    if o:
        f["category"] = o.get("category"); f["box"] = ent_box(o)
bld = [str(o["id"]) for o in S["objects"] if o.get("category") in ("building", "wall")]
out = dict(key=a.key, tag=a.tag, scene=a.scene, kit={k: v for k, v in km.items() if k != "lists"}, flags=flags,
           clean=[i for i in bld if i not in flags], boxes={i: ent_box(byid[i]) for i in bld}, cats={i: byid[i].get("category") for i in bld},
           err=r.stderr[-500:] if not km else "")
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1, default=list)
print(a.key, a.tag, "flagged", len(flags), "clean", len(out["clean"]), out["err"][:200])

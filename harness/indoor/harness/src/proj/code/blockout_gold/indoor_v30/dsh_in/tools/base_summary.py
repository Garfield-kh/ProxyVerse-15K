"""base_summary.py SID [--table [--cls RE] [--top N] [--min_vox N]] [--shells] : text summary of the dsh workspace base (rgbd env)."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys, os, json, re, collections
import numpy as np
P = (V2B_PROJ)
WS = os.environ.get("DSH_OUT", f"{P}/data/indoor_v30/dsh_in/ws")
a = sys.argv[1:]; sid = a.pop(0); d = f"{WS}/{sid}"; b = f"{d}/base"


def opt(n, df=None):
    if n not in a: return df
    i = a.index(n); v = a[i + 1]; del a[i:i + 2]; return v


if "--shells" in a:
    for S in ("shell", "planes"):
        f = f"{d}/l2_{S}.json"
        if not os.path.exists(f): print(f"  {S}: none"); continue
        ob = json.load(open(f))["objects"]; c = collections.Counter(str(o.get("category")) for o in ob)
        print(f"  {S}: {len(ob)} objects {dict(c.most_common(8))}")
    sys.exit(0)

I = json.load(open(f"{b}/instances.json")); seg = json.load(open(f"{b}/seg.json")); fc = json.load(open(f"{b}/floor_candidates.json"))
if "--table" in a:
    rx = opt("--cls"); top = int(opt("--top", 60)); mv = int(opt("--min_vox", 8))
    rows = [r for r in I["instances"] if r["n_vox"] >= mv and (not rx or re.search(rx, r["label"], re.I))]
    rows.sort(key=lambda r: -r["n_vox"])
    print(f"{'iid':>5} {'label':18s} {'vox':>6} {'votes':>6} {'vis':>4} {'frames':>11} {'centre (m)':>22} {'extent (m)':>18} split")
    for r in rows[:top]:
        print(f"{r['iid']:>5} {r['label'][:18]:18s} {r['n_vox']:>6} {r['votes']:>6} {r['max_vis_frames']:>4} {str(r['frames']):>11} "
              f"{str([round(x, 2) for x in r['center']]):>22} {str([round(x, 2) for x in r['ext']]):>18} {r.get('split') or ''}")
    print(f"({len(rows)} of {len(I['instances'])} instances shown up to {top}; extent = axis-aligned size of the voxels)")
    sys.exit(0)

z = np.load(f"{b}/points_inst.npz"); lab = collections.Counter(r["label"] for r in I["instances"])
dyn = json.load(open(f"{b}/dyn_tracks.json"))
print(f"{sid}  dataset={seg['ds']}  frames={seg['n_frames']}  image={seg['W']}x{seg['H']}  referee frames={len(seg['referee'])}  input labels={seg.get('labels')}")
print(f"  voxels (5 cm, non-structure candidates) {I['n_vox']}  instances {I['n_inst']}  (top classes {dict(lab.most_common(12))})")
print(f"  floor z={fc['floor_z']:.3f}  ceiling z={fc.get('ceil_z')}  storey heights={fc.get('ceil_heights')}  room_h={fc.get('room_h')}")
print(f"  dynamic: {dyn.get('humans')}; moved objects {len(dyn.get('objects', []))}; note: {dyn.get('limitation', '')}")
print(f"  files: {b}/points_inst.npz (xyz, label, inst, nfr, first, last, tri, tvox), instances.json, structure.json, floor_candidates.json, dyn_tracks.json, frames/, cameras.json (c2w)")
if os.path.exists(f"{b}/SNAPSHOT_FROM"): print("  snapshot of", open(f"{b}/SNAPSHOT_FROM").read().strip())

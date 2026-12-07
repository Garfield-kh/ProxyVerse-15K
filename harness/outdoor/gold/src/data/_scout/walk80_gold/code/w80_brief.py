

import json, os, shutil, argparse, collections
import numpy as np, cv2
ap = argparse.ArgumentParser()
for k in ("key", "scene", "sd", "quad", "cov", "extra", "stitch", "out"): ap.add_argument("--" + k)
a = ap.parse_args(); OUT = a.out; os.makedirs(f"{OUT}/kf", exist_ok=True); os.makedirs(f"{OUT}/prev", exist_ok=True)
S = json.load(open(a.scene)); O = S["objects"]; MPU = float(S["scale_ref"]["metres_per_unit"])
st = json.load(open(f"{a.sd}/W111_114_static.json")); dy = json.load(open(f"{a.sd}/W115_117_dyn.json")); sp = json.load(open(f"{a.sd}/W110_sep.json"))
L = [f"# Scene brief: {a.key}\n", f"Units: scene units, metres_per_unit = {MPU:.3f} (1 m = {1 / MPU:.5f} units). Frames 0..{len(S['frames']) - 1} "
     f"(~{S['frames'][-1]['t'] / max(1, len(S['frames']) - 1):.2f} s apart). Frame numbers = SCENE frames (newlabels/frames_all/<frame>.jpg, `./blk view scene.json <frame>`).\n"]
bad = [f["frame"] for f in S["frames"] if f.get("pose_flag")]
if bad: L.append(f"Frames with an unreliable camera pose (pose_flag): {bad}. Do not fit people / objects on these frames.\n")
L.append("Do NOT load / print scene.json whole. Use `./q` (see `./q -h`) for entity queries; edit with ONE python script per round.\n")
cnt = collections.Counter((o.get("category"), o.get("kind")) for o in O)
L.append("## Layers (category / kind : count)\n" + ", ".join(f"{c}/{k}: {n}" for (c, k), n in sorted(cnt.items(), key=lambda x: -x[1])) + "\n")

w = st["W111"]; L.append("## Gold v4 automatic checks on the start (static_dynamic_v30 W110-W117)\n")
L.append(f"- A1 per-frame void (photo building/ground rendered as background): mean {w['void_mean']:.4f}, p90 {w['void_p90']:.4f}, max {w['void_max']:.4f}, frames > 2 %: {w['frames_void_gt_2pct']}")
L.append(f"- A2 orbit/top view void (buildings not closed, seen from outside the camera path): building {st['W112']['void_bld']:.3f}, ground {st['W112']['void_gnd']:.4f}")
w3 = st["W113"]; L.append(f"- A3 buildings {w3['n_bld']}: thin slabs < 4 m {w3['n_slab_lt4m']}, < 6 m {w3['n_slab_lt6m']}, depth median {w3['thick_med']:.1f} m; marked imagined {w3['n_imagined']} (with basis {w3['n_imagined_with_basis']})")
L.append(f"- A4 ground: holes {st['W114']['hole_cells']} / cliffs {st['W114']['cliff_cells']} of {st['W114']['seen_cells']} seen 0.5 m cells")
sm = dy.get("summary", {})
L.append(f"- D1 tracks: people {sm.get('tracks_p')}, vehicles {sm.get('tracks_v')}; vanish in view p {sm.get('vanish_p')} / v {sm.get('vanish_v')}; pop-in p {sm.get('popin_p')} / v {sm.get('popin_v')}; in-track gap frames p {sm.get('gapfr_p')}")
L.append(f"- D2 jumps: position p {sm.get('jpos_p')} / v {sm.get('jpos_v')}, yaw p {sm.get('jyaw_p')} / v {sm.get('jyaw_v')}, size p {sm.get('jsize_p')} / v {sm.get('jsize_v')}")
L.append(f"- D3 identity: linkable fragment pairs p {sm.get('frag_link_p')} / v {sm.get('frag_link_v')}, vehicle class changes {sm.get('veh_cls_change')}, moving-class vehicles that never move {sm.get('veh_never_move')}")
L.append(f"- static/dynamic separation (W110): {json.dumps(sp.get('summary'))}\n")
if a.stitch and os.path.exists(a.stitch):
    ss = json.load(open(a.stitch))["summary"]
    L.append(f"NOTE: the deterministic track stitch W118 already ran on this start (tools/stitch.py): {ss['links']} fragment links, {ss['filled_boxes']} gap boxes interpolated "
             f"(marked \"interp\": true), {ss['sized']} tracks set to constant size. Remaining D items above are AFTER it. Check a few merged tracks (merged_from) against the photos.\n")

P = [o for o in O if o.get("category") == "person"]
L.append(f"## People: {len(P)} entities. `./q people [--frame F]` lists them; gt_* = ground truth (3DPW), keep exactly.\n")
gaps = {"_minh": 30}
if a.cov and os.path.exists(a.cov):
    j = json.load(open(a.cov)); rows = []
    def iou(p, q):
        ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1])); i = ix * iy
        return i / max(1e-9, (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i)
    for e in j["per_frame"]:
        sc = next(iter(e["scenes"].values())); rb = sc.get("persons_boxes") or []
        un = [b for b in e.get("persons_photo_boxes") or [] if not any(iou(b, r) > 0.3 for r in rb)]
        rows.append((e["frame"], e["persons_photo"], sc.get("persons"), len(un))); gaps[str(e["frame"])] = dict(photo_n=e["persons_photo"], render_n=sc.get("persons"), unmatched=un)
    L.append("Photo vs start-render person count (frame: photo/render/unmatched): " + ", ".join(f"f{f}: {p}/{r}/{u}" for f, p, r, u in rows) + "\n")
json.dump(gaps, open(f"{OUT}/people_gaps.json", "w"))

L.append("## Buildings (id | name | parts by role | height m | centre | extent scope)\n")
for o in O:
    if o.get("category") != "building": continue
    roles = collections.Counter(p.get("role", "?") for p in o.get("parts") or [])
    if o.get("poly"):
        c = np.array(o["poly"]).mean(0); h = (o.get("height") or 0) * MPU
    elif o.get("parts"):
        V = np.vstack([np.array(p["center"]) for p in o["parts"]]); c = V.mean(0); h = max((p["center"][2] + p["size"][2] / 2) for p in o["parts"]) * MPU
    else:
        b = (o.get("boxes") or [{"center": [0, 0, 0], "size": [0, 0, 0]}])[0]; c = np.array(b["center"]); h = b["size"][2] * MPU
    L.append(f"- {o['id']} | {str(o.get('name', ''))[:30]} | {dict(roles)} | {h:.1f} | {np.round(c[:2], 4).tolist()} | {(o.get('extent') or {}).get('scope')}")
VEHC = ("car", "van", "truck", "bus", "bicycle", "motorcycle", "tram", "bike")
veh = [o for o in O if o.get("category") in VEHC]
L.append(f"\n## Vehicles: {len(veh)}: " + ", ".join(f"{o['id']}({o['category']},{o.get('kind')})" for o in veh) + "\n")
oth = collections.defaultdict(list)
for o in O:
    if o.get("category") not in ("person", "building") + VEHC: oth[o.get("category")].append(o["id"])
L.append("## Other entities by category\n" + "\n".join(f"- {c}: {len(v)}: {', '.join(map(str, v[:25]))}" for c, v in sorted(oth.items(), key=lambda x: -len(x[1]))) + "\n")

D = ["# Defects (automatic gold v4 checks + review items; frames = SCENE frames). Fix in this order.\n"]
k = 0
def add(t, f=None):
    global k; k += 1; D.append(f"{k}. " + (f"[frame {f}] " if f is not None else "") + t)
if a.extra and os.path.exists(a.extra):
    for f, t in json.load(open(a.extra)): add("(review) " + t, f)
pf = sorted(w.get("per_frame", []), key=lambda r: -r["void"])
for r in pf[:6]:
    if r["void"] > 0.01: add(f"A1 void {r['void']:.3f} of the image (building {r['void_bld']:.3f}, ground {r['void_gnd']:.3f}): the photo shows structure there, the render shows background; extend / close the buildings or ground seen in this frame", r["frame"])
if st["W112"]["void_bld"] > 0.05:
    add(f"A2 from the orbit / top view {st['W112']['void_bld']:.2f} of the building area seen by the camera is open (facades without back / side walls / roof): close every building into a block (rule 8 A, mark imagined + basis)")
thin = [b for b in w3.get("bld", []) if b.get("thick", 99) < 6]
if thin: add("A3 thin / slab buildings (depth m): " + ", ".join(f"{b['id']} {b['thick']:.1f}" for b in thin[:15]) + " -> give plausible depth from same-street neighbours, close, mark imagined + basis")
if w3["n_imagined"] == 0: add("A3 no building marks its inferred extent: add \"extent\": {\"scope\": \"imagined\", \"basis\": ...} on every building whose depth / sides / roof are not seen")
if st["W114"]["hole_cells"] or st["W114"]["cliff_cells"]: add(f"A4 ground holes {st['W114']['hole_cells']} / cliffs {st['W114']['cliff_cells']} cells: make the ground continuous")
ev = collections.Counter((e[0], e[1]) for e in dy.get("events", []))
byk = collections.defaultdict(list)
for e in dy.get("events", []): byk[e[0]].append(f"{e[1]}@f{e[2]}")
for kk in ("vanish", "popin"):
    if byk.get(kk): add(f"D1 {kk} in view ({len(byk[kk])}): " + ", ".join(byk[kk][:30]) + (" ..." if len(byk[kk]) > 30 else "") + " -> merge with the matching fragment (rule 5 i) or bridge the gap (5 ii); delete ghosts (5 iii)")
for kk in ("jump_pos", "jump_yaw", "jump_size"):
    v = dy.get(kk) or {}
    if isinstance(v, dict) and sum(v.values()): add(f"D2 {kk}: people {v.get('p')} vehicles {v.get('v')} (see `./q id <id> --boxes`) -> smooth / fix the outlier frames")
if sm.get("frag_link_p") or sm.get("frag_link_v"): add(f"D3 linkable fragments people {sm.get('frag_link_p')} / vehicles {sm.get('frag_link_v')}: same person / vehicle split into several ids")
open(f"{OUT}/DEFECTS.md", "w").write("\n".join(D) + "\n")

kfl = []
if a.quad and os.path.exists(a.quad):
    vid = [f["frame"] for f in S["frames"] if not f.get("pose_flag")]; s2v = {f: i for i, f in enumerate(vid)}
    want = [r["frame"] for r in pf[:3]] + [vid[int(i * (len(vid) - 1) / 4)] for i in range(5)]
    cap = cv2.VideoCapture(a.quad); Wq = int(cap.get(3))
    for f in dict.fromkeys(want):
        if f not in s2v: continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, s2v[f]); ok, im = cap.read()
        if ok:
            fn = f"{OUT}/kf/f{f:02d}_start.jpg"; cv2.imwrite(fn, im[:, : Wq // 2], [cv2.IMWRITE_JPEG_QUALITY, 88]); kfl.append(os.path.basename(fn))
L.append("## Files\n- brief/DEFECTS.md: defects in priority order with frames; brief/kf/f<frame>_start.jpg: photo | start render (key frames)\n"
         "- brief/tools/stitch.py: the W118 track stitch (link fragments / fill gaps / constant size), reusable: `python3 brief/tools/stitch.py in.json out.json --log l.json`\n")
open(f"{OUT}/SUMMARY.md", "w").write("\n".join(L) + "\n")
shutil.copy((__import__('os').environ['V2B_PROJ'] + "/data/_scout/gold_outdoor_v2/code/g3/q"), f"{OUT}/q"); os.chmod(f"{OUT}/q", 0o755)
os.makedirs(f"{OUT}/tools", exist_ok=True); shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "w80_stitch.py"), f"{OUT}/tools/stitch.py")
for fn in ("NOTES.md", "decisions.jsonl"):
    p = f"{OUT}/prev/{fn}"
    if not os.path.exists(p): open(p, "w").write("")
print(a.key, "summary lines", len(L), "defects", k, "kf", len(kfl), "bytes", os.path.getsize(f"{OUT}/SUMMARY.md"))

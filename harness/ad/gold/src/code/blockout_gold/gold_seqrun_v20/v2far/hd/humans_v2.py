

import argparse, glob, hashlib, json, os, shutil, sys
import numpy as np
P = (__import__('os').environ['V2B_PROJ']); G = f"{P}/blockout/gold_seqrun_v20"; V2 = f"{G}/v2far"
PERSON = ("person", "pedestrian")

def pose_file(key):
    ds, seq = key.split("_", 1)
    for b in (f"{P}/labels/_seqrun_v19/{ds}/{seq}", f"{P}/labels/{ds}/{seq}"):
        for n in ("humans_pose_v2.json",):
            if os.path.exists(f"{b}/{n}"):
                return f"{b}/{n}"
    return None

def rot(R):
    return np.asarray(R, float)

def accepted_poses(key, pkg):

    pf = pose_file(key); M = f"{pkg}/materials/labels"
    clips = [os.path.basename(c) for c in sorted(glob.glob(f"{M}/*_seq"))]
    assert len(clips) == 1, clips
    clip = clips[0]; meta = json.load(open(f"{M}/{clip}/meta.json"))
    T = np.array((meta.get("structure") or {}).get("T_clip_to_structure", np.eye(4)), float)
    st = dict(pose_file=pf, clip=clip, tiers={})
    if not pf:
        return {}, None, st
    d = json.load(open(pf)); out = {}
    sk = dict(names=d["joint_names"], parents=d["parents"])
    for h in d["persons"]:
        for f in h["frames"]:
            st["tiers"][f["tier"]] = st["tiers"].get(f["tier"], 0) + 1
            if f["tier"] not in ("A", "B") or not f.get("chosen"):
                continue
            if (f.get("physical", {}).get("chosen", {}) or {}).get("flag") not in (None, "ok"):
                continue
            xyz = np.array(f["chosen"]["kp3d_world"], float) @ T[:3, :3].T + T[:3, 3]
            if not np.isfinite(xyz).all():
                continue
            out.setdefault((clip, str(h["id"])), {})[int(f["f"])] = xyz
    return out, sk, st

def gt_people(pkg):

    O = json.load(open(f"{pkg}/materials/labels/objects_merged.json")); O = O["objects"] if isinstance(O, dict) else O
    groups = {}
    for o in O:
        if o.get("box_src") == "gt":
            groups.setdefault(o.get("phys_id") or o["uid"], []).append(o)
    ids = {}
    for pid, gg in groups.items():
        if not any(str(g.get("src_cls", "")).lower().find("ped") >= 0 or g.get("cls_v02") == "person" for g in gg):
            continue
        for c in (pid, "gt_" + hashlib.sha256(pid.encode()).hexdigest()[:14]):
            ids[c] = gg
    return ids

def joints_for(gg, poses):

    jf = {}
    for o in gg:
        P_ = poses.get((o["clip"], str(o["id"])))
        if not P_:
            continue
        for t in o["track"]:
            f = t["frame"]
            if f not in P_:
                continue
            xyz = P_[f]; local = (xyz - np.array(t["center"])) @ rot(t["R"]); sz = np.array(t["size"])
            if np.mean(np.all(np.abs(local) < sz * .5 + .15, axis=1)) < .9:
                continue
            jf[f] = xyz
    keep = {}; prev = None
    for f in sorted(jf):
        a = jf[f]; shape = a - a[0]
        if prev and f == prev[0] + 1 and np.median(np.linalg.norm(shape - prev[1], axis=1)) > .25:
            continue
        keep[f] = a; prev = (f, shape)
    return keep

def apply(sc, people, poses):
    n = dict(persons=0, posed=0, pose_frames=0, unmatched=0, box_only=0)
    side = {}
    for o in sc["objects"]:
        if "poly" in o or not any(k in str(o.get("category", "")).lower() for k in PERSON):
            continue
        n["persons"] += 1
        gg = people.get(str(o["id"])) or people.get(str(o.get("v03_entity")))
        if gg is None:
            n["unmatched"] += 1; continue
        J = joints_for(gg, poses)
        bf = {b["frame"] for b in o.get("boxes", [])}
        J = {f: a for f, a in J.items() if f in bf}
        if not J:
            o["body_pose"] = "unknown"; o["synthetic_glyph"] = True; n["box_only"] += 1; continue
        o["kind"] = "human"; o["poses"] = {str(f): np.round(a, 4).tolist() for f, a in sorted(J.items())}
        o["body_pose"] = "measured_partial"; o["synthetic_glyph"] = False
        o["pose_src"] = "humans_pose_v2 tier A/B chosen (teacher pipeline pose_data rule); frames without joints = lparts envelope glyph"
        n["posed"] += 1; n["pose_frames"] += len(J); side[str(o["id"])] = o["poses"]
    return n, side

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--scene", action="append", required=True)
    ap.add_argument("--pkg"); ap.add_argument("--tag", default="v20"); a = ap.parse_args()
    pkg = a.pkg or f"{V2}/_staging/{a.key}"
    poses, sk, st = accepted_poses(a.key, pkg); people = gt_people(pkg)
    rep = dict(key=a.key, pkg=pkg, **st, accepted=sum(len(v) for v in poses.values()), gt_people=len({id(v[0]) for v in people.values()}), scenes={})
    for p in a.scene:
        bak = f"{p}.bak_pre_humans_{a.tag}"
        if not os.path.exists(bak):
            shutil.copy2(p, bak)
        sc = json.load(open(bak))
        n, side = apply(sc, people, poses)
        json.dump(sc, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
        pj = os.path.join(os.path.dirname(p), "poses.json")
        if os.path.exists(pj) and not os.path.exists(pj + f".bak_pre_humans_{a.tag}"):
            shutil.copy2(pj, pj + f".bak_pre_humans_{a.tag}")
        json.dump(dict(pose_source="labels humans_pose_v2.json (" + str(st["pose_file"]) + "): tier A/B chosen = fused Multi-HMR + Human3R, GT-box anchored",
                       joint_names=sk["names"] if sk else None, parents=sk["parents"] if sk else None, coords="world (scene.json frame, z-up, m)",
                       src="gt+model", src_note="joint articulation from the pose models; root / height / yaw from the GT boxes; frames without accepted joints are absent (envelope glyph)",
                       objects=side), open(pj, "w"))
        rep["scenes"][p] = n; print(a.key, os.path.relpath(p, G), n, flush=True)
    out = f"{G}/hd_v20/humans/{a.key}.json"; os.makedirs(os.path.dirname(out), exist_ok=True)
    old = json.load(open(out)) if os.path.exists(out) else {}
    old.setdefault("scenes", {}).update(rep.pop("scenes")); old.update(rep); json.dump(old, open(out, "w"), indent=1)

if __name__ == "__main__":
    main()

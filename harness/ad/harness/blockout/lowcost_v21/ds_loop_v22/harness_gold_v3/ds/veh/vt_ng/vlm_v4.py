#!/usr/bin/env python
"""vehicle_tmpl v4: three shape questions on the existing photo crops (Qwen3-VL-30B-A3B-Instruct, vLLM offline, greedy).
Which vehicles are asked is read from the frozen v3 reports (rollout121_v3_final_v23b):
  rear  : every v3 semi_tractor -> what is behind the cab: cargo_body | bare_frame | trailer | unclear   (long-nose straight truck vs tractor)
  doors : every v3 pickup + every vehicle whose photo vote was 'pickup' -> four_door | two_door | unclear     (crew cab vs regular cab)
  cons  : every construction vehicle (nuScenes vehicle.construction, Waymo photo 'construction') -> excavator | crane | loader | other | unclear
Output $W/vlm_v4/<q>/<key>.json {uid: [{file, label, raw}]}.     CUDA_VISIBLE_DEVICES=N python vlm_v4.py"""
import glob, hashlib, json, os, sys
from vllm import LLM, SamplingParams
P = os.environ["V2B_PROJ"]; W = __import__("os").environ.get("VT_W") or f"{P}/blockout/gold_seqrun_v20/vehicle_tmpl"; R3 = __import__("os").environ.get("VT_R3") or f"{W}/rollout121_v3_final_v23b"
MODEL = os.environ.get("VLM_MODEL", (os.environ["PV_EXT"] + '/ext_models/ckpt/qwen3-vl-30b-a3b-instruct'))
HEAD = "Look at the main vehicle in the CENTER of this photo crop (the one the crop is framed around; ignore vehicles at the edges). "
Q = {
    "rear": (["cargo_body", "bare_frame", "trailer", "unclear"], HEAD +
             "It is a large truck. Look at what is directly BEHIND its driver cab. Answer with exactly one word from this list:\n"
             "cargo_body (a box body, van body, tank, dump bed or flatbed cargo deck is mounted on the SAME chassis right behind the cab -- a straight / rigid truck), "
             "bare_frame (nothing behind the cab but an empty frame / fifth-wheel coupling -- a tractor unit without trailer), "
             "trailer (the cab is pulling a separate semi-trailer hitched behind it), "
             "unclear (cannot tell: too small, blurred, hidden or the rear is out of view)."),
    "doors": (["four_door", "two_door", "unclear"], HEAD +
              "It is a pickup truck. Look at its cab (the passenger compartment in front of the open cargo bed). Answer with exactly one word from this list:\n"
              "four_door (crew cab / double cab: two rows of full side doors and side windows on each side, a long cab), "
              "two_door (regular or single cab: one door and one side window per side, a short cab; also small rear-hinged half doors), "
              "unclear (cannot tell: too small, blurred, hidden, seen only from the front or back)."),
    "cons": (["excavator", "crane", "loader", "other", "unclear"], HEAD +
             "It is a construction / work machine. Answer with exactly one word from this list:\n"
             "excavator (tracked or wheeled digger: a rotating upper body with a cab and a long jointed boom + arm with a bucket), "
             "crane (a truck or crawler crane / boom lift: a carrier with a long telescopic or lattice boom on top), "
             "loader (wheel loader / backhoe loader / bulldozer / skid steer: a bucket or blade at the front, no long rotating boom), "
             "other (another kind of work vehicle, e.g. road roller, concrete mixer, drill rig, forklift, trailer), "
             "unclear (cannot tell: too small, blurred or hidden)."),
}


def waymo_uid(pid):
    return "gt_" + hashlib.sha256(pid.encode()).hexdigest()[:14]


def pick():
    items = {q: [] for q in Q}
    for f in sorted(glob.glob(f"{R3}/*/vehicle_report.json")):
        rp = json.load(open(f)); k = rp["key"]; ix_fn = f"{W}/crops/{k}/index.json"
        if not os.path.exists(ix_fn):
            continue
        ix = json.load(open(ix_fn)); by_id = {}
        for u, v in ix.items():
            by_id[v["phys_id"]] = u; by_id[waymo_uid(v["phys_id"])] = u
        vlm = json.load(open(f"{W}/vlm/{k}.json")) if os.path.exists(f"{W}/vlm/{k}.json") else {}
        for r in rp["objects"]:
            uid = by_id.get(str(r["id"]))
            if uid is None:
                continue
            labs = [v["label"] for v in vlm.get(uid, [])]
            qs = []
            if r["template"] == "semi_tractor":
                qs.append("rear")
            if r["template"] == "pickup" or "pickup" in labs:
                qs.append("doors")
            if r.get("src_cls") == "vehicle.construction" or r.get("how", "").startswith("photo_construction"):
                qs.append("cons")
            for q in qs:
                for vw in ix[uid]["views"]:
                    items[q].append((k, uid, vw["file"]))
    return items


def main():
    items = pick()
    for q, it in items.items():
        print(q, "crops", len(it), "vehicles", len({(k, u) for k, u, _ in it}), flush=True)
    llm = LLM(model=MODEL, allowed_local_media_path=os.path.realpath(W), gpu_memory_utilization=float(os.environ.get("VLM_GPU_UTIL", "0.8")),
              max_model_len=4096, limit_mm_per_prompt={"image": 1}, max_num_seqs=64)
    sp = SamplingParams(temperature=0.0, max_tokens=8)
    for q, it in items.items():
        labels, text = Q[q]; res = {}
        msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://" + os.path.realpath(f)}}, {"type": "text", "text": text}]}] for _, _, f in it]
        outs = llm.chat(msgs, sp, use_tqdm=False) if msgs else []
        for (k, uid, f), o in zip(it, outs):
            t = o.outputs[0].text.strip().lower().strip(".* \n").replace("-", "_").replace(" ", "_")
            lab = next((L for L in labels if t.startswith(L)), "unclear")
            res.setdefault(k, {}).setdefault(uid, []).append(dict(file=os.path.basename(f), label=lab, raw=t))
        os.makedirs(f"{W}/vlm_v4/{q}", exist_ok=True)
        for k, d in res.items():
            json.dump(d, open(f"{W}/vlm_v4/{q}/{k}.json", "w"), indent=1)
        print(q, "done", len(res), "keys", flush=True)


if __name__ == "__main__":
    main()

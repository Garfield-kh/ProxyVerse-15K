#!/usr/bin/env python
"""vehicle_tmpl rollout121: VLM vote on the truck HEAD shape (cab-over vs long-nose), Qwen3-VL-4B-Instruct, vLLM offline, greedy.
Asked on the photo crops ($W/crops/<key>/index.json, made by crops.py) of every GT vehicle whose median box fits the box_truck or
semi_tractor size window (cheap superset of the vehicles that can get a truck template).  One answer per crop:
  longnose | cabover | not_truck | unclear  (anything else -> unclear).  Output $W/vlm_head/<key>.json {uid: [{file, label, raw}]}.
  CUDA_VISIBLE_DEVICES=N python vlm_head.py KEYS_FILE"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vllm import LLM, SamplingParams
import replace_vehicles as RV
P = os.environ["V2B_PROJ"]; W = __import__("os").environ.get("VT_W") or f"{P}/blockout/gold_seqrun_v20/vehicle_tmpl"
MODEL = (os.environ["PV_EXT"] + '/ext_models/ckpt/qwen3-vl-4b-instruct')
LABELS = ["longnose", "cabover", "not_truck", "unclear"]
Q = ("Look at the main vehicle in the CENTER of this photo crop (the one the crop is framed around; ignore other vehicles at the edges). "
     "If it is a truck or a truck tractor, what does its FRONT look like? Answer with exactly one word from this list:\n"
     "longnose (conventional truck: the engine sits under a hood / bonnet that sticks out in front of the windshield), "
     "cabover (flat-fronted cab: the windshield and the front face are at the very front of the vehicle, no hood in front), "
     "not_truck (it is not a truck, e.g. a car, van, bus or a trailer without a cab), "
     "unclear (the front of the cab is not visible, e.g. only the back or the cargo box is seen, or it is too small, dark or hidden).")


def main():
    keys = [k.strip() for k in open(sys.argv[1]) if k.strip()]
    items = []
    for k in keys:
        fn = f"{W}/crops/{k}/index.json"
        if not os.path.exists(fn):
            continue
        for uid, v in json.load(open(fn)).items():
            if not (RV.size_ok("box_truck", v["size"]) or RV.size_ok("semi_tractor", v["size"])):
                continue
            for vw in v["views"]:
                items.append((k, uid, vw["file"]))
    print("crops", len(items), flush=True)
    res = {k: {} for k in keys}
    if items:
        llm = LLM(model=MODEL, allowed_local_media_path=os.path.realpath(W), gpu_memory_utilization=0.18, max_model_len=4096, limit_mm_per_prompt={"image": 1}, max_num_seqs=64)
        sp = SamplingParams(temperature=0.0, max_tokens=8)
        msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://" + os.path.realpath(f)}}, {"type": "text", "text": Q}]}] for _, _, f in items]
        outs = llm.chat(msgs, sp, use_tqdm=False)
        for (k, uid, f), o in zip(items, outs):
            t = o.outputs[0].text.strip().lower().strip(".* \n").replace("-", "_").replace(" ", "_")
            t = t.replace("cab_over", "cabover").replace("long_nose", "longnose").replace("not_a_truck", "not_truck")
            lab = next((L for L in LABELS if t.startswith(L)), "unclear")
            res[k].setdefault(uid, []).append(dict(file=os.path.basename(f), label=lab, raw=t))
    os.makedirs(f"{W}/vlm_head", exist_ok=True)
    for k, d in res.items():
        json.dump(d, open(f"{W}/vlm_head/{k}.json", "w"), indent=1)
    print("done", len(res), "keys", flush=True)


if __name__ == "__main__":
    main()

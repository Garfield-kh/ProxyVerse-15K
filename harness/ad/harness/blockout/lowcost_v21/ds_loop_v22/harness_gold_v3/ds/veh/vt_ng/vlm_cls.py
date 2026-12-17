#!/usr/bin/env python
"""vehicle_tmpl step B: VLM vote on the photo crops (Qwen3-VL-4B-Instruct, vLLM offline, greedy).
One question per crop, answer = one label from LABELS (anything else -> 'unclear'). Output $W/vlm/<key>.json {uid: [label per view]}.
  CUDA_VISIBLE_DEVICES=7 python vlm_cls.py KEYS_FILE"""
import json, os, sys, glob
from vllm import LLM, SamplingParams
P = os.environ["V2B_PROJ"]; W = __import__("os").environ.get("VT_W") or f"{P}/blockout/gold_seqrun_v20/vehicle_tmpl"
MODEL = (os.environ["PV_EXT"] + '/ext_models/ckpt/qwen3-vl-4b-instruct')
LABELS = ["sedan", "hatchback", "suv", "van", "pickup", "box_truck", "semi_tractor", "bus", "trailer", "motorcycle", "bicycle",
          "construction", "other", "unclear"]
Q = ("Look at the main vehicle in the CENTER of this photo crop (the one the crop is framed around; ignore other vehicles at the edges). "
     "What type is it? Answer with exactly one word from this list:\n"
     "sedan (low passenger car with a trunk), hatchback (small low passenger car without a trunk), suv (tall passenger car / crossover / jeep), "
     "van (minivan, passenger van or delivery van with a tall box-shaped body and no separate cargo box), "
     "pickup (pickup truck or utility-body pickup: cab plus open bed or tool boxes at the back), "
     "box_truck (truck with a separate closed cargo box behind the cab, or a dump / tank / garbage truck), "
     "semi_tractor (tractor unit of an articulated truck: big cab, pulls a trailer), bus (city bus or coach), "
     "trailer (a trailer or semi-trailer without its own cab), motorcycle (motorcycle or scooter), bicycle, "
     "construction (excavator, crane, forklift, road roller), other, unclear (cannot tell, too small, too dark or mostly hidden).")


def main():
    keys = [k.strip() for k in open(sys.argv[1]) if k.strip()]
    items = []
    for k in keys:
        fn = f"{W}/crops/{k}/index.json"
        if not os.path.exists(fn):
            continue
        for uid, v in json.load(open(fn)).items():
            for vw in v["views"]:
                items.append((k, uid, vw["file"]))
    print("crops", len(items), flush=True)
    llm = LLM(model=MODEL, allowed_local_media_path=os.path.realpath(W), gpu_memory_utilization=0.18, max_model_len=4096, limit_mm_per_prompt={"image": 1}, max_num_seqs=64)
    sp = SamplingParams(temperature=0.0, max_tokens=8)
    msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://" + os.path.realpath(f)}}, {"type": "text", "text": Q}]}] for _, _, f in items]
    outs = llm.chat(msgs, sp, use_tqdm=False) if msgs else []
    res = {}
    for (k, uid, f), o in zip(items, outs):
        t = o.outputs[0].text.strip().lower().strip(".* \n").replace("-", "_").replace(" ", "_")
        lab = next((L for L in LABELS if t.startswith(L)), "unclear")
        res.setdefault(k, {}).setdefault(uid, []).append(dict(file=os.path.basename(f), label=lab, raw=t))
    os.makedirs(f"{W}/vlm", exist_ok=True)
    for k, d in res.items():
        json.dump(d, open(f"{W}/vlm/{k}.json", "w"), indent=1)
    print("done", len(res), "keys", flush=True)


if __name__ == "__main__":
    main()

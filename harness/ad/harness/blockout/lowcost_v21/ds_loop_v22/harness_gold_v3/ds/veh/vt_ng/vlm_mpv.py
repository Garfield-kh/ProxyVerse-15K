#!/usr/bin/env python
"""vehicle_tmpl v2 (rollout121_v2): VLM vote minivan vs box-shaped van (Qwen3-VL-4B-Instruct, vLLM offline, greedy).
Asked on the photo crops of every GT vehicle that has at least one 'van' answer in the subtype vote ($W/vlm/<key>.json) or whose median
box fits the mpv size window.  One answer per crop: minivan | box_van | suv | other | unclear.  Output $W/vlm_mpv/<key>.json {uid: [...]}.
  CUDA_VISIBLE_DEVICES=N python vlm_mpv.py KEYS_FILE"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vllm import LLM, SamplingParams
import replace_vehicles_v2 as RV
P = os.environ["V2B_PROJ"]; W = __import__("os").environ.get("VT_W") or f"{P}/blockout/gold_seqrun_v20/vehicle_tmpl"
MODEL = (os.environ["PV_EXT"] + '/ext_models/ckpt/qwen3-vl-4b-instruct')
LABELS = ["minivan", "box_van", "suv", "other", "unclear"]
Q = ("Look at the main vehicle in the CENTER of this photo crop (the one the crop is framed around; ignore other vehicles at the edges). "
     "Answer with exactly one word from this list:\n"
     "minivan (family passenger minivan / MPV: short sloped hood in front of a long raked windshield, rounded roof, sliding side doors, "
     "car-like height, e.g. Honda Odyssey, Toyota Sienna, Chrysler Pacifica), "
     "box_van (tall box-shaped van with a flat or very short front and a tall flat roof: delivery, cargo or passenger van, e.g. Ford Transit, "
     "Mercedes Sprinter, Ram ProMaster, a step van), "
     "suv (SUV / crossover / jeep with a clear hood), other (anything else), unclear (cannot tell, too small, dark or hidden).")


def main():
    keys = [k.strip() for k in open(sys.argv[1]) if k.strip()]
    items = []
    for k in keys:
        fn = f"{W}/crops/{k}/index.json"
        if not os.path.exists(fn):
            continue
        vl = json.load(open(f"{W}/vlm/{k}.json")) if os.path.exists(f"{W}/vlm/{k}.json") else {}
        for uid, v in json.load(open(fn)).items():
            if not (any(x["label"] == "van" for x in vl.get(uid, [])) or RV.size_ok("mpv", v["size"])):
                continue
            for vw in v["views"]:
                items.append((k, uid, vw["file"]))
    print("crops", len(items), flush=True)
    res = {k: {} for k in keys}
    if items:
        llm = LLM(model=MODEL, allowed_local_media_path=os.path.realpath(W), gpu_memory_utilization=0.18, max_model_len=4096,
                  limit_mm_per_prompt={"image": 1}, max_num_seqs=64)
        sp = SamplingParams(temperature=0.0, max_tokens=8)
        msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://" + os.path.realpath(f)}}, {"type": "text", "text": Q}]}] for _, _, f in items]
        outs = llm.chat(msgs, sp, use_tqdm=False)
        for (k, uid, f), o in zip(items, outs):
            t = o.outputs[0].text.strip().lower().strip(".* \n").replace("-", "_").replace(" ", "_").replace("boxvan", "box_van")
            lab = next((L for L in LABELS if t.startswith(L)), "unclear")
            res[k].setdefault(uid, []).append(dict(file=os.path.basename(f), label=lab, raw=t))
    os.makedirs(f"{W}/vlm_mpv", exist_ok=True)
    for k, d in res.items():
        json.dump(d, open(f"{W}/vlm_mpv/{k}.json", "w"), indent=1)
    print("done", len(res), "keys", flush=True)


if __name__ == "__main__":
    main()

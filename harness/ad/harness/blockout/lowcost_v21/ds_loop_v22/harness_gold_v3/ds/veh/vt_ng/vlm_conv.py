

import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vllm import LLM, SamplingParams
import replace_vehicles_v3 as RV
P = (__import__('os').environ['V2B_PROJ']); W = __import__("os").environ.get("VT_W") or f"{P}/blockout/gold_seqrun_v20/vehicle_tmpl"
MODEL = os.environ.get("VLM_MODEL", ((__import__('os').environ['PV_EXT'] + '/ext_models/ckpt') + "/qwen3-vl-30b-a3b-instruct"))
OUTD = os.environ.get("VLM_CONV_OUT", f"{W}/vlm_conv")

LABELS = ["open_top", "closed_roof", "unclear"]
Q = ("Look at the main vehicle in the CENTER of this photo crop (the one the crop is framed around; ignore other vehicles at the edges). "
     "Answer with exactly one word from this list:\n"
     "open_top (a convertible / roadster driving with its roof folded down or removed: no roof above the seats, the cabin is open to the sky, "
     "only a low windshield frame sticks up above the doors, e.g. a Mazda MX-5 or a Mustang convertible with the top down), "
     "closed_roof (any vehicle with a roof over the cabin: including a convertible with its fabric soft top UP, and a pickup / flatbed / "
     "truck whose cargo bed is open but whose cab has a roof), "
     "unclear (cannot tell, too small, dark, hidden, or only part of the vehicle is visible).")

def main():
    keys = [k.strip() for k in open(sys.argv[1]) if k.strip()]
    items = []
    for k in keys:
        fn = f"{W}/crops/{k}/index.json"
        if not os.path.exists(fn):
            continue
        vl = json.load(open(f"{W}/vlm/{k}.json")) if os.path.exists(f"{W}/vlm/{k}.json") else {}
        for uid, v in json.load(open(fn)).items():
            if not (any(x["label"] in ("sedan", "hatchback") for x in vl.get(uid, [])) or RV.coarse_size_rule(v["size"]) == "car"):
                continue
            for vw in v["views"]:
                items.append((k, uid, vw["file"]))
    print("crops", len(items), flush=True)
    res = {k: {} for k in keys}
    if items:
        llm = LLM(model=MODEL, allowed_local_media_path=os.path.realpath(W), gpu_memory_utilization=float(os.environ.get("VLM_GPU_UTIL", "0.18")), max_model_len=4096, tensor_parallel_size=int(os.environ.get("VLM_TP", "1")),
                  limit_mm_per_prompt={"image": 1}, max_num_seqs=64)
        sp = SamplingParams(temperature=0.0, max_tokens=8)
        msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://" + os.path.realpath(f)}}, {"type": "text", "text": Q}]}] for _, _, f in items]
        outs = llm.chat(msgs, sp, use_tqdm=False)
        for (k, uid, f), o in zip(items, outs):
            t = o.outputs[0].text.strip().lower().strip(".* \n").replace("-", "_").replace(" ", "_")
            lab = next((L for L in LABELS if t.startswith(L)), "unclear")
            res[k].setdefault(uid, []).append(dict(file=os.path.basename(f), label=lab, raw=t))
    os.makedirs(OUTD, exist_ok=True)
    for k, d in res.items():
        json.dump(d, open(f"{OUTD}/{k}.json", "w"), indent=1)
    print("done", len(res), "keys", flush=True)

if __name__ == "__main__":
    main()

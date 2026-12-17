

import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vllm import LLM, SamplingParams
P = (__import__('os').environ['V2B_PROJ']); W = __import__("os").environ.get("VT_W") or f"{P}/blockout/gold_seqrun_v20/vehicle_tmpl"
MODEL = os.environ.get("VLM_MODEL", ((__import__('os').environ['PV_EXT'] + '/ext_models/ckpt') + "/qwen3-vl-30b-a3b-instruct"))
LABELS = ["roof_down", "soft_top_up", "hard_roof", "unclear"]
Q = ("Look at the main vehicle in the CENTER of this photo crop (the one the crop is framed around; ignore vehicles at the edges). "
     "Look only at what is above its side windows / doors. Answer with exactly one word from this list:\n"
     "roof_down (there is NO roof at all: the convertible top is folded away, you can see the seats, headrests or people's heads and "
     "shoulders open to the sky above the doors), "
     "soft_top_up (a fabric / canvas convertible top is raised and covers the cabin, often black or beige cloth), "
     "hard_roof (a normal metal / glass roof covers the cabin), "
     "unclear (cannot tell: too small, blurred, dark or hidden).")

def main():
    keys = [k.strip() for k in open(sys.argv[1]) if k.strip()]
    items = []
    for k in keys:
        fn = f"{W}/vlm_conv/{k}.json"
        if not os.path.exists(fn):
            continue
        ix = json.load(open(f"{W}/crops/{k}/index.json"))
        for uid, vs in json.load(open(fn)).items():
            if any(v["label"] == "open_top" for v in vs):
                for vw in ix[uid]["views"]:
                    items.append((k, uid, vw["file"]))
    print("crops", len(items), flush=True)
    res = {k: {} for k in keys}
    if items:
        llm = LLM(model=MODEL, allowed_local_media_path=os.path.realpath(W), gpu_memory_utilization=float(os.environ.get("VLM_GPU_UTIL", "0.18")),
                  max_model_len=4096, limit_mm_per_prompt={"image": 1}, max_num_seqs=64)
        sp = SamplingParams(temperature=0.0, max_tokens=8)
        msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://" + os.path.realpath(f)}}, {"type": "text", "text": Q}]}] for _, _, f in items]
        outs = llm.chat(msgs, sp, use_tqdm=False)
        for (k, uid, f), o in zip(items, outs):
            t = o.outputs[0].text.strip().lower().strip(".* \n").replace("-", "_").replace(" ", "_")
            lab = next((L for L in LABELS if t.startswith(L)), "unclear")
            res[k].setdefault(uid, []).append(dict(file=os.path.basename(f), label=lab, raw=t))
    os.makedirs(f"{W}/vlm_conv_confirm", exist_ok=True)
    for k, d in res.items():
        json.dump(d, open(f"{W}/vlm_conv_confirm/{k}.json", "w"), indent=1)
    print("done", len(res), "keys", flush=True)

if __name__ == "__main__":
    main()

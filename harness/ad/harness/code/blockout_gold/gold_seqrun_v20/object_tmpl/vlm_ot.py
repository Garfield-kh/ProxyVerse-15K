#!/usr/bin/env python
"""object_tmpl step B: photo votes on the crops of collect_ot.py (Qwen3-VL-4B-Instruct, vLLM offline, greedy decoding).
One question per crop (family-specific label list, see Q); answers outside the list -> 'unclear'.
  CUDA_VISIBLE_DEVICES=7 python vlm_ot.py LIST.txt     (LIST lines: <key> <tag>)  ->  $W/vlm/<key>/<tag>.json {item: [view votes]}
  OT_VLM=30b (Qwen3-VL-30B-A3B-Instruct, fp8 weights on load) -> $W/vlm_30b/...
  OT_VLM_URL=http://host:port: same messages / greedy max_tokens=10 / parse, sent to a resident vLLM OpenAI-compatible server
    (same engine args, --generation-config vllm); OT_VLM_PAR parallel requests (default 32)."""
import json, os, sys
P_ = os.environ["V2B_PROJ"]; W = f"{P_}/blockout/gold_seqrun_v20/object_tmpl"
MODELS = {"4b": (os.environ["PV_EXT"] + '/ext_models/ckpt/qwen3-vl-4b-instruct'),
          "30b": (os.environ["PV_EXT"] + '/ext_models/ckpt/qwen3-vl-30b-a3b-instruct')}
VLM = os.environ.get("OT_VLM", "4b"); MODEL = MODELS[VLM]
Q = {
    "tree": ("Look at the tree or plant inside the RED box in this photo crop. Which kind is it? "
             "Answer with exactly one word from this list:\n"
             "broadleaf (leafy tree with a rounded, oval or spreading crown), "
             "conifer (pine / spruce / fir / cypress-like evergreen with a cone-shaped or narrow pointed crown), "
             "palm (palm tree: tall bare stem with a tuft of fronds at the very top), "
             "bare (tree without leaves: only trunk and bare branches visible), "
             "shrub (low bush without a visible trunk), hedge (trimmed hedge row), "
             "unclear (cannot tell, mostly hidden, or no plant inside the red box).",
             ["broadleaf", "conifer", "palm", "bare", "shrub", "hedge", "unclear"]),
    "sign": ("Look at the traffic sign or sign board inside the RED box in this photo crop. Answer with exactly two words: the OUTLINE shape of "
             "the sign plate itself (ignore symbols printed on it: a square plate with a red circle printed on it is a rectangle), then its "
             "main background colour.\nShape, one of: circle, triangle (pointing up), triangle_down (pointing down, like a yield sign), "
             "octagon (stop sign), diamond (square plate standing on a corner), rectangle, pentagon (house-shaped: square bottom with a pointed top, like a yellow school-crossing sign), "
             "crossbuck (X-shaped railroad crossing sign), back (only the plain back of a sign is visible), unclear (no sign plate clearly "
             "visible inside the red box, too small, or cannot tell).\nColour, one of: red, white, yellow, green, blue, orange, brown, black.",
             ["circle", "triangle_down", "triangle", "octagon", "diamond", "rectangle", "pentagon", "crossbuck", "back", "unclear"]),
    "light": ("Look at the traffic signal head inside the RED box in this photo crop. First check that you can see its FRONT (the round lenses "
              "facing the camera). Answer with exactly one word from this list:\n"
              "vertical3, vertical4, vertical5 (lenses stacked in one column), horizontal3, horizontal4, horizontal5 (lenses side by side "
              "in one row), rail2 (railroad crossing signal: two round red lights side by side), single (one lens), "
              "back (only the back or side of the housing is visible, no lenses), unclear (no signal head inside the red box, or cannot tell).",
              ["vertical3", "vertical4", "vertical5", "horizontal3", "horizontal4", "horizontal5", "rail2", "single", "back", "unclear"]),
    "barrier": ("Look at the road barrier inside the RED box in this photo crop. Which kind is it? Answer with exactly one word from this list:\n"
                "jersey (low solid concrete or plastic wall barrier), water (hollow plastic water-filled barrier block), "
                "fence (temporary metal or mesh fence panel on feet), sawhorse (barricade made of striped horizontal boards on legs), "
                "drum (traffic drum or barrel), cone (traffic cone), other, unclear.",
                ["jersey", "water", "fence", "sawhorse", "drum", "cone", "other", "unclear"]),
    "pole": ("Look at the top of the pole inside the RED box in this photo crop. Which kind of pole is it? Answer with exactly one word from this list:\n"
             "utility (wooden or concrete utility pole carrying wires, with crossarms), streetlight (pole with a lamp), "
             "signpost (pole carrying signs), trafficlight (pole carrying traffic signals), other, unclear.",
             ["utility", "streetlight", "signpost", "trafficlight", "other", "unclear"]),
    "generic": ("What is the object inside the RED box in this photo crop? Answer with exactly one word from this list:\n"
                "cone, bollard, hydrant, bin, bench, shelter, other, unclear.",
                ["cone", "bollard", "hydrant", "bin", "bench", "shelter", "other", "unclear"]),
}
COLORS = ["red", "white", "yellow", "green", "blue", "orange", "brown", "black"]


def qkey(it):
    if it["fam"] != "furniture":
        return it["fam"]
    return {"barrier": "barrier", "pole": "pole"}.get(it.get("kindf"), "generic")


def parse(qk, t):
    t = t.strip().lower().replace("*", "").replace(".", " ").replace(",", " ").replace("-", "_")
    ws = t.split()
    labs = Q[qk][1]
    lab = next((L for L in labs if ws and ws[0].startswith(L)), None)
    if lab is None:
        lab = next((L for L in labs if L in t), "unclear")
    col = None
    if qk == "sign":
        col = next((c for c in COLORS if c in ws[1:]), None) or next((c for c in COLORS if c in t), None)
    return lab, col


def chat_http(url, msgs):
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    mid = json.load(urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=30))["data"][0]["id"]

    def one(m):
        body = json.dumps(dict(model=mid, messages=m, temperature=0.0, max_tokens=10)).encode()
        for att in range(3):
            try:
                rq = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", body, {"Content-Type": "application/json"})
                return json.load(urllib.request.urlopen(rq, timeout=600))["choices"][0]["message"]["content"] or ""
            except Exception as e:
                err = e
        raise err
    with ThreadPoolExecutor(int(os.environ.get("OT_VLM_PAR", "32"))) as ex:
        return list(ex.map(one, msgs))


def main():
    jobs = [l.split() for l in open(sys.argv[1]) if l.strip()]
    items = []
    for k, tag in jobs:
        fn = f"{W}/crops/{k}/{tag}/index.json"
        if not os.path.exists(fn):
            continue
        for iid, it in json.load(open(fn))["items"].items():
            for vw in it["views"]:
                items.append((k, tag, iid, qkey(it), vw["file"], vw["frame"]))
    print("crops", len(items), flush=True)
    url = os.environ.get("OT_VLM_URL")
    msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://" + os.path.realpath(f)}}, {"type": "text", "text": Q[qk][0]}]}]
            for _, _, _, qk, f, _ in items]
    if url:
        texts = chat_http(url, msgs) if msgs else []
    else:
        texts = offline(msgs)
    res = {}
    for (k, tag, iid, qk, f, fr), raw in zip(items, texts):
        lab, col = parse(qk, raw)
        res.setdefault((k, tag), {}).setdefault(iid, []).append(dict(file=os.path.basename(f), frame=fr, q=qk, label=lab, color=col, raw=raw.strip()))
    for (k, tag), d in res.items():
        od = f"{W}/vlm{'' if VLM == '4b' else '_' + VLM}/{k}"; os.makedirs(od, exist_ok=True)
        json.dump(d, open(f"{od}/{tag}.json", "w"), indent=1)
    print("done", len(res), "variants", "via", url or "offline", flush=True)


def offline(msgs):
    from vllm import LLM, SamplingParams
    kw = dict(gpu_memory_utilization=0.18) if VLM == "4b" else dict(gpu_memory_utilization=float(os.environ.get("OT_MEM", "0.55")), quantization="fp8")
    llm = LLM(model=MODEL, max_model_len=4096, limit_mm_per_prompt={"image": 1}, max_num_seqs=64, allowed_local_media_path=os.path.realpath(W), **kw)
    sp = SamplingParams(temperature=0.0, max_tokens=10)
    outs = llm.chat(msgs, sp, use_tqdm=False) if msgs else []
    return [o.outputs[0].text for o in outs]


if __name__ == "__main__":
    main()

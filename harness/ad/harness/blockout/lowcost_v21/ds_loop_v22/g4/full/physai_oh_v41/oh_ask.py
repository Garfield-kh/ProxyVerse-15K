#!/usr/bin/env python3
"""oh_ask.py TAGDIR KEY... (physai_oh_v41): for oh_probe candidates (first pass photo segmentation threshold keep()), ask Qwen qwen3.8 once for each cropped red-box image on 2 frames,
ask whether there is a solid spanning structure above the road at the red box. Count only if two frames agree (if inconsistent, ask a 3rd frame, best of 3). Write TAGDIR/<key>/ask.json. <=4 concurrent. Refuse to run on gold segments."""
import json, os, sys, base64, urllib.request, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_cls_v41'))
from cls_ask import GOLD, EP
Q = ("这是一张街景照片的局部。请只看红框里的那一部分（在道路上方或路边的空中）：那里有没有实体结构？只能选一个：\n"
     "A 桥/高架桥/人行天桥/隧道顶（有实体桥面或顶板）\n"
     "B 门架或横跨道路的横梁/悬臂（通常挂着指路牌或红绿灯）\n"
     "C 雨棚/顶棚/建筑物挑出来的顶盖\n"
     "D 没有实体结构：只有电线/架空线，或者只有天空\n"
     "E 树冠/树枝\n"
     "F 楼房的外墙（不是横跨道路的东西）\n"
     "G 看不清/其它\n"
     "只回答一个字母。")
LAB = dict(A="bridge", B="gantry", C="canopy", D="empty", E="tree", F="building", G="other")
def ask(path):
    b = base64.b64encode(open(path, "rb").read()).decode()
    body = dict(model="qwen3.8", chat_template_kwargs={"enable_thinking": False}, max_tokens=4, temperature=0,
                messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}}, {"type": "text", "text": Q}]}])
    err = ""
    for t in range(3):
        try:
            r = urllib.request.urlopen(urllib.request.Request(EP, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=120)
            a = json.loads(r.read())["choices"][0]["message"]["content"].strip().upper()
            a2 = a.strip(" .:：。)")   # only accept a single letter (or a letter followed by a non-letter); do not search the whole text for the first letter
            return LAB[a2[0]] if a2 and a2[0] in LAB and (len(a2) == 1 or not a2[1].isalpha()) else "bad:" + a[:10]
        except Exception as e: err = repr(e)[:80]; time.sleep(3)
    return "err:" + err
PCATS = ("building", "house", "wall", "bridge", "structure", "slab", "facade", "other")
def keep(c):
    """Photo segmentation threshold: enough visible pixels; sky+vegetation are the majority; few building walls+pole signs."""
    s = c.get("seg") or {}
    if len(c.get("frames", [])) < 2 or c.get("pxtot", 0) < 2000 or s.get("sky", 0) + s.get("veg", 0) < 0.5: return False
    if c.get("kind") == "G": return not c.get("heads")          # gantry/suspended wire with signal head attached is unchanged
    if c.get("cat") not in PCATS: return False   # floating parts only accept building/wall/bridge categories (tree crowns, canopies, signs are not deleted in this category)
    return s.get("bw", 0) + s.get("signpole", 0) <= 0.35
def qlock():
    """When QWEN_LOCK (a file path) is set, all segments of the chain share one file lock so total Qwen concurrency stays <= 4 (one segment asks at a time, 4 requests per segment)."""
    p = os.environ.get("QWEN_LOCK")
    if not p: return None
    import fcntl
    f = open(p, "a"); fcntl.flock(f, fcntl.LOCK_EX); return f
def main(td, keys):
    jobs = []
    for k in keys:
        if k in GOLD: raise SystemExit("refuse gold " + k)
        R = json.load(open(f"{td}/{k}/cand.json"))
        for ci, c in enumerate(R["cands"]):
            if keep(c):
                for f in c["frames"][:2]: jobs.append((k, ci, f, f"{td}/{k}/crop/c{ci}__{f}.jpg"))
    _lk = qlock()
    with ThreadPoolExecutor(4) as ex: res = list(ex.map(lambda j: ask(j[3]), jobs))
    out = {k: {} for k in keys}
    for (k, ci, f, p), a in zip(jobs, res): out[k].setdefault(str(ci), dict(frames=[], ans=[]))["ans"].append(a); out[k][str(ci)]["frames"].append(f)
    # if the two frames disagree and there is a 3rd frame: ask the 3rd frame, best of 3
    j3 = []
    for k in keys:
        R = json.load(open(f"{td}/{k}/cand.json"))
        for i, v in out[k].items():
            c = R["cands"][int(i)]
            if len(v["ans"]) == 2 and v["ans"][0] != v["ans"][1] and len(c["frames"]) >= 3:
                f = c["frames"][2]; j3.append((k, i, f, f"{td}/{k}/crop/c{i}__{f}.jpg"))
    with ThreadPoolExecutor(4) as ex: r3 = list(ex.map(lambda j: ask(j[3]), j3))
    for (k, i, f, p), a in zip(j3, r3): out[k][i]["ans"].append(a); out[k][i]["frames"].append(f)
    jobs += j3
    from collections import Counter
    for k, d in out.items():
        for i, v in d.items():
            top = Counter(v["ans"]).most_common(1)[0] if v["ans"] else (None, 0)
            v["cls"] = top[0] if top[1] >= 2 else None
        json.dump(d, open(f"{td}/{k}/ask.json.new", "w"), ensure_ascii=False, indent=1); os.replace(f"{td}/{k}/ask.json.new", f"{td}/{k}/ask.json")
        print(k, {i: v["ans"] for i, v in d.items()})
    nerr = sum(1 for d in out.values() for v in d.values() for a in v['ans'] if str(a).startswith('err:'))
    if nerr: raise SystemExit(f'qwen request failed x{nerr} (a failed request is not an answer; this step is marked fail, rerun to ask again)')
    print("ncalls", len(jobs))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])

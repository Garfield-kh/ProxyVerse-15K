

import sys, os, json, base64, io, time, urllib.request
from PIL import Image
K = sys.argv[1]
S = f"{__import__('os').environ['V2B_PROJ']}/data/indoor_v30/nymeria_work/segs/{K}/frames"
OUT = os.path.dirname(os.path.abspath(__file__)) + "/desc"; os.makedirs(OUT, exist_ok=True)
VLM = os.environ["V2B_QWEN_VL_BASE"].rstrip("/") + "/v1/chat/completions"
fr = sorted(os.listdir(S)); n = len(fr); idx = [round(i * (n - 1) / 7) for i in range(8)]; content = []

for a, b_ in zip(idx[0::2], idx[1::2]):
    ia = Image.open(f"{S}/{fr[a]}").convert("RGB"); ib = Image.open(f"{S}/{fr[b_]}").convert("RGB"); ia.thumbnail((448, 448)); ib.thumbnail((448, 448))
    im = Image.new("RGB", (ia.width + ib.width, max(ia.height, ib.height))); im.paste(ia, (0, 0)); im.paste(ib, (ia.width, 0)); b = io.BytesIO(); im.save(b, "JPEG", quality=85)
    content += [dict(type="text", text=f"left half = frame {a}, right half = frame {b_}:"), dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()))]
content.append(dict(type="text", text=("These are frames of one first-person (head-worn camera) walk through a home. Describe what a 3D modeller must build, by frame range: rooms in order, floor / wall materials, doors, stairs, windows, furniture and fixed objects with colours. "
    "Answer ONLY JSON: {\"scene\": \"English, frame-numbered, 60-120 words\", \"people\": \"English one sentence: who is visible in which frames (not the wearer's own hands), or none\"}")))
body = dict(model=os.environ.get("V2B_QWEN_VL_MODEL", "qwen3-vl-30b"), temperature=0, max_tokens=900, chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role="user", content=content)])
r = urllib.request.Request(VLM, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
for att in range(4):
    try:
        t = json.loads(urllib.request.urlopen(r, timeout=300).read())["choices"][0]["message"]["content"]; j = json.loads(t[t.find("{"):t.rfind("}") + 1]); assert j.get("scene"); break
    except Exception as e:
        print("desc attempt", att, repr(e)[:200], flush=True)
        if att == 3: raise
        time.sleep(30)
json.dump(j, open(f"{OUT}/{K}.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(j, ensure_ascii=False)[:300])

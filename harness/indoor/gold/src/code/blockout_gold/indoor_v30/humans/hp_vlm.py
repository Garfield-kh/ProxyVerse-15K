

import sys, os, json, base64, re, urllib.request, concurrent.futures as CF
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hp_common import WH, OUT, jload, jdump
URL = os.environ.get("HP_VLM_BASE", "http://127.0.0.1:8452/v1").rstrip("/") + "/chat/completions"
key = sys.argv[1]; WD = f"{WH}/{key}"; tracks = jload(f"{WD}/det_tracks.json")
PROMPT = ("These are 3 crops from a handheld phone video of a building interior, taken at different moments. Each crop has a YELLOW box around the "
          "same object that a detector called a 'person'. Detectors often fire on empty office chairs, coats or bags hanging on chairs or hooks, posters, "
          "screens and statues. Look carefully: is there a HUMAN HEAD (hair / face / back of the head) and a human body of a living person inside the box? "
          "Answer ONLY a JSON object: "
          '{"head_visible": true|false, "real_person": true|false, "kind": "real person|empty chair|clothes or bag on a chair or hook|poster or printed photo|screen image|statue or sculpture|mannequin|other object", '
          '"posture": "sitting|standing|walking|unknown"}. A real person may be small, blurry, partly hidden behind furniture or seen through glass; '
          "if you cannot see a head, it is not a real person.")

def crop(d):
    im = cv2.imread(f"{OUT}/_pkgs/{key}/materials/frames_all/{d['f']:05d}.jpg"); H, W = im.shape[:2]
    b = np.array(d["box"]); cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; s = max(b[2] - b[0], b[3] - b[1]) * 1.2 + 40
    x0, y0, x1, y1 = int(max(cx - s, 0)), int(max(cy - s, 0)), int(min(cx + s, W)), int(min(cy + s, H))
    cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 255), 2)
    c = im[y0:y1, x0:x1]; sc = 320 / max(c.shape[:2]); return cv2.resize(c, None, fx=sc, fy=sc)

def ask(t):
    ds = sorted(t["dets"], key=lambda d: -d["score"]); n = len(ds)
    pick = sorted({0, n // 2, n - 1}) if n >= 3 else list(range(n))
    byf = sorted(t["dets"], key=lambda d: d["f"]); pick = [byf[int(i)] for i in np.linspace(0, n - 1, min(3, n))]
    cs = [crop(d) for d in pick]; h = max(c.shape[0] for c in cs)
    cs = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, 6, cv2.BORDER_CONSTANT) for c in cs]
    ok, buf = cv2.imencode(".jpg", np.hstack(cs)); b64 = base64.b64encode(buf).decode()
    body = dict(model="qwen3.8", temperature=0, max_tokens=300, messages=[dict(role="user", content=[
        dict(type="image_url", image_url=dict(url=f"data:image/jpeg;base64,{b64}")), dict(type="text", text=PROMPT)])],
        chat_template_kwargs=dict(enable_thinking=False))
    for _ in range(3):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=120))
            txt = r["choices"][0]["message"]["content"]; m = re.search(r"\{.*\}", txt, re.S); j = json.loads(m.group(0))
            return t["track"], dict(real_person=bool(j.get("real_person")) and bool(j.get("head_visible", True)), head=j.get("head_visible"), kind=j.get("kind"), posture=j.get("posture"), frames=[d["f"] for d in pick], raw=txt[:300])
        except Exception as e:
            err = str(e)
    return t["track"], dict(real_person=None, kind="vlm_error", posture="unknown", raw=err[:200])

with CF.ThreadPoolExecutor(4) as ex: res = dict(ex.map(ask, tracks))
jdump({str(k): v for k, v in res.items()}, f"{WD}/vlm_tracks.json")
print(key, {k: (v["real_person"], v["kind"], v["posture"]) for k, v in res.items()})

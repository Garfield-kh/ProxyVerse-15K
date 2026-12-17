"""local_p1 shared-VLM client: qwen3.8 (indoor <= 4 parallel) main judge + qwen3-vl-30b (indoor <= 2 parallel) second checker."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_QWEN_BASE = _v2b_os.environ["V2B_QWEN_BASE"]
import json, base64, time, urllib.request, threading, cv2
EP = {"qwen38": (__import__("os").environ.get("P1_Q38_URL", (V2B_QWEN_BASE + "/v1/chat/completions")), "qwen3.8", 4), "q30b": ((V2B_QWEN_BASE + "/v1/chat/completions"), "qwen3-vl-30b", 2)}
_sem = {k: threading.Semaphore(v[2]) for k, v in EP.items()}


def ask(model, img_bgr, prompt, max_tokens=40, retries=3):
    url, name, _ = EP[model]
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88]); b64 = base64.b64encode(buf.tobytes()).decode()
    body = dict(model=name, max_tokens=max_tokens, temperature=0.0, chat_template_kwargs={"enable_thinking": False},
                messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}, {"type": "text", "text": prompt}]}])
    for k in range(retries):
        try:
            with _sem[model]:
                req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                r = json.load(urllib.request.urlopen(req, timeout=120))
                if model == "q30b":
                    time.sleep(0.3)
            return r["choices"][0]["message"]["content"].strip()
        except Exception as ex:
            err = f"ERR {type(ex).__name__}: {ex}"; time.sleep(2 + 3 * k)
    return err

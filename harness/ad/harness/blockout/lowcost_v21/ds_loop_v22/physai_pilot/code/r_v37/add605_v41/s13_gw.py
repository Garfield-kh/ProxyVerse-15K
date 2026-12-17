#!/usr/bin/env python3
"""s13_gw.py PORT [UPSTREAM_BASE] [LOG]: image-question gateway for the PhysicalAI segment chain.

The a6 segment scripts send their Qwen image questions to $S13_GW/<segment>/<category>/v1/... (S13_GW is read from
$A/conf/s13_gw, default $V2B_QWEN_BASE). A plain vLLM server answers such paths with 404; this gateway drops the two
leading path parts and forwards the request to UPSTREAM_BASE/v1/... (default $V2B_QWEN_BASE), with at most
S13_GW_INFLIGHT (default 8) requests in flight. A JSON request body gets
model = S13_GW_MODEL (default qwen3.8, the served Qwen name) and chat_template_kwargs.enable_thinking = false unless the
caller set it (the segment asks send model "deepseek-flash" and short answers; with thinking on the answer can be empty).
LOG (optional) gets one JSON line per request: segment, category, status, seconds and whether the answer content was
empty (no request or answer text). Listens on 127.0.0.1 unless S13_GW_HOST is set.
usage: python3 s13_gw.py PORT $V2B_QWEN_BASE gw.log; echo http://127.0.0.1:PORT > $A/conf/s13_gw"""
import json, os, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if len(sys.argv) < 2:
    print(__doc__); sys.exit(1)
PORT = int(sys.argv[1])
UP = (sys.argv[2] if len(sys.argv) > 2 else os.environ.get("V2B_QWEN_BASE", "")).rstrip("/")
LOG = sys.argv[3] if len(sys.argv) > 3 else ""
if not UP:
    sys.exit("no upstream: pass UPSTREAM_BASE or set V2B_QWEN_BASE")
SEM = threading.Semaphore(int(os.environ.get("S13_GW_INFLIGHT", "8"))); LK = threading.Lock()
MODEL = os.environ.get("S13_GW_MODEL", "qwen3.8")


def _body(b):
    try:
        d = json.loads(b)
    except Exception:
        return b
    if not isinstance(d, dict):
        return b
    d["model"] = MODEL
    k = d.get("chat_template_kwargs")
    if not isinstance(k, dict):
        k = d["chat_template_kwargs"] = {}
    k.setdefault("enable_thinking", False)
    return json.dumps(d).encode()


def _empty(data):
    try:
        return json.loads(data)["choices"][0]["message"].get("content") in (None, "")
    except Exception:
        return None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _go(self, method):
        parts = self.path.split("/")
        i = parts.index("v1") if "v1" in parts else 1
        seg, cat = (parts[1] if i > 1 else ""), (parts[2] if i > 2 else "")
        body = _body(self.rfile.read(int(self.headers.get("Content-Length", 0)))) if method == "POST" else None
        t0 = time.time()
        with SEM:
            try:
                req = urllib.request.Request(UP + "/" + "/".join(parts[i:]), data=body, method=method,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=900) as r:
                    code, data = r.status, r.read()
            except urllib.error.HTTPError as e:
                code, data = e.code, e.read()
            except Exception as e:
                code, data = 502, json.dumps({"error": {"message": repr(e)[:300]}}).encode()
        if LOG:
            with LK, open(LOG, "a") as f:
                f.write(json.dumps(dict(s=round(time.time() - t0, 1), seg=seg, cat=cat, code=code,
                                         empty=_empty(data) if method == "POST" else None)) + "\n")
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_POST(self):
        self._go("POST")

    def do_GET(self):
        self._go("GET")


ThreadingHTTPServer((os.environ.get("S13_GW_HOST", "127.0.0.1"), PORT), H).serve_forever()

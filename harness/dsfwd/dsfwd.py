#!/usr/bin/env python3
"""dsfwd.py: small local relay that forwards OpenAI-style chat requests to an OpenAI-compatible upstream
(DeepSeek API by default) and adds the API key, so harness scripts never hold the key.

usage: DS_API_KEY=... python3 dsfwd.py [HOST] PORT TICKET_FILE USAGE_LOG [--daemon]
       (or pass the key on the first stdin line instead of DS_API_KEY)
       HOST defaults to 127.0.0.1; bind another address only if other machines must reach the relay.
       The relay runs in the foreground; --daemon detaches it and prints the daemon pid.

- Clients call  http://HOST:PORT/<ticket>/v1/chat/completions  (V2B_DS_BASE=http://HOST:PORT, the ticket is the
  content of TICKET_FILE; it only gates access to the relay, it is not the API key).  The ticket is required: the
  relay refuses to start when TICKET_FILE is missing or empty.  Clients that take a plain base URL use
  V2B_DS_API=http://HOST:PORT/<ticket>.
- Environment: DS_BASE_URL (upstream base, default https://api.deepseek.com), DS_MODEL (model name written into every
  request, default deepseek-flash), DS_TIMEOUT (seconds, default 900).
- Limits: DSFWD_MAX_BODY (request body bytes, default 8388608; larger -> 413, no Content-Length -> 411),
  DSFWD_CLIENT_TIMEOUT (seconds a client may take to send its request / read the reply, default 120),
  DSFWD_MAX_CONN (requests forwarded at the same time, default 64; more -> 503). A body that is not a JSON object -> 400.
- The vLLM-only field chat_template_kwargs is removed, the model name is set to DS_MODEL.
- One usage line per request is appended to USAGE_LOG (token counts only, no content).
"""
import json, os, sys, time, threading, urllib.request, urllib.error
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ARGS = [a for a in sys.argv[1:] if a != '--daemon']; DAEMON = len(ARGS) != len(sys.argv) - 1
if len(ARGS) == 3: ARGS = ['127.0.0.1'] + ARGS
if len(ARGS) != 4: sys.exit(__doc__)
HOST, PORT, TOKF, LOG = ARGS[0], int(ARGS[1]), ARGS[2], ARGS[3]
if TOKF == '-': sys.exit('dsfwd: a ticket file is required (the no-ticket mode is not supported)')
try: TOK = open(TOKF).read().strip()
except OSError as e: sys.exit(f'dsfwd: cannot read ticket file {TOKF}: {e.strerror}')
if not TOK or '/' in TOK or len(TOK.split()) != 1:
    sys.exit('dsfwd: the ticket file must hold one non-empty token without spaces or slashes')
KEY = os.environ.get('DS_API_KEY') or sys.stdin.readline().strip()
assert KEY, 'no API key (DS_API_KEY or first stdin line)'
os.environ.pop('DS_API_KEY', None)
UP = os.environ.get('DS_BASE_URL', 'https://api.deepseek.com').rstrip('/') + '/chat/completions'
MODEL = os.environ.get('DS_MODEL', 'deepseek-flash')
TMO = float(os.environ.get('DS_TIMEOUT', '900'))
MAXB = int(os.environ.get('DSFWD_MAX_BODY', str(8 << 20)))
CTMO = float(os.environ.get('DSFWD_CLIENT_TIMEOUT', '120'))
SEM = threading.BoundedSemaphore(int(os.environ.get('DSFWD_MAX_CONN', '64')))
PFX = '/' + TOK + '/'
if DAEMON:
    pid = os.fork()
    if pid: print('forked', pid, flush=True); sys.exit(0)
    os.setsid(); sys.stdin.close(); fd = os.open(os.devnull, os.O_RDWR); os.dup2(fd, 0); os.dup2(fd, 1); os.dup2(fd, 2)
LK = threading.Lock()


class H(BaseHTTPRequestHandler):
    timeout = CTMO   # socket timeout for reading the request and writing the reply (not for the upstream wait)

    def log_message(s, *a): pass

    def _err(s, code, msg):
        out = json.dumps({'error': msg}).encode(); s.close_connection = True
        s.send_response(code); s.send_header('Content-Type', 'application/json'); s.send_header('Content-Length', str(len(out))); s.end_headers(); s.wfile.write(out)

    def do_POST(s):
        if not s.path.startswith(PFX): s.send_response(403); s.end_headers(); return
        try: n = int(s.headers.get('Content-Length', ''))
        except ValueError: return s._err(411, 'Content-Length required')
        if not 0 <= n <= MAXB: return s._err(413, f'request body larger than DSFWD_MAX_BODY={MAXB} bytes')
        if not SEM.acquire(blocking=False): return s._err(503, 'too many requests in flight (DSFWD_MAX_CONN)')
        try: s._fwd(n)
        finally: SEM.release()

    def _fwd(s, n):
        try: b = json.loads(s.rfile.read(n))
        except ValueError: return s._err(400, 'request body is not JSON')
        if not isinstance(b, dict): return s._err(400, 'request body must be a JSON object')
        b.pop('chat_template_kwargs', None); b['model'] = MODEL
        t0 = time.time(); code = 200
        try:
            r = urllib.request.urlopen(urllib.request.Request(UP, json.dumps(b).encode(), {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + KEY}), timeout=TMO); out = r.read()
        except urllib.error.HTTPError as e: code = e.code; out = e.read()
        except Exception as e: code = 502; out = json.dumps({'error': repr(e)[:300]}).encode()
        try:
            u = json.loads(out).get('usage', {}) if code == 200 else {}
            with LK, open(LOG, 'a') as f: f.write(json.dumps(dict(t=round(t0, 1), s=round(time.time() - t0, 1), code=code, seg=s.headers.get('X-Seg', ''), p=u.get('prompt_tokens'), hit=u.get('prompt_cache_hit_tokens'), miss=u.get('prompt_cache_miss_tokens'), c=u.get('completion_tokens'))) + '\n')
        except Exception: pass
        s.send_response(code); s.send_header('Content-Type', 'application/json'); s.send_header('Content-Length', str(len(out))); s.end_headers(); s.wfile.write(out)


ThreadingHTTPServer((HOST, PORT), H).serve_forever()

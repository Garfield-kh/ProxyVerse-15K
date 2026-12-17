"""dsfwd.py (v13): official DeepSeek via the indoor forwarder. Token read here from <V2B_DS_TOKEN_FILE>, never on a command line or in a log.
post(body, timeout) -> response json. Usage per call appended to DSFWD_USE (env, tab-separated: time key tag prompt completion).
qwen-style bodies (model qwen3.8, chat_template_kwargs) are turned into deepseek-flash bodies; max_tokens raised so reasoning does not eat the answer."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_DS_BASE = _v2b_os.environ["V2B_DS_BASE"]
V2B_DS_TOKEN_FILE = _v2b_os.environ["V2B_DS_TOKEN_FILE"]
V2B_HV = _v2b_os.environ["V2B_HV"]
import json, os, time, urllib.request
BASE = os.environ.get('DSFWD_BASE', (V2B_DS_BASE + '/'))   # env override; default <V2B_DS_BASE>/
SEG = os.environ.get('DSFWD_SEG')   # X-Seg header for the host route
def _url():
    t = open((V2B_DS_TOKEN_FILE)).read().strip(); return BASE + t + '/v1/chat/completions'
def post(body, timeout=300, tag='ds'):
    q = os.environ.get('EYE_QWEN')   # tag eye -> self-hosted qwen3.8 (V2B_QWEN_BASE), thinking off, free
    if q and tag == 'eye':
        b = dict(body); b['model'] = 'qwen3.8'; b['chat_template_kwargs'] = dict(enable_thinking=False); b['max_tokens'] = min(int(b.get('max_tokens') or 400), 400)
        qs = [x for x in q.split(',') if x]   # R8: comma list = round robin over several 180B endpoints
        try:   # override list file (re-read every call, so running lanes pick up moved servers) + fail over to the next server
            _o = [x.strip() for x in open(os.environ.get('DSFWD_EYE_FILE', (V2B_HV + '/help9/R8/batch/eye_qwen.txt'))).read().replace(',', '\n').split() if x.strip()]
            qs = _o or qs
        except Exception: pass
        i0 = int(time.time() * 1000) % len(qs); r = None; ex0 = None
        for j in range(len(qs)):
            q = qs[(i0 + j) % len(qs)]
            try:
                r = json.loads(urllib.request.urlopen(urllib.request.Request(q.rstrip('/') + '/chat/completions', data=json.dumps(b).encode(), headers={'Content-Type': 'application/json'}), timeout=timeout).read()); break
            except Exception as ex:
                ex0 = ex
        if r is None: raise ex0
        u = r.get('usage') or {}; f = os.environ.get('DSFWD_USE')
        if f:
            try: open(f, 'a').write('\t'.join([time.strftime('%H:%M:%S'), os.environ.get('KEY', ''), 'qwen_eye', str(u.get('prompt_tokens', 0)), str(u.get('completion_tokens', 0))]) + '\n')
            except Exception: pass
        return r
    b = dict(body); b['model'] = 'deepseek-flash'; b.pop('chat_template_kwargs', None)
    if tag == 'eye': b['max_tokens'] = max(int(b.get('max_tokens') or 0), int(os.environ.get('DSFWD_EYE_MAX', '4000')))
    _d = json.dumps(b).encode(); _t0 = time.time()
    _raw = urllib.request.urlopen(urllib.request.Request(_url(), data=_d, headers=dict({'Content-Type': 'application/json'}, **({'X-Seg': SEG} if SEG else {}))), timeout=timeout).read(); r = json.loads(_raw)
    if os.environ.get('DSFWD_BYTES'):   # request/response bytes per call (host route bandwidth)
        try: open(os.environ['DSFWD_BYTES'], 'a').write('%s\t%s\t%s\t%d\t%d\t%.1f\n' % (time.strftime('%H:%M:%S'), os.environ.get('DSFWD_KEY', '?'), tag, len(_d), len(_raw), time.time() - _t0))
        except Exception: pass
    u = r.get('usage') or {}; f = os.environ.get('DSFWD_USE')
    if f:
        try:
            with open(f, 'a') as fh: fh.write('%s\t%s\t%s\t%d\t%d\t%s\n' % (time.strftime('%H:%M:%S'), os.environ.get('DSFWD_KEY', '?'), tag, u.get('prompt_tokens', 0), u.get('completion_tokens', 0), ((r.get('choices') or [{}])[0]).get('finish_reason')))
        except Exception: pass
    return r

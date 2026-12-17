#!/usr/bin/env python3
"""cls_ask.py TAGDIR KEY... (physai_cls_v41): for suspicious objects selected by cls_probe, ask Qwen qwen3.8 once on each of 2 frames with red-box crops; counts only if both agree.
Writes TAGDIR/<key>/ask.json {id: {ans:[a,b], cls: agreed class or None}}. <= 4 concurrent requests. Must not be run on gold segments."""
import json, os, sys, base64, urllib.request, time
from concurrent.futures import ThreadPoolExecutor
EP = ((__import__("os").environ.get('V2B_QWEN_BASE', '<unset:V2B_QWEN_BASE>') + '/v1/chat/completions'))
W = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_wall_v40')
GOLD = set(t.split('/')[-2] if '/' in t else t for x in (open(W + '/list_gold.txt') if os.path.exists(W + '/list_gold.txt') else ()) for t in x.split())
Q = ("这是一张街景照片的局部。红框标出的区域里，最主要、占面积最大的那个实体是什么？只能选一个：\n"
     "A 楼房/建筑物（有窗户、门、屋顶的房子或高楼）\nB 实心墙（砖墙、水泥墙、石墙、挡土墙、实心隔音墙）\n"
     "C 能看穿的围栏（铁丝网、金属栏杆、护栏、木栅栏、格栅）\nD 绿篱/树墙（修剪整齐的灌木墙、密植成排的绿植）\n"
     "E 广告牌/招牌（立在杆子上的牌子、立式招牌柱、广告看板）\nF 车辆（卡车、公交、电车、货车、轿车）\nG 树（单棵或几棵树）\nH 天空/空地/看不清/其它\n"
     "只回答一个字母。")
LAB = dict(A='building', B='wall', C='fence', D='hedge', E='sign', F='vehicle', G='tree', H='other')
def ask(path):
    b = base64.b64encode(open(path, 'rb').read()).decode()
    body = dict(model='qwen3.8', chat_template_kwargs={'enable_thinking': False}, max_tokens=4, temperature=0,
                messages=[{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b}}, {'type': 'text', 'text': Q}]}])
    for t in range(3):
        try:
            r = urllib.request.urlopen(urllib.request.Request(EP, json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=120)
            a = json.loads(r.read())['choices'][0]['message']['content'].strip().upper()
            a2 = a.strip(' .:：。)')   # accept only a single letter (or a letter followed by a non-letter); no longer search the whole text for the first letter
            return LAB[a2[0]] if a2 and a2[0] in LAB and (len(a2) == 1 or not a2[1].isalpha()) else 'bad:' + a[:10]
        except Exception as e: err = repr(e)[:80]; time.sleep(3)
    return 'err:' + err
def keep(c):
    s = c['sus']; sg = c['seg']
    if s == ['small'] and sg['bw'] >= 0.8 and sg['sky'] < 0.15: return False   # small buildings whose photo region is almost all building are not asked
    return True
def qlock():
    """When QWEN_LOCK (a file path) is set, all segments of the chain share one file lock so total Qwen concurrency stays <= 4 (one segment asks at a time, 4 requests per segment)."""
    p = os.environ.get("QWEN_LOCK")
    if not p: return None
    import fcntl
    f = open(p, "a"); fcntl.flock(f, fcntl.LOCK_EX); return f
def main(td, keys):
    jobs = []
    for k in keys:
        if k in GOLD: raise SystemExit('refuse gold ' + k)
        R = json.load(open(f'{td}/{k}/cand.json'))
        for c in R['cands']:
            if c.get('selected') and keep(c):
                for f in c['frames']: jobs.append((k, c['id'], f, f"{td}/{k}/crop/{c['id']}__{f}.jpg"))
    _lk = qlock()
    with ThreadPoolExecutor(4) as ex: res = list(ex.map(lambda j: ask(j[3]), jobs))
    out = {}
    for (k, i, f, p), a in zip(jobs, res): out.setdefault(k, {}).setdefault(i, dict(frames=[], ans=[]))['ans'].append(a); out[k][i]['frames'].append(f)
    for k, d in out.items():
        for i, v in d.items(): v['cls'] = v['ans'][0] if len(v['ans']) == 2 and v['ans'][0] == v['ans'][1] else None
        json.dump(d, open(f'{td}/{k}/ask.json.new', 'w'), ensure_ascii=False, indent=1); os.replace(f'{td}/{k}/ask.json.new', f'{td}/{k}/ask.json')
        print(k, {i: v['ans'] for i, v in d.items()})
    nerr = sum(1 for d in out.values() for v in d.values() for a in v['ans'] if str(a).startswith('err:'))
    if nerr: raise SystemExit(f'qwen request failed x{nerr} (a failed request is not an answer; this step is marked fail, rerun to ask again)')
if __name__ == '__main__': main(sys.argv[1], sys.argv[2:])

#!/usr/bin/env python3
"""ll_merge.py SCENE_IN SCENE_OUT KEY [--log LOG.json] (fix_day_v42 r3 P0_ll): merge lladd* lane lines newly added by b2 lane-line infill (g4/full/physai_b2ll_v42) into this pipeline's fixed version.
 b2 scenes = chain original final + lladd* marking, all other objects byte-identical; this pipeline's fixed version = chain original final + vehicle/crown/tree-species fixes. The only difference is lladd*, so append lladd* objects directly.
 List physai_b2ll_v42/to_r3.tsv (segment, new scene, original final); segment not in list -> copy bytes unchanged. Verify: non-lladd object count in b2 scene = original final object count, else reject (log it, copy as is)."""
import json, os, sys, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fixlib import wjson, parse_args
TSV = (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_b2ll_v42/to_r3.tsv')
def main(sin, sout, key, logp=None):
    if os.path.realpath(sin) == os.path.realpath(sout): raise SystemExit('refuse: out aliases in')
    log = dict(key=key, tool='ll_merge')
    def wl():
        if logp: wjson(log, logp, indent=1)
    def same(why):
        log['skip'] = why; shutil.copyfile(sin, sout + '.new'); os.replace(sout + '.new', sout); wl(); print(key, why)
    rows = {}
    if os.path.exists(TSV):
        for l in open(TSV):
            p = l.rstrip('\n').split('\t')
            if len(p) >= 3: rows[p[0]] = p
    if key not in rows: return same('not_in_b2_list')
    _, b2p, origp = rows[key]; log['b2'] = b2p; log['orig'] = origp
    B = json.load(open(b2p)); O = json.load(open(origp))
    ll = [o for o in B['objects'] if str(o.get('id', '')).startswith('lladd')]
    if len(B['objects']) - len(ll) != len(O['objects']): log['err'] = 'b2 non-lladd count %d != orig %d' % (len(B['objects']) - len(ll), len(O['objects'])); return same('b2_mismatch')
    S = json.load(open(sin)); have = {o.get('id') for o in S['objects']}
    add = [o for o in ll if o.get('id') not in have]
    if not add: return same('nothing_to_add')
    S['objects'] += add; S.setdefault('fix_day_v42', {})['ll_merge'] = dict(added=len(add), src=b2p)
    log['added'] = len(add); wjson(S, sout); wl(); print(key, 'll_merge', len(add))
if __name__ == '__main__':
    a, lg, _ = parse_args(sys.argv[1:]); main(a[0], a[1], a[2], lg)

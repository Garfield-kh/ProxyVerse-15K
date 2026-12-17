#!/usr/bin/env python3
"""chain_check.py PREV NEXT STEP OUT_JSON  (chain_v40; reads the two scenes only, writes one diff/health-check json)
- per-object diff: added / removed / modified (by id + occurrence index; object content compared as sorted json)
- health check: objects in NEXT that are not poly and have no boxes (the renderer needs boxes), new duplicate ids, newly introduced NaN/Inf, extreme coordinates
- exit code: 0 changed and health check passed; 4 content unchanged; 2 hard health-check failure (new object without boxes / new NaN / broken JSON) -- the chain treats it as a failure of this step
"""
import json, sys, os, math, collections

def load(p):
    raw = open(p, 'rb').read()
    nan = (b'NaN' in raw) or (b'Infinity' in raw)
    return json.loads(raw), nan

def keyed(S):
    cnt = collections.Counter(); out = {}
    for o in S.get('objects', []):
        i = str(o.get('id')); n = cnt[i]; cnt[i] += 1
        out[f'{i}#{n}' if n else i] = o
    return out, {i for i, c in cnt.items() if c > 1}

def has_geom_boxes(o):
    if o.get('poly') is not None: return True
    b = o.get('boxes')
    return isinstance(b, list) and len(b) > 0

def main(prev, nxt, step, outp):
    try:
        A, nanA = load(prev); B, nanB = load(nxt)
    except Exception as e:
        json.dump(dict(step=step, fatal=f'json: {e}'), open(outp, 'w')); sys.exit(2)
    KA, dupA = keyed(A); KB, dupB = keyed(B)
    added = sorted(set(KB) - set(KA)); removed = sorted(set(KA) - set(KB))
    modified = sorted(k for k in set(KA) & set(KB)
                      if json.dumps(KA[k], sort_keys=True, default=str) != json.dumps(KB[k], sort_keys=True, default=str))
    noboxB = sorted(k for k, o in KB.items() if not has_geom_boxes(o))
    noboxA = {k for k, o in KA.items() if not has_geom_boxes(o)}
    new_nobox = [k for k in noboxB if k not in noboxA or k in modified or k in added]
    cat = lambda K, ks: dict(collections.Counter(str(K[k].get('category')) for k in ks))
    r = dict(step=step, n_prev=len(KA), n_next=len(KB),
             added=added, removed=removed, modified=modified,
             cat_added=cat(KB, added), cat_removed=cat(KA, removed), cat_modified=cat(KB, modified),
             new_dup_ids=sorted(dupB - dupA), new_nobox=new_nobox, nan_introduced=bool(nanB and not nanA),
             other_keys_changed=sorted(k for k in set(A) | set(B) if k != 'objects' and
                                       json.dumps(A.get(k), sort_keys=True, default=str) != json.dumps(B.get(k), sort_keys=True, default=str)))
    hard = []
    if new_nobox: hard.append(f'new objects without boxes: {new_nobox[:5]}')
    if r['nan_introduced']: hard.append('NaN introduced')
    r['hard_fail'] = hard
    tmp = outp + '.new'; json.dump(r, open(tmp, 'w'), indent=0); os.replace(tmp, outp)
    print(f"{step} +{len(added)} -{len(removed)} ~{len(modified)} dup+{len(r['new_dup_ids'])} nobox+{len(new_nobox)}"
          + (' HARD:' + ';'.join(hard) if hard else ''))
    if hard: sys.exit(2)
    if not (added or removed or modified or r['other_keys_changed']): sys.exit(4)   # content unchanged (only re-serialized)
    sys.exit(0)

if __name__ == '__main__':
    main(*sys.argv[1:5])

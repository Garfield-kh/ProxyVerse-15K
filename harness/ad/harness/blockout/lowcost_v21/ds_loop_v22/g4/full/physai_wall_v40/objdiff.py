

import json, sys
IGN = ('provenance', 'stat', 'stats', 'notes', 'note', 'log', 'meta', 'debug', 'score', 'scores', 'src', 'source', 'tags')
def sig(o):
    return json.dumps({k: v for k, v in o.items() if k not in IGN}, sort_keys=True, default=str)
def objdiff(a, b):
    A = {o.get('id'): sig(o) for o in json.load(open(a))['objects']}; B = {o.get('id'): sig(o) for o in json.load(open(b))['objects']}
    ad = [i for i in B if i not in A]; rm = [i for i in A if i not in B]; ch = [i for i in B if i in A and A[i] != B[i]]
    return dict(added=len(ad), removed=len(rm), changed=len(ch), n=len(ad) + len(rm) + len(ch), ids=(ad + rm + ch)[:50])
if __name__ == '__main__':
    print(json.dumps(objdiff(sys.argv[1], sys.argv[2])))

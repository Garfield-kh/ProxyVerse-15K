"""merge_new.py PRE FIXED OUT : take the m_lamp_attach result only for the entities this lane added (id smallobj:*); all others as in PRE"""
import json, sys
pre, fx, out = sys.argv[1:4]
a = json.load(open(pre)); b = {o['id']: o for o in json.load(open(fx))['objects']}
n = 0; objs = []
for o in a['objects']:
    if str(o['id']).startswith('smallobj:'):
        if o['id'] in b:
            if b[o['id']] != o: n += 1
            objs.append(b[o['id']])
        continue                                    # dropped by the attach module -> not added
    objs.append(o)
objs += [o for i, o in b.items() if str(i).startswith('smallobj:') and str(i) not in {x['id'] for x in objs} and '_post' in str(i)]
a['objects'] = objs
json.dump(a, open(out, 'w')); print('merged', n)

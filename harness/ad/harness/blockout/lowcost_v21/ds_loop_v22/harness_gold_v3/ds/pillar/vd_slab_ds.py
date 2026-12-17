

import json, sys, os
S = json.load(open(sys.argv[1])); n = 0
for o in S['objects']:
    if str(o.get('id', '')).startswith('viaduct_deck_') and 'poly' in o and o.get('height'):
        t = float(o.pop('height')); o['poly'] = [[x, y, round(z + t, 3)] for x, y, z in o['poly']]
        o['category'] = 'canopy'; o['kind'] = 'stuff'; o['thickness'] = round(t, 3); n += 1
os.makedirs(sys.argv[2], exist_ok=True)
json.dump(S, open(sys.argv[2] + '/scene.json', 'w')); print('vd_slab decks', n)

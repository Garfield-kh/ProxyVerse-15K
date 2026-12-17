

import copy,itertools,math
def missing_static_envelope(obj):
    return obj.get('kind') == 'static' and bool(obj.get('parts')) and not obj.get('boxes') and 'poly' not in obj
def repair_object(obj):
    if not missing_static_envelope(obj):return False
    parts=obj['parts']
    for p in parts:
        if not all(k in p for k in ('center','size','R')):raise ValueError('world part has no complete geometry')
        vals=list(p['center'])+list(p['size'])+[x for row in p['R'] for x in row]
        if not all(isinstance(x,(int,float)) and math.isfinite(x) for x in vals) or any(x<=0 for x in p['size']):raise ValueError('invalid world part geometry')
    if len(parts)==1:
        p=parts[0];box={k:copy.deepcopy(p[k]) for k in ('center','size','R')}
    else:
        corners=[]
        for p in parts:
            for signs in itertools.product((-1,1),repeat=3):
                v=[signs[i]*p['size'][i]/2 for i in range(3)]
                corners.append([p['center'][i]+sum(p['R'][i][j]*v[j] for j in range(3)) for i in range(3)])
        lo=[min(v[i] for v in corners) for i in range(3)];hi=[max(v[i] for v in corners) for i in range(3)]
        box=dict(center=[(a+b)/2 for a,b in zip(lo,hi)],size=[b-a for a,b in zip(lo,hi)],R=[[1,0,0],[0,1,0],[0,0,1]])
    obj['boxes']=[dict(frame=-1,**box)]
    return True
def repair_scene(scene):
    result=copy.deepcopy(scene)
    repaired=[o['id'] for o in result['objects'] if repair_object(o)]
    return result,repaired

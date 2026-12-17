#!/usr/bin/env python
"""pp_dedup.py SCENE_PP: two person tracks on the same spot (<.45 m, >=6 frames) are one person drawn twice (Loc35 160 s): drop those frames from the track with fewer frames. Track ends that rise >.35 m above the track's median height are flying tails (Loc32 155.5 s): drop. First run keeps SCENE_PP.orig. Prints counts."""
import json,sys,os,shutil,numpy as np
f=sys.argv[1]; o0=f+'.orig'
if not os.path.exists(o0): shutil.copy(f,o0)
s=json.load(open(o0)); T=[o for o in s['objects'] if str(o.get('id')).startswith('pp_p')]; C={o['id']:{b['frame']:np.array(b['center'],float) for b in o.get('boxes',[])} for o in T}; drop={o['id']:set() for o in T}; nd=nf=0
for i,a in enumerate(T):
    for b in T[i+1:]:
        x,y=a['id'],b['id']; near=[q for q in set(C[x])&set(C[y]) if np.linalg.norm((C[x][q]-C[y][q])[:2])<.45]
        if len(near)>=6:
            k=x if len(C[x])<len(C[y]) else y; drop[k]|=set(near); nd+=len(near)
for o in T:
    i=o['id']; fs=sorted(C[i]); 
    if len(fs)<8: continue
    z=np.array([C[i][q][2] for q in fs]); m=np.median(z); a=0; b=len(fs)-1
    while b>0 and z[b]-m>.35: drop[i].add(fs[b]); b-=1; nf+=1
    while a<b and z[a]-m>.35: drop[i].add(fs[a]); a+=1; nf+=1
for o in T:
    d=drop[o['id']]
    if not d: continue
    o['boxes']=[b for b in o['boxes'] if b['frame'] not in d]
    if isinstance(o.get('poses'),dict): o['poses']={k:v for k,v in o['poses'].items() if int(k) not in d}
s['objects']=[o for o in s['objects'] if not (str(o.get('id')).startswith('pp_p') and not o.get('boxes'))]
json.dump(s,open(f,'w')); print('dup_frames',nd,'fly_frames',nf)

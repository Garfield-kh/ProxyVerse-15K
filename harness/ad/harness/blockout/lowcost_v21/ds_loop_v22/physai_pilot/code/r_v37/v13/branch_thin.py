#!/usr/bin/env python3
"""branch_thin.py IN OUT (defect n8852e951 "branches are too wide here, just narrow them", same class n762fedda, nb750bc97, n329b4934):
entry preparation step: every role=branch cylinder of every tree gets thickness = clip(0.6 x original, 0.05, 0.15) m (only narrows, never thickens; position and length unchanged, no branch deleted). Trunks untouched. Matching template narrowing: see m_v37.py bare()."""
import json,sys
S=json.load(open(sys.argv[1])); n=0
for o in S.get('objects',[]):
    for p in o.get('parts') or []:
        if p.get('role')=='branch' and p.get('shape')=='cyl' and 'size' in p:
            ax=int(p.get('axis',2)); d=max(p['size'][i] for i in range(3) if i!=ax); nd=min(d,max(.05,min(.15,.6*d)))
            if nd<d-1e-4:
                for i in range(3):
                    if i!=ax: p['size'][i]=nd
                n+=1
json.dump(S,open(sys.argv[2],'w')); print('BRANCH_THIN',n)

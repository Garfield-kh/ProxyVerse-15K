#!/usr/bin/env python3
"""ll_adopt.py RUN KEY... (r22): adopt a LANE_LINE gate REVIEW only when it is due to marks_ratio (solid line repaved as 3 m segments, block count rises, total length unchanged) and len_out/len_in is in .95-1.03 (n29b 1.066 lost a blind comparison 3:0, extra thick white line at the curb): set cur to the candidate, record PASS_LL in chain.tsv, and re-chain final. Leave other REVIEWs unchanged."""
import json,os,sys
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot'); H=os.path.realpath(PP+'/../harness_gold_v3/ds/runs'); R=sys.argv[1]
for K in sys.argv[2:]:
    D=f'{H}/{R}/{K}'; L=D+'/LANE_LINE'
    try: v=json.load(open(L+'/gate/verdict.json')); l=json.load(open(L+'/lane/lane_line.json'))
    except Exception as e: print(K,'skip',repr(e)[:50]); continue
    rs=v.get('reasons') or []; r=l['len_out']/max(l['len_in'],1)
    ok=v.get('decision')=='REVIEW' and len(rs)==1 and rs[0].startswith('marks_ratio') and .95<=r<=1.03
    print(K,v.get('decision'),round(r,3),'ADOPT' if ok else 'keep')
    if ok:
        p=L+'/lane/scene.json'; open(D+'/cur.txt','w').write(p+'\n')
        if os.path.isdir(L+'/gate/raw_cand'): open(D+'/cur_raw.txt','w').write(L+'/gate/raw_cand\n')
        open(D+'/chain.tsv','a').write(f"{K}\tLANE_LINE_ADOPT\tPASS_LL\tmarks_ratio_only\t{p}\n")
        f=D+'/final/scene.json'
        if os.path.lexists(f): os.remove(f)
        os.symlink(p,f)

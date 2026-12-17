

import argparse,base64,collections,hashlib,json,os,re,shutil,subprocess,sys,threading,time,urllib.request
import cv2,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import dd_tool as T, frag75 as FR
P=T.P; D=P+'/r_v37'; PK=P+'/code/r_v34/ds_trial/ds/packs/runs/src-a'
V2=(__import__("os").environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/v2far'); SRV=P+'/gold/drv/blk_srv_far_physai_rc3.py'; OPY=T.O
a=argparse.ArgumentParser();a.add_argument('key');a.add_argument('entry');a.add_argument('gpu');a.add_argument('api');a.add_argument('--turns',type=int,default=120);a.add_argument('--mins',type=int,default=60);a.add_argument('--act',type=int,default=8);a.add_argument('--effort',type=int,default=40);a.add_argument('--tag',default='');a.add_argument('--seed',default='');A=a.parse_args()
if A.api=='env': A.api=os.environ['SB_API']
K=A.key; W=(os.environ.get('PV_LOCAL_DIR') or '/tmp')+f'/r_v37w/{K}{A.tag}'; R=f'{D}/rec/{K}{A.tag}'; os.makedirs(R,exist_ok=True); os.environ['DD82_REC']=R
N8=P+'/code/r_v37/v13'; import importlib.util as _iu; _sp=_iu.spec_from_file_location('frag82',N8+'/frag82.py'); F82=_iu.module_from_spec(_sp); _sp.loader.exec_module(F82)
sgt=lambda:time.strftime('%H:%M:%S',time.localtime()); U=dict(p=0,c=0,calls=0,cached=0); T0=time.time()
LOG=open(R+'/transcript.jsonl','a')
def log(**k): LOG.write(json.dumps(dict(t=sgt(),**k),ensure_ascii=False)[:20000]+'\n'); LOG.flush()
def setup():
    if os.path.exists(W): shutil.rmtree(W)
    os.makedirs(W); src=f'{PK}/{K}/work'
    for n in ('FORMAT.md','cameras.json','points.npz'): shutil.copy(f'{src}/{n}',W)
    shutil.copy(f'{src}/TASK.md',W+'/RULE_CARD.md')
    for n in ('frames','newlabels','ad_ref','bridge'):
        if os.path.exists(f'{src}/{n}'): shutil.copytree(f'{src}/{n}',f'{W}/{n}',symlinks=False)
    shutil.copy(A.entry,W+'/scene_start.json'); shutil.copy(A.entry,W+'/scene.json'); open(R+'/toolx.jsonl','w').close()
    [shutil.copy(x,W) for x in A.seed.split(',') if x]
    open(W+'/decisions.jsonl','a').close(); os.makedirs(W+'/blk_out'); T.own(W); os.chmod(W,0o755)
class Srv:
    def __init__(s): s.start()
    def start(s):
        os.makedirs(R+'/srv',exist_ok=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=A.gpu,HG_TORCH_GPUS=A.gpu,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMPY_MADVISE_HUGEPAGE='0')
        s.p=subprocess.Popen([OPY,'-u',SRV,'--key',K,'--base',W+'/scene_start.json','--out',R+'/srv'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(R+'/server.log','a'),text=True,bufsize=1,cwd=V2,env=env)
        print('srv pid',s.p.pid,flush=True); s.rd()
    def rd(s):
        l=s.p.stdout.readline()
        if not l: raise RuntimeError('server closed')
        return json.loads(l)
    def call(s,args,timeout=420):
        o={}
        def w():
            try: s.p.stdin.write(json.dumps(dict(tool='eval_scene',args=args))+'\n'); s.p.stdin.flush(); o['r']=s.rd()
            except Exception as e: o['e']=e
        t=threading.Thread(target=w,daemon=True); t.start(); t.join(timeout)
        if 'r' in o: return o['r']
        s.p.kill(); s.p.wait(); s.start(); return dict(ok=False,text=f'blk failed ({o.get("e","timeout")}); renderer restarted, try again',images=[])
def enc(path=None,buf=None,w=1500):
    im=cv2.imread(path) if path else cv2.imdecode(np.frombuffer(buf,np.uint8),1)
    if im is None: return None
    if im.shape[1]>w: im=cv2.resize(im,(w,int(im.shape[0]*w/im.shape[1])),interpolation=cv2.INTER_AREA)
    ok,b=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,80]); return {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(b.tobytes()).decode()}}
def inw(p):
    if p.startswith('/') or '..' in p: raise ValueError('relative paths inside the work dir only')
    return os.path.join(W,p)
def sandbox(cmd,timeout=300):
    if len(cmd)>20000: return 'command too long'
    sb=(['setpriv','--reuid=65534','--regid=65534','--clear-groups','unshare','-Urnp','--fork','--kill-child','--'] if os.environ.get('LC_SETPRIV_USERNS')=='1' else ['unshare','--net','--','setpriv','--reuid=65534','--regid=65534','--clear-groups']); c=['env','-i',f'HOME={W}','PATH='+os.environ['PV_CONDA_ROOT']+'/bin:/usr/bin:/bin','LANG=C.UTF-8','USER=nobody','TERM=dumb','OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2','MKL_NUM_THREADS=2','NUMPY_MADVISE_HUGEPAGE=0','OPENCV_FOR_THREADS_NUM=2','nice','-n','15','timeout','-s','KILL',str(timeout)]+sb+['bash','-c',cmd]
    try: r=subprocess.run(c,capture_output=True,text=True,timeout=timeout+20,stdin=subprocess.DEVNULL,errors='replace',cwd=W); o=r.stdout+('\n[stderr]\n'+r.stderr if r.stderr.strip() else ''); return f'[rc={r.returncode}]\n'+(o[:7000]+('\n...[cut]...\n'+o[-1500:] if len(o)>8500 else o[7000:]))
    except subprocess.TimeoutExpired: return '[timeout]'
fn=lambda n,d,p,r:{'type':'function','function':{'name':n,'description':d,'parameters':{'type':'object','properties':p,'required':r}}}
S={'type':'string'}
TOOLS=[fn('bash','Run a shell command in the work dir (sandbox, 300 s limit). python3 has numpy scipy opencv shapely.',{'command':S},['command']),
 fn('read_file','Read a text file in the work dir.',{'path':S,'offset':{'type':'integer'},'limit':{'type':'integer'}},['path']),
 fn('write_file','Write a text file in the work dir.',{'path':S,'content':S},['path','content']),
 fn('blk','Render or score a scene file. cmd: view (photo | blockout | sensor-depth error at frames; up to 3 frames per call), metrics, top (region = "x0 y0 z0 x1 y1 z1" optional), list (objects visible at a frame), ad (driving checks and geometry hints), orbit (4 oblique views), solidtop.',{'cmd':S,'scene':S,'frames':{'type':'array','items':{'type':'integer'}},'ids':{'type':'boolean'},'region':S},['cmd','scene']),
 fn('tool','Run a module or detector outside the sandbox. One command line; `help` lists them.',{'line':S},['line']),
 fn('view_images','Look at up to 4 image files in the work dir.',{'paths':{'type':'array','items':S}},['paths']),
 fn('round_begin','Start one repair round on ONE problem class. Takes a snapshot. scene.json may only change inside a round.',{'cls':{'type':'string','enum':['structure','road','vegetation','objects','lines']},'target':S,'frames':{'type':'array','items':{'type':'integer'}}},['cls','target','frames']),
 fn('round_end','End the round after rendering the changed scene.json with blk view. keep: harness checks for regressions and may still revert. revert: restores the snapshot; give reason (photo = the photos at named frames disagree with the change; gate = a check you ran fails; tool_error; metric = only err_c/hole got worse; other).',{'verdict':{'type':'string','enum':['keep','revert']},'note':S,'reason':{'type':'string','enum':['photo','gate','tool_error','metric','other']}},['verdict','note']),
 fn('decide','For one item of the PHOTO TO-DO list that you will NOT change: the id, 1-3 frame numbers where you looked at it in the photos, and what the photos show there (e.g. "frame 40: tree has full green leaves").',{'id':S,'frames':{'type':'array','items':{'type':'integer'}},'reason':S},['id','frames','reason']),
 fn('finish','Call when scene.json, decisions.jsonl and NOTES.md are written.',{'status':{'type':'string','enum':['fixed','partial','no_change']},'summary':S},['status','summary'])]
def api(msgs):
    b=dict(model=os.environ.get('LC_MODEL','deepseek-flash'),messages=msgs,tools=TOOLS,max_tokens=8000,temperature=.6,chat_template_kwargs=dict(reasoning_effort=A.effort))
    for i in range(6):
        try:
            r=json.load(urllib.request.urlopen(urllib.request.Request(A.api,json.dumps(b).encode(),{'Content-Type':'application/json','Authorization':'Bearer x','X-Seg':K}),timeout=600))
            u=r.get('usage',{}); U['p']+=u.get('prompt_tokens',0); U['c']+=u.get('completion_tokens',0); U['calls']+=1; U['cached']+=((u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
            return r['choices'][0]['message']
        except urllib.error.HTTPError as e: x=e.read()[:300]; log(ev='api_err',e=str(x))
        except Exception as e: log(ev='api_err',e=repr(e)[:200])
        time.sleep(15*(i+1))
    raise RuntimeError('api down')
def prune(m):

    n=0
    for x in reversed(m):
        if isinstance(x.get('content'),list):
            k=[]
            for c in x['content']:
                if c.get('type')=='image_url':
                    n+=1
                    if n>6: k.append({'type':'text','text':'[older image removed]'}); continue
                k.append(c)
            x['content']=k
RD=dict(pend=[],skip={},pend_warned=False,revq={},nudge=0,n=0,open=None,kept=0,rev=0,auto=0,empty=0,first_change=None,first_try=None,idle=False,viewed=(None,set()),ok=None,old=set(),claim=None)
SN=R+'/snaps'; os.makedirs(SN,exist_ok=True); D0={}
ALLOW=dict(structure={'structure','road'},road={'road','lines'},vegetation={'vegetation'},objects={'objects'},lines={'lines'})
RL=open(R+'/rounds.jsonl','a')
GRP=lambda c:('lines' if any(x in c for x in('marking','crosswalk','lane')) else 'road' if any(x in c for x in('road','ground','terrain','sidewalk','curb','grass','dirt','snow')) else 'objects' if 'lamp' in c else 'vegetation' if any(x in c for x in('tree','shrub','hedge','veget','bush','palm')) else 'structure' if any(x in c for x in('build','wall','bridge','tunnel','fence','barrier','gantry','overpass','roof','house','barn','shed','canopy','garage')) else 'objects')
def hsh(p):
    return hashlib.md5(open(p,'rb').read()).hexdigest() if os.path.exists(p) else ''
def sdiff(a,b):

    A=json.load(open(a)); B=json.load(open(b)); f=lambda S:collections.Counter(json.dumps(o,sort_keys=True) for o in S['objects'])
    x,y=f(A),f(B); d=[json.loads(o) for o in list((x-y).elements())+list((y-x).elements())]
    gr=collections.Counter(GRP(str(o.get('category')).lower()) for o in d); prot=[]
    if A.get('frames')!=B.get('frames'): prot.append('frames')
    if any(o.get('kind') in('dynamic','human') for o in d): prot.append('moving objects')
    return len({o.get('id') for o in d}),dict(gr),prot
def jz(x):
    try: return json.loads(x) if isinstance(x,str) else (x or {})
    except Exception: return {}
HARD=('tree','bury','ego','spike','roof','photo_pending','hill_wall','crown_gap','road_veg','trunk_tilt')
def hard(d):
    c=(d.get('new') or {}).get('counts') or {}; cm=(d.get('new') or {}).get('cam') or {}
    return {**{k:c.get(k) for k in HARD},'cam_inside':cm.get('inside')}
def hard_imp(a,b):

    x,y=hard(a),hard(b); ok=[k for k in x if isinstance(x[k],int) and isinstance(y[k],int)]
    return all(y[k]<=x[k] for k in ok) and any(y[k]<x[k] for k in ok)
def regress(a,b,chk=True,extra=0):

    bad=[]
    x,y=hard(a),hard(b)
    for k in x:
        if isinstance(x[k],int) and isinstance(y[k],int) and y[k]>x[k]: bad.append(f'new check {k} {x[k]}->{y[k]}')
        if isinstance(x[k],int) and y[k] is None: bad.append(f'new check {k} failed')
    ia=(a.get('new') or {}).get('ids') or {}; ib=(b.get('new') or {}).get('ids') or {}
    for k in ('tree','bury','ego'):
        nw=sorted(set(ib.get(k) or [])-set(ia.get(k) or []))
        fx=set(ia.get(k) or [])-set(ib.get(k) or [])

        if ia and nw and not (k in ('tree','bury') and len(nw)*2<=len(fx)): bad.append(f'new check {k}: new defect on {nw[:5]} (fixing one and breaking another is not allowed)')
    for n in ('edge','gap','hit','severe','cont'):
        if isinstance(b.get(n),dict) and b[n].get('err') and not (isinstance(a.get(n),dict) and a[n].get('err')): bad.append(f'detector {n} failed')
    s0,s1=a['severe'],b['severe']
    for k,v in (s1 or {}).items():
        if isinstance(v,(int,float)) and isinstance(s0.get(k),(int,float)) and v>s0[k]: bad.append(f'severe.{k} {s0[k]}->{v}')
    e0,e1=a['edge'],b['edge']
    for k,lim in (('bump',1),('wjump',1),('teeth',2)):
        if (e1.get(k) or 0)>(e0.get(k) or 0)+lim+extra: bad.append(f'edge.{k} {e0.get(k)}->{e1.get(k)}')
    if (e0.get('m2') or 0)>0 and (e1.get('m2') or 0)<.85*e0['m2']: bad.append(f"road area {e0['m2']}->{e1.get('m2')} m2")
    g0,g1=a['gap'].get('ghf'),b['gap'].get('ghf')
    if isinstance(g0,(int,float)) and isinstance(g1,(int,float)) and g1>g0+.05: bad.append(f'gap.ghf {g0}->{g1}')
    h0,h1=a['hit'],b['hit']
    nr=sorted(set(h1.get('road') or {})-set(h0.get('road') or {}))
    if nr: bad.append(f'new objects on the road: {nr[:10]}')
    nv=sorted(set(h1.get('veh') or {})-set(h0.get('veh') or {}))
    if nv: bad.append(f'new objects hit by cars: {nv[:10]}')
    for k in set(h0.get('veh') or {})&set(h1.get('veh') or {}):
        try:
            d0,d1=h0['veh'][k][2],h1['veh'][k][2]
            if d0 is not None and d1 is not None and d1>d0+.1: bad.append(f'collision deeper {k} {d0}->{d1}')
        except Exception: pass
    for k in ('other_veh','thin_veh','n_ego'):
        if (h1.get(k) or 0)>(h0.get(k) or 0): bad.append(f'hit.{k} {h0.get(k)}->{h1.get(k)}')
    for k in ('jump','gap','close_end','size'):
        if (b['cont'].get(k) or 0)>(a['cont'].get(k) or 0): bad.append(f'cont.{k}')
    if chk:
        p=jz(b.get('chkpath')); z=jz(b.get('chkz'))
        if not p or not z: bad.append('chkpath/chkz failed')
        if (p.get('lost_ego') or 0)>0 or (p.get('lost') or 0)>0: bad.append(f"road lost along the path {p.get('lost')}/{p.get('lost_ego')}")
        num=lambda v:isinstance(v,(int,float))
        mi=z.get('mark_in') or [None,None]; co=z.get('car_on') or [None,None]
        if num(mi[0]) and num(mi[1]) and mi[1]<mi[0]-.05: bad.append(f'marks in road {mi[0]}->{mi[1]}')
        if num(co[0]) and num(co[1]) and co[1]<co[0]-.02: bad.append(f'cars on road {co[0]}->{co[1]}')
    return bad
def fragbad(a,b):

    try:
        r=F82.compare(a,b); return [f"ground broken into {r['new']} new small pieces/islands ({r['na']}->{r['nb']}), e.g. at {r['where'][:3]}"] if r['new']>5 else []
    except Exception as e: return [f'fragment check failed: {e}']
def nanbad(p):
    t=open(p).read(); return ['scene has NaN/Infinity values'] if ('NaN' in t or 'Infinity' in t) else []
def toolx():

    X={}
    if os.path.exists(R+'/toolx.jsonl'):
        for l in open(R+'/toolx.jsonl'):
            try:
                for i,v in json.loads(l)['ch'].items(): X.setdefault(i,set()).add(v)
            except Exception: pass
    return X
def phase(turn):

    u=max((time.time()-T0)/(A.mins*60),turn/A.turns)
    return 2 if u>=.85 else 1 if u>=.65 else 0
SMALL=30; DC={}
def revert(n,why):
    shutil.copy(f'{SN}/{n}.json',W+'/scene.json'); shutil.copy(f'{SN}/{n}.json',W+'/scene_ok.json'); T.own(W+'/scene.json'); T.own(W+'/scene_ok.json'); RD['ok']=hsh(W+'/scene.json'); log(ev='revert',n=n,why=why[:300])
def rbegin(g,turn):
    if RD['open']: return f"round {RD['open']['n']} is still open: call round_end first."
    ph=phase(turn)
    if ph==2: return 'Too late for a new round. Write NOTES.md and call finish.'
    if RD['n']>=int(os.environ.get('MAX_ROUNDS','999')): return f"Round limit ({os.environ.get('MAX_ROUNDS')}) reached for this clip: write NOTES.md and call finish."
    if ph==1 and g.get('cls') in('structure','road'): return f"Past two thirds of the budget: no big change now (structure/road refused). Only a small round (vegetation, objects, lines; at most {SMALL} objects), or finish."
    fr=(g.get('frames') or [])[:3]
    if not fr: return 'name 1-3 frames for this round.'
    if g.get('cls') not in ALLOW: return 'cls must be one of '+','.join(ALLOW)
    RD['n']+=1; n=RD['n']; shutil.copy(W+'/scene.json',f'{SN}/{n}.json'); shutil.copy(W+'/scene.json',f'{W}/snap_{n}.json'); T.own(f'{W}/snap_{n}.json')
    RD['open']=dict(n=n,cls=g.get('cls'),target=g.get('target'),frames=fr,t0=time.time(),turn=turn,late=ph==1); RD['viewed']=(None,set())
    return f"round {n} open, class {g.get('cls')}, snapshot snap_{n}.json. Change scene.json for this class only, render it with blk view on the frames you named, then round_end."
def _bbox_ok(x):

    P=x.get('parts') or []
    if not P: return False
    lo=np.min([np.array(p['center'])-np.array(p['size'])/2 for p in P],0); hi=np.max([np.array(p['center'])+np.array(p['size'])/2 for p in P],0)
    return all(np.abs(np.array(b['center'])-(lo+hi)/2).max()<.01 and np.abs(np.array(b['size'])-(hi-lo)).max()<.01 for b in x.get('boxes',[]) if b.get('frame')==-1)
def TO(sa,sb):

    if sa is None or sb is None: return False
    A=json.loads(sa); B=json.loads(sb)
    if A.get('category')!='tree' or B.get('category')!='tree' or A.get('kind')!='static': return False
    ta=[p for p in A.get('parts',[]) if p.get('role')=='trunk']; tb=[p for p in B.get('parts',[]) if p.get('role')=='trunk']
    if len(ta)!=1 or len(tb)!=1: return False
    ka=lambda P:json.dumps([p for p in P if p.get('role')!='trunk'],sort_keys=True)
    if ka(A['parts'])!=ka(B['parts']): return False
    pa,pb=ta[0],tb[0]
    if {k:v for k,v in pa.items() if k not in('center','size')}!={k:v for k,v in pb.items() if k not in('center','size')}: return False
    if pa.get('shape')!='cyl' or pa['size'][:2]!=pb['size'][:2]: return False
    if np.abs(np.array(pa['center'])-pb['center']).max()>3 or not .3<=pb['size'][2]<=25: return False
    if A.get('boxes')!=B.get('boxes') and not _bbox_ok(B): return False
    ra={k:v for k,v in A.items() if k not in('parts','boxes','provenance')}; rb={k:v for k,v in B.items() if k not in('parts','boxes','provenance')}
    return ra==rb
def trunk_only(fa,fb):
    A0={x.get('id'):json.dumps(x,sort_keys=True) for x in json.load(open(fa))['objects']}; B0={x.get('id'):json.dumps(x,sort_keys=True) for x in json.load(open(fb))['objects']}
    ca=collections.Counter(x.get('id') for x in json.load(open(fa))['objects']); cb=collections.Counter(x.get('id') for x in json.load(open(fb))['objects'])
    return sum(1 for i in A0 if i in B0 and ca[i]==1 and cb[i]==1 and A0[i]!=B0[i] and TO(A0[i],B0[i]))
def rend(g,turn):
    o=RD['open']
    if not o: return 'no open round.'
    n=o['n']; cur=hsh(W+'/scene.json'); same=cur==hsh(f'{SN}/{n}.json'); rec=dict(o,end_turn=turn,verdict=g.get('verdict'),note=(g.get('note') or '')[:500],secs=round(time.time()-o['t0'])); rec.pop('t0')
    if g.get('verdict')=='revert' and not same and not RD['revq'].get(n):

        rs=g.get('reason'); nt_=str(g.get('note') or '')
        metric_only=rs=='metric' or (rs is None and re.search(r'err|hole',nt_,re.I) and not re.search(r'photo|frame',nt_,re.I))
        try:
            VA={json.loads(l)['id']:json.loads(l)['ans'] for l in open(R+'/vlm.jsonl')} if os.path.exists(R+'/vlm.jsonl') else {}
            SA_={x.get('id'):json.dumps(x,sort_keys=True) for x in json.load(open(f'{SN}/{n}.json'))['objects'] if not x.get('poly')}
            SB_={x.get('id'):json.dumps(x,sort_keys=True) for x in json.load(open(W+'/scene.json'))['objects'] if not x.get('poly')}
            chg=[i for i in set(SA_)|set(SB_) if SA_.get(i)!=SB_.get(i)]
            shape_only=bool(chg) and all(i in SA_ and i in SB_ and VA.get(i) in('bare','bare_narrow','conifer','palm','tall_pine') for i in chg)
        except Exception: shape_only=False
        if metric_only and shape_only:
            RD['revq'][n]=1; RD['nudge']+=1; log(ev='revert_nudge',n=n)
            return (f"Not reverted yet. Round {n} only changed tree shapes that the photo check supports, and the reason given is err_c/hole. "
                    "err_c/hole rise when a solid crown becomes branches or a cone; that is not a reason to revert. Look at the photo and the render at the round frames (blk view), "
                    "then call round_end again: keep, or revert with reason=photo and the frame numbers where the photo shows the old shape was right. The round stays open.")
    if g.get('verdict')=='revert' or same:
        if same: RD['empty']+=1; rec['result']='empty'
        else: RD['rev']+=1; rec['result']='reverted_by_model'; revert(n,'model')
        RD['open']=None; RL.write(json.dumps(rec,ensure_ascii=False)+'\n'); RL.flush(); return ('nothing changed in this round.' if same else f'restored snap_{n}.json.')+' If it is still the worst problem, retry it on a smaller area or another way; otherwise take the next problem, or finish.'
    if RD['viewed'][0]!=cur or not set(o['frames'])<=RD['viewed'][1]: return f"Render the current scene.json with blk view on frames {o['frames']} before round_end (newer than your last change)."
    nd,gr,prot=sdiff(f'{SN}/{n}.json',W+'/scene.json'); nt=trunk_only(f'{SN}/{n}.json',W+'/scene.json'); rec.update(changed=nd,groups=gr,trunk_only=nt); nd_raw=nd; nd=nd-nt; bad=nanbad(W+'/scene.json')
    if prot: bad.append('protected data changed: '+','.join(prot))
    SA0=json.load(open(f'{SN}/{n}.json'))['objects']; SB0=json.load(open(W+'/scene.json'))['objects']
    A1={x.get('id'):x for x in SA0 if not x.get('poly')}; B1={x.get('id'):x for x in SB0 if not x.get('poly')}
    TX=toolx(); exA=[i for i in set(A1)|set(B1) if json.dumps(A1.get(i),sort_keys=True)!=json.dumps(B1.get(i),sort_keys=True) and (json.dumps(B1[i],sort_keys=True) if i in B1 else None) in TX.get(i,set())]; ex=exA[:40]
    rec['tool_exempt']=len(ex); nd=max(nd-len(ex),0)
    xg=set(gr)-ALLOW[o['cls']]
    if xg:

        off=[i for i in set(A1)|set(B1) if json.dumps(A1.get(i),sort_keys=True)!=json.dumps(B1.get(i),sort_keys=True) and GRP(str((A1.get(i) or B1.get(i)).get('category')).lower()) in xg
             and not (i not in B1 or (i in A1 and A1[i].get('category')!=B1[i].get('category'))) and i not in ex]
        polych=[g for g in xg if g in('road','lines')]
        if off or polych: bad.append(f"round class {o['cls']} also changed {sorted(xg)} ({(off or polych)[:5]})")
        else: rec['xclass_ok']=sorted(xg)
    tot=len(SA0)
    if nd>.2*tot: bad.append(f'whole-layer rebuild: {nd} of {tot} objects changed; repair locally where the problem is')
    try:
        SA=json.load(open(f'{SN}/{n}.json'))['objects']; SB=json.load(open(W+'/scene.json'))['objects']; gp=lambda L:collections.Counter(GRP(str(x.get('category')).lower()) for x in L if not x.get('poly'))
        cnt=gp(SA); ids={g:{x.get('id') for x in SA if not x.get('poly') and GRP(str(x.get('category')).lower())==g} for g in cnt}
        A0={x.get('id'):json.dumps(x,sort_keys=True) for x in SA}; B0={x.get('id'):json.dumps(x,sort_keys=True) for x in SB}
        for g,c in cnt.items():
            ch=sum(1 for i in ids[g] if A0.get(i)!=B0.get(i) and not TO(A0.get(i),B0.get(i)) and i not in ex)
            if c>=20 and ch>.5*c: bad.append(f'{ch} of {c} {g} objects changed in one round: repair the ones that are wrong, not the whole class')
        pc=lambda L:sum(len(x.get('parts') or x.get('lparts') or []) for x in L if GRP(str(x.get('category')).lower())=='vegetation')
        if pc(SA)>0 and pc(SB)<.85*pc(SA) and o['cls']=='vegetation' and nd>.3*max(cnt.get('vegetation',1),1): bad.append(f'vegetation shapes simplified: parts {pc(SA)}->{pc(SB)}; keep the shape the photos show (bare trees stay bare)')
    except Exception as e: bad.append(f'class check failed: {e}')

    try:
        TREE_RE_=re.compile(r'tree|palm|conifer|pine|birch|oak')
        def _box(x):
            P_=[p for p in (x.get('parts') or []) if 'center' in p and 'size' in p]
            if not P_: return None
            lo=[];hi=[]
            for p in P_:
                R_=np.asarray(p.get('R') if p.get('R') is not None else np.eye(3),float);e=np.abs(R_)@(np.asarray(p['size'],float)/2);c_=np.asarray(p['center'],float);lo.append(c_-e);hi.append(c_+e)
            return np.min(lo,0),np.max(hi,0)
        def _span(x):
            b=_box(x);return 0. if b is None else float(max(b[1][0]-b[0][0],b[1][1]-b[0][1]))
        def _crz(x):
            c_=[p for p in (x.get('parts') or []) if p.get('shape') in('ell','cone')]
            return float(c_[0]['center'][2]) if c_ else None
        istree=lambda x:x.get('kind')=='static' and bool(TREE_RE_.search(str(x.get('category','')).lower()))
        S0={x.get('id'):x for x in json.load(open(R+'/scene_start.json'))['objects'] if not x.get('poly')}
        TJ=np.array([np.asarray(f_['c2w'],float)[:3,3] for f_ in json.load(open(W+'/scene.json'))['frames']])
        dtr=lambda x:(lambda b:float(np.min(np.hypot(*(TJ[:,:2]-(b[0][:2]+b[1][:2])/2).T))) if b is not None else 1e9)(_box(x))
        shr_n=[];shr_f=[];lift=[]
        for i,x0 in S0.items():
            if i not in B1 or not istree(x0): continue
            a_,b_=_span(x0),_span(B1[i])
            if a_>2 and b_<.5*a_ and a_-b_>1.5: (shr_n if dtr(x0)<30 else shr_f).append(i)
            z0,z1=_crz(x0),_crz(B1[i])

            zt=[_crz(json.loads(v)) for v in TX.get(i,()) if v]
            zr=max([z for z in [z0]+zt if z is not None]) if z0 is not None else None
            if zr is not None and z1 is not None and z1-zr>.5 and i not in exA: lift.append(i)
        dl=[i for i in A1 if i not in B1 and i not in exA and istree(A1[i]) and _span(A1[i])>1.]
        rec['tree_shrunk']=[len(shr_n),len(shr_f)]; rec['tree_deleted']=len(dl); rec['crown_lift']=len(lift)
        if shr_n or len(shr_f)>=3: bad.append(f'trees shrunk below half their start width (near: {shr_n[:5]}, far: {shr_f[:5]}): keep the size the photos and points show; a branch over the road or sidewalk is normal')
        if dl: bad.append(f'trees deleted without photo evidence ({dl[:5]}): delete trees only with the photo tools (tree_wall_delete, road_clear) or when they are duplicates/fragments you can show')
        if lift: bad.append(f'tree crowns raised more than 0.5 m above the start ({lift[:5]}) without evidence: a crown touching a building is better than a tree sitting on a roof')
    except Exception as e_: bad.append(f'tree size check failed: {e_}')
    if cur in RD['old']: bad.append('scene is back to an older snapshot: this undoes a kept round')
    if o['late']:

        same=set(A1)==set(B1) and all(A1[i].get('category')==B1[i].get('category') for i in A1)
        vch=[i for i in A1 if json.dumps(A1[i],sort_keys=True)!=json.dumps(B1.get(i),sort_keys=True)]
        veg=same and vch and all(GRP(str(A1[i].get('category')).lower())=='vegetation' for i in vch) and len({A1[i].get('category') for i in vch})==1
        lim=100 if veg else SMALL; n_late=max(nd_raw-len(ex),0)
        if o['cls']=='lines':

            ca=collections.Counter(json.dumps(x,sort_keys=True) for x in SA0 if GRP(str(x.get('category')).lower())=='lines'); cb=collections.Counter(json.dumps(x,sort_keys=True) for x in SB0 if GRP(str(x.get('category')).lower())=='lines')
            oth=nd_raw-len({json.loads(x).get('id') for x in (ca-cb)}|{json.loads(x).get('id') for x in (cb-ca)}); n_late=max(oth,0)+len({json.loads(x).get('id') for x in (cb-ca)})
        if n_late>lim: bad.append(f'late round changed {n_late} objects (limit {lim})')
    if not bad:
        shutil.copy(f'{SN}/{n}.json',f'{W}/snap_{n}.json'); T.own(f'{W}/snap_{n}.json'); hs=hsh(f'{SN}/{n}.json'); a=DC.get(hs) or T.detect(W,K,f'snap_{n}.json',start=f'snap_{n}.json'); b=T.detect(W,K,'scene.json',start=f'snap_{n}.json'); DC[cur]=b
        imp=hard_imp(a,b); e1=1 if (imp and RD.get('noise',0)<2) else 0; r0=regress(a,b); r1=regress(a,b,extra=e1); used=e1 and r1!=r0
        rr=r1; bad=rr+[x for x in regress(D0,b,chk=False,extra=RD.get('noise',0)+(1 if used else 0)) if x not in rr]+fragbad(f'{SN}/{n}.json',W+'/scene.json')+fragbad(R+'/scene_start.json',W+'/scene.json')
        rec['hard']=[hard(a),hard(b)]; rec['noise_used']=bool(used)
        if used and not bad: RD['noise']=RD.get('noise',0)+1; rec['chk']=[str(b.get('chkpath'))[:200],str(b.get('chkz'))[:200]]
    if bad:
        RD['auto']+=1; rec['result']='auto_reverted'; rec['bad']=bad; revert(n,'; '.join(bad)); t=f'Round rejected and snap_{n}.json restored: '+'; '.join(bad)+'. If it is still the worst problem, retry it on a smaller area or another way (for road shape prefer the road modules on a copy); otherwise take the next problem.'
    else:
        RD['kept']+=1; RD['old'].add(hs); RD['ok']=cur; shutil.copy(W+'/scene.json',W+'/scene_ok.json'); T.own(W+'/scene_ok.json'); shutil.copy(W+'/scene.json',R+'/scene_lastgood.json'); rec['result']='kept'; t=f'round {n} kept ({nd} objects changed: {gr}). Take the next problem class, or finish.'
    RD['open']=None; RL.write(json.dumps(rec,ensure_ascii=False)+'\n'); RL.flush(); return t
def guard(turn):

    cur=hsh(W+'/scene.json')
    if RD['first_change'] is None and RD['open'] and cur!=hsh(W+'/scene_start.json'): RD['first_change']=turn; log(ev='first_change',turn=turn)
    if RD['open'] and RD['open'].get('fc') is None and cur!=hsh(f"{SN}/{RD['open']['n']}.json"): RD['open']['fc']=turn
    if not RD['open'] and cur!=RD['ok']:
        shutil.copy(W+'/scene_ok.json',W+'/scene.json'); T.own(W+'/scene.json'); return 'scene.json was changed outside a round and has been restored. Open round_begin first.'
    return ''
def gate():

    shutil.copy(R+'/scene_start.json',W+'/scene_start.json'); T.own(W+'/scene_start.json')
    t=T.mod(W,K,'finish_tail','scene.json','scene_final.json',[])
    a=T.detect(W,K,'scene_start.json'); b=T.detect(W,K,'scene_final.json'); bad=regress(a,b,extra=RD.get('noise',0))+fragbad(R+'/scene_start.json',W+'/scene_final.json')+nanbad(W+'/scene_final.json')
    return dict(tail=t[:300],start=a,final=b,bad=bad)
def vlm_answers(sc):

    f=R+'/vlm.jsonl'
    if not os.path.exists(f):
        r=subprocess.run([T.G,'-W','ignore',N8+'/vlm_tree.py',sc,K,f+'.tmp','--max','80','--dist','40'],capture_output=True,text=True,timeout=1800,env=dict(T.ENV))
        if os.path.exists(f+'.tmp'): os.replace(f+'.tmp',f)
        else: log(ev='vlm_fail',e=(r.stderr or '')[-300:]); return '(photo check not available for this scene)'

        try:
            L_=[json.loads(l) for l in open(f)]
            if L_ and sum('URLError' in str(x.get('raw')) or 'err:' in str(x.get('raw')) for x in L_)>.5*len(L_):
                log(ev='vlm_down',n=len(L_)); os.rename(f,f+'.vlmdown'); RD['vlm_down']=True; return ''
        except Exception: pass
    ff=R+'/vlm_frames.json'
    if not os.path.exists(ff):
        subprocess.run([T.G,'-W','ignore',N8+'/vlm_tree.py',sc,K,'/dev/null','--max','0','--frames',ff],capture_output=True,text=True,timeout=900,env=dict(T.ENV))
    FQ=json.load(open(ff)) if os.path.exists(ff) else {}
    S0={o.get('id'):o for o in json.load(open(sc))['objects']}; L=[]
    fw=R+'/vlm_wall.jsonl'
    if not os.path.exists(fw):
        try:
            r=subprocess.run([T.G,'-W','ignore',N8+'/det_v37.py',sc,K,'--only','h'],capture_output=True,text=True,timeout=600,env=dict(T.ENV,DD82_REC=R))
            ids=[i['id'] for i in json.loads(r.stdout.strip().split('\n')[-1])['h']['items']][:80]

            sup=[]
            try:
                subprocess.run([T.G,'-W','ignore',N8+'/reproj.py',sc,K,'--frames','40','--out',R+'/reproj_start.json'],capture_output=True,text=True,timeout=1200,env=dict(T.ENV,HG_TORCH_GPUS=str(A.gpu)))
                sup=[i['id'] for i in json.load(open(R+'/reproj_start.json'))['items'] if i['grp']=='veg' and i['photo'] in('wall','building','road','fence')][:60]
            except Exception as e: log(ev='reproj_fail',e=repr(e)[:200])
            ids=list(dict.fromkeys(ids+sup))[:120]
            if ids: subprocess.run([T.G,'-W','ignore',N8+'/vlm_tree.py',sc,K,fw+'.tmp','--ids',','.join(ids),'--q','wall','--support',','.join(sup)],capture_output=True,text=True,timeout=1500,env=dict(T.ENV))
            os.replace(fw+'.tmp',fw) if os.path.exists(fw+'.tmp') else open(fw,'w').close()
        except Exception as e: log(ev='vlm_wall_fail',e=repr(e)[:200])
    WP=[json.loads(l)['id'] for l in open(fw) if json.loads(l)['ans'] in('wall_pattern','wall_plants')] if os.path.exists(fw) else []

    try:
        cand=json.loads(subprocess.run([T.G,'-W','ignore',N8+'/det_v37.py',sc,K,'--only','k'],capture_output=True,text=True,timeout=600,env=dict(T.ENV,DD82_REC=R)).stdout.strip().split('\n')[-1])['k']
    except Exception as e: cand={}; log(ev='cand_fail',e=repr(e)[:200])
    for q_,fn_,ok_,txt_ in (('roof','vlm_roof.jsonl','gable','BUILDINGS WITH PITCHED ROOFS in the photos but flat-topped in the model (add with house_roof)'),('struct','vlm_struct.jsonl','billboard','SOLID BLOCKS THAT ARE BILLBOARDS in the photos (convert with to_billboard)'),('road','vlm_road.jsonl','clear','OBJECTS ON/BY THE ROAD WHERE THE PHOTOS SHOW NOTHING (remove with road_clear)')):
        f_=R+'/'+fn_; ids_=cand.get(q_) or []
        if not os.path.exists(f_) and ids_:
            subprocess.run([T.G,'-W','ignore',N8+'/vlm_tree.py',sc,K,f_+'.tmp','--ids',','.join(ids_),'--q',q_],capture_output=True,text=True,timeout=1500,env=dict(T.ENV))
            if os.path.exists(f_+'.tmp'): os.replace(f_+'.tmp',f_)
        hit_=[json.loads(l)['id'] for l in open(f_) if json.loads(l)['ans']==ok_] if os.path.exists(f_) else []
        if hit_: L.append(f'{txt_}: {hit_[:30]}')

    fr_=R+'/vlm_roadveg.jsonl'
    if not os.path.exists(fr_):
        try:
            r=subprocess.run([T.G,'-W','ignore',N8+'/det_v37.py',sc,K,'--only','r'],capture_output=True,text=True,timeout=600,env=dict(T.ENV,DD82_REC=R))
            ids=[i['id'] for i in json.loads(r.stdout.strip().split('\n')[-1])['r']['items']][:60]
            if ids: subprocess.run([T.G,'-W','ignore',N8+'/vlm_tree.py',sc,K,fr_+'.tmp','--ids',','.join(ids),'--q','roadveg'],capture_output=True,text=True,timeout=1200,env=dict(T.ENV))
            os.replace(fr_+'.tmp',fr_) if os.path.exists(fr_+'.tmp') else open(fr_,'w').close()
        except Exception as e: log(ev='vlm_roadveg_fail',e=repr(e)[:200])
    RV=[(json.loads(l)['id'],json.loads(l)['ans']) for l in open(fr_) if json.loads(l)['ans'] in('pole','nothing','sign')] if os.path.exists(fr_) else []

    try:
        fs_=R+'/vlm_struct.jsonl'
        S0p={o.get('id'):str(o.get('category','')).lower() for o in json.load(open(sc))['objects']}
        PH_=[json.loads(l)['id'] for l in open(fs_) if json.loads(l)['ans']=='vehicle' and not any(t in S0p.get(json.loads(l)['id'],'') for t in('bridge','canopy','deck','girder','beam','roof','tunnel','gantry'))] if os.path.exists(fs_) else []
        if PH_: L.append(f"SOLID BLOCKS WHERE THE PHOTOS SHOW A VEHICLE (two views agree; often a passing car turned into a static board): {PH_[:20]}. Look at one frame, then try struct_phantom_clear (it only deletes blocks a moving-car track passes through).")
    except Exception as e: log(ev='phantom_list_fail',e=repr(e)[:200])

    ft_=R+'/vlm_topvis.jsonl'; pl_=R+'/wall_trim_plan.json'
    if not os.path.exists(ft_):
        try:
            rj_=json.load(open(R+'/reproj_start.json')) if os.path.exists(R+'/reproj_start.json') else {}
            S0c={o.get('id'):str(o.get('category','')).lower() for o in json.load(open(sc))['objects']}
            ids=[] if rj_.get('low_conf') else [i['id'] for i in rj_.get('items',[]) if i['grp']=='struct' and i['photo']=='vegetation' and any(t in S0c.get(i['id'],'') for t in('build','wall','fence','house'))][:20]
            if ids: subprocess.run([T.G,'-W','ignore',N8+'/vlm_tree.py',sc,K,ft_+'.tmp','--ids',','.join(ids),'--q','topvis'],capture_output=True,text=True,timeout=900,env=dict(T.ENV))
            os.replace(ft_+'.tmp',ft_) if os.path.exists(ft_+'.tmp') else open(ft_,'w').close()
            low_=[json.loads(l)['id'] for l in open(ft_) if json.loads(l)['ans']=='low']
            if low_:
                subprocess.run([T.G,'-W','ignore',N8+'/m_structveg.py','struct_veg_fix',sc,R+'/wall_trim_scene.tmp.json',K,'ids='+','.join(low_),'topvis='+ft_,'plan='+pl_,'dbg='+R+'/wall_trim_dbg.json'],capture_output=True,text=True,timeout=1500,env=dict(T.ENV,HG_TORCH_GPUS=str(A.gpu)))
                if os.path.exists(R+'/wall_trim_scene.tmp.json'): os.remove(R+'/wall_trim_scene.tmp.json')
        except Exception as e: log(ev='wall_trim_plan_fail',e=repr(e)[:200])
    TR_=sorted({r_['id'] for r_ in json.load(open(pl_))}) if os.path.exists(pl_) else []
    if TR_: L.append(f"WALLS/BUILDINGS MODELLED TOO TALL: the photos show a low wall with trees or sky above it where the model has a tall block (checked in two views): {TR_[:20]}. Look at one frame, then fix with wall_trim (only lowers the top to the wall height measured in the photos).")
    try:
        r=subprocess.run([T.G,'-W','ignore',N8+'/det_v37.py',sc,K,'--only','a'],capture_output=True,text=True,timeout=600,env=dict(T.ENV,DD82_REC=R))
        GP_=sorted({i['id'] for i in json.loads(r.stdout.strip().split('\n')[-1])['a']['items'] if i['kind'] in('crown_gap','crown_detached')})
        rt_=subprocess.run([T.G,'-W','ignore',N8+'/det_v37.py',sc,K,'--only','t'],capture_output=True,text=True,timeout=600,env=dict(T.ENV,DD82_REC=R))
        TT_=sorted({i['id'] for i in json.loads(rt_.stdout.strip().split('\n')[-1])['t']['items']})
        if TT_: L.append(f"SLANTED TRUNKS (new check trunk_tilt; user rule: every trunk is vertical, crowns are joined by moving the crown, never by tilting the trunk or adding a slanted branch): {TT_[:40]}. tree_upright fixes them.")
        L.append("TRUNK RULE: trunks must stay vertical. Never write code that tilts a trunk or adds a slanted branch to a leafy tree; the gate rejects any new slanted trunk.")
        if GP_: L.append(f"CROWNS NOT TOUCHING THEIR TRUNK (gap over 0.1 m, new check crown_gap; the user wants every crown joined to its trunk, no floating crowns): {GP_[:40]}. tree_connect joins them (trunk raised into the crown, or a branch from the trunk top into the crown).")
    except Exception as e: log(ev='gap_list_fail',e=repr(e)[:200])
    if RV: L.append(f"PLANT BLOCKS ON THE ROAD where the photos show a pole/lamp, a road sign or nothing (new check road_veg): {RV[:30]}. Look at one frame, then fix with road_veg_clear (deletes, turns into a pole from the LiDAR column, or into a sign).")
    if WP: L.append(f"PATTERNS ON WALLS: these trees/bushes touch a wall or stand in a tunnel, and the photos show only a pattern/stain on the wall or plants hanging on the wall there, not a standing tree: {WP[:40]}. Check one or two frames, then remove them with tree_wall_delete.")
    if FQ.get('season')=='all_bare': L.append('WHOLE CLIP: the photos show winter, all deciduous trees are leafless. tree_bare also accepts trees answered unclear or not asked (not conifers, not not_tree).')
    my=[int(i) for i,a in (FQ.get('mountain') or {}).items() if a=='yes']
    if my: L.append(f'The photos show distant hills/mountains above the horizon at frames {sorted(my)} (sampled every 20). If "new" -> far_missing is above 0 the model lacks them: far_terrain adds a coarse far ridge (one round, class road).')
    ty=[int(i) for i,a in (FQ.get('tunnel') or {}).items() if a=='yes']
    if ty: L.append(f'The photos show a tunnel/bridge/roof ceiling over the road at frames {sorted(ty)} (sampled every 10 frames); check "new" -> roof for frames where the model has nothing overhead.')
    for l in open(f):
        a=json.loads(l); o=S0.get(a['id'])
        if not o: continue
        sh={p.get('shape') for p in o.get('parts',[])}; cur='bare' if 'ell' not in sh and 'cone' not in sh else 'conifer' if 'cone' in sh else 'leafy'
        if FQ.get('season')=='all_bare' and cur=='leafy' and a['ans']=='unclear' and 'shrub' not in str(o.get('category')): L.append(f"{a['id']}: model has leafy, winter clip, photo answer {a['ans']} (frames {a['frames']}): likely bare too");continue
        if a['ans'] in('tall_pine','palm') and cur!='bare': L.append(f"{a['id']}: model has {cur}, photos (frames {a['frames']}) say {a['ans']}");continue
        if a['ans']=='bare_narrow' and cur!='bare': L.append(f"{a['id']}: model has {cur}, photos (frames {a['frames']}) say bare (tall narrow pointed, use tree_bare)");continue
        if a['ans'] in('bare','conifer','not_tree') and a['ans']!=cur: L.append(f"{a['id']}: model has {cur}, photos (frames {a['frames']}) say {a['ans']}")
    return '\n'.join(L[:40]) if L else '(no tree whose photo answer differs from its current shape)'
def pending_build(sc):

    try:
        r=subprocess.run([T.G,'-W','ignore',N8+'/det_v37.py',sc,K,'--only','j'],capture_output=True,text=True,timeout=600,env=dict(T.ENV,DD82_REC=R))
        wg=json.loads(r.stdout.strip().split('\n')[-1])['j'].get('winter_green') or []
        VL={json.loads(l)['id']:json.loads(l) for l in open(R+'/vlm.jsonl')}
        fq=R+'/vlm_frames.json'; season=json.load(open(fq)).get('season') if os.path.exists(fq) else None
        if season=='leafy': return []
        return [i for i in wg if i in VL and VL[i]['ans'] in('bare','bare_narrow') and len(VL[i].get('frames') or [])>=2][:40]
    except Exception as e: log(ev='pending_fail',e=repr(e)[:200]); return []
def pending_left():
    S1={x.get('id'):x for x in json.load(open(W+'/scene.json'))['objects'] if not x.get('poly')}
    ch=[];left=[]
    for i in RD['pend']:
        o=S1.get(i)
        if o is None or not any(p.get('shape')=='ell' for p in o.get('parts',[])): ch.append(i)
        elif i not in RD['skip']: left.append(i)
    return ch,left
def selfcheck():

    if os.path.exists(R+'/SELFCHECK_FAIL'): os.remove(R+'/SELFCHECK_FAIL')
    bad=[]; here=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if os.path.realpath(N8)!=os.path.realpath(here): bad.append(f'N8={N8} is not this version dir {here}')
    if os.path.realpath(T.N8)!=os.path.realpath(here): bad.append(f'dd_tool N8={T.N8} is not this version dir {here}')
    try:
        sp=_iu.spec_from_file_location('det_v37_sc',N8+'/det_v37.py'); DM=_iu.module_from_spec(sp); sp.loader.exec_module(DM)
        need=set('abcdefghijkmnrt'); miss=need-set(DM.DET)
        if miss: bad.append(f'det_v37 lacks checks {sorted(miss)}')
        ck=DM.counts({})
        for k in HARD:
            if k not in ck: bad.append(f'det_v37.counts lacks gate item {k}')
    except Exception as e: bad.append(f'det_v37 import failed: {e}')
    src=open(N8+'/m_v37.py').read()
    for op in T.NEWOPS:
        if f"op=='{op}'" not in src and not re.search(r"op in\([^)]*'"+op+"'",src): bad.append(f'm_v37 lacks tool {op}')
    if not bad:
        r=subprocess.run([T.G,'-W','ignore',N8+'/det_v37.py',A.entry,K],capture_output=True,text=True,timeout=1800,env=dict(T.ENV,DD82_REC=R))
        try:
            d=json.loads(r.stdout.strip().split('\n')[-1])
            for k,v in d.items():
                if isinstance(v,dict) and v.get('err'): bad.append(f'check {k} crashed on the entry scene: {v["err"][:160]}')
        except Exception as e: bad.append(f'det_v37 run failed rc={r.returncode}: {(r.stderr or "")[-200:]}')
    if bad:
        msg='SELFCHECK_FAIL '+K+' | '+' | '.join(bad)
        print(msg,flush=True); LOG.write(json.dumps(dict(t=sgt(),ev='selfcheck_fail',bad=bad))+'\n'); LOG.flush()
        open(R+'/SELFCHECK_FAIL','w').write(msg+'\n'); sys.exit(4)
    LOG.write(json.dumps(dict(t=sgt(),ev='selfcheck_ok',dir=N8))+'\n'); LOG.flush()
def main():
    selfcheck()
    setup(); srv=Srv(); RD['ok']=hsh(W+'/scene.json'); shutil.copy(W+'/scene.json',W+'/scene_ok.json'); shutil.copy(W+'/scene.json',R+'/scene_start.json'); shutil.copy(W+'/scene.json',R+'/scene_lastgood.json'); T.own(W+'/scene_ok.json')
    nf=len(json.load(open(W+'/scene_start.json'))['frames']); fps=10 if nf<=220 else 10
    d0=T.detect(W,K,'scene_start.json'); D0.update(d0); DC[hsh(W+'/scene_start.json')]=d0; iss='(none given: you find the problems yourself)'; log(ev='start',key=K,nf=nf)
    vq=vlm_answers(W+'/scene_start.json')
    if RD.get('vlm_down'):
        try: srv.p.kill(); srv.p.wait(timeout=30)
        except Exception: pass
        print('VLM_DOWN',K,flush=True); sys.exit(3)
    task=open(os.path.dirname(os.path.abspath(__file__))+'/TASK_TMPL.md').read()
    RD['pend']=pending_build(W+'/scene_start.json'); log(ev='pending',n=len(RD['pend']),ids=RD['pend'])
    if RD['pend']:
        task=('PHOTO TO-DO LIST (hard, handle every item before finish): the photo check says these trees are leafless (bare) in two views, but the model still has a solid leafy crown: '+', '.join(RD['pend'])+
              '.\nFor EACH id either change it with the photo tools (tree_bare; it must be in a kept round), or call decide(id, frames, reason) with the frames where you looked and what the photos show there. '
              'err_c/hole getting worse is not a reason to skip or revert these. finish is refused once while items are open.\n\n')+task
    dn=d0.pop('new',{}); dtxt=json.dumps(d0,ensure_ascii=False,default=str)[:3500]; d0['new']=dn
    for k,v in dict(KEY=K,NF=nf,FPS=fps,ISSUES=iss,DET=dtxt,NEW=json.dumps(dn,ensure_ascii=False,default=str)[:3500],VLM=vq,TURNS=A.turns,MINS=A.mins,ACT=A.act).items(): task=task.replace('{'+k+'}',str(v))
    open(W+'/TASK.md','w').write(task)
    msgs=[{'role':'system','content':'You repair 3-D blockouts of driving scenes by looking at renders and photos, writing code and checking results. Act through tool calls. Think briefly, then act.'},{'role':'user','content':task}]
    nfin=0; nview=0; res=None
    lastch=[0,RD['ok']]
    for turn in range(A.turns+12):
        left=A.mins*60-(time.time()-T0)

        try:
            h_=hsh(W+'/scene.json')
            if h_!=lastch[1]: lastch[:]=[turn,h_]
        except Exception: pass
        if turn>=45 and turn-lastch[0]>=16 and not RD.get('early') and not RD['open']: RD['early']=turn; log(ev='early_stop',turn=turn); A.turns=turn
        if turn==A.turns or left<300:
            if not any('wrap up' in str(m.get('content')) for m in msgs[-6:]): msgs.append({'role':'user','content':'Budget nearly used: wrap up now. Keep only what you verified, write NOTES.md and call finish.'})
        if left<-300: log(ev='overtime'); break
        if turn>=A.turns+6: msgs.append({'role':'user','content':'Last calls. Write NOTES.md now with write_file, then call finish. No other tool.'})
        if RD['n']==0 and turn==A.act-4: msgs.append({'role':'user','content':f'{turn} calls used and no round opened. Open a round by call {A.act} on the worst problem you have seen; if you have evidence nothing needs repair, say so in NOTES.md and finish after one tried round.'})
        if RD['n']==0 and turn>=A.act and not RD['idle']: RD['idle']=True; log(ev='idle_first_round',turn=turn); msgs.append({'role':'user','content':'Analysis call limit reached. Call round_begin now; every other tool is off until you do.'})
        if RD['open'] and RD['open'].get('fc') is None and turn==RD['open']['turn']+3: msgs.append({'role':'user','content':'Three calls in this round and scene.json is unchanged. Write the repair now (a tool on a copy, or your own script), apply it to scene.json, render the round frames and judge. Keep the same target; you can refine it in the next round.'})
        if RD['open'] and RD['open'].get('fc') is None and turn>=RD['open']['turn']+(26 if RD['open'].get('tried') else 16):
            o=RD['open']; RD['open']=None; RD['stall']=RD.get('stall',0)+1; RD['empty']+=1; r=dict(o,result='stalled'); r.pop('t0'); RL.write(json.dumps(r,ensure_ascii=False)+'\n'); RL.flush(); log(ev='stalled',turn=turn)
            msgs.append({'role':'user','content':'Sixteen calls in this round and nothing changed in scene.json: round closed. Open a new round; if the target is still the worst problem, keep it but apply a first version of the repair within a few calls.'})
        if RD['open']:
            age=time.time()-RD['open']['t0']
            if age>900 and not RD['open'].get('nudged'): RD['open']['nudged']=1; msgs.append({'role':'user','content':'This round has been open 15 minutes. Render scene.json and call round_end within a few calls; a round left open 20 minutes is reverted.'})
            if age>1200 or (phase(turn)==2 and age>600):
                o=RD['open']
                if hsh(W+'/scene.json')!=hsh(f"{SN}/{o['n']}.json"):

                    RD['viewed']=(hsh(W+'/scene.json'),set(o['frames'])); t=rend(dict(verdict='keep',note='timeout: harness gate check'),turn)
                    msgs.append({'role':'user','content':f"Round {o['n']} ran too long; the harness checked the current scene.json: "+t[:600]})
                else:
                    revert(o['n'],'round timeout'); RD['auto']+=1; RD['open']=None; r=dict(o,result='timeout',secs=round(age)); r.pop('t0'); RL.write(json.dumps(r,ensure_ascii=False)+'\n'); RL.flush()
                    msgs.append({'role':'user','content':f"Round {o['n']} ran too long and was reverted to its snapshot. Take a smaller step or finish."})
        prune(msgs); m=api(msgs); tc=m.get('tool_calls') or []
        log(ev='asst',turn=turn,text=(m.get('content') or '')[:1500],think=(m.get('reasoning_content') or m.get('reasoning') or '')[:1500],calls=[(c['function']['name'],c['function']['arguments'][:600]) for c in tc],u=dict(U))
        msgs.append({k:v for k,v in dict(role='assistant',content=m.get('content') or '',tool_calls=tc or None).items() if v is not None})
        if not tc: msgs.append({'role':'user','content':'Act through a tool call, or call finish.'}); continue
        ims=[]
        for c in tc:
            n=c['function']['name']
            try: g=json.loads(c['function']['arguments'] or '{}')
            except Exception: g={}
            txt=''
            try:
                if RD['n']==0 and turn>=A.act and n!='round_begin': raise ValueError('analysis limit reached: call round_begin now; other tools are off until then')
                if n=='round_begin': txt=rbegin(g,turn)
                elif n=='round_end':
                    txt=rend(g,turn)
                elif n=='bash': txt=sandbox(g['command'])
                elif n=='read_file':
                    L=open(inw(g['path']),errors='replace').read().split('\n'); o=int(g.get('offset') or 0); txt='\n'.join(L[o:o+int(g.get('limit') or 200)])[:9000]
                elif n=='write_file':
                    p=inw(g['path']); os.makedirs(os.path.dirname(p),exist_ok=True); open(p,'w').write(g['content']); T.own(p); txt='written'
                elif n=='tool':
                    txt=T.run(K,W,g.get('line','help'))
                    if RD['open'] and ' ok -> ' in txt: RD['open']['tried']=1
                    if RD['first_try'] is None and ' ok -> ' in txt: RD['first_try']=turn
                elif n=='view_images':
                    for q in (g.get('paths') or [])[:4]:
                        e=enc(path=inw(q)); ims+= [{'type':'text','text':q},e] if e else []
                    txt=f'{len(ims)//2} images below'
                elif n=='blk':
                    sc=json.load(open(inw(g['scene'])));
                    hc=hsh(W+'/scene.json'); okf=set()
                    cmd=g['cmd']; rg=[float(x) for x in g['region'].split()] if g.get('region') else None
                    fr=g.get('frames') or [0]
                    for f in (fr[:3] if cmd in('view','list') else [0]):
                        r=srv.call(dict(scene=sc,what=cmd,frame=int(f),mode='ids' if g.get('ids') else 'all',region=rg)); txt+=str(r.get('text'))[:3500]+'\n'; nview+=1
                        for j,im in enumerate(r.get('images',[])):
                            b=base64.b64decode(im); fnm=f'blk_out/{cmd}_{f}_{turn}_{j}.png'; open(W+'/'+fnm,'wb').write(b); e=enc(buf=b)
                            if e is not None: ims+=[{'type':'text','text':f'{cmd} frame {f} ({fnm})'},e]; okf.add(int(f))
                        T.own(W+'/blk_out')
                    if g['scene'] in('scene.json','./scene.json') and cmd=='view' and okf:
                        RD['viewed']=(hc,(RD['viewed'][1] if RD['viewed'][0]==hc else set())|okf)
                elif n=='decide':
                    i=str(g.get('id')); fr=[int(x) for x in (g.get('frames') or []) if str(x).lstrip('-').isdigit()]; rs=str(g.get('reason') or '').strip()
                    if i not in RD['pend']: txt=f'{i} is not on the PHOTO TO-DO list.'
                    elif not fr or len(rs)<15: txt='give 1-3 frame numbers and what the photos show there (a short sentence).'
                    elif re.search(r'err|hole',rs,re.I) and not re.search(r'leaf|leaves|green|conifer|needle|not a tree|pole|sign|wall|dark|hidden|occlud|cannot see',rs,re.I): txt='err_c/hole is not a reason; say what the photos show at those frames.'
                    else:
                        RD['skip'][i]=dict(frames=fr[:3],reason=rs[:300],turn=turn); open(W+'/decisions.jsonl','a').write(json.dumps(dict(type='photo_todo_skip',id=i,frames=fr[:3],reason=rs[:300]),ensure_ascii=False)+'\n'); T.own(W+'/decisions.jsonl')
                        json.dump(RD['skip'],open(R+'/pending_skip.json','w'),ensure_ascii=False); txt=f'recorded: {i} kept as is. Open items: {len(pending_left()[1])}.'
                elif n=='finish':
                    if RD['open']: txt=f"round {RD['open']['n']} is open: call round_end first."
                    elif RD['n']==0 and phase(turn)==0: txt='No round tried yet. Try at least one repair round before finishing.'
                    elif not os.path.exists(W+'/NOTES.md'): txt='NOTES.md missing: write it first.'
                    elif RD['pend'] and not RD['pend_warned'] and pending_left()[1] and phase(turn)<2:
                        RD['pend_warned']=True; lf=pending_left()[1]; log(ev='pending_refuse',left=lf)
                        txt=f"PHOTO TO-DO items still open ({len(lf)}): {lf[:40]}. Change them with tree_bare in a round, or call decide(id, frames, reason) for each, then finish."
                    else:
                        nd0=sdiff(R+'/scene_start.json',W+'/scene.json')[0]
                        if g.get('status') in('fixed','partial') and nd0==0:
                            RD['claim']=g.get('status'); log(ev='claim_no_change',status=g.get('status')); g['status']='no_change'; open(W+'/NOTES.md','a').write('\n\n[harness] the model reported status '+str(RD['claim'])+' but scene.json equals the entry scene; status set to no_change.\n')
                        T.own(W); res=gate(); nfin+=1; res['status']=g.get('status'); res['summary']=g.get('summary'); json.dump(res,open(R+'/gate.json','w'),ensure_ascii=False,indent=0,default=str)
                        txt='finish check against the fixed start: '+(('problems: '+'; '.join(res['bad'])) if res['bad'] else 'no new problems found')
                        if res['bad'] and nfin>=2:
                            shutil.copy(R+'/scene_lastgood.json',W+'/scene.json'); T.own(W); res=gate(); res['status']='reverted_lastgood'; log(ev='reverted_lastgood',bad=res['bad'])
                            if res['bad']: shutil.copy(R+'/scene_start.json',W+'/scene.json'); T.own(W); res=gate(); res['status']='reverted_all'; log(ev='reverted_all',bad=res['bad'])
                            res['summary']=g.get('summary'); json.dump(res,open(R+'/gate.json','w'),ensure_ascii=False,indent=0,default=str)
                        if not res['bad'] or nfin>=2: log(ev='finish',r=res['bad'],status=res['status']); raise StopIteration
                        txt+='\nFix these or restore what caused them (look at the places), then finish again.'
                else: txt='unknown tool'
            except StopIteration: raise
            except Exception as e: txt=f'error: {type(e).__name__}: {str(e)[:400]}'
            gd=guard(turn)
            if gd: txt+='\n'+gd
            log(ev='tool',n=n,out=txt[:1500]); msgs.append({'role':'tool','tool_call_id':c['id'],'content':txt})
        if ims: msgs.append({'role':'user','content':[{'type':'text','text':'Images:'}]+ims})
try:
    main()
    log(ev='no_finish')
    if RD['open']: revert(RD['open']['n'],'time up, open round'); RD['open']=None
    if not os.path.exists(W+'/NOTES.md'): open(W+'/NOTES.md','w').write('finish was not called; the harness closed the session.\n')
    T.own(W); res=gate(); res['status']='no_finish'; res['summary']=''; json.dump(res,open(R+'/gate.json','w'),ensure_ascii=False,indent=0,default=str)
except StopIteration: pass
except Exception as e: log(ev='crash',e=repr(e)[:500]); print('CRASH',repr(e),flush=True)
finally:
    for n in ('decisions.jsonl','NOTES.md','scene_final.json'):
        if os.path.exists(f'{W}/{n}'): shutil.copy(f'{W}/{n}',R)
    subprocess.run(f'cp {W}/*.py {R}/ 2>/dev/null',shell=True)
    json.dump(dict(U,mins=round((time.time()-T0)/60,1),end=sgt(),rounds=RD['n'],kept=RD['kept'],rev=RD['rev'],auto=RD['auto'],empty=RD['empty'],first_change=RD['first_change'],first_try=RD['first_try'],idle=RD['idle'],early=RD.get('early'),claim=RD['claim'],nudge=RD['nudge'],stalled=RD.get('stall',0),pend=len(RD['pend']),**(lambda c,l:dict(pend_changed=len(c),pend_skip=len(RD['skip']),pend_left=len(l)))(*((pending_left()) if os.path.exists(W+'/scene.json') else ([],[])))),open(R+'/usage.json','w'))
    print('DD_DONE',K,U,flush=True); os._exit(4 if os.path.exists(R+'/SELFCHECK_FAIL') else 0)

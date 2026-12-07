
from common import *
import copy,collections
def effective_nodes(d):return load(d/'nodes_input.json')+(load(d/'nodes_gap.json') if (d/'nodes_gap.json').exists() else [])+(load(d/'nodes_orphans.json') if (d/'nodes_orphans.json').exists() else [])
def src_frame_map(node):return {int(k):int(v) for k,v in node['frame_map'].items()}
def gtkey(ds,n):
    o=n['object']
    if o.get('src_id') is not None:return 'annotation:'+str(o['src_id'])
    if ds=='scannetpp':return 'scan_object:'+str(o['id'])
    return None
def static(o):return o.get('static',o.get('kind') not in ['dyn','dynamic','human'])
def getbox(o,f=None):
    tr=o.get('track',[])
    if not tr:return None
    if tr[0].get('f',-1)==-1:return tr[0]
    if f is not None:return next((t for t in tr if t['f']==f),None)
    return tr[len(tr)//2]
def phase_features(ds,seq):
    d=folder(ds,seq);cache=d/'_work/features.json'
    if cache.exists():return load(cache)
    nodes=effective_nodes(d);rows=load(d/'frame_index.json');cams=load(d/'cameras.json');meta=load(d/'meta.json')
    lookup={(n['clip'],int(n['local_id'])):j for j,n in enumerate(nodes)}
    feats=[dict(key=n['key'],hist=None,box=None,confidence=1.,n_train_points=0,observed_frames=[],dynamic_boxes=[]) for n in nodes]
    pts=collections.defaultdict(list);hists=collections.defaultdict(list);clouds={};counts=collections.Counter();depthrat=collections.defaultdict(list)
    use_rgb_hw=(meta['H'],meta['W']);vox=.01 if ds in ['ca1m','scannetpp'] else .15
    lastf={r['source_clip']:r['f'] for r in rows if not r['holdout']}
    def flush(c,final=False):
        st=clouds[c]
        if not st['x']:return
        x=np.concatenate(st['x']);co=np.concatenate(st['rgb']);w=np.concatenate(st['w'])
        x,w,co=voxel(x,vox,w,co);st.update(x=[x],rgb=[co],w=[w],since=0)
        if final:
            p=d/'_work/clouds'/(c+'.npz');p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists():np.savez_compressed(p,xyz=x,rgb=co,weight=w)
            st.update(x=[],rgb=[],w=[])
    for i,r in enumerate(rows):
        if r['holdout']:continue
        clip=r['source_clip'];f=r['source_frame'];D0=rd(frame(d,'depth',i))
        if D0 is None:raise RuntimeError(('missing_depth',ds,seq,i))
        conf0=rd(frame(d,'depth_conf',i));ins=rd(frame(d,'_inst_local',i))
        if ins is None:raise RuntimeError(('missing_inst',ds,seq,i))
        D=D0.astype(np.float32)*meta['depth_scale'];hw=D.shape
        if ins.shape!=hw:ins=resize(ins,hw)
        im=cv2.imread(str(rgbpath(d,i)));im=resize(im,hw);K=K_hw(cams[i]['K'],use_rgb_hw,hw);T=np.array(cams[i]['c2w'])
        dynamic_ids=[lid for (c,lid),j in lookup.items() if c==clip and not static(nodes[j]['object'])]
        mask=(conf0>=2)&~np.isin(ins,dynamic_ids)
        x,v,u=backproject(D,K,T,mask=mask,step=8);co=im[v,u,::-1];w=conf0[v,u].astype(float)
        st=clouds.setdefault(clip,dict(x=[],rgb=[],w=[],since=0));st['x'].append(x);st['rgb'].append(co);st['w'].append(w);st['since']+=1
        if st['since']>=50 or i==lastf[clip]:flush(clip,i==lastf[clip])

        ref=None
        for lay in ['depth_laser','depth_mesh','depth_lidar']:
            p=frame(d,lay,i)
            if p.exists():ref=resize(rd(p),hw).astype(np.float32)*meta['depth_scale'];break
        if ref is not None and f%5==0:
            m=(D>.2)&(ref>.2)&(ref<(4 if ds in ['ca1m','scannetpp'] else 100))&(conf0>=2)
            if m.sum()>30:depthrat[clip].append(float(np.median(D[m]/ref[m])))
        ids=np.unique(ins)
        hsv=None
        for lid in ids:
            j=lookup.get((clip,int(lid)))
            if not lid or j is None:continue
            ft=feats[j];ft['observed_frames'].append(i);o=nodes[j]['object'];isstatic=static(o)

            if isstatic and ft['n_train_points']>0 and f%15!=0:continue
            m=(ins==lid)&(conf0>=2)
            xx,vy,ux=backproject(D,K,T,mask=m,step=4)
            if len(xx)>0:
                xx=xx[::max(1,len(xx)//2000)][:2000]
                if isstatic:
                    pts[j].append(xx)
                    if sum(len(p) for p in pts[j])>16000:pts[j]=[np.concatenate(pts[j])[::2]]
                else:
                    box=fitbox(xx)
                    if box:box['f']=i;ft['dynamic_boxes'].append(box)
                ft['n_train_points']+=len(xx)
            if hsv is None:hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
            pix=hsv[:,:,0][ins==lid]
            if len(pix):
                h=np.histogram(pix[::max(1,len(pix)//2000)],bins=18,range=(0,180))[0].astype(float)+.01
                hists[j].append(h/h.sum())
        counts[clip]+=1
        if i%500==0:print(ds,seq,'features',i,'/',len(rows),flush=True)
    for j,n in enumerate(nodes):
        o=n['object'];ft=feats[j];key=gtkey(ds,n);ft['gt_key']=key
        if key:ft['box']=getbox(o)
        elif o.get('kind')=='unresolved_region':ft['box']=None
        elif pts[j]:ft['box']=fitbox(np.concatenate(pts[j]))
        elif ft['dynamic_boxes']:ft['box']=ft['dynamic_boxes'][len(ft['dynamic_boxes'])//2]
        if hists[j]:
            h=np.mean(hists[j],axis=0);ft['hist']=(h/h.sum()).tolist()
        ft['confidence']=float(max(.1,(o.get('inst_conf_mean') or o.get('conf') or 1)))*max(1,len(ft['observed_frames']))**.5
        ft['observed_frames']=sorted(set(ft['observed_frames']))

        ft['input_box']=getbox(o)
    allx=[];allrgb=[];allw=[];clipclouds=[]
    for p in sorted((d/'_work/clouds').glob('*.npz')):
        z=np.load(p);allx.append(z['xyz']);allrgb.append(z['rgb']);allw.append(z['weight']);clipclouds.append(dict(clip=p.stem,path=str(p),n_points=len(z['xyz'])))
    x=np.concatenate(allx);rgb=np.concatenate(allrgb);w=np.concatenate(allw)
    baseline=d/'points_clip_concat.npz'
    if not baseline.exists():np.savez_compressed(baseline,xyz=x,rgb=rgb,weight=w)
    x,w,rgb=voxel(x,vox,w,rgb)
    target=d/'points_static.npz'
    if not target.exists():np.savez_compressed(target,xyz=x,rgb=rgb,weight=w)
    out=dict(features=feats,clipclouds=clipclouds,voxel_m=vox,n_points_before=sum(x['n_points'] for x in clipclouds),n_points_after=len(x),
             depth_scale_by_clip={k:arrstats(v) for k,v in depthrat.items()},training_frames_by_clip=dict(counts),
             holdout_frames_excluded=[r['f'] for r in rows if r['holdout']],geometry_source='只用非留出帧conf>=2深度，动态mask剔除；不引用源points_static')
    dump(cache,out);return out
def association(ds,nodes,features,cams):
    parent=list(range(len(nodes)));members={i:{i} for i in range(len(nodes))};edges=[]
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b,e):
        a,b=find(a),find(b)
        if a==b:return False

        aa={nodes[j]['clip'] for j in members[a]};bb={nodes[j]['clip'] for j in members[b]}
        if (aa&bb)-{'_gap'}:return False

        for j in members[a]:
            if nodes[j]['clip']!='_gap':continue
            for k in members[b]:
                if nodes[k]['clip']=='_gap' and set(features[j]['observed_frames'])&set(features[k]['observed_frames']):return False
        if len(members[a])<len(members[b]):a,b=b,a
        parent[b]=a;members[a]|=members.pop(b);edges.append(e);return True
    groups=collections.defaultdict(list)
    for j,f in enumerate(features):
        if f['gt_key']:groups[f['gt_key']].append(j)
    for key,inds in groups.items():
        for j in inds[1:]:union(inds[0],j,dict(a=nodes[inds[0]]['key'],b=nodes[j]['key'],method='official_identity',src_id=key))

    cats=collections.defaultdict(list)
    for j,f in enumerate(features):
        if not f['gt_key'] and f['box'] and f['observed_frames']:cats[nodes[j]['object'].get('cls','object')].append(j)
    candidates=[]
    for cls,inds in cats.items():
        for ai,a in enumerate(inds):
            fa=features[a];oa=nodes[a]['object']
            for b in inds[ai+1:]:
                if nodes[a]['clip']==nodes[b]['clip'] and nodes[a]['clip']!='_gap':continue
                fb=features[b];ob=nodes[b]['object']
                if static(oa)!=static(ob):continue

                af,bf=fa['observed_frames'],fb['observed_frames']
                dist=float(np.linalg.norm(np.array(fa['box']['center'])-fb['box']['center']))
                diag=min(np.linalg.norm(fa['box']['size']),np.linalg.norm(fb['box']['size']))
                if static(oa) and dist>max(1.,diag):continue
                hista,histb=fa['hist'],fb['hist']
                sim=float(np.sqrt(np.array(hista)*histb).sum()) if hista and histb else 0.
                iou=obb_iou(fa['box'],fb['box'])
                if static(oa):ok=iou>=.2 and sim>=.72 and dist<=max(.4,.65*diag)
                else:
                    ta=[cams[x]['t'] for x in [af[0],af[-1]]];tb=[cams[x]['t'] for x in [bf[0],bf[-1]]]
                    dt=max(0,max(ta[0],tb[0])-min(ta[1],tb[1]))

                    ba=fa['dynamic_boxes'];bb=fb['dynamic_boxes']
                    if ba and bb:
                        if ta[1]<=tb[0]:p,q=ba[-1],bb[0]
                        elif tb[1]<=ta[0]:p,q=bb[-1],ba[0]
                        else:continue
                        dist=float(np.linalg.norm(np.array(p['center'])-q['center']))
                    ok=dt<=.6 and dist<=max(.8,dt*(4 if cls in ['person','pedestrian'] else 15)) and sim>=.8
                if ok:candidates.append((iou+.3*sim,a,b,dict(a=nodes[a]['key'],b=nodes[b]['key'],method='train_3D_class_HSV',cls=cls,iou3d=iou,hist_similarity=sim,center_distance_m=dist)))
    for _,a,b,e in sorted(candidates,reverse=True,key=lambda v:v[0]):union(a,b,e)
    grouped=collections.defaultdict(list)
    for i in range(len(nodes)):grouped[find(i)].append(i)
    return list(grouped.values()),edges
def weighted_box(boxes,weights):
    if len(boxes)==1:return copy.deepcopy(boxes[0])
    ref=boxes[int(np.argmax(weights))];R=np.array(ref['R']);lo=[];hi=[]
    for b in boxes:
        c=corners(b)@R;lo.append(c.min(0));hi.append(c.max(0))
    w=np.array(weights);w=w/w.sum();lo=np.average(lo,axis=0,weights=w);hi=np.average(hi,axis=0,weights=w)
    return dict(f=-1,center=(R@((lo+hi)/2)).tolist(),size=np.maximum(hi-lo,.01).tolist(),R=R.tolist())
def globalize_object(o,node,newid):
    o=copy.deepcopy(o);fm=src_frame_map(node);o['id']=newid
    for k in ['frames']:
        if isinstance(o.get(k),list):o[k]=sorted({fm[int(f)] for f in o[k] if int(f) in fm})
    if isinstance(o.get('inst_conf'),list):
        o['inst_conf']=[[fm[int(x[0])],*x[1:]] for x in o['inst_conf'] if int(x[0]) in fm]
    if o.get('track'):
        for b in o['track']:
            if b.get('f',-1)>=0:b['f']=fm[int(b['f'])]
    return o
def phase_joint(ds,seq,featdata):
    d=folder(ds,seq)
    if (d/'JOINT_DONE.json').exists():return
    nodes=effective_nodes(d);features=featdata['features'];rows=load(d/'frame_index.json');cams=load(d/'cameras.json')
    grouped,edges=association(ds,nodes,features,cams);idmap={};objects=[];disp=[]
    for gid,inds in enumerate(grouped,1):
        assert gid<65535
        for j in inds:idmap[nodes[j]['key']]=gid
        best=max(inds,key=lambda j:features[j]['confidence'])
        o=globalize_object(nodes[best]['object'],nodes[best],gid)
        o['merged_sources']=[dict(clip=nodes[j]['clip'],id=nodes[j]['local_id'],key=nodes[j]['key']) for j in inds]
        o['inst_conf']=sorted([x for j in inds for x in globalize_object(nodes[j]['object'],nodes[j],gid).get('inst_conf',[])],key=lambda x:x[0])
        o['frames']=sorted(set(f for j in inds for f in globalize_object(nodes[j]['object'],nodes[j],gid).get('frames',features[j]['observed_frames'])))
        o['n_frames']=len(o['frames'])
        boxes=[features[j]['box'] for j in inds if features[j]['box']];weights=[features[j]['confidence'] for j in inds if features[j]['box']]
        isgt=any(features[j]['gt_key'] for j in inds)
        if static(o):
            box=weighted_box(boxes,weights) if boxes else None
            o['track']=[dict(box,f=-1)] if box else []
        elif isgt:
            tr={}
            for j in inds:
                for b in globalize_object(nodes[j]['object'],nodes[j],gid).get('track',[]):tr[b['f']]=b
            o['track']=[tr[f] for f in sorted(tr)]
        else:
            tr={b['f']:copy.deepcopy(b) for j in inds for b in features[j]['dynamic_boxes']}
            if tr:
                size=np.median([b['size'] for b in tr.values()],axis=0).tolist()
                for b in tr.values():b['size']=size

                keys=sorted(tr)
                for f in o['frames']:
                    if f in tr:continue
                    pos=np.searchsorted(keys,f)
                    if 0<pos<len(keys) and cams[keys[pos]]['t']-cams[keys[pos-1]]['t']<=.6:
                        a,b=keys[pos-1],keys[pos];alpha=(cams[f]['t']-cams[a]['t'])/max(cams[b]['t']-cams[a]['t'],1e-6)
                        bb=copy.deepcopy(tr[a]);bb['f']=f;bb['center']=((1-alpha)*np.array(tr[a]['center'])+alpha*np.array(tr[b]['center'])).tolist();bb['interpolated_from_training_frames']=[a,b];tr[f]=bb
            o['track']=[tr[f] for f in sorted(tr)]
        o['joint_fit']=dict(confidence_weighted=True,n_source_nodes=len(inds),depth_fit_uses_holdout=False,gt_identity=isgt)
        if len(boxes)>1 and static(o):
            centers=np.array([b['center'] for b in boxes]);sizes=np.array([b['size'] for b in boxes])
            disp.append(dict(id=gid,n=len(boxes),center_rms_before_m=float(np.sqrt(np.mean(np.sum((centers-centers.mean(0))**2,axis=1)))),
                             size_cv_before=float(np.mean(sizes.std(0)/np.maximum(sizes.mean(0),.01))),center_rms_after_m=0.,size_cv_after=0.,
                             note='after=每个关联组只发布一个框；不是对独立GT准确度提升的声明'))
        objects.append(o)

    node_lookup={n['key']:n for n in nodes};conf_lut={}
    for n in nodes:
        per=collections.defaultdict(dict)
        for x in n['object'].get('inst_conf',[]):
            if len(x)>1:per[int(x[0])][int(n['local_id'])]=int(x[1])
        for f,val in per.items():conf_lut.setdefault((n['clip'],f),{}).update(val)
    for i,r in enumerate(rows):
        src=frame(d,'_inst_local',i);a=rd(src);maxid=int(a.max());lut=np.zeros(maxid+1,np.uint16)
        for lid in np.unique(a):
            if lid:lut[lid]=idmap.get(r['source_clip']+':'+str(lid),0)
        out=lut[a]
        if np.array_equal(a,out):link(src,frame(d,'inst',i))
        else:png(frame(d,'inst',i),out)
        cfpath=frame(d,'_inst_conf_local',i)
        if cfpath.exists():
            cf=np.minimum(rd(cfpath),3).astype(np.uint8);cf[out==0]=0
            for lid in np.unique(a):
                no=node_lookup.get(r['source_clip']+':'+str(lid))
                if no and no['object'].get('kind')=='unresolved_region':cf[a==lid]=1
            png(frame(d,'inst_conf',i),cf)
        else:
            cl=np.ones(maxid+1,np.uint8);cl[0]=0
            for lid,v in conf_lut.get((r['source_clip'],r['source_frame']),{}).items():
                if lid<=maxid:cl[lid]=min(3,max(1,v))
            cf=cl[a];cf[out==0]=0;png(frame(d,'inst_conf',i),cf)
        if i%1000==0:print(ds,seq,'remap',i,'/',len(rows),flush=True)
    dump(d/'objects.json',objects);dump(d/'id_map.json',idmap);dump(d/'association_edges.json',edges)

    human_refs=[]
    for c in clips(ds,seq):
        for name in ['humans.json','humans_pose.json','humans_pose_v2_tc_v17.json','humans_tc_v17b.json']:
            if (c/name).exists():
                fm=next((n['frame_map'] for n in nodes if n['clip']==c.name),{})
                human_refs.append(dict(clip=c.name,layer=name,path=os.path.relpath(c/name,d),frame_map=fm,
                                       id_map={str(n['local_id']):idmap[n['key']] for n in nodes if n['clip']==c.name}))
    humanobjects=[dict(id=o['id'],cls=o.get('cls'),track=o['track'],source='official_box' if o['joint_fit']['gt_identity'] else 'pseudo_train_only_box',pose_available=any(ref['clip'] in [s['clip'] for s in o['merged_sources']] for ref in human_refs)) for o in objects if o.get('cls') in ['person','pedestrian','human'] or o.get('kind')=='human']
    dump(d/'humans.json',dict(version='full-pilot-human-references-v19',persons=humanobjects,source_layers=human_refs,
                             note='检测/骨架直接复用已有层，含global frame/id映射；无源姿态的片段只有检测框，不虚构SMPL'))
    pre=[x['center_rms_before_m'] for x in disp];sz=[x['size_cv_before'] for x in disp]
    matched=[g for g in grouped if len(g)>1];duplicate_before=sum(len(g) for g in matched)

    join=dict(n_source_object_ids=len(nodes),n_global_object_ids=len(objects),n_merged_groups=len(matched),
              same_physical_object_ids_before=duplicate_before,same_physical_object_ids_after=len(matched),
              id_fragment_boundaries_before=sum(len(g)-1 for g in matched),id_fragment_boundaries_after=0,
              official_identity_merges=sum(e['method']=='official_identity' for e in edges),
              fitted_geometry_appearance_merges=sum(e['method']!='official_identity' for e in edges),
              switches_note='跨clip同一关联组的命名空间重置次数；拟合物体无人工身份GT，不能解释为真实IDSW准确率')
    report=dict(dataset=ds,sequence=seq,pose=dict(source=load(d/'meta.json')['gt_sources'].get('cameras','official GT'),
                transformed=False,clip_to_full='所有输入在共同官方世界系；仅恢复绝对时间，不重估GT',nuscenes_zfix_reapplied=False),
                association=join,box_dispersion=dict(per_group=disp,center_rms_before_m=arrstats(pre),size_cv_before=arrstats(sz),
                center_rms_after_m=0.,size_cv_after=0.,weights='sqrt(训练可见帧数) * 实例置信度；同一组参考轴下加权框界'),
                depth=dict(scale_bias_applied=False,reason='这些数据均有米制传感器GT锚；不缩放GT深度。报告逐clip训练像素深度/GT比值检查，不宣称伪深度无误差',
                train_scale_ratio_by_clip=featdata['depth_scale_by_clip']),
                fusion=dict(n_points_clip_concat=featdata['n_points_before'],n_points_full=featdata['n_points_after'],voxel_m=featdata['voxel_m'],
                holdout_frames=featdata['holdout_frames_excluded'],train_counts=featdata['training_frames_by_clip'],modeling_read_holdout_depth=False,
                source_points_static_used=False))
    dump(d/'joint_report.json',report);dump(d/'JOINT_DONE.json',dict(time=time.time(),n_objects=len(objects),n_frames=len(rows)))
    print('JOINT_DONE',ds,seq,join,flush=True)
def run(ds,seq):
    d=folder(ds,seq)
    while not (d/'PREPARED.json').exists():time.sleep(30)
    if ds=='oxspires':
        while not (d/'GAPS_DONE.json').exists():time.sleep(30)
    if (d/'JOINT_DONE.json').exists():return
    logevent(d,'joint_start');features=phase_features(ds,seq);phase_joint(ds,seq,features);logevent(d,'joint_done')
if __name__=='__main__':
    limits(12)
    for ds,seq in PICKS:
        if len(sys.argv)>1 and ds not in sys.argv[1:]:continue
        run(ds,seq)

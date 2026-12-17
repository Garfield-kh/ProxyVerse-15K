#!/usr/bin/env python3
"""bare_lib.py (r21): sky-through ratio inside the projected tree crown. Per tree, up to 6 frames at 8-40 m from the camera; fraction of pixels inside the projected crown box that are closer to the sky colour. Sky colour = median of the brightest 30% in the top 15% rows of the image."""
import json,math,os
import numpy as np,cv2
PP=(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/physai_pilot')
class Seg:
    def __init__(s,K,scene):
        s.K=K; s.C=json.load(open(f'{PP}/aspect169/{K}/cams169.json')); s.F=scene['frames']; s.W,s.H=s.C['width'],s.C['height']; s.cache={}; s.cam=[np.asarray(f['c2w'],float) for f in s.F]
    def img(s,i):
        if i not in s.cache:
            p=f'{PP}/_staging/{s.K}/materials/frames_all/{i:05d}.jpg'; im=cv2.imread(p)
            if im is None: s.cache[i]=None
            else:
                im=cv2.resize(im,(s.W,s.H)); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32); t=g[:s.H*15//100]; th=np.percentile(t,70); sky=float(np.median(t[t>=th])); s.cache[i]=(g,sky)
        return s.cache[i]
    def through(s,c,r,hz,nmax=6):
        """c crown centre (world frame), r horizontal radius, hz half height. Returns (median sky-through ratio, frame count)"""
        c=np.asarray(c,float); idx=[]
        for i,M in enumerate(s.cam):
            d=M[:3,:3].T@(c-M[:3,3])
            if 8<d[2]<40: idx.append((i,d))
        if not idx: return None,0
        idx=idx[::max(1,len(idx)//nmax)][:nmax]; v=[]
        for i,d in idx:
            I=s.img(i)
            if I is None: continue
            g,sky=I; K=np.asarray(s.C['frames'][i]['K'],float); u=K[0,0]*d[0]/d[2]+K[0,2]; w=K[1,1]*d[1]/d[2]+K[1,2]; ru=K[0,0]*r/d[2]*.8; rv=K[1,1]*hz/d[2]*.8
            x0,x1,y0,y1=int(u-ru),int(u+ru),int(w-rv),int(w+rv)
            if x0<0 or y0<0 or x1>=s.W or y1>=s.H or x1-x0<8 or y1-y0<8: continue
            v.append(float((g[y0:y1,x0:x1]>sky*.8).mean()))
        return (float(np.median(v)) if v else None),len(v)

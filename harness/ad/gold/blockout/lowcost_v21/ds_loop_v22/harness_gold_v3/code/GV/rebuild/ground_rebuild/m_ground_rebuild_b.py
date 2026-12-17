#!/usr/bin/env python3
"""Independent map-constrained ground rebuild B. CPU only, deterministic.

CLI dependencies: numpy, scipy, shapely >=2.1. No repository/cluster imports.
Camera buffer is 80 m. XY partitions cover it exactly; a 4 m internal mesh
never quantizes the map outline. Curb runs remain single simple strip entities
(the renderer only supports one poly per stuff object); see NOTES for this
explicit exception to the all-triangle surface representation.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt, gaussian_filter, minimum_filter, map_coordinates
import shapely
from shapely.geometry import Polygon, LineString, Point, box, shape
from shapely.ops import unary_union, split

MODULE = 'm_ground_rebuild_b'
GROUND = {'road','sidewalk','terrain','curb','ground','grass','drivable_area','walkway','parking','carpark','path','lane'}
BUFFER_M = 80.
OVERLAYS = {'crosswalk','marking','ped_crossing','lane_marking'}
BASE = GROUND - {'curb'}

def poly3(o):
    p = o.get('poly', [])
    return np.asarray(json.loads(p) if isinstance(p, str) else p, float)

def is_ground(o):
    return o.get('kind') == 'stuff' and 'poly' in o and o.get('category') in GROUND

def polygons(g):
    if g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g]
    return [p for c in getattr(g, 'geoms', []) for p in polygons(c)]

def clean(g):
    return unary_union(polygons(shapely.make_valid(g)))

def geom(o):
    p = poly3(o)
    return clean(Polygon(p[:,:2])) if len(p) >= 3 else Polygon()

def region_for(scene):
    xy = np.asarray([[f['c2w'][0][3], f['c2w'][1][3]] for f in scene['frames']],float)
    if not len(xy):
        raise ValueError('No camera path: refusing to guess a working region')
    return shapely.set_precision((LineString(xy) if len(xy)>1 else Point(xy[0])).buffer(BUFFER_M,quad_segs=32),1e-6)

def map_regions(mapping, region):
    regs = mapping.get('regions', {})
    def get(name):
        v = regs.get(name)
        return shapely.set_precision(clean(shape(v)).simplify(0.,preserve_topology=True),1e-6).intersection(region) if v else Polygon()
    road = get('drivable_area')
    sidewalk = get('walkway').difference(road)
    return road, sidewalk, region.difference(unary_union([road,sidewalk]))

class Field:
    """Robust per-class continuous height fields from semantic LiDAR.

    0.75 m bins use p20; elevated ghost bins (>1.5 m above local low)
    are rejected before nearest-filled Gaussian smoothing. All interpolation
    queries are bilinear and share one grid, eliminating cell-edge jumps.
    """
    def __init__(self, xyz, sem, names, region):
        good = np.isin(sem,[i for i,n in enumerate(names) if n in ('road','sidewalk','terrain','ground')]) & np.isfinite(xyz).all(1)
        X = np.asarray(xyz[good],float); S = sem[good]
        if len(X)<10:
            raise ValueError('Insufficient semantic ground LiDAR')
        self.Xraw=X.copy(); self.kraw=cKDTree(self.Xraw[:,:2]);self.reference_ready=False
        self.names = list(names); self.region = region; self.res=.75
        x0,y0,x1,y1=region.buffer(25).bounds
        self.origin=np.floor([x0,y0]); self.nx=int(np.ceil((x1-self.origin[0])/self.res))+1; self.ny=int(np.ceil((y1-self.origin[1])/self.res))+1
        ij=np.floor((X[:,:2]-self.origin)/self.res).astype(int)
        keep=(ij[:,0]>=0)&(ij[:,1]>=0)&(ij[:,0]<self.nx)&(ij[:,1]<self.ny)
        X=X[keep]; S=S[keep]; ij=ij[keep]; ids=ij[:,1]*self.nx+ij[:,0]
        def grid(mask):
            a=np.full(self.nx*self.ny,np.nan); order=np.argsort(ids[mask],kind='stable'); ii=ids[mask][order]; zz=X[mask,2][order]
            starts=np.r_[0,np.flatnonzero(np.diff(ii))+1]; ends=np.r_[starts[1:],len(ii)]
            for b,e in zip(starts,ends):
                if e>b: a[ii[b]]=np.percentile(zz[b:e],20)
            return a.reshape(self.ny,self.nx)
        raw=grid(np.ones(len(X),bool)); known=np.isfinite(raw)
        if not known.any(): raise ValueError('No local ground points')
        low=minimum_filter(np.where(known,raw,np.inf),size=41,mode='nearest')
        reject=known&(raw>low+1.5); raw[reject]=np.nan
        self.grids={}; self.conf={}; self.ghost_bins=int(reject.sum())
        for name in ('all','road','sidewalk','terrain'):
            a=raw.copy() if name=='all' else grid(S==self.names.index(name)) if name in self.names else np.full_like(raw,np.nan)
            a[np.isfinite(a)&(a>low+1.5)]=np.nan
            valid=np.isfinite(a)
            if valid.sum()<4: a=raw.copy(); valid=np.isfinite(a)
            d,nn=distance_transform_edt(~valid,return_indices=True)
            a=a[tuple(nn)]; self.conf[name]=d*self.res
            self.grids[name]=gaussian_filter(a,1.5,mode='nearest')
        self.road=None;self.walk=None
    def prepare_reference(self):
        if self.reference_ready:return
        # EXACT ghost policy from m_ground_z.LG, independent of rebuild field.
        keep=np.ones(len(self.Xraw),bool)
        for st in range(0,len(self.Xraw),20000):
            nb=self.kraw.query_ball_point(self.Xraw[st:st+20000,:2],2.)
            for j,ix in enumerate(nb):
                if len(ix)>=5 and self.Xraw[st+j,2]-np.percentile(self.Xraw[ix,2],5)>1.5:
                    keep[st+j]=False
        self.X=self.Xraw[keep];self.kd=cKDTree(self.X[:,:2]);self.reference_ready=True
    def ground_z(self,xy):
        ix=self.kraw.query_ball_point(np.asarray(xy)[:2],2.)
        return np.percentile(self.Xraw[ix,2],10) if len(ix)>=10 else np.nan
    def sample(self,xy,name='all'):
        xy=np.atleast_2d(xy); q=(xy-self.origin)/self.res-.5
        return map_coordinates(self.grids[name],[q[:,1],q[:,0]],order=1,mode='nearest')
    def z(self,xy,cat):
        xy=np.atleast_2d(xy); road=self.sample(xy,'road')
        if cat in ('road',)+tuple(OVERLAYS): return road
        walk=self.sample(xy,'sidewalk')
        if self.road is not None and not self.road.is_empty:
            d=shapely.distance(shapely.points(xy),self.road)
            # A genuine raised sidewalk may stand up to 25 cm over the road.
            walk=walk+(np.clip(walk-road,0,.25)-(walk-road))*np.clip(1-d/4,0,1)
        if cat in ('sidewalk','curb'): return walk
        z=self.sample(xy,'terrain')
        if self.walk is not None and not self.walk.is_empty:
            d=shapely.distance(shapely.points(xy),self.walk); z=walk+np.clip(z-walk,-.30*d,.30*d)
        if self.road is not None and not self.road.is_empty:
            d=shapely.distance(shapely.points(xy),self.road); z=road+np.clip(z-road,-.30*d,.20+.30*d)
        return z
    def reference(self,xy,zcur):
        # Adapted from code/modules/m_ground_z.py LG.z (same thresholds).
        self.prepare_reference()
        out=np.full(len(xy),np.nan); tol=np.full(len(xy),np.nan)
        for r,f in ((2.,1.),(6.,2.),(15.,4.)):
            m=np.flatnonzero(np.isnan(out))
            if not len(m): break
            nb=self.kd.query_ball_point(np.asarray(xy)[m],r)
            for i,idx in zip(m,nb):
                if len(idx)<10: continue
                zz=self.X[idx,2]; p10,p90=np.percentile(zz,[10,90])
                if p90-p10>.5+.1*r: out[i]=np.inf; continue
                if np.sum(np.abs(zz-zcur[i])<.5)>2: out[i]=zcur[i]; tol[i]=.5; continue
                if r>2 and p10<zcur[i]: out[i]=np.inf; continue
                if p10>zcur[i]+.5:
                    ix=self.kd.query_ball_point(xy[i],15.)
                    if len(ix)>=10 and p10-np.percentile(self.X[ix,2],2)>3: out[i]=np.inf; continue
                    if r>2:
                        ix=self.kd.query_ball_point(xy[i],30.)
                        if len(ix)>=10 and p10-np.percentile(self.X[ix,2],2)>3: out[i]=np.inf; continue
                out[i]=p10;tol[i]=.5*f
        out[~np.isfinite(out)]=np.nan
        return out,tol

# Source: code/modules/_w1_ground.py renderer-identical earclip, copied standalone.
def earclip(xy):
    """returns (tris, fan_fallback) exactly as common/scripts/gpu_render.py _earclip triangulates a slab cap."""
    n = len(xy)
    if n == 3:
        return [(0, 1, 2)], False
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    tris = []; guard = 0; fb = False

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1; m = len(idx); ok = False
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = xy[i0], xy[i1], xy[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            inside = False
            if len(idx)>16:
                jj=np.asarray([j for j in idx if j not in (i0,i1,i2)])
                pts=xy[jj]
                ca=(b[0]-a[0])*(pts[:,1]-a[1])-(b[1]-a[1])*(pts[:,0]-a[0])
                cb=(c[0]-b[0])*(pts[:,1]-b[1])-(c[1]-b[1])*(pts[:,0]-b[0])
                cc=(a[0]-c[0])*(pts[:,1]-c[1])-(a[1]-c[1])*(pts[:,0]-c[0])
                inside=bool(np.any((ca>=0)&(cb>=0)&(cc>=0)))
            else:
                for j in idx:
                    if j in (i0,i1,i2): continue
                    p=xy[j]
                    if cross(a,b,p)>=0 and cross(b,c,p)>=0 and cross(c,a,p)>=0:
                        inside=True;break
            if inside:
                continue
            tris.append((i0, i1, i2)); idx.pop(k); ok = True; break
        if not ok:
            fb = True; tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]; idx = idx[:3]; break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris, fb


def tri_z(P, tris, xy):
    """z of the ear-clipped slab at xy (nan outside)."""
    z = np.full(len(xy), np.nan)
    for a, b, c in tris:
        A, B, C = P[a], P[b], P[c]
        v0 = B[:2] - A[:2]; v1 = C[:2] - A[:2]; den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-12:
            continue
        d = xy - A[:2]
        u = (d[:, 0] * v1[1] - v1[0] * d[:, 1]) / den; v = (v0[0] * d[:, 1] - d[:, 0] * v0[1]) / den
        m = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & np.isnan(z)
        z[m] = A[2] + u[m] * (B[2] - A[2]) + v[m] * (C[2] - A[2])
    return z


def triangles(g, cell=4.):
    """Exact constrained triangles; grid cuts only affect interior mesh edges."""
    if g.is_empty: return
    x0,y0,x1,y1=g.bounds
    for ix in range(math.floor(x0/cell),math.ceil(x1/cell)):
        for iy in range(math.floor(y0/cell),math.ceil(y1/cell)):
            q=g.intersection(box(ix*cell,iy*cell,(ix+1)*cell,(iy+1)*cell))
            for p in polygons(q):
                if p.area < 1e-10: continue
                for t in shapely.constrained_delaunay_triangles(p).geoms:
                    if t.area > 1e-10: yield np.asarray(t.exterior.coords)[:-1,:2]

def defect_geometry(P,cat):
    # Thresholds copied from code/modules/m_ground_tri.py classify.
    pg=Polygon(P[:,:2])
    if not pg.is_valid or pg.area<1e-10: return 'invalid'
    ts,fb=earclip(P[:,:2])
    if fb and pg.convex_hull.area>pg.area*1.001+1e-3: return 'fan_fallback'
    if cat=='terrain' and len(P)>=8 and np.ptp(P[:,2])>=.3 and ts:
        t=P[np.asarray(ts)]; n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); le=np.linalg.norm(n,axis=1); n/=np.maximum(le[:,None],1e-12); n*=np.sign(n[:,2:3]+1e-12)
        edges=np.max([np.linalg.norm(t[:,1]-t[:,0],axis=1),np.linalg.norm(t[:,2]-t[:,1],axis=1),np.linalg.norm(t[:,0]-t[:,2],axis=1)],axis=0)
        m=(edges>=6)&(le/2>1e-4)
        if m.sum()>=3:
            avg=n[m].mean(0);avg/=np.linalg.norm(avg)
            if np.degrees(np.arccos(np.clip(n[m]@avg,-1,1))).max()>2: return 'sliver_fan'
    return None

class Surface:
    def __init__(self,objects):
        self.objects=[]; self.P=[]; self.geos=[]
        for o in objects:
            if is_ground(o) and o.get('category')!='curb' and not o.get('height'):
                p=poly3(o)
                if len(p)<3:continue
                g=geom(o)
                if g.is_empty:continue
                self.objects.append(o);self.P.append(p);self.geos.append(g)
        self.tree=shapely.STRtree(self.geos)
    def z(self,xy):
        xy=np.atleast_2d(xy);out=np.full(len(xy),np.nan)
        pairs=self.tree.query(shapely.points(xy),predicate='intersects')
        if not len(pairs[0]):return out
        for i in np.unique(pairs[1]):
            j=pairs[0,pairs[1]==i]; p=self.P[i];z=tri_z(p,earclip(p[:,:2])[0],xy[j]);current=out[j]
            out[j]=np.fmax(current,z)
        return out

def detect(scene, mapping, lidar=None, region=None):
    """Pure map/geometry detector: terrain/walk inside road or road outside map.

    Scene identifiers and coordinates are never used. One hit per offending
    ground cap, with XY and disagreement area in square metres.
    """
    region=region_for(scene) if region is None else region
    road,walk,_=map_regions(mapping,region);hits=[]
    for o in scene['objects']:
        if not is_ground(o) or o.get('category')=='curb':continue
        g=geom(o)
        if not g.intersects(region):continue
        q=g.intersection(region);c=o.get('category')
        if q.area<=1e-8:continue
        bad=q.intersection(road) if c in ('terrain','sidewalk','ground','grass','walkway') else q.difference(road) if c in ('road','drivable_area') else Polygon()
        if bad.area>.05:
            h=dict(id=o['id'],kind='MAP_GROUND_CLASS',category=c,xy=list(bad.representative_point().coords)[0],measure=round(bad.area,5));hits.append(h)
        else:
            p=poly3(o);k=defect_geometry(p,c)
            if k:hits.append(dict(id=o['id'],kind=k,xy=p[:,:2].mean(0).tolist(),measure=len(p)))
    return hits

def edge_poke(scene,region):
    # Same policy as m_edge_poke.py; restrict actual overlap to working region.
    street={'road','sidewalk','curb','parking','carpark','lane','drivable_area','crosswalk','ped_crossing','walkway','path'}
    oo=[o for o in scene['objects'] if is_ground(o) or (o.get('kind')=='stuff' and o.get('category') in ('crosswalk','ped_crossing') and 'poly' in o)]
    oo=[o for o in oo if not o.get('height') and len(poly3(o))>=3]
    gg=[geom(o) for o in oo];tt=shapely.STRtree(gg);cache={};hits=[]
    for b,o in enumerate(oo):
        if o['category'] not in street or not gg[b].intersects(region):continue
        for a in tt.query(gg[b],predicate='intersects'):
            if a==b or oo[a]['category'] in street:continue
            ov=gg[a].intersection(gg[b]).intersection(region)
            if ov.area<.05:continue
            x0,y0,x1,y1=ov.bounds;xx,yy=np.meshgrid(np.arange(x0+.25,x1,.5),np.arange(y0+.25,y1,.5));xy=np.c_[xx.ravel(),yy.ravel()]
            if not len(xy):xy=np.array(ov.representative_point().coords)
            xy=xy[shapely.contains_xy(ov,xy[:,0],xy[:,1])]
            if not len(xy):continue
            for i in (a,b):
                if i not in cache:
                    p=poly3(oo[i]);cache[i]=(p,earclip(p[:,:2])[0])
            za=tri_z(*cache[a],xy);zb=tri_z(*cache[b],xy);bad=np.isfinite(za)&np.isfinite(zb)&(za>zb+.03)
            if bad.any():hits.append(dict(a=oo[a]['id'],b=o['id'],dz=float(np.max((za-zb)[bad]))))
    return len({h['a'] for h in hits}),hits

def selfcheck(scene,mapping,field,region):
    counts={'D42_D74':0,'D45':0,'D46':0,'EDGE_POKE':0,'visible_terrain_sidewalk_inside_drivable':0}
    details={k:[] for k in counts};rows=[]
    road,_,_=map_regions(mapping,region)
    for o in scene['objects']:
        if not (is_ground(o) or (o.get('kind')=='stuff' and o.get('category') in OVERLAYS and 'poly' in o)):continue
        P=poly3(o)
        if len(P)<3:continue
        g=geom(o)
        if not g.intersects(region) or g.intersection(region).area<=1e-8:continue
        c=o.get('category');k=defect_geometry(P,c)
        if k:counts['D42_D74']+=1;details['D42_D74'].append({'id':o['id'],'kind':k})
        inside=shapely.intersects(shapely.points(P[:,:2]),region)
        if not o.get('height') and c not in OVERLAYS:
            rows.append((o,P,inside))
        if c in ('terrain','sidewalk','ground','grass','walkway'):
            a=g.intersection(road).area
            if a>.05:counts['visible_terrain_sidewalk_inside_drivable']+=1;details['visible_terrain_sidewalk_inside_drivable'].append(dict(id=o['id'],area=a))
    if rows:
        PP=np.concatenate([p[m] for _,p,m in rows]);unique,inverse=np.unique(PP,axis=0,return_inverse=True);zl,tol=field.reference(unique[:,:2],unique[:,2]);d=np.abs(unique[:,2]-zl);bad=np.isfinite(d)&(d>tol);offset=0
        for o,p,m in rows:
            ids=inverse[offset:offset+int(m.sum())];offset+=int(m.sum())
            if bad[ids].any():counts['D45']+=1;details['D45'].append(dict(id=o['id'],max_dz=float(np.max(d[ids][bad[ids]]))))
    # D46 is measured per original SOURCE slab, exactly as
    # m_slab_thin.steep_ground_grouped; raw LiDAR p10 within 2 m confirms slopes.
    import re
    suffix=re.compile(r'(~t-?\d+_-?\d+(_\d+)?|_pc\d+(g\d+)?)+$')
    groups={}
    for o in scene['objects']:
        if not (is_ground(o) or (o.get('kind')=='stuff' and o.get('category') in OVERLAYS and 'poly' in o)):continue
        if o.get('category')=='curb' or o.get('height'):continue
        p=poly3(o)
        if len(p)<3 or geom(o).intersection(region).area<=1e-8:continue
        pid=suffix.sub('',str(o['id']))
        groups.setdefault(pid,[]).append(p)
    for pid,ps in groups.items():
        p=np.concatenate(ps)
        coef=np.linalg.lstsq(np.c_[p[:,:2],np.ones(len(p))],p[:,2],rcond=None)[0]
        slope=math.degrees(math.atan(np.linalg.norm(coef[:2])))
        if slope>35 and np.ptp(p[:,2])>1:
            lz=np.asarray([field.ground_z(xy) for xy in p[:,:2]])
            if not(np.isfinite(lz).all() and np.max(np.abs(lz-p[:,2]))<.5):
                counts['D46']+=1;details['D46'].append(dict(id=pid,slope=slope,rise=float(np.ptp(p[:,2]))))
    counts['EDGE_POKE'],details['EDGE_POKE']=edge_poke(scene,region)
    return dict(counts=counts,details=details)

def make_object(oid,cat,xy,z,thickness=.12,**extra):
    xy=np.asarray(xy);z=np.asarray(z)
    # Renderer earclip returns 3-vertex rings unchanged; orient new top caps up.
    a,b=xy[1]-xy[0],xy[2]-xy[0]
    if len(xy)==3 and a[0]*b[1]-a[1]*b[0]<0:
        xy=xy[[0,2,1]];z=z[[0,2,1]]
    return dict(id=oid,kind='stuff',category=cat,poly=np.c_[xy,z].tolist(),thickness=thickness,
                provenance=MODULE+': official-map partition; robust class-semantic LiDAR heightfield; constrained mesh',**extra)

def support_report(scene,surface,region):
    """Report contact at world primitive/track feet; never mutate solids."""
    rows=[]
    for o in scene['objects']:
        if o.get('kind') not in ('static','dynamic','human'):continue
        if o.get('category') in ('building','house','wall'):continue
        parts=o.get('parts') if o.get('kind')=='static' else None
        parts=parts or o.get('boxes',[])
        feet=[]
        for p in parts:
            if not all(k in p for k in ('center','size')):continue
            R=np.asarray(p.get('R',np.eye(3)),float);c=np.asarray(p['center'],float);sz=np.asarray(p['size'],float)
            z=c[2]-float(np.dot(np.abs(R[2]),sz/2))
            feet.append((c[0],c[1],z,p.get('frame',-1)))
        if not feet:continue
        if o.get('kind')=='static': feet=[min(feet,key=lambda a:a[2])]
        xy=np.asarray([v[:2] for v in feet]);inside=shapely.intersects(shapely.points(xy),region);z=surface.z(xy)
        bad=inside&np.isfinite(z)&(np.abs(np.asarray([f[2] for f in feet])-z)>.05)
        if bad.any():
            ds=np.asarray([f[2] for f in feet])-z
            rows.append(dict(id=o['id'],category=o.get('category'),n_frames=int(bad.sum()),max_float=float(max(0,np.nanmax(ds[bad]))),max_burial=float(max(0,-np.nanmin(ds[bad]))),samples=[dict(frame=feet[i][3],xy=xy[i].tolist(),foot_z=feet[i][2],ground_z=float(z[i])) for i in np.flatnonzero(bad)[:5]]))
    return rows

def rebuild(scene,mapping,field,region):
    road,walk,terrain=map_regions(mapping,region);field.road=road;field.walk=walk
    original_walk=walk
    oldsurface=Surface(scene['objects']);records=[];objs=[];seam_xy=[];seam_z=[];used={o.get('id') for o in scene['objects']};counter=0
    def newid(tag):
        nonlocal counter
        while True:
            v=f'{MODULE}_{tag}_{counter:06d}';counter+=1
            if v not in used:used.add(v);return v
    # Preserve uncut objects verbatim; crossing old caps are cut exactly at region.
    for o in scene['objects']:
        if not is_ground(o):
            if o.get('kind')=='stuff' and o.get('category') in OVERLAYS and 'poly' in o:
                p=poly3(o);inside=shapely.intersects(shapely.points(p[:,:2]),region)
                if inside.any():
                    q=p.copy();q[inside,2]=field.z(p[inside,:2],'road')+.020
                    n=dict(o,poly=q.tolist());objs.append(n);records.append(dict(id=o['id'],action='redrape',why='overlay vertices inside working region on new road +20mm'));continue
            objs.append(o);continue
        g=geom(o)
        if not g.intersects(region) or g.intersection(region).area<1e-10:objs.append(o);continue
        outside=g.difference(region)
        records.append(dict(id=o['id'],action='replace_inside' if outside.is_empty else 'clip_outside',why=f'{BUFFER_M:g}m camera path rebuild',removed_area_m2=g.intersection(region).area))
        if outside.area>1e-10:
            P=poly3(o);ts=earclip(P[:,:2])[0]
            # Intersect each original rendered triangle: outside surface remains exactly linear.
            for a,b,c in ts:
                tri=Polygon(P[[a,b,c],:2]);cut=tri.intersection(outside)
                for xy in triangles(cut,cell=1e6):
                    z=tri_z(P,[(a,b,c)],xy)
                    n=dict(o,id=newid('outside'),poly=np.c_[xy,z].tolist(),provenance=MODULE+': exact outside clip; original rendered triangle height retained');objs.append(n)
            boundary=g.intersection(region.boundary)
            if not boundary.is_empty:
                xy=np.asarray(shapely.get_coordinates(boundary))[:,:2]
                if len(xy):
                    zz=oldsurface.z(xy);ok=np.isfinite(zz);seam_xy.extend(xy[ok]);seam_z.extend(zz[ok])
    # Project collar samples onto the EXACT seam and sample original rendered
    # triangles there. A 16 m collar spreads legacy height offsets gently.
    # No nearest endpoint stepping or invented elevation on the seam.
    seam_kd=cKDTree(np.asarray(seam_xy)) if seam_xy else None
    seam_values=np.asarray(seam_z)
    zcache={}
    def zf(xy,cat):
        xy=np.asarray(xy);z=field.z(xy,cat)
        d=shapely.distance(shapely.points(xy),region.boundary)
        near=np.flatnonzero(d<16.)
        for j in near:
            key=tuple(xy[j])
            if key not in zcache:
                ln=shapely.shortest_line(Point(xy[j]),region.boundary)
                pt=np.asarray(ln.coords)[-1,:2]
                zz=oldsurface.z(pt[None])[0]
                if not np.isfinite(zz):
                    # Numerical boundary points can lie 1e-12 outside a cap.
                    # Probe both sides 0.1 mm; preserve the exterior top.
                    vec=xy[j]-pt;vec/=max(np.linalg.norm(vec),1e-12)
                    vv=oldsurface.z(np.array([pt+vec*.0001,pt-vec*.0001]))
                    zz=np.nanmax(vv) if np.isfinite(vv).any() else np.nan
                if not np.isfinite(zz) and seam_kd is not None:
                    sd,sj=seam_kd.query(pt)
                    sw=max(0.,1-sd/16.)
                    zz=z[j]*(1-sw)+seam_values[sj]*sw
                zcache[key]=zz
            zz=zcache[key]
            if np.isfinite(zz):
                w=max(0.,1-d[j]/16.)
                z[j]=z[j]*(1-w)+zz*w
        return z
    # Curb is outside road: 20 cm strip, clipped to non-road ground.
    curb=road.buffer(.20,join_style=1).difference(road).intersection(region) if not road.is_empty else Polygon()
    # Omit artificial camera-buffer end caps: curbs only along actual map boundary.
    curb=curb.difference(region.boundary.buffer(.201))
    curb=shapely.set_precision(clean(curb),1e-6);walk=walk.difference(curb);terrain=region.difference(unary_union([road,walk,curb]))
    assert terrain.intersection(road).area<1e-5, 'Partition overlay failed'
    for cat,g in [('road',road),('sidewalk',walk),('terrain',terrain)]:
        for xy in triangles(g):
            objs.append(make_object(newid(cat),cat,xy,zf(xy,cat),.08 if cat=='terrain' else .12))
    def curb_z(xy):
        xy=np.asarray(xy);zr=zf(xy,'road');zt=zf(xy,'terrain')
        if not original_walk.is_empty:
            near_walk=shapely.distance(shapely.points(xy),original_walk)<.25
            zt=np.where(near_walk,zf(xy,'sidewalk'),zt)
        d=shapely.distance(shapely.points(xy),road)
        return zr+(zt-zr)*np.clip(d/.20,0,1)
    curb_exceptions=[]
    runs=[]
    for p in polygons(curb):
        # Split closed strips at two natural joins, never into cell fragments.
        pending=[p]
        while pending:
            q=pending.pop()
            if not q.interiors:
                runs.append(q);continue
            hole=Polygon(q.interiors[0]);pt=hole.representative_point();x0,y0,x1,y1=q.bounds
            cut=LineString([(x0-1,pt.y),(x1+1,pt.y)])
            children=polygons(split(q,cut))
            if len(children)<=1:
                cut=LineString([(pt.x,y0-1),(pt.x,y1+1)]);children=polygons(split(q,cut))
            if len(children)<=1:
                for xy in triangles(q):
                    objs.append(make_object(newid('curb'),'curb',xy,curb_z(xy),.18))
                curb_exceptions.append(dict(why='closed strip could not split into simple runs; triangulated'))
            else:pending.extend(children)
    for run,p in enumerate(runs):
        p=shapely.segmentize(p,1.);xy=np.asarray(p.exterior.coords)[:-1,:2];z=curb_z(xy)
        o=make_object(newid('curb'),'curb',xy,z,.18,curb_run=run)
        if defect_geometry(poly3(o),'curb'):
            for q in triangles(p):objs.append(make_object(newid('curb'),'curb',q,curb_z(q),.18,curb_run=run))
            curb_exceptions.append(dict(run=run,why='earclip unsafe run triangulated to avoid fan'))
        else:objs.append(o)
    # Absolute LiDAR validation uses the independent legacy ground reference,
    # not the smoothed reconstruction field. Shared XYZ vertices are repaired
    # once, preventing cracks between adjacent mesh triangles.
    candidates=[(i,poly3(o)) for i,o in enumerate(objs) if str(o.get('id','')).startswith(MODULE+'_') and '_outside_' not in str(o.get('id','')) and is_ground(o)]
    correction_rows=[]
    if candidates:
        allp=np.concatenate([p for _,p in candidates]);unique,inverse=np.unique(allp,axis=0,return_inverse=True)
        lz,lt=field.reference(unique[:,:2],unique[:,2]);bad=np.isfinite(lz)&(np.abs(unique[:,2]-lz)>lt)
        fixed=unique.copy();fixed[bad,2]=lz[bad]
        st=0
        for i,p in candidates:
            ix=inverse[st:st+len(p)];st+=len(p)
            if bad[ix].any():
                correction_rows.append(dict(id=objs[i]['id'],n_vertices=int(bad[ix].sum()),max_delta_m=float(np.max(np.abs(fixed[ix,2]-p[:,2])))))
                objs[i]=dict(objs[i],poly=fixed[ix].tolist())
    # Measure geometric coverage independently of the generation partitions.
    newgeos=[geom(o) for o in objs if is_ground(o) and str(o.get('id','')).startswith(MODULE+'_') and '_outside_' not in str(o.get('id',''))]
    cover=unary_union(newgeos)
    coverage=dict(missing_m2=region.difference(cover).area,extra_m2=cover.difference(region).area,
                  overlap_m2=max(0.,sum(g.area for g in newgeos)-cover.area))
    if coverage['missing_m2']>.01 or coverage['extra_m2']>.01 or coverage['overlap_m2']>.01:
        raise ValueError('Ground coverage failed: '+str(coverage))
    # Paint must follow the actual rendered road triangles, including collar.
    road_surface=Surface(objs)
    for i,o in enumerate(objs):
        if o.get('kind')=='stuff' and o.get('category') in OVERLAYS and 'poly' in o:
            pp=poly3(o); inside=shapely.intersects(shapely.points(pp[:,:2]),region)
            zz=road_surface.z(pp[:,:2]);m=inside&np.isfinite(zz)
            if m.any():
                pp[m,2]=zz[m]+.020;objs[i]=dict(o,poly=pp.tolist())
    new=dict(scene,objects=objs)
    oldnonground=[o for o in scene['objects'] if not is_ground(o) and not(o.get('kind')=='stuff' and o.get('category') in OVERLAYS)]
    newnonground=[o for o in objs if not is_ground(o) and not(o.get('kind')=='stuff' and o.get('category') in OVERLAYS)]
    assert oldnonground==newnonground,'Non-ground preservation failed'
    # Independent seam-height audit, after absolute height corrections.
    boundary_samples=[]
    for o in objs:
        if not(is_ground(o) and str(o.get('id','')).startswith(MODULE+'_') and '_outside_' not in str(o.get('id',''))):continue
        pp=poly3(o);d=shapely.distance(shapely.points(pp[:,:2]),region.boundary)
        boundary_samples.extend(pp[d<2e-6,:2])
    seam_audit=dict(n_samples=0,n_over_5cm=0,max_delta_m=0.,samples=[])
    if boundary_samples:
        pts=np.unique(np.asarray(boundary_samples),axis=0)
        oldz=oldsurface.z(pts);newz=Surface([o for o in objs if str(o.get('id','')).startswith(MODULE+'_') and '_outside_' not in str(o.get('id',''))]).z(pts);ok=np.isfinite(oldz)&np.isfinite(newz)
        dd=np.abs(oldz-newz);bad=ok&(dd>.05)
        seam_audit=dict(n_samples=int(ok.sum()),n_over_5cm=int(bad.sum()),max_delta_m=float(np.max(dd[ok])) if ok.any() else 0.,
                        samples=[dict(xy=pts[i].tolist(),old_z=float(oldz[i]),new_z=float(newz[i])) for i in np.flatnonzero(bad)])
    old_ids={o['id'] for o in scene['objects']}
    records.extend(dict(id=o['id'],action='add',why=o.get('provenance'),category=o.get('category')) for o in objs if o['id'] not in old_ids)
    before_support=support_report(scene,oldsurface,region)
    after_support=support_report(new,Surface(objs),region)
    # Compare entities already problematic on the source ground separately.
    old_issue={r['id']:r for r in before_support}
    introduced=[r['id'] for r in after_support if r['id'] not in old_issue]
    return new,dict(changes=records,region_area_m2=region.area,buffer_m=BUFFER_M,curb_run_exceptions=curb_exceptions,ghost_bins=field.ghost_bins,
                    lidar_vertex_corrections=correction_rows,coverage=coverage,seam_audit=seam_audit,
                    non_ground_unchanged=True,seam_samples=len(seam_z),support_issues=after_support,
                    support_issues_before=before_support,support_new_entities=introduced)


def load_inputs(inp,key,staging):
    scene=json.load(open(inp));root=Path(staging)
    # maps is a sibling of data/staging; derive it, never embed machine paths.
    candidates=[root.parent/'maps'/'gt_footprints_nullfixed'/f'{key}.json',Path(inp).resolve().parent.parent.parent/'maps'/'gt_footprints_nullfixed'/f'{key}.json',Path.cwd()/'maps'/'gt_footprints_nullfixed'/f'{key}.json']
    mp=next((p for p in candidates if p.exists()),None)
    if mp is None:raise FileNotFoundError('Official map missing: '+str(candidates))
    mapping=json.load(open(mp));region=region_for(scene)
    if not mapping.get('regions',{}).get('drivable_area'):return scene,mapping,region,None
    with np.load(root/key/'materials'/'points_static_sem.npz') as d:
        field=Field(d['xyz'],d['sem'],d['seg_classes'].tolist(),region)
    return scene,mapping,region,field

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--in',dest='inp',required=True);ap.add_argument('--key',required=True);ap.add_argument('--staging',required=True);ap.add_argument('--out',required=True);ap.add_argument('--frozen',action='store_true');ap.add_argument('--detect-only',action='store_true');ap.add_argument('--selfcheck',action='store_true');a=ap.parse_args();start=time.time()
    if not a.detect_only and any((Path(a.out)/n).exists() for n in ('scene.json',MODULE+'_log.json')):raise FileExistsError('Refusing to overwrite existing scene or log')
    scene,mapping,region,field=load_inputs(a.inp,a.key,a.staging)
    skipped=field is None
    before=[] if skipped else detect(scene,mapping,field,region)
    if a.detect_only:print(json.dumps(dict(key=a.key,n_hits=len(before),hits=before,skipped=skipped)));return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'scene.json').exists():raise FileExistsError('Refusing to overwrite '+str(out/'scene.json'))
    new,log=(scene,dict(changes=[],skipped='No polygonal drivable map (Waymo skipped)')) if skipped else rebuild(scene,mapping,field,region)
    after=[] if skipped else detect(new,mapping,field,region)
    log.update(key=a.key,module=MODULE,frozen=a.frozen,detect_before=len(before),detect_after=len(after),hits_before=before,hits_after=after)
    if a.selfcheck and not skipped:log['selfcheck']=dict(base=selfcheck(scene,mapping,field,region),ours=selfcheck(new,mapping,field,region))
    log['seconds']=round(time.time()-start,3)
    with (out/'scene.json').open('x') as f:json.dump(new,f,separators=(',',':'),allow_nan=False)
    with (out/(MODULE+'_log.json')).open('x') as f:json.dump(log,f,indent=1,allow_nan=False)
    print(json.dumps({k:log[k] for k in ('key','detect_before','detect_after','seconds')},ensure_ascii=False),flush=True)
if __name__=='__main__':main()

"""tape_render.py: at render time puts tape on kind=human (people drawn from pose), as in indoor pp_tape2: computed per frame from the drawn torso box and head sphere. install(GR) is called after render_gn."""
import os
import sys
sys.path.insert(0,(os.environ["V2B_HV"] + '/help9/mv7')); sys.path.insert(0,(os.environ["V2B_HV"] + '/help9/d8'))
import pp_tape2 as P2
_seen={}
def install(GR):
    if getattr(GR,"_tape_render",False): return
    oi0=GR.object_instances
    def oi(o,f,outdoor,L0,cache):
        r=oi0(o,f,outdoor,L0,cache)
        if o.get("kind")=="human" and r and (o.get("tape") or {}).get("on") and r[-1][0]=="sph":
            t=P2.tape_parts(r,float(o.get("person_h_m") or 1.7),GR)
            k=str(o.get("id")); 
            if k not in _seen:
                _seen[k]=len(t); print("TAPE",k[:24],"parts",[p[0] for p in r][-4:],"n",len(r),"tape",len(t),flush=True)
            r=list(r)+t
        return r
    GR.object_instances=oi; GR._tape_render=True

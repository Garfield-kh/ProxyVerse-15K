"""pp_noshadow.install(GR): indoor light sits at the camera, so anything within NEAR metres of the lens (the wearer hand and forearm) threw a big shadow on the floor. Those triangles no longer cast. Renderer file untouched."""
import torch
NEAR=.9
def install(GR):
    if getattr(GR,"_pp_ns",False): return
    orig=GR._shadow
    def sh(raster,tri,Pw,n,hit,outdoor,c2w,depth,caster=None):
        if not outdoor and len(tri):
            cam=torch.as_tensor(c2w[:3,3],device=tri.device,dtype=tri.dtype); far=(tri-cam).norm(dim=-1).max(dim=1).values>NEAR; tri=tri[far]
        return orig(raster,tri,Pw,n,hit,outdoor,c2w,depth,caster)
    GR._shadow=sh; GR._pp_ns=True
    # the indoor palette recolours every non-human object by category: sleeve and phone keep their own rgb (call after other_palette.install)
    oi0=GR.object_instances
    def oi(o,f,outdoor,L0,cache):
        r=oi0(o,f,outdoor,L0,cache)
        if str(o.get("id","")).startswith(("wearer_forearm","wearer_uarm","wearer_phone")) and o.get("lparts") and o["lparts"][0].get("rgb") is not None:
            c=tuple(o["lparts"][0]["rgb"]); return [(m,M,c) for m,M,_ in r]
        return r
    GR.object_instances=oi

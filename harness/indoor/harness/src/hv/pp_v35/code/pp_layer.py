#!/usr/bin/env python
"""pp_layer.py KEY SCENE_JSON T0 T1 OUTDIR   people-and-hands layer for one window of one recording.
Input: SCENE_JSON = any scene with static objects, floors and frames on the recording clock (t in seconds).
Output in OUTDIR:
  scene_pp.json   the scene on every 15 fps frame of [T0,T1): static objects kept, old people and wearer objects replaced
  layer.json      only the new objects (people pp_*, hands wearer_*) and the dense frames, to merge into another scene
  report.json     per person: before/after float, under floor, penetration, slide, jumps, seat stretches; hands: frames, jitter, phone; ghost: persons drawn with no mask under them
  frames/ cameras.json sam/ tracks.* phmr.pkl   work files; a rerun reuses them
Env: PP_GPU (default 0), PP_RENDER=1 also writes video.mp4 (photo | input | new). PP_SAM2=1: hand, person and phone masks in one batched pass (pp_sam2.py).
Sources: EgoBody keys (ego_*) use continuous GT SMPL-X. Nymeria uses PromptHMR-Vid at 15 fps, observer root from the GT head. Other datasets: not wired, exits 3."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_CONDA = _v2b_os.environ["V2B_CONDA"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import sys,os,json,subprocess
X=os.path.dirname(os.path.abspath(__file__)); Y=(V2B_CONDA + "/envs/main/bin/python"); PH=(V2B_CONDA + "/envs/v2b_phmr/bin/python"); JO=(V2B_CONDA + "/envs/v2b_josh/bin/python"); TP=(V2B_PROJ)
K,SC,T0,T1,N=sys.argv[1:6]; SC=os.path.abspath(SC); N=os.path.abspath(N); os.makedirs(N,exist_ok=True); G=os.environ.get("PP_GPU","0")
env=dict(os.environ,PYTHONNOUSERSITE="1",NUMPY_MADVISE_HUGEPAGE="0",OMP_NUM_THREADS="4",CUDA_VISIBLE_DEVICES=G,HG_TORCH_GPUS=G,DN_SAM=N+"/sam")
def run(*a,cwd=N,e=env):
    print("+"," ".join(a)[:160],flush=True); subprocess.run(a,cwd=cwd,env=e,check=True)
ego=K.startswith("ego_")
if not ego and not K.startswith("nym_"): print("dataset not wired:",K); sys.exit(3)
if not os.path.exists(N+"/cameras.json"):
    if ego: run(PH,X+"/pp_ego.py",K,T0,T1,N,SC)
    else:
        seq=json.load(open(f"{TP}/data/indoor_v30/nymeria_work/segs/{K}/seg.json"))["seq"]; run(Y,X+"/old/dn_frames.py",seq,K,T0,T1,"15",N)
run(Y,X+"/old/dn_scene.py",SC,N+"/now.json",N,"hold")
if ego:
    run(Y,X+"/pp_egomerge.py",N); out=N+"/pp_v2.json"; hands={}
else:
    if os.environ.get("PP_SAM2") and not os.path.exists(N+"/SAM_OK"): run(JO,X+"/pp_sam2.py",N,K,N+"/sam",N+"/sam_phone"); open(N+"/SAM_OK","w").close(); open(N+"/PHONE_OK","w").close()
    if not os.path.exists(N+"/SAM_OK"): run(JO,X+"/old/dn_sam.py",N,K,N+"/sam"); open(N+"/SAM_OK","w").close()
    if not os.path.exists(N+"/phmr.pkl"):
        run(Y,X+"/pp_track.py",N,K,N+"/now.json")
        e2=dict(env,TORCH_HOME=f"{TP}/data/_scout/humans_temporal_r2/_phmr_cache/torch_hub",HF_HOME=f"{TP}/data/_scout/humans_temporal_r2/_phmr_cache/hf",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        run(PH,"-u",X+"/pp_phmr.py",N,K,cwd=f"{TP}/third_party/PromptHMR",e=e2)
    if not os.path.exists(N+"/PHONE_OK"): run(JO,X+"/pp_samphone.py",N,K,N+"/sam_phone"); open(N+"/PHONE_OK","w").close()
    run(Y,X+"/pp_hand.py",K,N+"/now.json",N+"/hand.json"); run(Y,X+"/pp_people.py",N,K,N+"/now.json",N+"/ppl.json")
    a=json.load(open(N+"/ppl.json")); b=json.load(open(N+"/hand.json")); a["objects"]=[o for o in a["objects"] if not str(o.get("id")).startswith("wearer_")]+[o for o in b["objects"] if str(o.get("id")).startswith("wearer_")]; out=N+"/scene_pp.json"; json.dump(a,open(out,"w")); hands=json.load(open(N+"/hand.json.hand.json"))
    run(Y,X+"/pp_ghost.py",N,K,N+"/now.json",N+"/ppl.json")
s=json.load(open(out))
if out!=N+"/scene_pp.json": json.dump(s,open(N+"/scene_pp.json","w"))
new=[o for o in s["objects"] if str(o.get("id")).startswith(("pp_","wearer_"))]
json.dump(dict(key=K,t0=float(T0),t1=float(T1),fps=round((len(s["frames"])-1)/max(s["frames"][-1]["t"]-s["frames"][0]["t"],1e-6),2),width=s["width"],height=s["height"],frames=s["frames"],objects=new),open(N+"/layer.json","w"))
pr=json.load(open(N+"/ppl.json.rep.json")) if os.path.exists(N+"/ppl.json.rep.json") else dict(src="GT")
gh=json.load(open(N+"/ppl.json.ghost.json")) if os.path.exists(N+"/ppl.json.ghost.json") else None
json.dump(dict(people=pr,ghost=gh,hands={k:v for k,v in hands.items() if k not in("per_frame","rejlog")}),open(N+"/report.json","w"),indent=0)
if os.environ.get("PP_RENDER"): run(Y,X+"/pp_render.py",N+"/video.mp4",K,"15","480","input=now.json","new=scene_pp.json")
print("PP_LAYER_OK",N,len(new),"objects",flush=True)

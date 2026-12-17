"""dn_sam.py DN KEY OUT [PART NPART]: h_sam.py on dense frames DN/frames. Same prompts and outputs; frame index = dense index."""
import os as _v2b_os  # harness config: values come from env.sh (see config.example.yaml)
V2B_LOCAL = _v2b_os.environ["V2B_LOCAL"]
V2B_PROJ = _v2b_os.environ["V2B_PROJ"]
import os,sys,json,time,numpy as np,torch
from PIL import Image
P=(V2B_PROJ); sys.path.insert(0,f"{P}/gitclone/JOSH/third_party/sam3")
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
DN,K,out=sys.argv[1:4]; part=int(sys.argv[4]) if len(sys.argv)>4 else 0; npart=int(sys.argv[5]) if len(sys.argv)>5 else 1
ck=os.environ.get("PV_CKPT", "") + "/sam3/sam3.pt"; snap=(V2B_LOCAL + "/.cache/huggingface/hub/models--facebook--sam3/snapshots"); ck=ck if os.path.exists(ck) else [f"{snap}/{d}/sam3.pt" for d in os.listdir(snap) if os.path.exists(f"{snap}/{d}/sam3.pt")][0]; os.makedirs(out,exist_ok=True)
model=build_sam3_image_model(checkpoint_path=ck,load_from_HF=False,device="cuda"); proc=Sam3Processor(model,confidence_threshold=.25)
PR=["hand","gloved hand","human arm","person"]; cam=json.load(open(f"{DN}/cameras.json"))["frames"]; ms=[]; meta=[]; t0=time.time(); N=0
for j,F in enumerate(cam):
    if j%npart!=part: continue
    img=Image.open(f"{DN}/frames/{j:05d}.jpg").convert("RGB"); W,H=img.size; N+=1
    with torch.autocast("cuda",dtype=torch.bfloat16):
        st=proc.set_image(img)
        for p in PR:
            proc.reset_all_prompts(st); r=proc.set_text_prompt(p,st)
            if not len(r["masks"]): continue
            m=r["masks"].detach().float().cpu().numpy(); s_=r["scores"].detach().float().cpu().numpy(); bx=r["boxes"].detach().float().cpu().numpy()
            for k in range(len(s_)):
                mk=m[k].reshape(H,W)>.5
                if mk.sum()<30: continue
                meta.append(dict(frame=j,t=float(F["t"]),j=j,prompt=p,score=round(float(s_[k]),3),box=[round(float(v),1) for v in bx[k]],area=int(mk.sum()),row=len(ms))); ms.append(np.packbits(mk.reshape(-1)))
    if N%100==0: print(K,part,N,round(time.time()-t0),flush=True)
sfx=f".p{part}" if npart>1 else ""
np.savez_compressed(f"{out}/{K}{sfx}.npz",m=np.array(ms) if ms else np.zeros((0,1),np.uint8)); json.dump(dict(key=K,W=W,H=H,n=N,sec_per_frame=(time.time()-t0)/max(N,1),dets=meta),open(f"{out}/{K}{sfx}.json","w")); print(K,part,"DONE",N,len(meta),round((time.time()-t0)/max(N,1),3),flush=True)

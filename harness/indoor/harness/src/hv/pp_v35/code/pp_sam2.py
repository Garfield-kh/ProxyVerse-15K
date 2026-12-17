

import os,sys,json,time,numpy as np,torch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
P=os.environ["V2B_PROJ"]; sys.path.insert(0,f"{P}/gitclone/JOSH/third_party/sam3")
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.data_misc import FindStage,interpolate
from sam3.model import box_ops
DN,K,o1,o2=sys.argv[1:5]; B=int(os.environ.get("PP_SAM_B",8)); TH=.25
snap=os.environ["V2B_LOCAL"] + "/.cache/huggingface/hub/models--facebook--sam3/snapshots"; ck=[f"{snap}/{d}/sam3.pt" for d in os.listdir(snap) if os.path.exists(f"{snap}/{d}/sam3.pt")][0]
os.makedirs(o1,exist_ok=True); os.makedirs(o2,exist_ok=True)
model=build_sam3_image_model(checkpoint_path=ck,load_from_HF=False,device="cuda"); proc=Sam3Processor(model,confidence_threshold=TH)
PR=["hand","gloved hand","human arm","person","cell phone","smartphone"]; NP=len(PR); cam=json.load(open(f"{DN}/cameras.json"))["frames"]; n=len(cam); t0=time.time()
OUT=[dict(ms=[],meta=[]),dict(ms=[],meta=[])]
with torch.autocast("cuda",dtype=torch.bfloat16),torch.inference_mode(): TX=model.backbone.forward_text(PR,device="cuda")
load=lambda j:Image.open(f"{DN}/frames/{j:05d}.jpg").convert("RGB")
@torch.inference_mode()
def run(ch,js):
    b=len(ch); H,W=ch[0].height,ch[0].width
    with torch.autocast("cuda",dtype=torch.bfloat16):
        bo=proc.set_image_batch(ch)["backbone_out"]; bo.update(TX)
        fi=FindStage(img_ids=torch.arange(b,device="cuda").repeat_interleave(NP),text_ids=torch.arange(NP,device="cuda").repeat(b),input_boxes=None,input_boxes_mask=None,input_boxes_label=None,input_points=None,input_points_mask=None)
        o=model.forward_grounding(backbone_out=bo,find_input=fi,geometric_prompt=model._get_dummy_prompt(num_prompts=b*NP),find_target=None)
        pr=(o["pred_logits"].sigmoid()*o["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1); sc=torch.tensor([W,H,W,H],device="cuda"); kept=(pr>TH).cpu()
        for q in range(b*NP):
            k=kept[q]
            if not k.any(): continue
            j=js[q//NP]; p=PR[q%NP]; G=OUT[1 if q%NP>=4 else 0]
            m=(interpolate(o["pred_masks"][q][k.to(pr.device)].unsqueeze(1),(H,W),mode="bilinear",align_corners=False).sigmoid().float()>.5).cpu().numpy().reshape(-1,H,W)
            s_=pr[q][k.to(pr.device)].float().cpu().numpy(); bx=(box_ops.box_cxcywh_to_xyxy(o["pred_boxes"][q][k.to(pr.device)])*sc).float().cpu().numpy()
            for i in range(len(s_)):
                if m[i].sum()<30: continue
                G["meta"].append(dict(frame=j,t=float(cam[j]["t"]),j=j,prompt=p,score=round(float(s_[i]),3),box=[round(float(v),1) for v in bx[i]],area=int(m[i].sum()),row=len(G["ms"]))); G["ms"].append(np.packbits(m[i].reshape(-1)))
    return H,W
pool=ThreadPoolExecutor(4); s=0; H=W=0; nxt=[pool.submit(load,j) for j in range(0,min(B,n))]; lastp=0
while s<n:
    js=list(range(s,min(s+B,n))); ch=[f.result() for f in nxt[:len(js)]]; nxt=[pool.submit(load,j) for j in range(s+len(js),min(s+2*len(js),n))]
    try: H,W=run(ch,js)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache(); assert B>1,"out of memory at batch 1"; B//=2; print("OOM, batch",B,flush=True); nxt=[pool.submit(load,j) for j in range(s,min(s+B,n))]; continue
    s+=len(js)
    if s-lastp>=400: lastp=s; print(K,s,n,round(time.time()-t0),flush=True)
sec=(time.time()-t0)/max(n,1)
for G,out in zip(OUT,(o1,o2)):
    np.savez_compressed(f"{out}/{K}.npz",m=np.array(G["ms"]) if G["ms"] else np.zeros((0,1),np.uint8)); json.dump(dict(key=K,W=W,H=H,n=n,sec_per_frame=sec,dets=G["meta"]),open(f"{out}/{K}.json","w"))
print(K,"DONE",n,len(OUT[0]["meta"]),len(OUT[1]["meta"]),round(sec,3),"s/frame",round(time.time()-t0),"s",flush=True)

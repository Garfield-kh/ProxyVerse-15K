#!/usr/bin/env python
"""hand_layer.py WIN IN OUT LOG [--mode on|off]   (fix2_hand)  wearer hand / phone layer switch, run right before render
(same call shape as batch/ppl_steps.sh: WIN IN OUT LOG).
Root cause it fixes: gpu_render._prep drops every indoor non-stuff object whose max(boxes[0].size) < min_size (0.12 m), for ALL frames.
 The wearer hand boxes (template hand_v4, lparts_size 0.18) are sized from the photo mask at their depth, mostly 0.09-0.12 m, so whether a
 window shows the wearer's hand depends on the size of its first box: in the checker H list 62 of 102 flagged moments had the hand in
 scene.json but cut by this rule (51 all hands cut, 11 one side cut).
--mode on (default): every wearer_* object with lparts whose first box is under the cut gets all box sizes AND lparts_size multiplied by
 the same k = 0.125 / max(boxes[0].size). local_parts() draws parts at box.size / lparts_size, so the picture is identical, only the cut no
 longer fires. Objects get "hl_k" = k. Centres, rotations, frames untouched. Nothing else in the scene changes.
Only the local_parts() render path (production render mode L1, kind != human) is picture-identical; L0 renders would change.
 Degenerate boxes (first box < 0.02 m) or lparts_size < 1 mm are left alone.
--mode off: all wearer_* objects (hands, forearms, upper arms, phone) removed -> a consistent "no wearer layer" film.
LOG: json with per-object first-box size, k, and counts."""
import sys,json
a=[x for x in sys.argv[1:] if not x.startswith("--")]; WIN,IN,OUT,LOG=a[:4]
MODE=sys.argv[sys.argv.index("--mode")+1] if "--mode" in sys.argv else "on"; assert MODE in("on","off"),"--mode on|off"
CUT=float(sys.argv[sys.argv.index("--cut")+1]) if "--cut" in sys.argv else .12; TGT=CUT*1.04   # --cut must equal the renderer min_size (passes() default 0.12)
s=json.load(open(IN)); rep=dict(win=WIN,mode=MODE,objects={},cut_before=0,cut_after=0)
keep=[]
for o in s["objects"]:
    i=str(o.get("id",""))
    if not i.startswith("wearer_"): keep.append(o); continue
    if MODE=="off": rep["objects"][i]=dict(removed=True); continue
    if not o.get("boxes") or "poly" in o: keep.append(o); continue
    m=max(o["boxes"][0]["size"]); cut=o.get("kind")!="stuff" and m<CUT; rep["cut_before"]+=int(cut)
    k=1.0
    ref=o.get("lparts_size") or list(o["boxes"][0]["size"]); ref=[float(ref)]*3 if isinstance(ref,(int,float)) else [float(v) for v in ref]
    if cut and o.get("lparts") and o.get("kind")!="human" and m>=.02 and min(ref)>=1e-3:   # local_parts() path only (L1 render, not L0)
        k=TGT/m
        o["lparts_size"]=[v*k for v in ref]
        for b in o["boxes"]: b["size"]=[v*k for v in b["size"]]
        o["hl_k"]=round(k,4)
    rep["cut_after"]+=int(o.get("kind")!="stuff" and max(o["boxes"][0]["size"])<CUT)
    rep["objects"][i]=dict(first=round(m,4),k=round(k,4),frames=len(o["boxes"])); keep.append(o)
s["objects"]=keep
json.dump(s,open(OUT,"w")); json.dump(rep,open(LOG,"w"),indent=1)
print(json.dumps(dict(win=WIN,mode=MODE,cut_before=rep["cut_before"],cut_after=rep["cut_after"])))

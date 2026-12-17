#!/usr/bin/env python
"""winscene.py WINDOW_SCENE DS_FINAL OUT: the reference's window scene with its static pieces swapped for DeepSeek's. People, wearer hands, forearms, phone (kind human, dynamic) stay exactly as the reference's layer. Prints counts."""
import json,sys
w=json.load(open(sys.argv[1])); d=json.load(open(sys.argv[2]))
keep=[o for o in w["objects"] if o.get("kind") in("human","dynamic")]; st=[o for o in d["objects"] if o.get("kind") not in("human","dynamic")]
for o in st: o["category"]=str(o.get("category")).split("__#")[0]
w["objects"]=st+keep; json.dump(w,open(sys.argv[3],"w")); print("static",len(st),"layer",len(keep))

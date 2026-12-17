

import argparse, json, os
a = argparse.ArgumentParser(); a.add_argument("--key", required=True); a.add_argument("--in", dest="i", required=True); a.add_argument("--out", required=True); x = a.parse_args()
S = json.load(open(x.i)); n = 0
for o in S["objects"]:
    if str(o.get("category")).lower() == "bridge":
        for p in o.get("parts") or []:
            if p.get("rgb") is None: p["rgb"] = [.72, .72, .72]; n += 1
os.makedirs(x.out, exist_ok=True); json.dump(n, open(x.out + "/cat_color_log.json", "w"))
if n: json.dump(S, open(x.out + "/scene.json", "w"))
print("CAT_COLOR", n)

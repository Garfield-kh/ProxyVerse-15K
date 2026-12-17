#!/usr/bin/env python
import os
# a5: physai night flag for the gold tree modules, same rule as qa_tree v4eval/brightness_night_v1.json (m_crown_carve_v5 docstring):
# night = mean image brightness < 45 OR (sky-band (top 25 %) median < 60 AND mean < 88); 5 evenly spaced frames, grey, 1/4 size (sky_bright_v1.py).
# output value per key = mean brightness, or 0.0 when night (m_crown_carve_v5 reads value < NIGHT_B=45 as night).
import json, glob, sys, cv2, numpy as np
V2 = (os.environ["V2B_PROJ"] + '/blockout/gold_seqrun_v20/v2far'); out = {}; info = {}
for k in [l.strip() for l in open(sys.argv[1]) if l.strip()]:
    fs = sorted(glob.glob(f"{V2}/_staging/{k}/materials/frames_all/*.jpg"))
    if not fs: continue
    mv, sv = [], []
    for f in [fs[int(i * (len(fs) - 1) / 4)] for i in range(5)]:
        im = cv2.imread(f, cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if im is not None: mv.append(float(im.mean())); sv.append(float(np.median(im[: im.shape[0] // 4])))
    m, s = float(np.median(mv)), float(np.median(sv)); night = m < 45 or (s < 60 and m < 88)
    out[k] = 0.0 if night else round(m, 1); info[k] = dict(mean=round(m, 1), sky=round(s, 1), night=night)
json.dump(out, open(sys.argv[2], "w"), indent=0); json.dump(info, open(sys.argv[2].replace(".json", "_info.json"), "w"), indent=0)
print({k: v for k, v in info.items()})

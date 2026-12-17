#!/usr/bin/env python3
"""pm_vlm.py SCENE DET.json OUT.jsonl [--crops DIR] -- targeted Qwen questions for whole-missing-pole candidates (pole_miss_v40)
Each LiDAR candidate column is projected into 2 different frames (reuses best_frames/crop of pole_v39/pole_vlm; red box = pole body, bottom = LiDAR ground),
each asked separately as a 9-way choice; it is a pole only if both answers are pole classes (utility_pole/street_lamp/traffic_signal/sign_pole/plain_pole);
if both types agree that type is used, otherwise plain_pole (plain pole only). Only 1 view -> not added. The production path uses only Qwen."""
import json, os, sys, argparse, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor as E
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pole_v39"))
from pole_vlm import best_frames, crop, call
Q = ("The narrow red box marks a place next to a road. Is there a POLE standing on the ground inside the red box? "
     "Answer with exactly one word:\n"
     "utility_pole = a tall wooden or concrete utility/power pole (often with wires)\n"
     "street_lamp = a street light pole with a lamp head\n"
     "traffic_signal = a pole carrying traffic signal lights\n"
     "sign_pole = a post carrying a road sign or street name sign\n"
     "plain_pole = some other thin metal pole or post\n"
     "tree = a tree trunk or palm trunk\n"
     "building = part of a building, wall, column, fence or bus shelter\n"
     "not_pole = nothing like a pole in the box (car, person, sky, bush, empty)\n"
     "unclear = too dark, too small, or blocked\n"
     "One word only.")
OPT = ("utility_pole", "street_lamp", "traffic_signal", "sign_pole", "plain_pole", "tree", "building", "not_pole", "unclear")
POLE = OPT[:5]

def main():
    a = argparse.ArgumentParser(); a.add_argument("scene"); a.add_argument("det"); a.add_argument("out"); a.add_argument("--crops", default=""); A = a.parse_args()
    S = json.load(open(A.scene)); R = json.load(open(A.det))
    C = [(n, c) for n, c in enumerate(R["cands"]) if c["cand"]]
    if A.crops: os.makedirs(A.crops, exist_ok=True)
    def job(t):
        n, c = t
        F = best_frames(S, np.array(c["xy"]), c["ground"])
        ims = []
        for _, i, uv in F:
            img = cv2.imread(S["frames"][i]["image"]); im = crop(img, uv) if img is not None else None
            if im is not None: ims.append((i, im))
        r = dict(n=n, xy=c["xy"], ground=c["ground"], frames=[i for i, _ in ims])
        if len(ims) < 2: r["ans"] = "no_view"; return r
        per = [call([im], Q, OPT)[0] for _, im in ims]; r["per"] = per
        if all(p in POLE for p in per): r["ans"] = per[0] if len(set(per)) == 1 else "plain_pole"
        else: r["ans"] = "reject"
        if A.crops:
            for i, im in ims: cv2.imwrite(f"{A.crops}/c{n:03d}_f{i}_{r['ans']}_{'-'.join(per)}.jpg", im)
        return r
    with E(int(os.environ.get("VLM_PAR", "6"))) as ex: out = list(ex.map(job, C))
    with open(A.out + ".new", "w") as f:
        for r in out: f.write(json.dumps(r) + "\n")
    os.replace(A.out + ".new", A.out)
    import collections; print(os.path.basename(A.out), len(out), collections.Counter(r["ans"] for r in out).most_common())

if __name__ == "__main__": main()

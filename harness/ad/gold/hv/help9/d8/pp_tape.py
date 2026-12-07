"""Indoor adapter for the shared outdoor person_tape.py (imported, never copied, so algorithm and look stay one module).
# is_observer people are the visible second participant in Nymeria, not the camera wearer: they get tape too.
add(scene) -> scene with front_tape objects. install(GR) -> front_tape keeps its own rgb (the indoor palette recolours by category).
Why an adapter: indoor people carry `src`, not `pose_src`; and a seated person has a short box, which person_tape reads as body height.
So on a private copy: pose_src gets the SMPL source, box height and person_h_m become the standing height. Scene units are metres (pose_units_to_m 1).
Used the same way by gold and DeepSeek renders."""
import os
import sys
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/data/_scout/gold_distill/code/person_tape'))
import person_tape as PT
def _standing(o):
    h = float(o.get("person_h_m") or 1.7)
    q = dict(o, person_h_m=h, pose_src="SMPL " + str(o.get("src") or ""))
    q["boxes"] = [dict(b, size=[b["size"][0], b["size"][1], h]) for b in o.get("boxes") or []]
    return q
def add(sc):
    hs = [_standing(o) for o in sc["objects"] if o.get("kind") == "human" and o.get("category") != "front_tape"]
    d, rep = PT.run(dict(up=sc.get("up", "z"), frames=sc["frames"], objects=hs))
    new = d["objects"][len(hs):]
    return dict(sc, objects=sc["objects"] + new), rep
def install(GR):
    if getattr(GR, "_pp_tape", False): return
    oi0 = GR.object_instances
    def oi(o, f, outdoor, L0, cache):
        r = oi0(o, f, outdoor, L0, cache)
        if o.get("category") == "front_tape" and o.get("lparts"):
            c = tuple(o["lparts"][0]["rgb"]); return [(m, M, c) for m, M, _ in r]
        return r
    GR.object_instances = oi; GR._pp_tape = True

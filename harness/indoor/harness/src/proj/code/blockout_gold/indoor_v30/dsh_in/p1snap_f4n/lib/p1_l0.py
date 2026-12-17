"""L0 input normalisation (local_p1): the gold input package is already normalised (5 fps, undistorted pinhole, GT cameras c2w, metric z-up).
Builds local_p1/<sid>/base/{cameras.json, mesh_crop.npz -> pkg, frames -> pkg frames_all, seg.json}.  usage: python p1_l0.py SID"""
import sys, os, json, numpy as np
from tcommon import *
sid = sys.argv[1]; b = sd(sid); os.makedirs(b, exist_ok=True); pk = pkg(sid)
cm = jload(f"{pk}/materials/cameras.json")
for i, f in enumerate(cm["frames"]):
    assert f["frame"] == i, (sid, i, f["frame"])
jdump(cm, f"{b}/cameras.json")
for src, dst in ((f"{pk}/materials/labels/mesh_crop.npz", f"{b}/mesh_crop.npz"), (f"{pk}/materials/frames_all", f"{b}/frames")):
    if not os.path.lexists(dst):
        os.symlink(src, dst)
man = jload(f"{pk}/MANIFEST.json")
seg = dict(sid=sid, ds=ds_of(sid), n_frames=len(cm["frames"]), W=cm["width"], H=cm["height"], referee=man.get("referee"),
           labels=sorted(os.listdir(f"{pk}/materials/labels")))
jdump(seg, f"{b}/seg.json")
print(sid, "L0 ok", seg["n_frames"], "frames", seg["W"], "x", seg["H"], seg["labels"])

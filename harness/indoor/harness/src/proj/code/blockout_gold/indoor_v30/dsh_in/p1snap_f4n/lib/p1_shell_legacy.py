"""L2 candidate B (local_p1): GT-mesh plane fit (structure_mesh.py: floor / ceiling / wall planes with door openings) converted to blk -> <sid>/l2_planes.json.
Closure of this candidate is done by the W200 lane (inferred walls along open floor edges, GT see-through columns left open).  usage: python p1_shell_legacy.py SID"""
import sys, json
from tcommon import *
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v02"); sys.path.insert(0, f"{P}/code_sim/sim2blockout"); sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
import v02_lib as L, tmpl_ext_v03 as X
X.register()
import conv_v03_old as C, validate_v03 as VV
sid = sys.argv[1]; st = jload(f"{sd(sid)}/structure.json")
sc = {"format": VV.FORMAT_V03, "template_lib_version": VV.TEMPLATE_LIB_V03, "template_lib_base": L.TEMPLATE_LIB, "template_lib_ext": X.EXT_VERSION,
      "classes_version": L.CLASSES_VERSION, "scene_id": sid, "dataset": ds_of(sid), "source_type": "real", "scale_mode": "metric", "outdoor": False, "entities": st["entities"]}
out, stats = C.convert(sc, jload(f"{pkg(sid)}/referee/frames.json"), f"{GOLD}/_staging/{sid}/materials/frames_all", 0)
jdump(dict(objects=out["objects"], note="structure_mesh planes"), f"{od(sid)}/l2_planes.json"); print(sid, "planes", len(out["objects"]))

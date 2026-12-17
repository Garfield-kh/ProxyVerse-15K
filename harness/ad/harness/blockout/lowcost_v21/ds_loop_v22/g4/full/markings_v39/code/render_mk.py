"""render_mk.py: same as tape_v36/render_tape.py (tape people), and additionally colors marking/crosswalk by each object's own color (the original renderer used a uniform gray 0.9 per category, so yellow lines were drawn white).
Usage as render_tape.py: python render_mk.py <render_nup.py|render_gn_v2.py> args..."""
import os
import runpy, sys
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/gold_new')); sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/tape_v36'))
import render_gn as RG, tape_render
tape_render.install(RG.GR)
GR = RG.GR
_sm0 = GR.surface_meshes
PAINT = ("marking", "crosswalk", "road_marking")


def _sm_paint(o, cache):
    r = _sm0(o, cache)
    c = o.get("color")
    if o.get("category") in PAINT and isinstance(c, (list, tuple)) and len(c) >= 3 and all(isinstance(v, (int, float)) for v in c[:3]):
        return [(V, F, tuple(float(v) for v in c[:3])) for V, F, _ in r]
    return r


GR.surface_meshes = _sm_paint
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")

#!/usr/bin/env python
"""physai dataset policy wrapper: run a frozen module with D77 (terrain_inside_drivable) marked NOT EVALUATED when the
segment's drivable map is not an official dataset map (PhysicalAI-AV has no HD map; same policy as the A arm's gate_physai.py:
"D77 no official map, not evaluated").  For official / verified maps D77 runs unchanged.  Usage: python nomap_d77.py MODULE.py [module args...]"""
import os
import runpy, sys
sys.path.insert(0, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/harness_gold_v3/gate/C7'))
import terrain_inside_drivable as T77
_orig = T77.detect
def detect(scene, gt, source_scene=None, allow_derived=False):
    if gt.get("source_kind") != "official_dataset_map" and not (allow_derived and gt.get("source_kind") == "derived_official_GT_paired_road_edges"):
        sys.stderr.write(f"[nomap_d77] D77 not evaluated (map source_kind={gt.get('source_kind')!r}, no official map)\n")
        return dict(items=[], errors=[], overlaps=[], tested=0, not_evaluated="no official dataset map")
    return _orig(scene, gt, source_scene, allow_derived)
T77.detect = detect
mod = sys.argv[1]; sys.argv = sys.argv[1:]
sys.path.insert(0, mod.rsplit("/", 1)[0])
runpy.run_path(mod, run_name="__main__")

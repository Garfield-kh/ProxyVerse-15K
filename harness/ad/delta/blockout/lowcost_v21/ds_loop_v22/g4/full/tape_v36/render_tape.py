import os
import runpy,sys
sys.path.insert(0,(os.environ["V2B_PROJ"] + '/code/blockout_gold/gold_seqrun_v20/gold_new')); sys.path.insert(0,(os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/tape_v36'))
import render_gn as RG, tape_render
tape_render.install(RG.GR)
sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")

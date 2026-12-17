#!/usr/bin/env python
"""err_c for physai keys: eval_g2 (gold_new) unchanged; only adds dataset 'physai' (outdoor) to the eval_far adapter table
(the frozen table knows nuscenes/waymo/... only = the same 'dataset dispatch' gap as the lanes). Same args as eval_g2.py."""
import os
import sys
P = os.environ["V2B_PROJ"]
sys.path.insert(0, f'{P}/code/blockout_gold/gold_seqrun_v20/gold_new'); sys.path.insert(0, f'{P}/code/blockout_gold/gold_seqrun_v20/v2far')
import eval_g2 as E
E.FE.OUTDOOR = dict(E.FE.OUTDOOR, physai=True)
E.main()

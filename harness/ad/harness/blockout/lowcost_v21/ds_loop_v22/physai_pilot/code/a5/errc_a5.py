#!/usr/bin/env python
"""[a5 copy: + shrub family row] err_c for physai keys: eval_g2 (gold_new) unchanged; only adds dataset 'physai' (outdoor) to the eval_far adapter table
(the frozen table knows nuscenes/waymo/... only = the same 'dataset dispatch' gap as the lanes). Same args as eval_g2.py."""
import os
import sys
P = os.environ["V2B_PROJ"]
sys.path.insert(0, f'{P}/code/blockout_gold/gold_seqrun_v20/gold_new'); sys.path.insert(0, f'{P}/code/blockout_gold/gold_seqrun_v20/v2far')
import eval_g2 as E
E.FE.OUTDOOR = dict(E.FE.OUTDOOR, physai=True)
# a5: physai trees carry obj_tmpl family 'shrub', which the per-family diagnostic table does not list -> ValueError whenever the object
# count is unchanged (eval_g2 only builds famid then).  Adding the family only adds one diagnostic row; err_c ('all') is unchanged.
E.FAMS = tuple(E.FAMS) + ('shrub',)
E.main()

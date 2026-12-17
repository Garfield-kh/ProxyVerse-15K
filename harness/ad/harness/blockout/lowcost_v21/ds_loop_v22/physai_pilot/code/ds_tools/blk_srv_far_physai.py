#!/usr/bin/env python
"""physai gold: runs the UNCHANGED v2far tool server blk_srv_far.py with two extra registrations:
  1. dataset "physai" -> pkg_adapter.PkgAdapter (generic staging adapter; staging = v2far/_staging/physai_* symlinks made by the
     physai pilot), outdoor=True;
  2. blk_srv_strictad2 builds its ADCheck only for ds in (waymo, nuscenes); the same ADCheck is also built for physai from
     v2far/_adref/physai_* (adref3_physai.py = the pilot AD reference; no official map -> map items N/A).
Nothing else differs (rule card, AD checks, referee, hd renderer are the v2far ones)."""
import os, sys, runpy
P = os.environ["V2B_PROJ"]
V2C = f"{P}/code/blockout_gold/gold_seqrun_v20/v2far"
sys.path.insert(0, f"{P}/code/blockout_gold/blk_v17")
import pkg_adapter as PA
import blk_srv_free as S
import blk_srv_strictad2 as AD2
PA.OUTDOOR = dict(PA.OUTDOOR, physai=True)
S.C.ADAPTERS["physai"] = PA.make("physai")
_i2 = S.Server.__init__


def _init_physai(self, a):
    _i2(self, a)
    if self.adc is None and self.ds == "physai" and os.path.exists(f"{AD2.REF}/{self.key}/adref.json"):
        self.adc = AD2.AD.ADCheck(f"{AD2.REF}/{self.key}"); self.adc.set_init(self.sc0)
        self.ad0 = self.adc.check(self.sc0)[0]


S.Server.__init__ = _init_physai
sys.argv[0] = f"{V2C}/blk_srv_far.py"
runpy.run_path(f"{V2C}/blk_srv_far.py", run_name="__main__")

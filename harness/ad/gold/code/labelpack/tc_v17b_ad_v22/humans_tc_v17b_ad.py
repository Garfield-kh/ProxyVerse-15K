

import os, sys
P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, f"{P}/code/labelpack/tc_v17b")
import humans_tc_v17b as HB
HB.H3RAW = os.environ["POSE_V2_OUT"].rstrip("/") + "/h3r_raw"
_init = HB.Clip.__init__

def _init_ad(self, ds, clip, sim_weak=False):
    _init(self, ds, clip, sim_weak)
    if self.meta.get("dataset") in ("waymo", "nuscenes"):
        self.metric = True; self.ms = 1.0

HB.Clip.__init__ = _init_ad
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adcls
HB.PERSON = adcls.PersonSet()
if __name__ == "__main__":
    HB.main()

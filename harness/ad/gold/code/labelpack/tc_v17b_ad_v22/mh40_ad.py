

import os, sys
P = (__import__('os').environ['V2B_PROJ'])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{P}/code/labelpack/tc_v17")
import adcls
import mh_tc_v17 as MT
MT.WM.OUT = f"{P}/labels/_tc_v17/tc_v17b/mh_raw40"
MT.WM.PERSON = adcls.PersonSet()
if __name__ == "__main__":
    MT.WM.main()

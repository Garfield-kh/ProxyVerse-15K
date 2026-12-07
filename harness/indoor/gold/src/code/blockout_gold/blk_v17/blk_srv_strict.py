

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blk_srv_free as S
import pkg_adapter as PA
for k, v in PA.ADAPTERS.items():
    S.C.ADAPTERS[k] = v
if __name__ == "__main__":
    S.main()

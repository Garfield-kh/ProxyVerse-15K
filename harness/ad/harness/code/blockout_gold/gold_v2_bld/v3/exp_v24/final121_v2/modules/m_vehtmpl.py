

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, (__import__('os').environ['V2B_PROJ'] + "/code/blockout_gold/gold_v2_bld/v3/sv_v25"))
import w2lib as W
import sv_vehtmpl as T

def detect(S, ctx):
    return [dict(code="VEH_GENERIC", **h) for h in T.detect(S)]

def fix(S, ctx):
    S2, lg = T.fix(S, ctx["key"])
    return S2, dict(summary=lg["summary"], items=lg["log"])

if __name__ == "__main__":
    W.cli("m_vehtmpl", detect, fix)

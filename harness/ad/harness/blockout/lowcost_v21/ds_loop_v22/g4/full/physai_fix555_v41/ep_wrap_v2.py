#!/usr/bin/env python3
"""ep_wrap_v2.py SCRIPT ARGS...: = ep_wrap.py plus two rules: fail immediately if VLM_EP is not set (no silent fallback to a hard-coded old address);
when cls_ask.ask returns bad: (Qwen answered but not with an allowed letter) it is recorded as err:, so cls_ask.main exits non-zero at the end (invalid answers are not answers)."""
import os, sys, runpy
scr = sys.argv[1]; sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(scr)))
ep = os.environ.get("VLM_EP")
if not ep: raise SystemExit("ep_wrap_v2: VLM_EP not set")
sys.path.insert(1, (os.environ["V2B_PROJ"] + '/blockout/lowcost_v21/ds_loop_v22/g4/full/physai_cls_v41'))
import cls_ask; cls_ask.EP = ep
_ask0 = cls_ask.ask
def _ask(p):
    a = _ask0(p)
    return ("err:" + a) if str(a).startswith("bad:") else a
cls_ask.ask = _ask
runpy.run_path(scr, run_name="__main__")

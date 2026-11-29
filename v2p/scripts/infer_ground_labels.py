#!/usr/bin/env python3
"""Command line entry: runs proxyverse_v2p.infer.ground_infer_labels as a script (all arguments are passed through; see --help)."""
import os, runpy, sys
sys.dont_write_bytecode = True
try:
    import proxyverse_v2p  # noqa: F401  (installed with pip install -e .)
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
runpy.run_module("proxyverse_v2p.infer.ground_infer_labels", run_name="__main__", alter_sys=True)

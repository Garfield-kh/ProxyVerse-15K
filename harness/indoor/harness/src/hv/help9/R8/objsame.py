# objsame.py A B : exit 0 = objects equal, 1 = differ, 2 = read error (pfre3 fix)
import json, sys
try:
    a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
    sys.exit(0 if a["objects"] == b["objects"] else 1)
except SystemExit: raise
except Exception: sys.exit(2)

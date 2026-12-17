

import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r12_tools as T

REG_MAX = int(os.environ.get("R12B_REG_MAX", "999"))
SETS = os.environ.get("R12B_SETS", "R;R,C;R,K;R,H;R,G;R,G,H;R,C,H;R,H,K")

def _num(cid):
    m = re.match(r"D(\d+)", str(cid)); return int(m.group(1)) if m else 999

def reg_gate(rg):
    return None if rg is None else sum(int(v["n"] or 0) for k, v in rg.items() if v["sev"] == "gate" and _num(k) <= REG_MAX)

_src_of = T.src_of

def src_of(n):
    if n == "post/ty":
        return T.R("post", "_prep", "ty", "scene.json")
    return _src_of(n)

_postab = T.do_postab

def do_postab(a):
    if not a.sets:
        a.sets = SETS
    print("(R12B: the sets also skip H (ground apron) / G (ground patches); if no set is <= ty, `adopt post/ty` keeps the tree-yield-only version.)")
    return _postab(a)

_post = T.do_post

def do_post(a):
    print("(R12B: if anything is worse than ty, `tmpl postab` also tries skipping H (ground apron) / G (ground patches).)")
    return _post(a)

T.reg_gate = reg_gate; T.src_of = src_of; T.do_postab = do_postab; T.do_post = do_post

if __name__ == "__main__":
    T.main()

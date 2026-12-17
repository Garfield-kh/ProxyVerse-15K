#!/usr/bin/env python3
"""link_code.py [--dry] : make the harness code visible at the paths the stage scripts compose at run time.

The stage scripts build script and module paths from the work roots (V2B_HV, V2B_PROJ), e.g. "$H/R8/phys_fix.py".
This tool places a symlink for every harness file listed in MANIFEST.tsv at its position inside the work roots,
pointing back into the harness (src/... or adapters/...).  It never overwrites an existing file or link that points
elsewhere (reported as SKIP), so pointing V2B_HV at an existing production tree is refused unless --allow-existing.
"""
import os, sys
HR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dry = "--dry" in sys.argv; allow = "--allow-existing" in sys.argv
roots = {k: os.environ.get(k) for k in ("V2B_HV", "V2B_PROJ")}
for k, v in roots.items():
    if not v: sys.exit("set %s first (source env.sh)" % k)
n = skip = same = 0
for l in open(os.path.join(HR, "MANIFEST.tsv")):
    if l.startswith("orig\t"): continue
    _, rel, lk = l.rstrip("\n").split("\t")
    root, sub = lk.split("/", 1)
    dst = os.path.join(roots[root], sub); src = os.path.join(HR, rel)
    if os.path.islink(dst) and os.path.realpath(dst) == os.path.realpath(src): same += 1; continue
    if os.path.lexists(dst):
        skip += 1; print("SKIP existing", dst)
        if not allow: continue
        continue
    if not dry:
        os.makedirs(os.path.dirname(dst), exist_ok=True); os.symlink(src, dst)
    n += 1
# working dirs the drivers cd into (no code inside, must exist)
# people stage (d22/full.sh chain) writes per-recording tables into these help9 sub-dirs and expects them to exist (H3)
PEOPLE_WORKDIRS = ['d9', 'd10/fk', 'd11/handfix', 'd11/pfit', 'd12/armside', 'd12/phys', 'd12/physfit', 'd12/tail', 'd17/arm', 'd17/cross', 'd17/ego', 'd17/grip', 'd17/hold', 'd17/hout', 'd17/idfix', 'd17/merge', 'd17/mirror', 'd17/miss', 'd17/off', 'd17/pe', 'd17/place', 'd17/seam', 'd17/still', 'd17/twin', 'd18/hout', 'd18/hp', 'd20/av', 'd20/gap', 'd20/hb', 'd20/hold', 'd20/hout', 'd20/hp', 'd21/ph', 'd21/ph2', 'd22/s3', 'd6/link']
for d in ("V2B_PROJ/code/blockout_gold/indoor_v30/dsh_in/eval",) + tuple("V2B_HV/help9/" + x for x in PEOPLE_WORKDIRS):
    r, sub = d.split("/", 1)
    if not dry: os.makedirs(os.path.join(roots[r], sub), exist_ok=True)
# ds3 start registry (prep13 adds each recording under a file lock; decide reads the recording note from it): start empty
_si = os.path.join(roots["V2B_PROJ"], "code/blockout_gold/indoor_v30/dsh_in/drv/starts_in.json")
if not dry and not os.path.exists(_si):
    os.makedirs(os.path.dirname(_si), exist_ok=True); open(_si, "w").write("{}\n")
print("linked %d, already %d, skipped %d%s" % (n, same, skip, " (dry run)" if dry else ""))
if skip and not allow: sys.exit(2)

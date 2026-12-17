"""g4/svng2/mv_roots.py: extra multiview roots for the gold side-camera detectors (sv_v25: sv_detect / sv_sidebld /
sv_bldyield / gm_360 gm_counts, all read sv_common.MV).  sv_common.MV is hard-wired to labels/_multiview_v24, which only
holds gold keys; non-gold keys (VAL64, full set) then fail with FileNotFoundError -> GT2n MISSING_INPUT on every stage.
Set MV_ROOTS=rootA:rootB (each root laid out like _multiview_v24: <ds>/<clip>/cameras_mv.json, _check/<file>); then
sv_v25/sv_common.py calls common() and sv_v25/sv_detect.py calls detect() right after their module body.
No MV_ROOTS -> neither is called (original behaviour).  Original files under labels/ are not modified.
Resolution per key: entry <ds>/<clip> (and each _check/<file>) is taken from the FIRST root in MV_ROOTS that has it, then
from labels/_multiview_v24 as last fallback; implemented as a private union dir of symlinks
svng2/_union/<sha1(MV_ROOTS)[:10]>/ refreshed once per process (new keys appear automatically).  A key found nowhere has no
entry -> the detector still raises FileNotFoundError -> MISSING_INPUT (not silent).
detect(): sv_detect.occlusion(key, objs, cache_dir) writes cache_dir/occ_KEY.json through a fixed name occ_KEY.json.tmp;
concurrent gate verdicts of a new key race on it, so occlusion is wrapped with an exclusive flock per key
(svng2/_locks/occ_KEY.lock): the first caller computes + writes, the others then read the cache.  Keys resolved from an
MV_ROOTS root (non-gold) write their cache to svng2/_occ_cache instead of the gold cache dir; gold keys keep the original
cache dir.  (Formerly loaded as an interpreter start-up hook; the code is the same.)"""
import os, sys
_FALL = (os.environ["V2B_PROJ"] + '/labels/_multiview_v24')
_HERE = os.path.dirname(os.path.abspath(__file__))


def _link(dst, src):
    if os.path.islink(dst) and os.readlink(dst) == src:
        return
    tmp = f"{dst}.tmp{os.getpid()}"
    os.symlink(src, tmp); os.replace(tmp, dst)


def _union(roots):
    import hashlib
    U = os.path.join(_HERE, "_union", hashlib.sha1(":".join(roots).encode()).hexdigest()[:10])
    for sub in ("waymo", "nuscenes", "_check"):
        os.makedirs(os.path.join(U, sub), exist_ok=True)
    with open(os.path.join(U, "ROOTS.txt"), "w") as f:
        f.write("\n".join(roots + [_FALL]) + "\n")
    for sub in ("waymo", "nuscenes", "_check"):
        seen = set()
        for r in roots + [_FALL]:
            d = os.path.join(r, sub)
            if not os.path.isdir(d):
                continue
            for n in sorted(os.listdir(d)):
                if n in seen or ".tmp" in n:
                    continue
                p = os.path.join(d, n)
                if sub != "_check" and not os.path.exists(os.path.join(p, "cameras_mv.json")):
                    continue                    # incomplete entry in this root -> look further down the list
                seen.add(n); _link(os.path.join(U, sub, n), p)
    return U


ROOTS = [os.path.abspath(r) for r in os.environ.get("MV_ROOTS", "").split(":") if r]
_state = {}


def _union_dir():
    if "U" not in _state:
        _state["U"] = _union(ROOTS)
    return _state["U"]


def common(mod):
    """sv_common: point MV at the union dir"""
    if ROOTS:
        mod.MV = _union_dir(); mod.MV_ROOTS = ROOTS


def detect(mod):
    """sv_detect: per-key lock around occlusion(); non-gold keys get their own cache dir"""
    if not ROOTS:
        return
    occ0 = mod.occlusion

    def occlusion(key, objs, cache_dir=None, *a, **kw):
        import fcntl
        ds, clip = key.split("_", 1); e = os.path.join(_union_dir(), ds, clip)
        if cache_dir and os.path.exists(e) and not os.path.realpath(e).startswith(os.path.realpath(_FALL) + os.sep):
            cache_dir = os.path.join(_HERE, "_occ_cache"); os.makedirs(cache_dir, exist_ok=True)
        os.makedirs(os.path.join(_HERE, "_locks"), exist_ok=True)
        with open(os.path.join(_HERE, "_locks", f"occ_{key}.lock"), "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            return occ0(key, objs, cache_dir, *a, **kw)
    mod.occlusion = occlusion
